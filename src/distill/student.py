"""The distillation student: token embeddings in, predicted h at each global layer out.

Two pre-norm transformer blocks with causal attention and RoPE, then one readout per
global layer. A readout is a linear map followed by RMSNorm with Scout's frozen
`input_layernorm` weight for that layer, because real h is exactly such an RMSNorm
output. The frozen embedding table is not part of the module: callers look the tokens
up in Scout's table and pass the rows in.

Design: docs/ai/specs/2026-12-18-scout-distill-design.md.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def rope_tables(T: int, head_dim: int, theta: float) -> tuple[Tensor, Tensor]:
    """cos and sin of pos * theta^(-2i / head_dim), each (T, head_dim / 2), float32."""
    inv = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    ang = torch.arange(T, dtype=torch.float64)[:, None] * inv[None, :]
    return ang.cos().float(), ang.sin().float()


def rope_rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate each pair (x[2i], x[2i+1]) of x (..., T, head_dim) by its position's angle."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: Tensor) -> Tensor:
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight).to(x.dtype)


class Block(nn.Module):
    def __init__(self, d: int, n_heads: int, mlp_hidden: int, eps: float):
        super().__init__()
        self.n_heads = n_heads
        self.norm1 = RMSNorm(d, eps)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d, eps)
        self.gate_up = nn.Linear(d, 2 * mlp_hidden, bias=False)
        self.down = nn.Linear(mlp_hidden, d, bias=False)

    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        T, d = x.shape
        qkv = self.qkv(self.norm1(x)).view(T, 3, self.n_heads, d // self.n_heads)
        q, k, v = qkv.permute(1, 2, 0, 3)  # each (heads, T, head_dim)
        q = rope_rotate(q.float(), cos, sin).to(v.dtype)
        k = rope_rotate(k.float(), cos, sin).to(v.dtype)
        a = F.scaled_dot_product_attention(q[None], k[None], v[None], is_causal=True)
        x = x + self.out(a[0].transpose(0, 1).reshape(T, d))
        gate, up = self.gate_up(self.norm2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


class Student(nn.Module):
    def __init__(
        self,
        *,
        d_in: int,
        d_model: int,
        n_heads: int,
        n_blocks: int,
        mlp_hidden: int,
        n_out: int,
        d_out: int,
        rope_theta: float,
        norm_eps: float,
        embed_scale: float = 1.0,
        norm_weight: Tensor | None = None,
        out_mean: Tensor | None = None,
    ):
        super().__init__()
        if d_model % n_heads or (d_model // n_heads) % 2:
            raise ValueError(
                f"d_model {d_model} must split into {n_heads} heads of even size"
            )
        self._config = dict(
            d_in=d_in,
            d_model=d_model,
            n_heads=n_heads,
            n_blocks=n_blocks,
            mlp_hidden=mlp_hidden,
            n_out=n_out,
            d_out=d_out,
            rope_theta=float(rope_theta),
            norm_eps=float(norm_eps),
        )
        self.norm_eps = float(norm_eps)
        self.embed_proj = nn.Linear(d_in, d_model, bias=False)
        self.blocks = nn.ModuleList(
            Block(d_model, n_heads, mlp_hidden, norm_eps) for _ in range(n_blocks)
        )
        self.final_norm = RMSNorm(d_model, norm_eps)
        self.readout_weight = nn.Parameter(torch.empty(n_out, d_out, d_model))
        self.readout_bias = nn.Parameter(torch.zeros(n_out, d_out))
        if norm_weight is None:
            norm_weight = torch.ones(n_out, d_out)
        if norm_weight.shape != (n_out, d_out):
            raise ValueError(
                f"norm_weight is {tuple(norm_weight.shape)}, need {(n_out, d_out)}"
            )
        # Frozen: Scout's input_layernorm weight per global layer, and 1 / RMS of its
        # embedding table. Buffers, so a checkpoint carries them.
        self.register_buffer("norm_weight", norm_weight.detach().float().clone())
        self.register_buffer("embed_scale", torch.tensor(float(embed_scale)))
        self._rope: tuple[Tensor, Tensor] | None = None

        for name, p in self.named_parameters():
            if p.ndim >= 2 and not name.endswith("bias"):  # readout_bias is (n, D)
                residual_out = name.endswith(("out.weight", "down.weight"))
                std = 0.02 / math.sqrt(2 * n_blocks) if residual_out else 0.02
                nn.init.normal_(p, std=std)
        if out_mean is not None:
            self.init_readout_at_mean(out_mean)

    @torch.no_grad()
    def init_readout_at_mean(self, mean: Tensor) -> None:
        """Start every readout at the mean of real h, (n_out, d_out).

        Real h has a large mean (entries above 100 at the late layers), and a readout
        that starts at a zero bias and random weights is worse than predicting that
        mean for hundreds of steps. With zero weights and the bias along mean / weight,
        every token's prediction is the mean rescaled to an RMSNorm output, and the
        weights then learn only what depends on the token.
        """
        w = self.norm_weight
        if mean.shape != w.shape:
            raise ValueError(f"mean is {tuple(mean.shape)}, need {tuple(w.shape)}")
        u = torch.where(w.abs() > 1e-6, mean.to(w) / w, torch.zeros_like(w))
        rms = u.pow(2).mean(-1, keepdim=True).sqrt()
        if bool((rms <= 0).any()):
            raise ValueError(
                "a layer's mean is zero: it gives the readout no direction"
            )
        self.readout_bias.copy_(u / rms)
        self.readout_weight.zero_()

    def config(self) -> dict:
        """The constructor's scalar arguments; with the state dict, enough to rebuild."""
        return dict(self._config)

    def _rope_tables(self, T: int, device) -> tuple[Tensor, Tensor]:
        if (
            self._rope is None
            or self._rope[0].shape[0] != T
            or self._rope[0].device != device
        ):
            c = self._config
            cos, sin = rope_tables(T, c["d_model"] // c["n_heads"], c["rope_theta"])
            self._rope = (cos.to(device), sin.to(device))
        return self._rope

    def trunk(self, emb: Tensor) -> Tensor:
        """Embedding rows (T, d_in) -> features (T, d_model)."""
        x = self.embed_proj(emb.float() * self.embed_scale)
        cos, sin = self._rope_tables(x.shape[0], x.device)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.final_norm(x)

    def readout(self, z: Tensor, i: int) -> Tensor:
        """Predicted h for output i from trunk features: (T, d_out), float32."""
        with torch.autocast(device_type=z.device.type, enabled=False):
            y = F.linear(z.float(), self.readout_weight[i], self.readout_bias[i])
            y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.norm_eps)
            return y * self.norm_weight[i]

    def forward(self, emb: Tensor) -> Tensor:
        """Every output at once, (n_out, T, d_out). For short sequences and tests: at
        32,768 tokens the trainer and the writers take one readout at a time."""
        z = self.trunk(emb)
        return torch.stack([self.readout(z, i) for i in range(self._config["n_out"])])


def save_student(path: Path, student: Student, **extra) -> None:
    """Write the student beside whatever the caller records about it. Atomic."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    state = {"model": student.config(), "state_dict": student.state_dict(), **extra}
    torch.save(state, tmp)
    tmp.replace(path)


def load_student(path: Path, device="cpu") -> tuple[Student, dict]:
    """Rebuild a student from `save_student`'s file; returns it in eval mode and the
    rest of the checkpoint."""
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    student = Student(**ckpt["model"])
    student.load_state_dict(ckpt["state_dict"])
    return student.to(device).eval(), ckpt
