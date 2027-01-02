"""Transformer parts for `generator_type: transformer` and
`critic_type: set_transformer`.

Spec: docs/ai/specs/2026-12-20-generic-generator-design.md. The two models
use attention for different things. The generator attends among the noise
tokens of one row, so its rows stay independent. The critic
(`src.models.critic.SetTransformerCritic`) attends across the rows of a
batch, which is where rows meet.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class SelfAttention(nn.Module):
    """Multi-head self-attention over the tokens of each sequence.

    Written with matmul and softmax, not `F.scaled_dot_product_attention`.
    The critic's gradient penalty differentiates twice through this layer,
    and the trainer reads the attention weights to log their entropy; both
    need the plain operations.
    """

    def __init__(self, width: int, heads: int):
        super().__init__()
        if heads < 1 or width % heads != 0:
            raise ValueError(
                f"heads must divide the width: got width {width}, heads {heads}"
            )
        self.heads = int(heads)
        self.head_dim = width // self.heads
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)

    def _split(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """`(b, t, width)` to q, k, v, each `(b, heads, t, head_dim)`."""
        b, t, _ = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        return qkv[0], qkv[1], qkv[2]

    def _weights(self, q: Tensor, k: Tensor) -> Tensor:
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        return torch.softmax(scores, dim=-1)

    def weights(self, x: Tensor) -> Tensor:
        """Attention probabilities, `(b, heads, t, t)`; each row sums to 1."""
        q, k, _ = self._split(x)
        return self._weights(q, k)

    def forward(self, x: Tensor) -> Tensor:
        b, t, width = x.shape
        q, k, v = self._split(x)
        y = self._weights(q, k) @ v
        return self.out(y.transpose(1, 2).reshape(b, t, width))


class TransformerBlock(nn.Module):
    """Pre-norm block: `x + attn(norm1(x))`, then `x + mlp(norm2(x))`. No dropout."""

    def __init__(self, width: int, heads: int, mlp_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = SelfAttention(width, heads)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, width)
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class TransformerGenerator(nn.Module):
    """A row from its own noise, split into tokens that attend to each other.

        z, latent_dim per row   ->  num_tokens tokens of latent_dim / num_tokens
        each token              ->  Linear to width, plus an embedding of its index
        depth pre-norm blocks, self-attention among the tokens of the same row
        all tokens, flattened   ->  Linear to output_dim  (-> ReLU if output_nonneg)

    Row i depends on z_i alone: the batch dimension is never attended over.
    That is deliberate. On a corpus whose rows have no order, a generator
    whose rows could see each other might arrange one batch to satisfy a set
    critic, and the arrangement would not carry over to a corpus assembled
    from many batches.

    One linear readout maps all tokens to the whole row, so no order is
    assumed among the output coordinates.

    `output_nonneg` follows from the data, not from a choice: the trainer
    refuses it when it contradicts the training rows
    (`check_output_nonneg` in `src.train.train_wgan_gp`). With it the output
    has exact zeros, as SIFT does. The trainer's `normalize_l2` follows when
    `model.output_normalize` is on.

    With `num_components` K the noise is a mixture. The largest of the first K
    entries of z picks one of K components, each equally likely, and the
    component's learned embedding is added to the tokens, which are cut from
    the other entries. A continuous map of one Gaussian cannot tear it into
    separate clusters; a discrete choice can. The choice is read from z, so
    every caller still draws `randn(n, latent_dim)`.
    """

    def __init__(
        self,
        latent_dim: int,
        output_dim: int,
        num_tokens: int,
        width: int,
        depth: int,
        heads: int,
        mlp_dim: int,
        output_nonneg: bool,
        num_components: int = 0,
    ):
        super().__init__()
        token_noise = latent_dim - num_components
        if num_components and (token_noise < 1 or token_noise % num_tokens != 0):
            raise ValueError(
                f"transformer_components must leave noise that the tokens divide: "
                f"got latent_dim {latent_dim}, transformer_components "
                f"{num_components}, transformer_tokens {num_tokens}"
            )
        if num_tokens < 1 or token_noise % num_tokens != 0:
            raise ValueError(
                f"transformer_tokens must divide latent_dim: got latent_dim "
                f"{latent_dim}, transformer_tokens {num_tokens}"
            )
        if depth < 1:
            raise ValueError(f"transformer_depth must be positive, got {depth}")
        self.latent_dim = int(latent_dim)
        self.num_tokens = int(num_tokens)
        self.num_components = int(num_components)
        self.token_dim = token_noise // self.num_tokens
        self.output_nonneg = bool(output_nonneg)
        self.embed = nn.Linear(self.token_dim, width)
        self.pos = nn.Parameter(torch.empty(self.num_tokens, width))
        nn.init.normal_(self.pos, std=0.02)
        if self.num_components:
            # As large as the embedded noise, so components differ from the start.
            self.components = nn.Parameter(
                torch.empty(self.num_components, self.num_tokens, width)
            )
            nn.init.normal_(self.components, std=0.5)
        self.blocks = nn.ModuleList(
            TransformerBlock(width, heads, mlp_dim) for _ in range(depth)
        )
        self.norm = nn.LayerNorm(width)
        self.readout = nn.Linear(self.num_tokens * width, output_dim)

    def forward(self, z: Tensor) -> Tensor:
        n = z.shape[0]
        k = self.num_components
        tokens = z[:, k:].reshape(n, self.num_tokens, self.token_dim)
        h = self.embed(tokens) + self.pos
        if k:
            h = h + self.components[z[:, :k].argmax(dim=1)]
        for block in self.blocks:
            h = block(h)
        x = self.readout(self.norm(h).reshape(n, -1))
        return torch.relu(x) if self.output_nonneg else x
