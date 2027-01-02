from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.models.conditional import FlagConditionedGenerator
from src.models.transformer import TransformerGenerator


class Generator(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        output_dim: int,
        hidden_dims: Iterable[int],
        negative_slope: float = 0.2,
    ):
        super().__init__()
        dims: list[int] = [latent_dim, *list(hidden_dims), output_dim]
        layers = []
        for i in range(len(dims) - 2):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.LeakyReLU(negative_slope=negative_slope, inplace=True))
        layers.append(nn.Linear(dims[-2], dims[-1]))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class LinearSkipGenerator(nn.Module):
    """An MLP trunk plus a full-rank linear map from a separate latent block.

    The latent of size `latent_dim` is split: the first `latent_dim -
    skip_dim` entries feed the trunk (a plain `Generator`), the last
    `skip_dim` entries feed a bias-free linear map `W`. Output is the sum:

        x = trunk(z[:, :t]) + W z[:, t:]        t = latent_dim - skip_dim

    Why: the trunk's Jacobian has rank about 15 on every family measured, so
    its samples lie on a low-dimensional sheet that a per-vector critic
    cannot see and that ANN-difficulty statistics read as "too easy". With
    the skip term, d x / d z_skip = W, so the output's local dimension is at
    least rank(W) whatever the trunk does; the trunk is left to supply the
    structure a Gaussian lacks. See
    docs/ai/specs/2026-09-11-linear-skip-generator-design.md.

    The split lives here rather than in a second latent argument so that
    every sampling site (`sample_generator`, `src.sample.generate`) keeps
    drawing `randn(n, latent_dim)` and checkpoints keep loading from
    `run_config.yaml` unchanged.
    """

    def __init__(
        self,
        latent_dim: int,
        output_dim: int,
        hidden_dims: Iterable[int],
        negative_slope: float = 0.2,
        skip_dim: int | None = None,
        skip_init: str = "orthogonal",
        skip_init_gain: float = 1.0,
    ):
        super().__init__()
        skip_dim = output_dim if skip_dim is None else int(skip_dim)
        if skip_dim <= 0 or skip_dim >= latent_dim:
            raise ValueError(
                f"skip_dim must be in (0, latent_dim); got skip_dim={skip_dim}, "
                f"latent_dim={latent_dim}"
            )
        if skip_init not in ("orthogonal", "identity"):
            raise ValueError(
                f"skip_init must be 'orthogonal' or 'identity', got {skip_init!r}"
            )
        if skip_init == "identity" and skip_dim != output_dim:
            raise ValueError(
                f"identity skip_init needs skip_dim == output_dim; got {skip_dim} != {output_dim}"
            )
        self.skip_dim = skip_dim
        self.trunk_latent_dim = latent_dim - skip_dim
        self.trunk = Generator(
            latent_dim=self.trunk_latent_dim,
            output_dim=output_dim,
            hidden_dims=hidden_dims,
            negative_slope=negative_slope,
        )
        self.skip = nn.Linear(skip_dim, output_dim, bias=False)
        with torch.no_grad():
            if skip_init == "identity":
                self.skip.weight.copy_(torch.eye(output_dim))
            else:
                nn.init.orthogonal_(self.skip.weight, gain=skip_init_gain)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        t = self.trunk_latent_dim
        return self.trunk(z[:, :t]) + self.skip(z[:, t:])

    @torch.no_grad()
    def component_energies(self, z: Tensor) -> dict[str, float]:
        """Mean squared norm of the trunk and skip terms on `z`, the skip
        term's share of the pre-normalisation output energy, and the mean
        |cos| between the two terms.

        These are the quantities docs/datasets/nytimes.md measured on v1's
        checkpoints after the fact: the trunk's energy grew 38x while the
        skip's held near skip_dim, and the per-vector critic could not see
        the balance move. Logged per evaluation so a run shows the drift
        as it happens.
        """
        t = self.trunk_latent_dim
        trunk = self.trunk(z[:, :t]).float()
        skip = self.skip(z[:, t:]).float()
        trunk_energy = float((trunk * trunk).sum(dim=1).mean())
        skip_energy = float((skip * skip).sum(dim=1).mean())
        total = trunk_energy + skip_energy
        cos = torch.nn.functional.cosine_similarity(trunk, skip, dim=1, eps=1e-12)
        return {
            "trunk_energy": trunk_energy,
            "skip_energy": skip_energy,
            "skip_share": skip_energy / total if total > 0.0 else 0.0,
            "trunk_skip_abs_cos": float(cos.abs().mean()),
        }


def _unit(x: Tensor, eps: float) -> Tensor:
    return x / torch.linalg.vector_norm(x, dim=1, keepdim=True).clamp(min=eps)


def _effective_rank(x: Tensor) -> float:
    """exp(Shannon entropy of the covariance eigenvalue ratios): the same
    definition as `src.eval.eda.metrics.effective_rank`, in torch, so this
    module does not import the report.

    The eigendecomposition runs on the CPU even when `x` sits on a GPU. On
    the box (torch 2.13.0+cu126, driver 570.181) `torch.linalg.eigvalsh` on a
    CUDA tensor takes the whole process down with a segfault when it is
    called from inside a training run -- not at the call itself, but at the
    next cuBLAS matmul, which lands in the critic and reads as a critic bug.
    Measured 2026-09-16: jobs `...T074115Z-dbce65` and `...T084249Z-58ed20`
    died that way on the first critic step after an evaluation, while the
    same run with this decomposition on the CPU (`...T091023Z-18c25d`) and
    one with the readout stubbed out (`...T090023Z-8f1ee2`) both completed.
    A segfault cannot be caught, so the trainer's try/except around the
    readout does not help; keeping the decomposition off the GPU does. The
    covariance is `output_dim` square (256 on NYTimes), so both the copy and
    the decomposition are negligible beside one evaluation.
    """
    x = x.detach().float().cpu()
    x = x - x.mean(dim=0, keepdim=True)
    eig = torch.linalg.eigvalsh(x.T @ x / max(x.shape[0] - 1, 1)).clamp(min=0.0)
    ratio = eig / eig.sum().clamp(min=1.0e-12)
    return float(torch.exp(-(ratio * torch.log(ratio + 1.0e-12)).sum()))


class SphericalGenerator(nn.Module):
    """Unit-norm output with a constant residual angle and a residual shape
    conditioned on the trunk.

        u = unit(direction(h)),  h = trunk(z[:, :t])
        v = tangent_out(act(tangent_in(z[:, t:]) * (1 + gamma(h)) + beta(h)))
        t = unit(v - (v . u) u)
        x = cos(r) u + sin(r) t,     r = radius_min + (radius_max - radius_min) sigmoid(radius_raw)

    Why: on NYTimes the linear-skip generator's hubs are rows whose residual
    share is a few percent smaller than their neighbours' (trunk-norm CV
    0.06-0.08 was enough for hubness 17-30; equalising it gave 3-6), and a
    fixed linear residual cannot reach the corpus's local dimension without
    losing its global rank. So the angle `r` is one scalar shared by every
    sample, and the tangent direction's shape follows `h` through the
    per-channel modulation while its magnitude, sin(r), does not. See
    docs/ai/specs/2026-09-15-spherical-generator-design.md.

    Output is unit-norm to float precision, so the trainer's `normalize_l2`
    and the sampler's normalisation are no-ops on it. Under
    `model.output_normalize: false` they are skipped altogether.
    """

    def __init__(
        self,
        latent_dim: int,
        output_dim: int,
        hidden_dims: Iterable[int],
        negative_slope: float = 0.2,
        skip_dim: int | None = None,
        tangent_hidden_dim: int = 512,
        radius_init: float = 0.95,
        radius_min: float = 0.2,
        radius_max: float = 1.5,
        eps: float = 1.0e-8,
    ):
        super().__init__()
        hidden_dims = list(hidden_dims)
        skip_dim = output_dim if skip_dim is None else int(skip_dim)
        if skip_dim <= 0 or skip_dim >= latent_dim:
            raise ValueError(
                f"skip_dim must be in (0, latent_dim); got skip_dim={skip_dim}, "
                f"latent_dim={latent_dim}"
            )
        if not hidden_dims:
            raise ValueError("hidden_dims must not be empty: the tangent head reads h")
        if tangent_hidden_dim <= 0:
            raise ValueError(
                f"tangent_hidden_dim must be positive, got {tangent_hidden_dim}"
            )
        if not 0.0 < radius_min:
            raise ValueError(f"radius_min must be positive, got {radius_min}")
        if not radius_min < radius_init:
            raise ValueError(
                f"radius_min must be below radius_init; got radius_min={radius_min}, "
                f"radius_init={radius_init}"
            )
        if not radius_init < radius_max:
            raise ValueError(
                f"radius_init must be below radius_max; got radius_init={radius_init}, "
                f"radius_max={radius_max}"
            )
        if not radius_max < math.pi / 2:
            raise ValueError(f"radius_max must be below pi/2, got {radius_max}")
        self.skip_dim = skip_dim
        self.trunk_latent_dim = latent_dim - skip_dim
        self.radius_min = float(radius_min)
        self.radius_max = float(radius_max)
        self.eps = float(eps)

        dims = [self.trunk_latent_dim, *hidden_dims]
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.LeakyReLU(negative_slope=negative_slope, inplace=True))
        self.trunk = nn.Sequential(*layers)
        self.direction = nn.Linear(hidden_dims[-1], output_dim, bias=False)
        self.tangent_in = nn.Linear(skip_dim, tangent_hidden_dim)
        # Default init, not zero: the residual's dependence on h exists from
        # step one, which is what the location-dependence test measures.
        self.gamma = nn.Linear(hidden_dims[-1], tangent_hidden_dim)
        self.beta = nn.Linear(hidden_dims[-1], tangent_hidden_dim)
        self.tangent_act = nn.LeakyReLU(negative_slope=negative_slope)
        self.tangent_out = nn.Linear(tangent_hidden_dim, output_dim)
        p = (radius_init - radius_min) / (radius_max - radius_min)
        self.radius_raw = nn.Parameter(torch.tensor(math.log(p / (1.0 - p))))

    @property
    def radius(self) -> Tensor:
        return self.radius_min + (self.radius_max - self.radius_min) * torch.sigmoid(
            self.radius_raw
        )

    def tangent_raw(self, h: Tensor, z_skip: Tensor) -> Tensor:
        """The tangent head's output before projection onto the tangent
        space at u. Exposed so a test can hold the modulation constant and
        confirm the head then stops depending on the trunk."""
        a = self.tangent_in(z_skip) * (1.0 + self.gamma(h)) + self.beta(h)
        return self.tangent_out(self.tangent_act(a))

    def components(self, z: Tensor) -> tuple[Tensor, Tensor]:
        t_dim = self.trunk_latent_dim
        h = self.trunk(z[:, :t_dim])
        u = _unit(self.direction(h), self.eps)
        v = self.tangent_raw(h, z[:, t_dim:])
        v = v - (v * u).sum(dim=1, keepdim=True) * u
        return u, _unit(v, self.eps)

    def forward(self, z: Tensor) -> Tensor:
        u, t = self.components(z)
        r = self.radius
        return torch.cos(r) * u + torch.sin(r) * t

    @torch.no_grad()
    def diagnostics(self, z: Tensor) -> dict[str, float]:
        """Per-evaluation readout: the shared angle, and the effective rank
        of the trunk's direction over `z`, which shows whether u is
        collapsing into a sheet the way linear_skip's trunk did."""
        u, _ = self.components(z)
        return {
            "radius": float(self.radius),
            "direction_effective_rank": _effective_rank(u),
        }


class GatedGenerator(nn.Module):
    """Generate non-negative unit vectors with a learnable point mass at zero.

    The gate is sampled in `eval()` mode too: `eval()` does not switch to a
    deterministic threshold, so two forward passes on the same `z` give
    different supports. That is intentional -- the gate noise is part of the
    generative distribution, not a training-time regularizer like dropout, and
    thresholding at inference would sample from a different distribution than
    the critic was trained against. Callers needing reproducible output should
    seed the global RNG (`torch.manual_seed`) rather than rely on `eval()`.
    """

    def __init__(
        self,
        latent_dim: int,
        output_dim: int,
        hidden_dims: Iterable[int],
        negative_slope: float = 0.2,
        gate_temperature: float = 0.5,
        logit_clamp: float = 10.0,
        eps: float = 1.0e-8,
    ):
        super().__init__()
        hidden_dims = list(hidden_dims)
        if latent_dim <= 0 or output_dim <= 0 or any(dim <= 0 for dim in hidden_dims):
            raise ValueError("model dimensions must be greater than zero")
        if not hidden_dims:
            raise ValueError("GatedGenerator requires at least one hidden dimension")
        if negative_slope < 0:
            raise ValueError("negative_slope must not be negative")
        if gate_temperature <= 0:
            raise ValueError("gate_temperature must be greater than zero")
        if logit_clamp <= 0:
            raise ValueError("logit_clamp must be greater than zero")
        if eps <= 0:
            raise ValueError("eps must be greater than zero")

        dims: list[int] = [latent_dim, *hidden_dims]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.LeakyReLU(negative_slope=negative_slope, inplace=True))
        self.trunk = nn.Sequential(*layers)
        self.magnitude_head = nn.Linear(dims[-1], output_dim)
        self.gate_head = nn.Linear(dims[-1], output_dim)
        self.gate_temperature = float(gate_temperature)
        self.logit_clamp = float(logit_clamp)
        self.eps = float(eps)

    def _sample_gate(self, logits: torch.Tensor) -> torch.Tensor:
        """Sample a hard binary-concrete gate, returned in ``logits.dtype``.

        Draw in float32 under AMP: eps=1e-8 rounds to zero in float16, which
        would leave log(0) capable of poisoning gate gradients. The upcast is
        needed only for the noise sampling itself, so the gate is cast back
        before returning; the module therefore preserves the dtype implied by
        the enclosing autocast region instead of silently promoting it.
        """
        sample_logits = (
            logits.float()
            if logits.dtype in (torch.float16, torch.bfloat16)
            else logits
        )
        u = torch.rand_like(sample_logits).clamp(self.eps, 1.0 - self.eps)
        logistic = torch.log(u) - torch.log1p(-u)
        soft = torch.sigmoid((sample_logits + logistic) / self.gate_temperature)
        hard = (soft > 0.5).to(soft.dtype)
        # Preserve the unit-norm contract even if every stochastic gate in a
        # row is off. This is vanishingly rare at 128 dimensions but otherwise
        # silently produces an invalid zero vector.
        empty = hard.sum(dim=1, keepdim=True) == 0
        fallback = F.one_hot(sample_logits.argmax(dim=1), sample_logits.shape[1]).to(
            hard.dtype
        )
        # Note: on a rescued row the straight-through gradient still comes from
        # `soft`, i.e. from the gate the forward pass did *not* take. This is
        # the one place forward and backward genuinely disagree. It is harmless
        # in practice -- the rescued coordinate is the argmax logit, so `soft`
        # is its largest entry anyway, and all-off rows are vanishingly rare at
        # d=128 -- so the behaviour is left as is.
        hard = torch.where(empty, fallback, hard)
        return (hard + soft - soft.detach()).to(logits.dtype)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.trunk(z)
        # The gate fallback rescues a row whose gates all close, but not one
        # whose magnitudes all underflow: softplus saturates to exactly 0.0
        # below about -90 in float32, and a rescued gate over a zero magnitude
        # still normalizes to the zero vector. Floor the magnitude above `eps`
        # so the unit-norm contract holds under divergence too -- a floor at or
        # below `eps` would not, since the norm would stay inside the clamp
        # below. Exact zeros are unaffected: those come from the gate.
        magnitude = F.softplus(self.magnitude_head(h)).clamp(min=self.eps * 100.0)
        raw_logits = self.gate_head(h)
        logits = self.logit_clamp * torch.tanh(raw_logits / self.logit_clamp)
        x = self._sample_gate(logits) * magnitude
        norm = torch.linalg.vector_norm(x, dim=1, keepdim=True)
        return x / torch.clamp(norm, min=self.eps)


class StructuredGateGenerator(nn.Module):
    """Gated generator whose support statistics match SIFT's measured shape.

    `GatedGenerator` samples every coordinate's gate independently at a rate
    the trunk controls, so its non-zero count is Binomial(d, p) with standard
    deviation sqrt(d p (1-p)) -- about 4.76 at d=128, p=0.77. Real SIFT
    measures 14.45. That is an expressiveness ceiling, not a tuning problem:
    no parameter setting of independent gates reaches it.

    Three additions lift it, each targeting a measured property of the real
    descriptors (see tools/probes/):

    1. A per-vector scalar added to every gate logit, making the non-zero
       count a mixture of binomials whose variance the trunk can learn.
    2. A convolution over the logits reshaped to the (4,4,8) descriptor grid,
       producing the measured local correlation (Task 2).
    3. Smoothing of the gate *noise* with a fixed kernel, so sampling is
       correlated and not merely the logits (Task 3).

    Deliberately not a subclass of GatedGenerator: v2 is the frozen baseline
    this variant is measured against, and inheritance would let a change to
    it silently move the comparison.
    """

    def __init__(
        self,
        latent_dim: int,
        output_dim: int,
        hidden_dims: Iterable[int],
        negative_slope: float = 0.2,
        gate_temperature: float = 0.5,
        logit_clamp: float = 10.0,
        layout: Sequence[int] = (4, 4, 8),
        gate_kernel: int = 3,
        noise_kernel_sigma: float = 0.65,
        eps: float = 1.0e-8,
    ):
        super().__init__()
        hidden_dims = list(hidden_dims)
        layout = tuple(int(v) for v in layout)
        if latent_dim <= 0 or output_dim <= 0 or any(dim <= 0 for dim in hidden_dims):
            raise ValueError("model dimensions must be greater than zero")
        if not hidden_dims:
            raise ValueError(
                "StructuredGateGenerator requires at least one hidden dimension"
            )
        if negative_slope < 0:
            raise ValueError("negative_slope must not be negative")
        if gate_temperature <= 0:
            raise ValueError("gate_temperature must be greater than zero")
        if logit_clamp <= 0:
            raise ValueError("logit_clamp must be greater than zero")
        if eps <= 0:
            raise ValueError("eps must be greater than zero")
        if len(layout) != 3 or any(v <= 0 for v in layout):
            raise ValueError(f"layout must be three positive dimensions, got {layout}")
        if layout[0] * layout[1] * layout[2] != output_dim:
            raise ValueError(
                f"layout {layout} has {layout[0] * layout[1] * layout[2]} cells "
                f"but output_dim is {output_dim}"
            )
        if gate_kernel < 1 or gate_kernel % 2 == 0:
            raise ValueError(
                f"gate_kernel must be a positive odd number, got {gate_kernel}"
            )
        if noise_kernel_sigma <= 0:
            raise ValueError("noise_kernel_sigma must be greater than zero")

        dims: list[int] = [latent_dim, *hidden_dims]
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.LeakyReLU(negative_slope=negative_slope, inplace=True))
        self.trunk = nn.Sequential(*layers)
        self.magnitude_head = nn.Linear(dims[-1], output_dim)
        self.gate_head = nn.Linear(dims[-1], output_dim)
        # One scalar per vector, broadcast across all coordinates. This is the
        # entire over-dispersion mechanism.
        self.sparsity_head = nn.Linear(dims[-1], 1)
        # Local coupling over the (row, col, orientation) grid. Identity-init
        # so the module starts as an uncoupled gate and learns structure.
        self.gate_coupling = nn.Conv3d(1, 1, kernel_size=gate_kernel, bias=False)
        with torch.no_grad():
            self.gate_coupling.weight.zero_()
            centre = gate_kernel // 2
            self.gate_coupling.weight[0, 0, centre, centre, centre] = 1.0
        self.layout = layout
        self.gate_kernel = int(gate_kernel)
        self.noise_kernel_sigma = float(noise_kernel_sigma)
        self.gate_temperature = float(gate_temperature)
        self.logit_clamp = float(logit_clamp)
        self.eps = float(eps)
        # Fixed, not learned: a trainable noise kernel could be driven toward
        # zero, removing gate stochasticity and collapsing the support
        # distribution -- the failure this class exists to prevent.
        #
        # The flip side is that the default sigma has to be right on its own,
        # since training cannot correct it. 0.65 was picked by sweeping sigma
        # and measuring the resulting gate correlation against the real
        # profile: it lands +0.329 at separation 1 and +0.271 at offset 8,
        # against the measured +0.317 and +0.275.
        #
        # Non-persistent: the kernel is a pure function of `gate_kernel` and
        # `noise_kernel_sigma`, both of which come from the run config. Were it
        # in the state dict, loading a checkpoint trained at one sigma into a
        # model configured with another would silently reinstate the old kernel
        # while `noise_kernel_sigma` still reported the configured value.
        self.register_buffer(
            "noise_kernel",
            self._gaussian_kernel(gate_kernel, noise_kernel_sigma),
            persistent=False,
        )
        self.register_buffer(
            "noise_scale", self._position_noise_scale(output_dim), persistent=False
        )

    @staticmethod
    def _gaussian_kernel(size: int, sigma: float) -> torch.Tensor:
        """Separable 3-D Gaussian, L2-normalised.

        Scaling by the L2 norm rather than the sum is deliberate: convolving
        i.i.d. unit-variance noise with weights w gives variance sum(w^2), so
        an L2-normalised kernel leaves the noise scale unchanged *where the
        convolution sees independent inputs*. It does not at the grid edges:
        replicate padding feeds one draw into several taps, whose coefficients
        add before squaring, so a corner cell would carry about 64% more noise
        std than an interior one. `_position_noise_scale` corrects that
        exactly; this kernel alone does not.
        """
        coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2.0
        line = torch.exp(-(coords**2) / (2.0 * sigma**2))
        kernel = line[:, None, None] * line[None, :, None] * line[None, None, :]
        kernel = kernel / torch.linalg.vector_norm(kernel)
        return kernel.reshape(1, 1, size, size, size)

    def _position_noise_scale(self, output_dim: int) -> torch.Tensor:
        """Per-position reciprocal std of the smoothing map, computed exactly.

        Smoothing is linear, so pushing the `output_dim` one-hot basis vectors
        through it recovers its matrix M, where column j lists the coefficients
        every input draw contributes to output position j. On i.i.d.
        unit-variance noise the output std at j is therefore the L2 norm of
        column j -- padding-induced coefficient sharing included -- and the
        reciprocal restores unit std at every position, not just the interior.
        """
        with torch.no_grad():
            basis = torch.eye(output_dim)
            smoothed = F.conv3d(self._pad_grid(basis), self.noise_kernel)
            column_norms = torch.linalg.vector_norm(
                smoothed.reshape(output_dim, -1), dim=0
            )
        return 1.0 / column_norms

    def _sample_gate(self, logits: torch.Tensor) -> torch.Tensor:
        """Sample a hard binary-concrete gate, returned in ``logits.dtype``.

        Draw in float32 under AMP: eps=1e-8 rounds to zero in float16, which
        would leave log(0) capable of poisoning gate gradients.
        """
        sample_logits = (
            logits.float()
            if logits.dtype in (torch.float16, torch.bfloat16)
            else logits
        )
        u = torch.rand_like(sample_logits).clamp(self.eps, 1.0 - self.eps)
        logistic = self._smooth_noise(torch.log(u) - torch.log1p(-u))
        soft = torch.sigmoid((sample_logits + logistic) / self.gate_temperature)
        hard = (soft > 0.5).to(soft.dtype)
        # Preserve the unit-norm contract even if every gate in a row closes.
        empty = hard.sum(dim=1, keepdim=True) == 0
        fallback = F.one_hot(sample_logits.argmax(dim=1), sample_logits.shape[1]).to(
            hard.dtype
        )
        hard = torch.where(empty, fallback, hard)
        return (hard + soft - soft.detach()).to(logits.dtype)

    def _pad_grid(self, x: torch.Tensor) -> torch.Tensor:
        """Reshape to descriptor grid and apply padding for convolutions.

        Orientation is padded **circularly** -- bin 7 neighbours bin 0, since a
        gradient direction between two bins deposits in both. The 4x4 spatial
        grid is not periodic, so its edges replicate: opposite corners of the
        patch are not neighbours.
        """
        batch = x.shape[0]
        rows, cols, orient = self.layout
        pad = self.gate_kernel // 2
        grid = x.reshape(batch, 1, rows, cols, orient)
        # F.pad's tuple runs last-dim-first: (W, W, H, H, D, D).
        grid = F.pad(grid, (pad, pad, 0, 0, 0, 0), mode="circular")
        grid = F.pad(grid, (0, 0, pad, pad, pad, pad), mode="replicate")
        return grid

    def _couple(self, logits: torch.Tensor) -> torch.Tensor:
        """Mix each gate logit with its neighbours on the descriptor grid."""
        grid = self._pad_grid(logits)
        return self.gate_coupling(grid).reshape(logits.shape[0], -1)

    def _smooth_noise(self, noise: torch.Tensor) -> torch.Tensor:
        """Correlate i.i.d. noise over the descriptor grid.

        Correlated logits with independent noise still sample near
        independently: the correlation has to be in the draw, not only in the
        mean.

        The per-position rescaling makes the output std exactly 1 at every
        coordinate for i.i.d. unit-variance input, so smoothing leaves the
        gate's effective temperature unchanged across the whole grid rather
        than only in its interior. It is a per-position gain, so the
        neighbour correlation the smoothing exists to produce survives it.
        """
        batch = noise.shape[0]
        grid = self._pad_grid(noise)
        kernel = self.noise_kernel.to(grid.dtype)
        smoothed = F.conv3d(grid, kernel).reshape(batch, -1)
        return smoothed * self.noise_scale.to(smoothed.dtype)

    def _gate_logits(self, h: torch.Tensor) -> torch.Tensor:
        logits = self._couple(self.gate_head(h)) + self.sparsity_head(h)
        return self.logit_clamp * torch.tanh(logits / self.logit_clamp)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.trunk(z)
        # Floor the magnitude above `eps` so the unit-norm contract holds under
        # divergence: softplus saturates to exactly 0.0 below about -90 in
        # float32, and an open gate over a zero magnitude still normalizes to
        # the zero vector. Exact zeros come from the gate, not from here.
        magnitude = F.softplus(self.magnitude_head(h)).clamp(min=self.eps * 100.0)
        x = self._sample_gate(self._gate_logits(h)) * magnitude
        norm = torch.linalg.vector_norm(x, dim=1, keepdim=True)
        return x / torch.clamp(norm, min=self.eps)


# `gated` was called `sparse` before b29e317. The rename changed the code but
# not the run configs already on disk, and a run config is the historical
# record of a run that happened -- so the old name still has to build the
# architecture it named, or those checkpoints become unloadable.
GENERATOR_TYPE_ALIASES = {"sparse": "gated"}

# Every key `generator_type: transformer` reads. None has a default: a
# checkpoint is rebuilt from its run config, so a size the config does not
# record would change with the code.
TRANSFORMER_KEYS = (
    "latent_dim",
    "transformer_tokens",
    "transformer_width",
    "transformer_depth",
    "transformer_heads",
    "transformer_mlp_dim",
    "output_nonneg",
)


def _build_transformer(
    model_cfg: Mapping[str, Any], output_dim: int
) -> TransformerGenerator:
    missing = [key for key in TRANSFORMER_KEYS if key not in model_cfg]
    if missing:
        raise ValueError(
            f"generator_type 'transformer' needs every key of {TRANSFORMER_KEYS} "
            f"in the model block; missing: {missing}"
        )
    nonneg = model_cfg["output_nonneg"]
    if not isinstance(nonneg, bool):
        raise ValueError(f"model.output_nonneg must be true or false, got {nonneg!r}")
    components = 0
    if "transformer_components" in model_cfg:
        components = model_cfg["transformer_components"]
        if type(components) is not int or components < 2:
            raise ValueError(
                "model.transformer_components must be an integer of at least 2, "
                f"got {components!r}"
            )
    return TransformerGenerator(
        latent_dim=int(model_cfg["latent_dim"]),
        output_dim=output_dim,
        num_tokens=int(model_cfg["transformer_tokens"]),
        width=int(model_cfg["transformer_width"]),
        depth=int(model_cfg["transformer_depth"]),
        heads=int(model_cfg["transformer_heads"]),
        mlp_dim=int(model_cfg["transformer_mlp_dim"]),
        output_nonneg=nonneg,
        num_components=components,
    )


def build_generator(model_cfg: Mapping[str, Any], output_dim: int) -> nn.Module:
    """Build the configured generator, defaulting to the legacy MLP."""
    kind = model_cfg.get("generator_type", "mlp")
    kind = GENERATOR_TYPE_ALIASES.get(kind, kind)
    if kind == "book_latent":
        raise ValueError(
            "generator_type 'book_latent' is built by "
            "src.models.book_latent.build_book_latent and sampled by "
            "src.sample.sample_books, not by build_generator"
        )
    if "output_nonneg" in model_cfg and kind != "transformer":
        # Refused, not ignored: a config that sets it expects exact zeros,
        # and no other generator type applies the ReLU it switches.
        raise ValueError(
            "model.output_nonneg is read by generator_type 'transformer' only, "
            f"got generator_type {kind!r}"
        )
    if "transformer_components" in model_cfg and kind != "transformer":
        raise ValueError(
            "model.transformer_components is read by generator_type 'transformer' "
            f"only, got generator_type {kind!r}"
        )
    n_flags = model_cfg.get("n_flags")
    if n_flags is not None:
        if int(n_flags) != 2:
            raise ValueError(f"n_flags must be 2 (body/tail), got {n_flags!r}")
        if kind != "mlp":
            raise ValueError(
                f"n_flags is supported for generator_type 'mlp' only, got {kind!r}"
            )
        base = Generator(
            latent_dim=int(model_cfg["latent_dim"]) + 2,
            output_dim=output_dim,
            hidden_dims=model_cfg["generator_hidden_dims"],
            negative_slope=float(model_cfg["negative_slope"]),
        )
        return FlagConditionedGenerator(base, 2)
    if kind == "transformer":
        # Before `common`: this type has no generator_hidden_dims.
        return _build_transformer(model_cfg, output_dim)
    common = {
        "latent_dim": int(model_cfg["latent_dim"]),
        "output_dim": output_dim,
        "hidden_dims": model_cfg["generator_hidden_dims"],
        "negative_slope": float(model_cfg["negative_slope"]),
    }
    if kind == "mlp":
        return Generator(**common)
    if kind == "gated":
        return GatedGenerator(
            **common,
            gate_temperature=float(model_cfg.get("gate_temperature", 0.5)),
            logit_clamp=float(model_cfg.get("logit_clamp", 10.0)),
        )
    if kind == "structured_gated":
        return StructuredGateGenerator(
            **common,
            gate_temperature=float(model_cfg.get("gate_temperature", 0.5)),
            logit_clamp=float(model_cfg.get("logit_clamp", 10.0)),
            layout=tuple(model_cfg.get("layout", (4, 4, 8))),
            gate_kernel=int(model_cfg.get("gate_kernel", 3)),
            noise_kernel_sigma=float(model_cfg.get("noise_kernel_sigma", 0.65)),
        )
    if kind == "linear_skip":
        return LinearSkipGenerator(
            **common,
            skip_dim=model_cfg.get("skip_dim"),
            skip_init=str(model_cfg.get("skip_init", "orthogonal")),
            skip_init_gain=float(model_cfg.get("skip_init_gain", 1.0)),
        )
    if kind == "spherical":
        return SphericalGenerator(
            **common,
            skip_dim=model_cfg.get("skip_dim"),
            tangent_hidden_dim=int(model_cfg.get("tangent_hidden_dim", 512)),
            radius_init=float(model_cfg.get("radius_init", 0.95)),
            radius_min=float(model_cfg.get("radius_min", 0.2)),
            radius_max=float(model_cfg.get("radius_max", 1.5)),
        )
    raise ValueError(f"Unknown generator_type: {kind}")
