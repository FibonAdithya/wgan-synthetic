"""The distillation loss: squared error in real h's principal basis, each component
divided by its real variance, with the variance floored, plus a share of the plain error.

A plain squared error is dominated by the top principal components, which is the blind
spot of the GAN critic (the key-projection check, 2026-12-18). Dividing each component by
its variance weights every direction equally. Below the floor the directions are mostly
bf16 rounding, so they share the floor's weight instead of growing without bound.

The whitened error alone gives the top components almost no weight (8 of 5,120 terms),
and those 8 carry 48-90% of each head's key variance. In the pilot the student trained
on it stayed worse than the mean in plain R2. So the trainer adds `plain_weight` times
the plain error over the total variance: at the mean predictor the two parts are about
equal, and neither the top components nor the low-variance ones are left out.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor


@dataclass
class Whitening:
    layers: tuple[int, ...]
    books: tuple[int, ...]  # the books the statistics were fitted on
    mean: Tensor  # (n, D)
    basis: Tensor  # (n, D, D), column j is component j
    var: Tensor  # (n, D), descending
    floor_index: int

    def __post_init__(self):
        D = self.var.shape[1]
        if not 0 <= self.floor_index < D:
            raise ValueError(f"floor_index {self.floor_index} is outside 0..{D - 1}")
        floor = self.var[:, self.floor_index]
        if bool((floor <= 0).any()):
            raise ValueError(
                f"variance at floor_index {self.floor_index} is not positive: "
                f"{floor.tolist()}"
            )

    def scale(self, plain_weight: float = 0.0) -> Tensor:
        """Per-component weight of the error, as a square root, (n, D):
        sqrt(1 / max(var, var[floor_index]) + plain_weight * D / trace)."""
        floor = self.var[:, self.floor_index : self.floor_index + 1]
        weight = 1.0 / torch.maximum(self.var, floor)
        if plain_weight:
            D = self.var.shape[1]
            weight = weight + plain_weight * D / self.var.sum(-1, keepdim=True)
        return weight.sqrt()

    def mean_predictor_loss(self, plain_weight: float = 0.0) -> Tensor:
        """The loss of predicting the mean for every token, per layer, on the rows the
        statistics were fitted on: mean(min(1, var / var[floor_index])) + plain_weight."""
        floor = self.var[:, self.floor_index : self.floor_index + 1]
        return torch.clamp(self.var / floor, max=1.0).mean(-1) + plain_weight

    def matrices(self, plain_weight: float = 0.0) -> Tensor:
        """(n, D, D): with wmat = matrices(c)[i], `whitened_loss(h_hat, h, wmat)` is
        the whitened error plus c * ||h_hat - h||^2 / trace, the second term being
        c * (1 - R2) on the rows the statistics were fitted on."""
        return self.basis * self.scale(plain_weight)[:, None, :]

    def to(self, device) -> Whitening:
        return Whitening(
            self.layers,
            self.books,
            self.mean.to(device),
            self.basis.to(device),
            self.var.to(device),
            self.floor_index,
        )

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        torch.save(
            {
                "layers": list(self.layers),
                "books": list(self.books),
                "mean": self.mean.cpu(),
                "basis": self.basis.cpu(),
                "var": self.var.cpu(),
                "floor_index": self.floor_index,
            },
            tmp,
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> Whitening:
        d = torch.load(Path(path), map_location="cpu", weights_only=True)
        return cls(
            tuple(d["layers"]),
            tuple(d["books"]),
            d["mean"],
            d["basis"],
            d["var"],
            int(d["floor_index"]),
        )


def fit_whitening(
    capture_dir: Path,
    layers: Sequence[int],
    books: Sequence[int],
    *,
    n_sink: int,
    floor_index: int,
    device,
) -> Whitening:
    """Mean and principal axes of real h per layer, over the non-sink rows of `books`."""
    from src.eval import kv_gate
    from src.kv.surgery import fit_pca

    mean, basis, var = [], [], []
    for layer in layers:
        h = [
            b.to(device).float() for b in kv_gate.load_books(capture_dir, layer, books)
        ]
        pca = fit_pca(h, n_sink)
        mean.append(pca.mean.cpu())
        basis.append(pca.basis.cpu())
        var.append(pca.var.cpu())
        del h, pca
    return Whitening(
        tuple(int(x) for x in layers),
        tuple(int(b) for b in books),
        torch.stack(mean),
        torch.stack(basis),
        torch.stack(var),
        int(floor_index),
    )


def whitened_loss(h_hat: Tensor, h: Tensor, wmat: Tensor) -> Tensor:
    """Mean over tokens of ||diag(scale) V^T (h_hat - h)||^2 / D, for wmat = V diag(scale)."""
    return ((h_hat - h) @ wmat).pow(2).mean()


def r2_sums(h_hat: Tensor, h: Tensor, mean: Tensor) -> tuple[Tensor, Tensor]:
    """(sum of squared error, sum of squares about the mean), float64 scalars.
    R2 over several books is 1 - sum(sse) / sum(sst)."""
    sse = (h_hat - h).double().pow(2).sum()
    sst = (h - mean).double().pow(2).sum()
    return sse, sst
