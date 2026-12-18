"""Body hubness of h during training, on the rows the intrinsic measurement uses.

`src.eval.ann_difficulty.compute` cuts a set to `max_rows` with a seeded draw and counts
k-occurrences from a brute-force neighbour search. Here the same rows are picked before
the student writes anything, so a validation pass keeps 20,000 rows instead of 380,000,
and the neighbour search runs on the card. The statistic itself is ann_difficulty's.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from src.eval.ann_difficulty import hubness_skew, k_occurrence


def body_sample_positions(
    n_books: int, T: int, n_sink: int, n_tail: int, max_rows: int, seed: int
) -> list[np.ndarray]:
    """Per book, the sorted body positions that `ann_difficulty._subsample` keeps when
    the body rows (positions n_sink .. T - n_tail - 1 of each book, in book order) are
    stacked and cut to `max_rows`. max_rows <= 0 keeps every row."""
    per = T - n_sink - n_tail
    if per < 1:
        raise ValueError(
            f"T={T} leaves no body rows for n_sink={n_sink}, n_tail={n_tail}"
        )
    n = n_books * per
    if max_rows <= 0 or n <= max_rows:
        idx = np.arange(n)
    else:
        idx = np.sort(
            np.random.default_rng(seed).choice(n, size=max_rows, replace=False)
        )
    return [n_sink + idx[idx // per == b] % per for b in range(n_books)]


def hubness_skew_rows(x: Tensor, k: int = 10) -> float:
    """Skewness of the k-occurrence counts of the rows of x under L2, self excluded."""
    x = x.double()
    n = x.shape[0]
    sq = (x * x).sum(1)
    d = sq[:, None] + sq[None, :] - 2.0 * (x @ x.T)
    d.fill_diagonal_(float("inf"))
    idx = torch.topk(d, k, dim=1, largest=False).indices.cpu().numpy()
    return float(hubness_skew(k_occurrence(idx, n, k)))
