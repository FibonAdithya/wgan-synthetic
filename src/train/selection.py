"""Checkpoint selection for the trainer.

`best_generator.pt` used to be chosen by the smallest covariance Frobenius
gap (`cov_fro`). On NYTimes that chose step 1,000 of a 100,000-step run,
because the covariance gap is smallest for a tight cone, while the
statistics the project actually gates on (src/eval/ann_difficulty.py) got
worse for the rest of training. A generator built to fix local dimension
needs a selector that can see local dimension.

`gate` scores a checkpoint on the normalised gaps of the two statistics that
read local dimension -- LID median and relative contrast -- between the
fake holdout sample and the real holdout. Hubness skew and IVF Gini are
measured and logged but not scored: their noise floors are wider, and on a
near-isotropic corpus Gini mostly reflects k-means behaviour.

The holdout is smaller than the canonical N on a dataset page, so these
numbers rank checkpoints of one run against each other; they are not the
family's profile and must not be copied into a dataset page.

With `training.gate_reference_path` the real side is no longer the holdout
but the rows a gate measurement itself reads from the family's gate file
(`gate_reference_statistics`), and the fake side is `GATE_ROWS` generated
rows. The target is then the gate's own real statistics. Without that the
holdout's real can sit outside the gate's band: on NYTimes the holdout keeps
the corpus's exact duplicates and reads LID 59.4 where the gate's real reads
56.0 and the band ends at 58.8.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from src.eval import ann_difficulty
from src.models.critic import DEFAULT_DISTANCE_FLOOR

SELECTORS = ("cov_fro", "gate")

# The gate's canonical k / k_hub / nlist (gates/*.yaml). max_rows=0 means
# "all rows": the caller passes the holdout, and the holdout is the sample.
GATE_K = 100
GATE_K_HUB = 10
GATE_NLIST = 256

# The rows a gate measurement reads from a real file. `eda_report` draws
# GATE_MAX_VECTORS rows with GATE_SEED (its --max-vectors and --seed
# defaults), L2-normalises them, and `ann_difficulty.compute` cuts them to
# GATE_ROWS with the same seed (the gates' canonical n). The job scripts
# measure every run with these defaults, whatever the run's own seed.
GATE_MAX_VECTORS = 50000
GATE_ROWS = 20000
GATE_SEED = 42

SCORED = ("lid_median", "relative_contrast_median")
LOGGED = (
    "lid_median",
    "relative_contrast_median",
    "hubness_skew",
    "ivf_gini",
    "near_duplicate_fraction",
    "lid_discarded_queries",
    "zero_rows",
    "measured_rows",
)

# A checkpoint whose surviving queries are a minority is unmeasurable, the
# same principle as the None guard in selection_score below.
MAX_DISCARD_FRACTION = 0.5


def gate_statistics(
    x: np.ndarray,
    *,
    metric: str,
    seed: int,
    distance_floor: float = DEFAULT_DISTANCE_FLOOR,
    max_rows: int = 0,
) -> dict[str, float | int | None]:
    """The four ANN-difficulty statistics of `x`, plus the LID discard count.

    Rows with an exact-zero L2 norm are dropped before measuring, on
    whichever side has them: the real NYTimes holdout carries exact-zero
    rows (`docs/datasets/nytimes.md`), and a zero row sits at the origin
    rather than on the sphere, which corrupts every one of these statistics
    -- on the shipped 12,500-row holdout it roughly halves the reference
    LID. The fake side structurally has none, because the trainer's
    `normalize_l2` clamps its divisor rather than dividing by zero. Exact
    duplicate rows are left alone; only exact zeros are a preprocessing
    artefact, not a legitimate query. `zero_rows` and `measured_rows` are
    logged so a run's metadata says how much of the holdout the statistics
    were actually measured on.

    `max_rows` cuts the measured rows to that many, drawn with `seed`, as
    `ann_difficulty.compute` does for a gate measurement; 0 keeps them all.

    `near_duplicate_fraction` is the share of measured rows whose nearest
    other row is within `distance_floor`, the same constant the
    neighbourhood critic floors its distances at. It is logged, not
    scored: it says whether a run learned to make near-copies. Measured on
    the holdout, so the real-side figure is far below the corpus's 14%
    (a copy is only counted if its twin is also in the holdout).
    """
    x = np.ascontiguousarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=1)
    zero_mask = norms == 0.0
    zero_rows = int(np.count_nonzero(zero_mask))
    measured = x[~zero_mask] if zero_rows else x
    m = ann_difficulty.compute(
        measured,
        k=GATE_K,
        k_hub=GATE_K_HUB,
        nlist=GATE_NLIST,
        max_rows=max_rows,
        seed=seed,
        metric=metric,
    )
    s = ann_difficulty.summary(m)
    s["zero_rows"] = zero_rows
    s["measured_rows"] = int(m.num_rows)
    s["near_duplicate_fraction"] = (
        float(np.mean(m.nearest_distance <= distance_floor))
        if m.nearest_distance is not None and m.nearest_distance.size
        else None
    )
    return {k: s[k] for k in LOGGED}


def gate_reference_rows(x: np.ndarray) -> np.ndarray:
    """The rows of a real file that a gate measurement reads, L2-normalised.

    The same draw as `src.eval.eda.series.load_series` makes for the real
    series: at most GATE_MAX_VECTORS rows, chosen with GATE_SEED and kept in
    file order, then divided by their norms. It is repeated here, not
    imported, so that the trainer does not depend on the report package;
    `tests/test_selection.py` checks the two against each other.
    """
    if x.shape[0] > GATE_MAX_VECTORS:
        rng = np.random.default_rng(GATE_SEED)
        x = x[np.sort(rng.choice(x.shape[0], size=GATE_MAX_VECTORS, replace=False))]
    x = np.asarray(x)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.clip(norm, 1.0e-8, None)).astype(np.float32, copy=False)


def gate_reference_statistics(
    x: np.ndarray,
    *,
    metric: str,
    distance_floor: float = DEFAULT_DISTANCE_FLOOR,
) -> dict[str, float | int | None]:
    """The statistics a gate measurement reports for the real file whose rows are `x`.

    This is the target of `select_on: gate` when `training.gate_reference_path`
    is set. A file with exact-zero rows is refused: the gate measures its file
    as it is, so dropping them here would measure other rows than the gate
    does. (The as-shipped NYTimes corpus has 197; its gate file is the cleaned
    corpus.)
    """
    stats = gate_statistics(
        gate_reference_rows(x),
        metric=metric,
        seed=GATE_SEED,
        distance_floor=distance_floor,
        max_rows=GATE_ROWS,
    )
    if stats["zero_rows"]:
        raise ValueError(
            f"the gate reference has {stats['zero_rows']} exact-zero rows among the "
            "rows a gate measurement reads; point training.gate_reference_path at "
            "the file the family's gate measures"
        )
    return stats


def selection_score(
    fake: Mapping[str, float | int | None], real: Mapping[str, float | int | None]
) -> float:
    """Sum over LID and contrast of |fake - real| / real. Lower is better.

    Infinite when a statistic is missing or None on either side (every query
    discarded), or when the real value is zero: an unmeasurable checkpoint
    must never win by accident.

    Also infinite when the fake side carries both `lid_discarded_queries`
    and `measured_rows`, and either there were zero measured rows or more
    than `MAX_DISCARD_FRACTION` of them were discarded from the LID/contrast
    estimators: a checkpoint whose surviving queries are a minority is
    unmeasurable, the same principle as the None guard above. Either key
    absent skips the check, so hand-built stats dicts in existing tests stay
    valid.
    """
    discarded = fake.get("lid_discarded_queries")
    measured = fake.get("measured_rows")
    if discarded is not None and measured is not None:
        if measured == 0 or discarded / measured > MAX_DISCARD_FRACTION:
            return math.inf
    total = 0.0
    for key in SCORED:
        f, r = fake.get(key), real.get(key)
        if f is None or r is None or r == 0:
            return math.inf
        total += abs(float(f) - float(r)) / abs(float(r))
    return total


def prefixed(
    stats: Mapping[str, float | int | None], prefix: str
) -> dict[str, float | int | None]:
    return {prefix + k: v for k, v in stats.items()}
