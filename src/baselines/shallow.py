"""Shallow density baselines for the SIFT, GloVe and NYTimes gates.

Three models, fitted to the rows of a real corpus and sampled to an `.npy` that
`eda_report --synthetic-path` measures like any GAN rung's samples:

- ``gaussian``: one full-covariance Gaussian.
- ``mppca``: a mixture of probabilistic PCA in the style of NVIDIA cuVS's
  ``synthesize_dataset``. We run k-means with C clusters, then fit each
  cluster's residuals with probabilistic PCA of rank r: the top r
  eigenvectors scaled by sqrt(eigenvalue - sigma^2), plus isotropic noise
  sigma^2 equal to the mean of the discarded eigenvalues (the PPCA maximum
  likelihood estimate). Cluster weights are the clusters' row shares.
- ``twin``: a tier-2 synthetic twin following Herman (arXiv 2609.00364,
  appendix, "Tier 2"). We run the same k-means as ``mppca`` and give each
  cluster its full covariance plus a ridge of 5% of that cluster's mean
  eigenvalue (``0.05 * trace(cov) / d``). Herman also checks the twin against
  his own cluster panel within 2%; we do not compute that panel, so the check
  is omitted.

cuVS also draws each row's norm from a per-cluster model. We leave that out,
because every gate L2-normalises a set before measuring it, so a norm model
cannot move a gate statistic. Design and grid:
docs/ai/specs/2026-12-18-shallow-baselines-design.md.

    python -m src.baselines.shallow --real-path data/sift_1m.npy \\
        --model mppca --clusters 256 --rank 8 --fit-seed 0 \\
        --out runs/shallow/sift/mppca_c256_r8_s0.npy
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from src.eval.eda.series import maybe_l2_normalize


@dataclass(frozen=True)
class GaussianModel:
    mean: np.ndarray  # (d,)
    chol: np.ndarray  # (d, d) lower-triangular, cov = chol @ chol.T


@dataclass(frozen=True)
class MPPCAModel:
    weights: np.ndarray  # (C,), sums to 1
    means: np.ndarray  # (C, d)
    components: np.ndarray  # (C, d, r), columns scaled by sqrt(lambda - sigma^2)
    noise_std: np.ndarray  # (C,), sigma


@dataclass(frozen=True)
class TwinModel:
    weights: np.ndarray  # (C,), sums to 1
    means: np.ndarray  # (C, d)
    chols: np.ndarray  # (C, d, d) lower-triangular, cov_c = chols[c] @ chols[c].T


def fit_gaussian(x: np.ndarray) -> GaussianModel:
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean(axis=0)
    cov = np.cov(x, rowvar=False)
    # A tiny ridge keeps the factorisation defined for rank-deficient data.
    ridge = 1e-9 * max(float(np.trace(cov)) / cov.shape[0], 1e-12)
    chol = np.linalg.cholesky(cov + ridge * np.eye(cov.shape[0]))
    return GaussianModel(mean=mean, chol=chol)


def _ppca(xc: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Mean, scaled components (d, rank) and noise variance of one cluster."""
    n, d = xc.shape
    mu = xc.mean(axis=0)
    comps = np.zeros((d, rank))
    if n < 2:
        return mu, comps, np.nan  # noise filled in by the caller
    r = xc - mu
    cov = (r.T @ r) / n
    lam, vec = np.linalg.eigh(cov)
    lam, vec = lam[::-1].clip(min=0.0), vec[:, ::-1]
    # At most n - 1 directions carry variance; keep one dimension for noise.
    k = min(rank, n - 1, d - 1)
    noise_var = float(lam[k:].mean())
    comps[:, :k] = vec[:, :k] * np.sqrt(np.clip(lam[:k] - noise_var, 0.0, None))
    return mu, comps, noise_var


def _cluster(
    x: np.ndarray, n_clusters: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """k-means labels, per-cluster row counts and the non-empty cluster ids.

    Shared by ``mppca`` and ``twin`` so the two differ only in the
    per-cluster model."""
    km = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=seed,
        batch_size=max(4096, 4 * n_clusters),
        n_init=3,
    )
    labels = km.fit_predict(np.asarray(x, dtype=np.float32))
    counts = np.bincount(labels, minlength=n_clusters)
    keep = np.flatnonzero(counts)  # k-means can leave a cluster empty
    return labels, counts, keep


def fit_mppca(x: np.ndarray, n_clusters: int, rank: int, seed: int) -> MPPCAModel:
    x = np.asarray(x, dtype=np.float32)
    labels, counts, keep = _cluster(x, n_clusters, seed)
    xd = x.astype(np.float64)
    means, comps, noise = [], [], []
    for c in keep:
        mu, w, nv = _ppca(xd[labels == c], rank)
        means.append(mu)
        comps.append(w)
        noise.append(nv)
    noise = np.array(noise)
    # A one-row cluster has no spread of its own; give it the typical noise of
    # the others so it does not emit exact duplicates of one point.
    fallback = np.nanmedian(noise) if np.isfinite(noise).any() else 1e-6
    noise = np.where(np.isfinite(noise) & (noise > 0), noise, fallback)
    return MPPCAModel(
        weights=counts[keep] / counts.sum(),
        means=np.stack(means),
        components=np.stack(comps),
        noise_std=np.sqrt(noise),
    )


def fit_twin(
    x: np.ndarray, n_clusters: int, seed: int, ridge_frac: float = 0.05
) -> TwinModel:
    x = np.asarray(x, dtype=np.float32)
    labels, counts, keep = _cluster(x, n_clusters, seed)
    xd = x.astype(np.float64)
    d = x.shape[1]
    means, covs, ridges = [], [], []
    for c in keep:
        xc = xd[labels == c]
        mu = xc.mean(axis=0)
        r = xc - mu
        cov = (r.T @ r) / len(xc)  # divide by n, as _ppca does
        means.append(mu)
        covs.append(cov)
        ridges.append(ridge_frac * float(np.trace(cov)) / d)
    ridges = np.array(ridges)
    # A one-row (or all-identical) cluster has zero covariance, so its own
    # ridge is zero and the factorisation fails; give it the typical ridge of
    # the others, as fit_mppca does with the noise.
    ok = np.isfinite(ridges) & (ridges > 0)
    fallback = max(float(np.median(ridges[ok])) if ok.any() else 0.0, 1e-12)
    ridges = np.where(ok, ridges, fallback)
    chols = np.stack(
        [np.linalg.cholesky(cov + rg * np.eye(d)) for cov, rg in zip(covs, ridges)]
    )
    return TwinModel(
        weights=counts[keep] / counts.sum(), means=np.stack(means), chols=chols
    )


def sample(
    model: GaussianModel | MPPCAModel | TwinModel, n: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if isinstance(model, GaussianModel):
        z = rng.standard_normal((n, model.mean.shape[0]))
        return (model.mean + z @ model.chol.T).astype(np.float32)
    if isinstance(model, TwinModel):
        c = rng.choice(len(model.weights), size=n, p=model.weights)
        out = np.empty((n, model.means.shape[1]), dtype=np.float32)
        for k in np.unique(c):
            idx = np.flatnonzero(c == k)
            z = rng.standard_normal((len(idx), model.means.shape[1]))
            out[idx] = model.means[k] + z @ model.chols[k].T
        return out
    c = rng.choice(len(model.weights), size=n, p=model.weights)
    d, r = model.components.shape[1:]
    out = np.empty((n, d), dtype=np.float32)
    # Draw cluster by cluster so memory stays at one cluster's rows.
    for k in np.unique(c):
        idx = np.flatnonzero(c == k)
        z = rng.standard_normal((len(idx), r))
        eps = rng.standard_normal((len(idx), d))
        out[idx] = model.means[k] + z @ model.components[k].T + model.noise_std[k] * eps
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--real-path", type=Path, required=True)
    p.add_argument("--model", choices=["gaussian", "mppca", "twin"], required=True)
    p.add_argument("--clusters", type=int, default=256)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument(
        "--fit-seed", type=int, default=0, help="k-means seed (mppca and twin)"
    )
    p.add_argument(
        "--ridge-frac",
        type=float,
        default=0.05,
        help="twin only: ridge as a fraction of each cluster's mean eigenvalue",
    )
    p.add_argument(
        "--sample-seed", type=int, default=42, help="as the GAN rungs were sampled"
    )
    p.add_argument("--num-samples", type=int, default=50000)
    p.add_argument(
        "--preprocess",
        choices=["none", "l2"],
        default="l2",
        help="Applied to the real rows before fitting; every gate measures at l2.",
    )
    p.add_argument("--out", type=Path, required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    x = maybe_l2_normalize(np.load(args.real_path).astype(np.float32), args.preprocess)
    t0 = time.perf_counter()
    if args.model == "gaussian":
        model = fit_gaussian(x)
    elif args.model == "twin":
        model = fit_twin(
            x, n_clusters=args.clusters, seed=args.fit_seed, ridge_frac=args.ridge_frac
        )
    else:
        model = fit_mppca(
            x, n_clusters=args.clusters, rank=args.rank, seed=args.fit_seed
        )
    t1 = time.perf_counter()
    s = sample(model, args.num_samples, seed=args.sample_seed)
    t2 = time.perf_counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, s)
    clustered = args.model in ("mppca", "twin")
    meta = {
        "model": args.model,
        "clusters": args.clusters if clustered else None,
        "clusters_nonempty": int(len(model.weights)) if clustered else None,
        "rank": args.rank if args.model == "mppca" else None,
        "fit_seed": args.fit_seed if clustered else None,
        "ridge_frac": args.ridge_frac if args.model == "twin" else None,
        "sample_seed": args.sample_seed,
        "num_samples": args.num_samples,
        "preprocess": args.preprocess,
        "input": str(args.real_path),
        "input_sha256": _sha256(args.real_path),
        "fit_rows": int(x.shape[0]),
        "dim": int(x.shape[1]),
        "fit_seconds": round(t1 - t0, 2),
        "sample_seconds": round(t2 - t1, 2),
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
