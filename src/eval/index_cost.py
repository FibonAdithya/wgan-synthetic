"""What an index pays to search a corpus: faiss work counts at a target recall.

The gates accept a corpus on four statistics of its vectors. This module
measures what IVF and HNSW indexes actually spend to search it, so that the
statistics can be checked against index cost
(docs/ai/specs/2026-12-20-ranking-transfer-design.md).

Each corpus is drawn once into a base of N_BASE rows and N_QUERIES queries that
are never in the base. Every row is L2-normalised, as the gates do, and on
unit vectors L2 order equals cosine order, so one squared-L2 path serves every
family. Per corpus we build:

- IVF-Flat with NLIST lists, and sweep nprobe over search_profile.NPROBES,
  recording the fraction of the base scanned;
- HNSW-Flat with M = HNSW_M and efConstruction = EF_CONSTRUCTION, and sweep
  efSearch over search_profile.EFS (ef >= K), recording distance
  computations per query.

The cost of a corpus is the work at recall@K of each target in TARGETS,
linearly interpolated, or None when the sweep never reaches it. faiss runs
single-threaded while it measures, because the HNSW build is deterministic
only then, so the work counts depend only on the data and the seeds.

    python -m src.eval.index_cost prepare --input F --label L --out-dir D
    python -m src.eval.index_cost prepare-real --input F --count 10 --prefix real_d --out-dir D
    python -m src.eval.index_cost measure --corpus-dir D --label L [--label L ...] --out costs.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import faiss
import numpy as np

from src.kv.search_profile import EFS, NPROBES, recall, work_at_target

N_BASE = 20000
N_QUERIES = 1000
K = 10
TARGETS = (0.90, 0.95)
NLIST = 256
HNSW_M = 32
EF_CONSTRUCTION = 200


def _cost_names(targets) -> tuple[str, ...]:
    return tuple(f"ivf_scan@{t:.2f}" for t in targets) + tuple(
        f"hnsw_ndis@{t:.2f}" for t in targets
    )


COST_NAMES = _cost_names(TARGETS)

LABEL_RE = re.compile(r"^[a-z0-9][a-z0-9_]*$")
RESERVED_LABELS = {"real"}


def label_seed(label: str, purpose: str) -> int:
    """A seed from a label: the first 8 bytes of sha256("purpose:label"), mod 2**31.

    Python's hash() of a string changes between processes, so it is never used.
    """
    digest = hashlib.sha256(f"{purpose}:{label}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 2**31


def normalise_rows(x: np.ndarray) -> np.ndarray:
    """Unit rows as C-contiguous float32; refuses non-finite values and zero rows."""
    x = np.asarray(x, dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{int((~np.isfinite(x)).any(1).sum())} rows hold a non-finite value")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    small = norms[:, 0] < 1e-12
    if np.any(small):
        raise ValueError(f"{int(small.sum())} rows have norm below 1e-12")
    return np.ascontiguousarray(x / norms, dtype=np.float32)


def draw_corpus(
    x: np.ndarray, label: str, n_base: int = N_BASE, n_queries: int = N_QUERIES
) -> tuple[np.ndarray, np.ndarray]:
    """Base and queries from one permutation seeded by the label; both normalised."""
    need = n_base + n_queries
    if len(x) < need:
        raise ValueError(f"{label}: need {need} rows, the input has {len(x)}")
    perm = np.random.default_rng(label_seed(label, "draw")).permutation(len(x))
    base = normalise_rows(x[np.sort(perm[:n_base])])
    queries = normalise_rows(x[np.sort(perm[n_base:need])])
    return base, queries


def disjoint_draws(n_rows: int, count: int, size: int, seed: int) -> list[np.ndarray]:
    """`count` disjoint index arrays of `size`, consecutive chunks of one seeded permutation."""
    if count * size > n_rows:
        raise ValueError(
            f"{count} draws of {size} need {count * size} rows; the input has {n_rows}"
        )
    perm = np.random.default_rng(seed).permutation(n_rows)
    return [perm[i * size : (i + 1) * size] for i in range(count)]


def exact_topk(base: np.ndarray, queries: np.ndarray, k: int = K) -> np.ndarray:
    """(len(queries), k) int64 ids of the nearest base rows by squared L2, nearest first.

    Computed in float64, so the expansion |q|^2 - 2 q.b + |b|^2 does not reorder
    near neighbours through float32 cancellation.
    """
    b = np.asarray(base, dtype=np.float64)
    q = np.asarray(queries, dtype=np.float64)
    bn = (b * b).sum(1)
    out = np.empty((len(q), k), dtype=np.int64)
    step = 256
    for s in range(0, len(q), step):
        qs = q[s : s + step]
        d = (qs * qs).sum(1)[:, None] - 2.0 * qs @ b.T + bn[None, :]
        part = np.argpartition(d, k - 1, axis=1)[:, :k]
        order = np.argsort(np.take_along_axis(d, part, 1), axis=1, kind="stable")
        out[s : s + step] = np.take_along_axis(part, order, 1)
    return out


def _sweep_ivf(ivf, queries: np.ndarray, gt: np.ndarray, n_base: int) -> list[list]:
    out = []
    for nprobe in NPROBES:
        if nprobe > ivf.nlist:
            continue
        ivf.nprobe = nprobe
        faiss.cvar.indexIVF_stats.reset()
        _, found = ivf.search(queries, K)
        scan = faiss.cvar.indexIVF_stats.ndis / (len(queries) * n_base)
        out.append([int(nprobe), float(recall(found, gt)), float(scan)])
    return out


def _sweep_hnsw(hnsw, queries: np.ndarray, gt: np.ndarray) -> list[list]:
    out = []
    for ef in EFS:
        if ef < K:
            continue
        hnsw.hnsw.efSearch = ef
        faiss.cvar.hnsw_stats.reset()
        _, found = hnsw.search(queries, K)
        ndis = faiss.cvar.hnsw_stats.ndis / len(queries)
        out.append([int(ef), float(recall(found, gt)), float(ndis)])
    return out


def measure(base: np.ndarray, queries: np.ndarray, *, seed: int) -> dict:
    """Work counts for IVF-Flat and HNSW-Flat to reach each target recall@K.

    `seed` seeds the IVF k-means. Returns conditions, the costs (None when a
    target is not reached), reached flags, and both full curves as lists of
    [setting, recall, work].
    """
    base = normalise_rows(base)
    queries = normalise_rows(queries)
    d = base.shape[1]
    gt = exact_topk(base, queries, K)
    old_threads = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        ivf = faiss.IndexIVFFlat(faiss.IndexFlatL2(d), d, NLIST)
        ivf.cp.seed = int(seed)
        ivf.train(base)
        ivf.add(base)
        ivf_curve = _sweep_ivf(ivf, queries, gt, len(base))
        del ivf
        hnsw = faiss.IndexHNSWFlat(d, HNSW_M)
        hnsw.hnsw.efConstruction = EF_CONSTRUCTION
        hnsw.add(base)
        hnsw_curve = _sweep_hnsw(hnsw, queries, gt)
        del hnsw
    finally:
        faiss.omp_set_num_threads(old_threads)

    costs, reached = {}, {}
    for t in TARGETS:
        for name, curve in ((f"ivf_scan@{t:.2f}", ivf_curve), (f"hnsw_ndis@{t:.2f}", hnsw_curve)):
            work, ok = work_at_target(curve, t)
            costs[name] = None if work is None else float(work)
            reached[name] = bool(ok)
    return {
        "conditions": {
            "n_base": int(len(base)),
            "n_queries": int(len(queries)),
            "dim": int(d),
            "k": K,
            "targets": list(TARGETS),
            "nlist": NLIST,
            "hnsw_m": HNSW_M,
            "ef_construction": EF_CONSTRUCTION,
            "ivf_seed": int(seed),
            "nprobes": [p for p in NPROBES if p <= NLIST],
            "efs": [e for e in EFS if e >= K],
            "faiss_version": faiss.__version__,
        },
        "costs": costs,
        "reached": reached,
        "ivf_curve": ivf_curve,
        "hnsw_curve": hnsw_curve,
    }
