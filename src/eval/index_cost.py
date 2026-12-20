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
# Real draws are written by prepare-real only; the analysis reads this prefix as real.
REAL_DRAW_PREFIX = "real_d"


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
        raise ValueError(
            f"{int((~np.isfinite(x)).any(1).sum())} rows hold a non-finite value"
        )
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
    try:
        base = normalise_rows(x[np.sort(perm[:n_base])])
        queries = normalise_rows(x[np.sort(perm[n_base:need])])
    except ValueError as exc:
        raise ValueError(f"{label}: {exc}") from exc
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
        for name, curve in (
            (f"ivf_scan@{t:.2f}", ivf_curve),
            (f"hnsw_ndis@{t:.2f}", hnsw_curve),
        ):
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


# --------------------------------------------------------------------- CLI --


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_label(
    parser: argparse.ArgumentParser, label: str, real_draw: bool = False
) -> None:
    """Exit 2 on a label eda_report or the file layout cannot carry.

    Only prepare-real (``real_draw=True``) may write a label that starts with
    REAL_DRAW_PREFIX, because the analysis counts every such label as a real draw.
    """
    reserved = label in RESERVED_LABELS or (
        not real_draw and label.startswith(REAL_DRAW_PREFIX)
    )
    if not LABEL_RE.fullmatch(label) or reserved:
        parser.error(
            f"label {label!r} must match {LABEL_RE.pattern}, not be one of "
            f"{sorted(RESERVED_LABELS)}, and start with {REAL_DRAW_PREFIX!r} only "
            "when written by prepare-real"
        )


def _write_corpus(out_dir: Path, label: str, base, queries, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / f"{label}_base.npy", base)
    np.save(out_dir / f"{label}_queries.npy", queries)
    (out_dir / f"{label}.json").write_text(json.dumps(meta, indent=2) + "\n")


def _load(path: Path, rows: int | None) -> np.ndarray:
    x = np.load(path, mmap_mode="r")
    if rows is not None:
        x = x[:rows]
    return np.asarray(x, dtype=np.float32)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.eval.index_cost")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("prepare", help="draw one corpus's base and queries")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument(
        "--rows", type=int, default=None, help="use only the first ROWS rows"
    )
    p.add_argument("--n-base", type=int, default=N_BASE)
    p.add_argument("--n-queries", type=int, default=N_QUERIES)

    r = sub.add_parser("prepare-real", help="disjoint draws from one real file")
    r.add_argument("--input", type=Path, required=True)
    r.add_argument("--count", type=int, default=10)
    r.add_argument("--prefix", default="real_d")
    r.add_argument("--out-dir", type=Path, required=True)

    m = sub.add_parser(
        "measure", help="index cost of prepared corpora, appended as JSON lines"
    )
    m.add_argument("--corpus-dir", type=Path, required=True)
    m.add_argument("--label", action="append", required=True)
    m.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)

    if args.cmd == "prepare":
        _check_label(p, args.label)
        x = _load(args.input, args.rows)
        base, queries = draw_corpus(x, args.label, args.n_base, args.n_queries)
        meta = {
            "label": args.label,
            "input": str(args.input),
            "input_sha256": _sha256(args.input),
            "input_rows": int(len(x)),
            "draw_seed": label_seed(args.label, "draw"),
        }
        _write_corpus(args.out_dir, args.label, base, queries, meta)
    elif args.cmd == "prepare-real":
        _check_label(r, f"{args.prefix}0", real_draw=True)
        x = _load(args.input, None)
        size = N_BASE + N_QUERIES
        seed = label_seed(args.prefix, "real-draws")
        sha = _sha256(args.input)
        for i, idx in enumerate(disjoint_draws(len(x), args.count, size, seed)):
            label = f"{args.prefix}{i}"
            try:
                base = normalise_rows(x[np.sort(idx[:N_BASE])])
                queries = normalise_rows(x[np.sort(idx[N_BASE:])])
            except ValueError as exc:
                raise ValueError(f"{label}: {exc}") from exc
            meta = {
                "label": label,
                "input": str(args.input),
                "input_sha256": sha,
                "input_rows": int(len(x)),
                "draw_seed": seed,
                "draw_index": i,
            }
            _write_corpus(args.out_dir, label, base, queries, meta)
    else:
        for label in args.label:
            _check_label(m, label, real_draw=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "a") as f:
            for label in args.label:
                t0 = time.perf_counter()
                base_path = args.corpus_dir / f"{label}_base.npy"
                base = np.load(base_path)
                queries = np.load(args.corpus_dir / f"{label}_queries.npy")
                result = measure(base, queries, seed=label_seed(label, "ivf"))
                rec = {
                    "label": label,
                    "base_sha256": _sha256(base_path),
                    **result,
                    "seconds": round(time.perf_counter() - t0, 3),
                }
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(f"{label}: {rec['costs']} ({rec['seconds']} s)", file=sys.stderr)


if __name__ == "__main__":
    main()
