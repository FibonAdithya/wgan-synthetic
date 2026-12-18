"""Gate diagnostic: the student's h plus real residuals that have lost their link to context.

Real h is the student's prediction plus a residual, h = h_hat + r, and the student's h alone
is too easy to search (docs/results/scout-kv/distill/). Each set below gives r back in a
reduced form and goes through the gate's real split, so the result says what a generator of
r would have to model:

- `shuffled`: h_hat + r taken from another token of the same book and the same segment
  (body or tail). Every residual vector stays whole, so the residuals keep their
  distribution and lose their relation to the token they are added to.
- `gaussian`: h_hat + a Gaussian draw with the mean and covariance of r over the same book
  and segment. This also removes everything in r beyond its covariance.
- `neighbour`: h_hat + r taken from a token whose h_hat is near: one of the 10 nearest other
  tokens of the same book and segment, by Euclidean distance between student rows, drawn
  uniformly. The residual then depends on the token only through the student's output, so
  this set is what a residual generator conditioned on h_hat could reach at best.
- `neighbour_other`: as `neighbour`, but the near token is looked for in the other books
  only, so no residual comes from the book it is added to. A generator trained on other text
  would be in this position.
- `student`: h_hat alone. It must reproduce `kv_gate measure-real` on the student's
  capture, which checks this module's path through the gate.

    python -m src.distill.residual --capture-dir /workspace/kv/capture \
        --student-dir /workspace/kv/distill/capture --mode shuffled --out shuffled.jsonl

The sink row keeps real h in the two residual sets; the gate drops it.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import Tensor

from src.eval import kv_gate
from src.kv.transforms import load_layer_weights

MODES = ("student", "shuffled", "gaussian", "neighbour", "neighbour_other")
NEIGHBOURS = 10
DIST_CHUNK = 2048
COV_CHUNK = 4096


def segments(n_rows: int, n_sink: int, n_tail: int) -> list[tuple[int, int]]:
    """Row ranges of the body and of the tail of one book."""
    if n_rows - n_tail <= n_sink:
        raise ValueError(
            f"{n_rows} rows leave no body after {n_sink} sink and {n_tail} tail"
        )
    return [(n_sink, n_rows - n_tail), (n_rows - n_tail, n_rows)]


def shuffled_residual(
    real: Tensor, student: Tensor, *, n_sink: int, n_tail: int, generator
) -> Tensor:
    """student + the real residual of another row of the same segment."""
    out = real.clone()
    for lo, hi in segments(len(real), n_sink, n_tail):
        idx = lo + torch.randperm(hi - lo, generator=generator, device=real.device)
        out[lo:hi] = student[lo:hi] + (real[idx] - student[idx])
    return out


def _mean_cov(r: Tensor) -> tuple[Tensor, Tensor]:
    """Mean and covariance of the rows of r, accumulated in float64."""
    mean = r.double().mean(0) if len(r) <= COV_CHUNK else None
    if mean is None:
        mean = sum(c.double().sum(0) for c in r.split(COV_CHUNK)) / len(r)
    cov = torch.zeros(r.shape[1], r.shape[1], dtype=torch.float64, device=r.device)
    for c in r.split(COV_CHUNK):
        d = c.double() - mean
        cov += d.T @ d
    return mean, cov / max(len(r) - 1, 1)


def gaussian_residual(
    real: Tensor, student: Tensor, *, n_sink: int, n_tail: int, generator
) -> Tensor:
    """student + a Gaussian draw with the mean and covariance of the real residual over the
    same segment. A segment with fewer rows than dimensions has a singular covariance, and
    the draw then stays in the span of its rows."""
    out = real.clone()
    for lo, hi in segments(len(real), n_sink, n_tail):
        r = real[lo:hi] - student[lo:hi]
        mean, cov = _mean_cov(r)
        lam, vec = torch.linalg.eigh(cov)
        root = (vec * lam.clamp_min(0).sqrt()).to(r.dtype)  # cov = root @ root.T
        z = torch.randn(r.shape, generator=generator, device=r.device, dtype=r.dtype)
        out[lo:hi] = student[lo:hi] + mean.to(r.dtype) + z @ root.T
    return out


def neighbour_residual(
    real: Tensor,
    student: Tensor,
    *,
    n_sink: int,
    n_tail: int,
    generator,
    k: int = NEIGHBOURS,
) -> Tensor:
    """student + the real residual of one of the k nearest other student rows of the same
    segment, drawn uniformly. Distances are Euclidean, between centred rows, in float64."""
    out = real.clone()
    for lo, hi in segments(len(real), n_sink, n_tail):
        n = hi - lo
        kk = min(k, n - 1)
        if kk < 1:
            raise ValueError(
                f"a segment of {n} rows has no other row to take a residual from"
            )
        s = student[lo:hi].double()
        s = s - s.mean(0)
        sq = (s * s).sum(1)
        picks = torch.empty(n, dtype=torch.long, device=s.device)
        for a in range(0, n, DIST_CHUNK):
            q = s[a : a + DIST_CHUNK]
            dist = sq[a : a + DIST_CHUNK, None] + sq[None, :] - 2.0 * (q @ s.T)
            rows = torch.arange(len(q), device=s.device)
            dist[rows, a + rows] = float("inf")  # never the token's own residual
            near = dist.topk(kk, dim=1, largest=False).indices
            choice = torch.randint(
                0, kk, (len(q),), generator=generator, device=s.device
            )
            picks[a : a + DIST_CHUNK] = near[rows, choice]
        idx = lo + picks
        out[lo:hi] = student[lo:hi] + (real[idx] - student[idx])
    return out


def other_book_residuals(
    reals: list[Tensor],
    students: list[Tensor],
    *,
    n_sink: int,
    n_tail: int,
    generator,
    k: int = NEIGHBOURS,
) -> list[Tensor]:
    """For every book, student + the real residual of one of the k nearest student rows of the
    same segment in the other books, drawn uniformly. Distances are Euclidean, between rows
    centred on the segment's mean over all books."""
    if len(reals) < 2:
        raise ValueError("residuals from other books need at least two books")
    outs = [r.clone() for r in reals]
    for lo, hi in segments(len(reals[0]), n_sink, n_tail):
        centre = torch.cat([s[lo:hi] for s in students]).mean(0)
        rows = [s[lo:hi] - centre for s in students]
        res = [r[lo:hi] - s[lo:hi] for r, s in zip(reals, students)]
        for b in range(len(reals)):
            others = [i for i in range(len(reals)) if i != b]
            cand = torch.cat([rows[i] for i in others])
            cand_res = torch.cat([res[i] for i in others])
            kk = min(k, len(cand))
            sq = (cand * cand).sum(1)
            picks = torch.empty(hi - lo, dtype=torch.long, device=cand.device)
            for a in range(0, hi - lo, DIST_CHUNK):
                q = rows[b][a : a + DIST_CHUNK]
                dist = (q * q).sum(1, keepdim=True) + sq[None, :] - 2.0 * (q @ cand.T)
                near = dist.topk(kk, dim=1, largest=False).indices
                choice = torch.randint(
                    0, kk, (len(q),), generator=generator, device=cand.device
                )
                picks[a : a + DIST_CHUNK] = near[
                    torch.arange(len(q), device=cand.device), choice
                ]
            outs[b][lo:hi] = students[b][lo:hi] + cand_res[picks]
    return outs


def student_only(real: Tensor, student: Tensor, **_) -> Tensor:
    return student


TRANSFORMS = {
    "student": student_only,
    "shuffled": shuffled_residual,
    "gaussian": gaussian_residual,
    "neighbour": neighbour_residual,
}


def transform_seed(layer: int, book: int, seed: int) -> int:
    return 1_000_003 * int(layer) + 1_009 * int(book) + int(seed)


def measure(
    capture_dir,
    student_dir,
    mode: str,
    books,
    layers,
    seed: int,
    out,
    *,
    n_sink: int = 1,
    n_tail: int = 1024,
    nlist: int = 256,
    hnsw_m: int = 48,
    ef_construction: int = 500,
    threads: int = 15,
) -> None:
    """One gate record per (layer, KV head), as `kv_gate.measure_real` writes them, for
    books whose h is `TRANSFORMS[mode](real, student)`."""
    import faiss

    if mode not in MODES:
        raise ValueError(f"mode {mode!r} is not one of {MODES}")
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; refusing to append duplicate records")
    faiss.omp_set_num_threads(threads)
    dev = kv_gate._device()
    for layer in layers:
        real = kv_gate.load_books(capture_dir, layer, books)
        stud = kv_gate.load_books(student_dir, layer, books)
        h_books = []
        for b, r, s in zip(books, real, stud):
            if r.shape != s.shape:
                raise ValueError(
                    f"layer {layer} book {b}: student rows {tuple(s.shape)}, real {tuple(r.shape)}"
                )
        if mode == "neighbour_other":
            g = torch.Generator(device=dev).manual_seed(transform_seed(layer, 0, seed))
            h_books = other_book_residuals(
                [r.to(dev).float() for r in real],
                [s.to(dev).float() for s in stud],
                n_sink=n_sink,
                n_tail=n_tail,
                generator=g,
            )
        for b, r, s in zip(books, real, stud):
            if mode == "neighbour_other":
                break
            g = torch.Generator(device=dev).manual_seed(transform_seed(layer, b, seed))
            h_books.append(
                TRANSFORMS[mode](
                    r.to(dev).float(),
                    s.to(dev).float(),
                    n_sink=n_sink,
                    n_tail=n_tail,
                    generator=g,
                )
            )
        del real, stud
        w = load_layer_weights(capture_dir, layer)
        wk, wq = w["k_proj"].to(dev).float(), w["q_proj"].to(dev).float()
        for rec in kv_gate.real_layer_records(
            h_books,
            wk,
            wq,
            layer,
            books,
            seed,
            n_sink=n_sink,
            n_tail=n_tail,
            nlist=nlist,
            hnsw_m=hnsw_m,
            ef_construction=ef_construction,
            source=f"distill+{mode}",
        ):
            kv_gate._append(out, rec)
            print(layer, rec["kv_head"], rec["seconds"], "s", flush=True)
        del h_books
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--capture-dir", type=Path, required=True)
    ap.add_argument("--student-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--books", type=kv_gate.parse_books, default=list(range(12, 20)))
    ap.add_argument(
        "--layers",
        type=lambda t: [int(x) for x in t.split(",")],
        default=list(kv_gate.GLOBAL_LAYERS),
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=15)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    measure(
        a.capture_dir,
        a.student_dir,
        a.mode,
        a.books,
        a.layers,
        a.seed,
        a.out,
        threads=a.threads,
    )
    print("RESIDUAL_COMPLETE", a.mode, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
