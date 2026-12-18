"""How close is the residual that the `neighbour` set gives a token to the token's own?

    PYTHONPATH=. python docs/results/scout-kv/distill/neighbour_stats.py --capture-dir ... \
        --student-dir ... --layers 11,15,27,43 --out neighbour_stats.json

The `neighbour` set of `src.distill.residual` gives each token the real residual of one of
the 10 nearest other student rows of its book and segment. If that residual were nearly the
token's own, the set would be real h again and passing the gate would mean nothing. For each
layer and book, with the picks the gate run used (same seed), over the body rows:

- `explained`: 1 - mean||r_pick - r_own||^2 / (2 mean||r_own - mean r||^2). It is 1 when the
  picked residual equals the token's own and about 0 when it is unrelated to it;
  `explained_shuffled` is the same for a random other body row.
- `student_gap`: mean||s_pick - s_own||^2 / (2 mean||s_own - mean s||^2), how near the picked
  student row is on the same scale.
- the distance in positions between the token and its pick: median, and the shares within
  1, 16 and 1,024 positions.
"""

import argparse
import json
from pathlib import Path

import torch

from src.distill.residual import neighbour_residual, transform_seed
from src.eval import kv_gate

N_SINK, N_TAIL = 1, 1024


def picks(student: torch.Tensor, layer: int, book: int, seed: int) -> torch.Tensor:
    """The row each row takes its residual from, read back through a residual whose first
    component is the row's own index."""
    marked = student.clone()
    marked[:, 0] += torch.arange(
        len(student), device=student.device, dtype=student.dtype
    )
    g = torch.Generator(device=student.device).manual_seed(
        transform_seed(layer, book, seed)
    )
    out = neighbour_residual(marked, student, n_sink=N_SINK, n_tail=N_TAIL, generator=g)
    return (out[:, 0] - student[:, 0]).round().long()


def book_stats(real: torch.Tensor, student: torch.Tensor, idx: torch.Tensor) -> dict:
    body = slice(N_SINK, len(real) - N_TAIL)
    r = (real - student)[body].double()
    s = student[body].double()
    j = idx[body] - N_SINK
    if (
        int(j.min()) < 0
        or int(j.max()) >= len(r)
        or bool((j == torch.arange(len(r), device=j.device)).any())
    ):
        raise ValueError("a pick is outside the body or is the token itself")
    scale = lambda x: 2.0 * float(((x - x.mean(0)) ** 2).sum(1).mean())  # noqa: E731
    perm = torch.randperm(
        len(r),
        device=r.device,
        generator=torch.Generator(device=r.device).manual_seed(0),
    )
    gap = (j - torch.arange(len(r), device=j.device)).abs().double()
    return {
        "explained": 1.0 - float(((r[j] - r) ** 2).sum(1).mean()) / scale(r),
        "explained_shuffled": 1.0
        - float(((r[perm] - r) ** 2).sum(1).mean()) / scale(r),
        "student_gap": float(((s[j] - s) ** 2).sum(1).mean()) / scale(s),
        "position_gap_median": float(gap.median()),
        "position_gap_le_1": float((gap <= 1).double().mean()),
        "position_gap_le_16": float((gap <= 16).double().mean()),
        "position_gap_le_1024": float((gap <= 1024).double().mean()),
        "n_rows": int(len(r)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--capture-dir", type=Path, required=True)
    ap.add_argument("--student-dir", type=Path, required=True)
    ap.add_argument("--layers", default="11,15,27,43")
    ap.add_argument("--books", type=kv_gate.parse_books, default=list(range(12, 20)))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    dev = kv_gate._device()
    report = {
        "books": a.books,
        "seed": a.seed,
        "student_dir": str(a.student_dir),
        "layers": {},
    }
    for layer in map(int, a.layers.split(",")):
        real = kv_gate.load_books(a.capture_dir, layer, a.books)
        stud = kv_gate.load_books(a.student_dir, layer, a.books)
        per_book = []
        for b, r, s in zip(a.books, real, stud):
            r, s = r.to(dev).float(), s.to(dev).float()
            per_book.append({"book": b} | book_stats(r, s, picks(s, layer, b, a.seed)))
        keys = [k for k in per_book[0] if k not in ("book", "n_rows")]
        mean = {k: sum(x[k] for x in per_book) / len(per_book) for k in keys}
        report["layers"][layer] = {"mean": mean, "books": per_book}
        print(layer, json.dumps(mean), flush=True)
        a.out.with_suffix(".partial.json").write_text(
            json.dumps(report, indent=1) + "\n"
        )
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    print("NEIGHBOUR_STATS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
