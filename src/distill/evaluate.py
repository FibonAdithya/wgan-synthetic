"""Score the student's written h against the real capture on held-out books.

Reads two directories in the capture layout (real, and `src.distill.write_h`'s output):

- explained variance per layer, `R2 = 1 - ||h_hat - h||^2 / ||h - mean||^2`, and the
  whitened loss the student was trained on, over the non-sink rows of the books;
- at a few layers, the intrinsic statistics of the body rows (hubness skew at k = 10,
  LID, relative contrast, IVF Gini) for the student and for real, measured as
  `src.kv.surgery` measured its sets, so they compare with docs/results/scout-kv/v3-surgery.

The search gate itself is `python -m src.eval.kv_gate measure-real --capture-dir <student dir>`.

    OMP_NUM_THREADS=16 python -m src.distill.evaluate --student-dir /workspace/kv/distill/capture \
        --capture-dir /workspace/kv/capture --whitening /workspace/kv/distill/whitening.pt \
        --books 12-19 --out /workspace/kv/distill/eval.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from src.distill.loss import Whitening, r2_sums, whitened_loss
from src.eval import kv_gate
from src.eval.ann_difficulty import compute, summary
from src.kv.surgery import INTRINSIC, flat_rows
from src.models.conditional import BODY


def evaluate_capture(
    student_dir: Path,
    capture_dir: Path,
    whitening: Whitening,
    books: Sequence[int],
    *,
    intrinsic_layers: Sequence[int],
    n_sink: int = 1,
    n_tail: int = 1024,
    device="cpu",
    intrinsic_kw: dict | None = None,
) -> dict:
    """R2 and whitened loss for every layer in `whitening`, and body intrinsic
    statistics for student and real at `intrinsic_layers`."""
    shared = sorted(set(books) & set(whitening.books))
    if shared:
        raise ValueError(
            f"books {shared} fitted the whitening statistics; score held-out books"
        )
    kw = {**INTRINSIC, **(intrinsic_kw or {})}
    wmats = whitening.matrices()
    layers_out = []
    for i, layer in enumerate(whitening.layers):
        real = kv_gate.load_books(capture_dir, layer, books)
        pred = kv_gate.load_books(student_dir, layer, books)
        wmat, mean = wmats[i].to(device), whitening.mean[i].to(device)
        sse = sst = loss = 0.0
        for r, p in zip(real, pred):
            if r.shape != p.shape:
                raise ValueError(
                    f"layer {layer}: student rows {tuple(p.shape)}, real {tuple(r.shape)}"
                )
            r, p = r[n_sink:].to(device).float(), p[n_sink:].to(device).float()
            a, c = r2_sums(p, r, mean)
            sse, sst = sse + float(a), sst + float(c)
            loss += float(whitened_loss(p, r, wmat))
        rec = {
            "layer": int(layer),
            "r2": 1.0 - sse / sst,
            "whitened_loss": loss / len(books),
            "n_rows": int(sum(len(r) - n_sink for r in real)),
        }
        if layer in intrinsic_layers:
            for name, hb in (("real", real), ("student", pred)):
                x, flags = flat_rows(hb, n_sink=n_sink, n_tail=n_tail)
                body = x[flags == BODY]
                rec[f"body_{name}"] = {
                    "n_rows": int(len(body)),
                    **summary(compute(body, **kw)),
                }
        layers_out.append(rec)
        print(json.dumps(rec), flush=True)
    return {
        "books": list(books),
        "whitening_books": list(whitening.books),
        "floor_index": whitening.floor_index,
        "n_sink": n_sink,
        "n_tail": n_tail,
        "intrinsic": kw,
        "layers": layers_out,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--student-dir", type=Path, required=True)
    ap.add_argument("--capture-dir", type=Path, required=True)
    ap.add_argument("--whitening", type=Path, required=True)
    ap.add_argument("--books", type=kv_gate.parse_books, default=list(range(12, 20)))
    ap.add_argument(
        "--intrinsic-layers",
        type=lambda t: [int(x) for x in t.split(",")],
        default=[11, 15, 43],
    )
    ap.add_argument("--n-tail", type=int, default=1024)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    report = evaluate_capture(
        a.student_dir,
        a.capture_dir,
        Whitening.load(a.whitening),
        a.books,
        intrinsic_layers=a.intrinsic_layers,
        n_tail=a.n_tail,
        device=kv_gate._device(),
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    print("EVALUATE_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
