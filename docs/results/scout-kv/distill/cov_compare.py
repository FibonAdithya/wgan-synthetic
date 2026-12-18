"""Real vs student covariance of body h at a few global layers.

The same summaries as the v1 comparison (`cov_compare.py` on the box, 2026-12-18), with the
generated rows read from a directory in the capture layout (`src.distill.write_h`'s
output) instead of drawn from a generator, so the array names are the same and one
report script reads both.

Run on the box from the repo root:
    PYTHONPATH=. python docs/results/scout-kv/distill/cov_compare.py \
        --capture-dir /workspace/kv/capture --student-dir /workspace/kv/distill/capture \
        --layers 11,15,43 --out /workspace/kv/distill/cov.npz

Real body rows: books 12-19, positions 1 .. T-1025 (sink and last 1,024 dropped), as the gate.
Student body rows: the same books and positions, so the two sets are paired token for token.
A real-vs-real split (books 12-15 vs 16-19) gives the gap two real samples show.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.eval import kv_gate


def body(capture_dir, layer, books, dev, n_sink, n_tail):
    hs = kv_gate.load_books(capture_dir, layer, books)
    return torch.cat([h[n_sink : len(h) - n_tail] for h in hs]).to(dev, torch.float64)


def cov(x):
    x = x - x.mean(0)
    return x.T @ x / (len(x) - 1)


def block_abs(c, b):
    d = c.shape[0] // b
    return c.abs().reshape(d, b, d, b).mean((1, 3))


def corr(c):
    s = c.diagonal().clamp_min(1e-30).sqrt()
    return c / s[:, None] / s[None, :]


def compare_layer(real, fake, half_a, half_b, *, top, block):
    """Arrays and scalars for one layer from four row sets (float64, on one device)."""
    c_r, c_f, c_a, c_b = cov(real), cov(fake), cov(half_a), cov(half_b)
    lam, V = torch.linalg.eigh(c_r)
    lam, V = lam.flip(0), V.flip(1)
    cf_rb = V.T @ c_f @ V  # student covariance in real's eigenbasis
    cb_rb = V.T @ c_b @ V  # second real half in the same basis
    fro = lambda x, y: float((x - y).norm() / y.norm())  # noqa: E731
    f32 = lambda t: t.float().cpu().numpy()  # noqa: E731
    arrays = {
        "lam_real": f32(lam),
        "lam_fake": f32(torch.linalg.eigvalsh(c_f).flip(0)),
        "fake_var_on_real_axes": f32(cf_rb.diagonal()),
        "half_var_on_real_axes": f32(cb_rb.diagonal()),
        "corr_fake_top": f32(corr(cf_rb)[:top, :top]),
        "corr_half_top": f32(corr(cb_rb)[:top, :top]),
        "blk_real": f32(block_abs(c_r, block)),
        "blk_fake": f32(block_abs(c_f, block)),
        "blk_half_a": f32(block_abs(c_a, block)),
        "blk_half_b": f32(block_abs(c_b, block)),
    }
    scalars = {
        "n_rows": len(real),
        "rel_fro_fake_vs_real": fro(c_f, c_r),
        "rel_fro_half_b_vs_half_a": fro(c_b, c_a),
        "trace_real": float(c_r.trace()),
        "trace_fake": float(c_f.trace()),
    }
    return arrays, scalars


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture-dir", type=Path, required=True)
    ap.add_argument("--student-dir", type=Path, required=True)
    ap.add_argument("--layers", default="11,15,43")
    ap.add_argument("--books", type=kv_gate.parse_books, default=list(range(12, 20)))
    ap.add_argument("--n-sink", type=int, default=1)
    ap.add_argument("--n-tail", type=int, default=1024)
    ap.add_argument("--top", type=int, default=128)
    ap.add_argument("--block", type=int, default=40)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    if len(a.books) % 2:
        raise SystemExit("the real-vs-real split needs an even number of books")
    dev = kv_gate._device()
    first, second = a.books[: len(a.books) // 2], a.books[len(a.books) // 2 :]
    out, meta = {}, {}
    for L in map(int, a.layers.split(",")):
        rows = lambda d, books: body(d, L, books, dev, a.n_sink, a.n_tail)  # noqa: E731
        arrays, scalars = compare_layer(
            rows(a.capture_dir, a.books),
            rows(a.student_dir, a.books),
            rows(a.capture_dir, first),
            rows(a.capture_dir, second),
            top=a.top,
            block=a.block,
        )
        out |= {f"L{L:02d}_{k}": v for k, v in arrays.items()}
        meta[L] = scalars | {"student_dir": str(a.student_dir), "books": a.books}
        print(L, json.dumps(meta[L]), flush=True)
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    a.out.with_suffix(".json").write_text(json.dumps(meta, indent=1) + "\n")
    print("COV_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
