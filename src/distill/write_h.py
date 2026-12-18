"""Write the student's h for captured books in the capture's own layout.

The output directory has `doc{b}/h_L{LL}.safetensors` and `doc{b}/book.json` for each
book and a `weights` link to the real capture's projection weights, so
`python -m src.eval.kv_gate measure-real --capture-dir <out-dir> --source distill` reads
the student's h exactly as it reads real h. Row 0, the sink, is written as predicted; the
gate drops it.

Only Scout's embedding table is needed, not the model:

    OMP_NUM_THREADS=16 python -m src.distill.write_h \
        --checkpoint runs/scout_kv/distill/main/best_student.pt \
        --model-dir /workspace/models/scout --capture-dir /workspace/kv/capture \
        --parquet /workspace/data/pg19-test/data/test-00000-of-00001-29a571947c0b5ccc.parquet \
        --books 0-19 --out-dir /workspace/kv/distill/capture
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from src.data.kv_capture import h_path, write_bf16_safetensor
from src.distill.books import capture_book_ids
from src.distill.student import Student, load_student

EMBED_SUFFIX = "language_model.model.embed_tokens.weight"


def embed_key(weight_map: dict) -> str:
    """The text embedding table's name in a checkpoint's weight map."""
    keys = [k for k in weight_map if k.endswith(EMBED_SUFFIX)]
    if len(keys) != 1:
        raise KeyError(
            f"expected one tensor ending in {EMBED_SUFFIX!r} in the weight map, "
            f"found {keys}"
        )
    return keys[0]


@torch.no_grad()
def write_student_h(
    student: Student,
    table: Tensor,
    ids_books: Tensor,
    books: Sequence[int],
    layers: Sequence[int],
    capture_dir: Path,
    out_dir: Path,
    *,
    amp_dtype=None,
    meta: dict | None = None,
) -> None:
    """One doc{b} per book under out_dir, refusing any that already exists."""
    capture_dir, out_dir = Path(capture_dir), Path(out_dir)
    dirs = [out_dir / f"doc{b}" for b in books]
    for d in dirs:
        if d.exists():
            raise FileExistsError(f"{d} already exists; refusing to overwrite it")
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = out_dir / "weights"
    if not weights.exists():
        os.symlink((capture_dir / "weights").resolve(), weights)
    device = table.device
    for b, ids, d in zip(books, ids_books, dirs):
        emb = F.embedding(ids.to(device), table)
        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype or torch.bfloat16,
            enabled=amp_dtype is not None,
        ):
            z = student.trunk(emb)
        z = z.float()
        d.mkdir()
        for i, layer in enumerate(layers):
            h_hat = student.readout(z, i).cpu().numpy()
            write_bf16_safetensor(h_path(out_dir, b, layer), "h", h_hat)
        book = json.loads((capture_dir / f"doc{b}" / "book.json").read_text())
        book = {
            k: book[k]
            for k in ("row", "title", "n_tokens_full", "n_tokens")
            if k in book
        }
        (d / "book.json").write_text(json.dumps(book | {"source": "distill"}, indent=1))
    record = {"source": "distill", "global_layers": list(layers), "books": list(books)}
    (out_dir / "meta.json").write_text(json.dumps(record | (meta or {}), indent=1))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    from transformers import AutoTokenizer

    from src.eval.kv_gate import parse_books
    from src.kv.scout_teacher import read_tensor

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--capture-dir", type=Path, required=True)
    ap.add_argument("--parquet", type=Path, required=True)
    ap.add_argument("--books", type=parse_books, default=parse_books("0-19"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args(argv)

    device = torch.device(a.device)
    student, ckpt = load_student(a.checkpoint, device)
    weight_map = json.loads((a.model_dir / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    table = read_tensor(a.model_dir, weight_map, embed_key(weight_map)).to(device)
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    ctx = json.loads((a.capture_dir / f"doc{a.books[0]}" / "book.json").read_text())[
        "n_tokens"
    ]
    ids = capture_book_ids(
        a.capture_dir,
        a.parquet,
        lambda text: tok(text, return_tensors="pt").input_ids[0],
        a.books,
        ctx,
    )
    write_student_h(
        student,
        table,
        ids,
        a.books,
        ckpt["layers"],
        a.capture_dir,
        a.out_dir,
        amp_dtype=torch.bfloat16 if device.type == "cuda" else None,
        meta={
            "checkpoint": str(a.checkpoint),
            "checkpoint_sha256": _sha256(a.checkpoint),
            "checkpoint_books": ckpt.get("books"),
            "real_capture": str(a.capture_dir),
        },
    )
    print("WRITE_H_COMPLETE", a.out_dir, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
