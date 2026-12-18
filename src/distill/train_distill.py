"""Online distillation of Scout's h into the two-layer student.

One process holds the teacher and the student on one card. Each iteration the teacher
reads one new PG-19 train book and its h at the global layers goes into a ring buffer in
host RAM; the student then takes `steps_per_book` steps, each on one book drawn from the
buffer. Every `eval_every_books` books the student is scored on the captured validation
books and the lowest validation loss is kept as `best_student.pt`.

    OMP_NUM_THREADS=16 python -m src.distill.train_distill --config configs/scout_kv/distill/main.yaml

Design: docs/ai/specs/2026-12-18-scout-distill-design.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import Tensor

from src.data.kv_capture import h_path, read_bf16_tensor
from src.device import resolve_device
from src.distill.books import BookStream, capture_book_ids, pg19_texts
from src.distill.buffer import RingBuffer
from src.distill.hubness import body_sample_positions, hubness_skew_rows
from src.distill.loss import Whitening, fit_whitening, r2_sums, whitened_loss
from src.distill.student import Student, save_student
from src.train.gpu_lock import claim_gpu
from src.train.train_wgan_gp import gpu_preflight, set_seed

REL_ERR_LIMIT = 2e-2  # as the capture: bf16 rounding is ~4e-3, a wrong layer is >5e-2
MEMORY_SHARE = 0.7  # of the container's limit that buffer + validation books may take
CGROUP_MEMORY_MAX = Path("/sys/fs/cgroup/memory.max")
REQUIRED = {
    "teacher": ("model_dir", "gpu_weights"),
    "data": (
        "train_parquet_dir",
        "dataset",
        "dataset_revision",
        "capture_dir",
        "capture_parquet",
        "val_books",
        "test_books",
        "layers",
        "ctx",
        "n_sink",
        "n_tail",
    ),
    "model": ("d_model", "n_heads", "n_blocks", "mlp_hidden"),
    "loss": ("floor_index", "plain_weight", "whitening_path"),
    "training": (
        "n_books",
        "steps_per_book",
        "buffer_books",
        "warm_books",
        "pin_memory",
        "lr",
        "betas",
        "warmup_steps",
        "weight_decay",
        "grad_clip",
        "eval_every_books",
        "log_every_steps",
        "hub_layers",
        "hub_rows",
        "hub_seed",
        "gpu_lock_timeout_s",
    ),
}


def total_steps(training: dict) -> int:
    """Student steps in a run: none until `warm_books` books are buffered, then
    `steps_per_book` after every teacher book."""
    books = int(training["n_books"]) - int(training["warm_books"]) + 1
    return int(training["steps_per_book"]) * books


def validate_config(config: dict) -> None:
    for key in ("seed", "device", "output_dir", *REQUIRED):
        if key not in config:
            raise ValueError(f"config is missing {key!r}")
    for section, keys in REQUIRED.items():
        missing = [k for k in keys if k not in config[section]]
        if missing:
            raise ValueError(f"config section {section!r} is missing {missing}")
    data, tr = config["data"], config["training"]
    shared = sorted(set(data["val_books"]) & set(data["test_books"]))
    if shared:
        raise ValueError(
            f"books {shared} are in both val_books and test_books; a checkpoint must "
            "not be selected on the books it is tested on"
        )
    if not data["val_books"]:
        raise ValueError("val_books is empty")
    bad = [L for L in tr["hub_layers"] if L not in data["layers"]]
    if bad:
        raise ValueError(f"hub_layers {bad} are not in data.layers")
    for key in ("steps_per_book", "warm_books", "eval_every_books", "log_every_steps"):
        if int(tr[key]) < 1:
            raise ValueError(f"training.{key} must be at least 1, got {tr[key]}")
    if not int(tr["warm_books"]) <= int(tr["buffer_books"]):
        raise ValueError("training.warm_books exceeds buffer_books")
    if int(tr["n_books"]) < int(tr["warm_books"]):
        raise ValueError(
            "training.n_books is below warm_books: no student step would run"
        )
    if not 0 <= int(tr["warmup_steps"]) < total_steps(tr):
        raise ValueError(
            f"training.warmup_steps {tr['warmup_steps']} must be below the run's "
            f"{total_steps(tr)} student steps"
        )
    ctx, n_sink, n_tail = int(data["ctx"]), int(data["n_sink"]), int(data["n_tail"])
    if float(config["loss"]["plain_weight"]) < 0:
        raise ValueError("loss.plain_weight must not be negative")
    if n_sink < 0 or n_tail < 0 or ctx - n_sink - n_tail < 1:
        raise ValueError(
            f"ctx={ctx} leaves no body for n_sink={n_sink}, n_tail={n_tail}"
        )


def lr_at(step: int, base: float, warmup: int, total: int) -> float:
    """Learning rate of student step `step` (0-based): linear warmup to `base` over
    `warmup` steps, then a half cosine that would reach 0 at step `total`."""
    if step < warmup:
        return base * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * 0.5 * (1.0 + math.cos(math.pi * p))


def check_memory(need_bytes: int, limit_file: Path = CGROUP_MEMORY_MAX) -> int | None:
    """Refuse a buffer the container cannot hold. `free` reports the host's RAM; the
    kernel kills the process at the container's limit without a message."""
    try:
        text = Path(limit_file).read_text().strip()
    except OSError:
        return None
    if not text.isdigit():
        return None
    limit = int(text)
    if need_bytes > MEMORY_SHARE * limit:
        raise MemoryError(
            f"buffer and validation books need {need_bytes / 2**30:.0f} GiB, over "
            f"{MEMORY_SHARE:.0%} of the container's {limit / 2**30:.0f} GiB limit "
            f"({limit_file}); lower training.buffer_books"
        )
    return limit


def embed_rms(table: Tensor, chunk: int = 16384) -> float:
    """Root mean square of the embedding table's entries."""
    total = 0.0
    for part in table.split(chunk):
        total += float(part.double().pow(2).sum())
    return math.sqrt(total / table.numel())


@contextmanager
def tf32(enabled: bool):
    """TF32 for the float32 matmuls inside the block, restored on exit.

    The student's readouts and the whitened loss are float32 matmuls of 32,768 x 5,120
    rows, and TF32 makes them several times faster. The flag is process-wide, though, and
    Scout computes its RoPE angles with a float32 matmul of the positions: under TF32
    those positions would be rounded to a 10-bit mantissa. So it is on only around the
    student's computation and off whenever the teacher runs.
    """
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = enabled
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


def _autocast(device: torch.device, amp_dtype):
    return torch.autocast(
        device_type=device.type,
        dtype=amp_dtype or torch.bfloat16,
        enabled=amp_dtype is not None,
    )


def distill_backward(
    student: Student, emb: Tensor, h: Tensor, wmats: Tensor, *, n_sink: int, amp_dtype
) -> Tensor:
    """Accumulate the gradient of the mean whitened loss over layers; returns the
    per-layer losses, (n_layers,), detached.

    The readouts are backpropagated one layer at a time into a detached copy of the trunk
    output, and the trunk is backpropagated once from the summed gradient. This is the
    same gradient as one graph over all layers, but only one layer's (T, D) tensors are
    alive at a time: at 32,768 tokens and 12 layers that is about 4 GB instead of 40.
    """
    n = wmats.shape[0]
    with _autocast(emb.device, amp_dtype):
        z = student.trunk(emb)
    leaf = z.detach().float().requires_grad_(True)
    losses = []
    for i in range(n):
        h_hat = student.readout(leaf, i)[n_sink:]
        loss = whitened_loss(h_hat, h[i, n_sink:].float(), wmats[i])
        (loss / n).backward()
        losses.append(loss.detach())
    z.backward(leaf.grad.to(z.dtype))
    return torch.stack(losses)


@torch.no_grad()
def evaluate_books(
    student: Student,
    table: Tensor,
    ids_books: Tensor,
    h_books: list[Tensor],
    wmats: Tensor,
    means: Tensor,
    *,
    n_sink: int,
    hub: dict[int, int],
    hub_pos: list[np.ndarray],
    amp_dtype,
) -> dict:
    """Whitened loss and R2 per layer over the given books, and the hubness skew of the
    predicted body rows at the layers in `hub` (layer -> index into the outputs)."""
    device, n = wmats.device, wmats.shape[0]
    loss = torch.zeros(n, dtype=torch.float64)
    sse = torch.zeros(n, dtype=torch.float64)
    sst = torch.zeros(n, dtype=torch.float64)
    rows: dict[int, list[Tensor]] = {layer: [] for layer in hub}
    for b, ids in enumerate(ids_books):
        emb = F.embedding(ids.to(device), table)
        with _autocast(device, amp_dtype):
            z = student.trunk(emb)
        z = z.float()
        h = h_books[b].to(device)
        pos = torch.as_tensor(hub_pos[b], dtype=torch.long, device=device)
        for i in range(n):
            h_hat = student.readout(z, i)
            hi = h[i].float()
            loss[i] += float(whitened_loss(h_hat[n_sink:], hi[n_sink:], wmats[i]))
            a, c = r2_sums(h_hat[n_sink:], hi[n_sink:], means[i])
            sse[i] += float(a)
            sst[i] += float(c)
            for layer, j in hub.items():
                if j == i:
                    rows[layer].append(h_hat[pos])
        del h
    loss /= len(ids_books)
    return {
        "loss": float(loss.mean()),
        "loss_layers": loss.tolist(),
        "r2_layers": (1.0 - sse / sst).tolist(),
        "hubness": {
            str(layer): hubness_skew_rows(torch.cat(r)) for layer, r in rows.items()
        },
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _commit() -> dict:
    root = Path(__file__).resolve().parents[2]
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=root,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except OSError:
        return {"commit": None, "dirty": None}
    return {"commit": head or None, "dirty": bool(dirty)}


def _load_whitening(config: dict, layers, device) -> tuple[Whitening, Path]:
    data, loss_cfg = config["data"], config["loss"]
    path = Path(loss_cfg["whitening_path"])
    floor = int(loss_cfg["floor_index"])
    books = tuple(int(b) for b in data["val_books"])
    if path.exists():
        w = Whitening.load(path)
        if (w.layers, w.books) != (tuple(layers), books):
            raise ValueError(
                f"{path} was fitted on layers {w.layers}, books {w.books}; the config "
                f"asks for layers {tuple(layers)}, books {books}"
            )
        w.floor_index = floor
        w.__post_init__()
        return w, path
    w = fit_whitening(
        Path(data["capture_dir"]),
        layers,
        books,
        n_sink=int(data["n_sink"]),
        floor_index=floor,
        device=device,
    )
    w.save(path)
    return w, path


def train(config: dict, teacher=None) -> Path:
    """Run the distillation; returns the path of `best_student.pt`."""
    validate_config(config)
    set_seed(int(config["seed"]))
    device = resolve_device(config["device"], strict=True)
    gpu_meta = gpu_preflight(device)
    out_dir = Path(config["output_dir"])
    best = out_dir / "best_student.pt"
    if best.exists():
        raise FileExistsError(f"{best} exists; this run is already trained")
    out_dir.mkdir(parents=True, exist_ok=True)
    timeout_s = float(config["training"]["gpu_lock_timeout_s"])
    with claim_gpu(device, run_dir=out_dir, timeout_s=timeout_s):
        _train(config, teacher, device, gpu_meta, out_dir)
    return best


def _train(config, teacher, device, gpu_meta, out_dir: Path) -> None:
    data, tr = config["data"], config["training"]
    seed = int(config["seed"])
    layers = tuple(int(x) for x in data["layers"])
    val_books = [int(b) for b in data["val_books"]]
    ctx, n_sink, n_tail = int(data["ctx"]), int(data["n_sink"]), int(data["n_tail"])
    n_books, K = int(tr["n_books"]), int(tr["steps_per_book"])
    warm_books, eval_every = int(tr["warm_books"]), int(tr["eval_every_books"])
    log_every = int(tr["log_every_steps"])
    capture_dir = Path(data["capture_dir"])
    t0 = time.time()
    on_card = device.type == "cuda"
    amp_dtype = torch.bfloat16 if on_card else None

    def say(*parts):
        print(f"[{time.time() - t0:7.0f}s]", *parts, flush=True)

    with (out_dir / "run_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    if teacher is None:
        from src.distill.teacher import ScoutTeacher

        teacher = ScoutTeacher(
            Path(config["teacher"]["model_dir"]), str(config["teacher"]["gpu_weights"])
        )
        say("teacher loaded")
    if tuple(teacher.layers) != layers:
        raise ValueError(
            f"data.layers {layers} are not the teacher's global layers {teacher.layers}"
        )
    table = teacher.embed_weight
    D = teacher.norm_weight.shape[1]

    pin = bool(tr["pin_memory"]) and on_card
    book_bytes = RingBuffer.book_bytes(len(layers), ctx, D)
    # Counted conservatively: a pinned slot may be rounded up to a power of two by
    # torch's pinned-memory allocator (not measured here).
    slot_bytes = 1 << (book_bytes - 1).bit_length() if pin else book_bytes
    need = int(tr["buffer_books"]) * slot_bytes + len(val_books) * book_bytes
    limit = check_memory(need)
    say(f"buffer + validation books: {need / 2**30:.0f} GiB; container limit {limit}")

    whitening, wpath = _load_whitening(config, layers, device)
    plain_weight = float(config["loss"]["plain_weight"])
    wmats = whitening.matrices(plain_weight).to(device)
    means = whitening.mean.to(device)
    say("whitening ready", str(wpath))

    val_ids = capture_book_ids(
        capture_dir, Path(data["capture_parquet"]), teacher.tokenize, val_books, ctx
    )
    val_h = [
        torch.stack([read_bf16_tensor(h_path(capture_dir, b, L), "h") for L in layers])
        for b in val_books
    ]
    say("validation books loaded")

    # The teacher must reproduce the capture, or the targets are not the gate's h.
    got = teacher.h(val_ids[0])
    want = val_h[0].to(device)
    rel = [
        float((g.float() - w.float()).norm() / w.float().norm())
        for g, w in zip(got, want)
    ]
    del got, want
    if not all(math.isfinite(r) and r <= REL_ERR_LIMIT for r in rel):
        raise RuntimeError(
            f"teacher h differs from the capture on book {val_books[0]}: relative "
            f"error per layer {rel} (limit {REL_ERR_LIMIT})"
        )
    say("teacher reproduces the capture; worst relative error", max(rel))

    hub = {int(L): layers.index(int(L)) for L in tr["hub_layers"]}
    hub_pos = body_sample_positions(
        len(val_books), ctx, n_sink, n_tail, int(tr["hub_rows"]), int(tr["hub_seed"])
    )
    real_hub = {}
    for layer, i in hub.items():
        rows = torch.cat(
            [val_h[b][i][torch.from_numpy(p)] for b, p in enumerate(hub_pos)]
        )
        real_hub[str(layer)] = hubness_skew_rows(rows.to(device).float())
    say("real body hubness on the validation books", real_hub)

    student = Student(
        d_in=table.shape[1],
        n_out=len(layers),
        d_out=D,
        rope_theta=teacher.rope_theta,
        norm_eps=teacher.norm_eps,
        embed_scale=1.0 / embed_rms(table),
        norm_weight=teacher.norm_weight,
        out_mean=whitening.mean,
        **{k: int(config["model"][k]) for k in REQUIRED["model"]},
    ).to(device)
    n_params = sum(p.numel() for p in student.parameters())
    decay, no_decay = [], []
    for name, p in student.named_parameters():
        (no_decay if p.ndim < 2 or name.endswith("bias") else decay).append(p)
    base_lr = float(tr["lr"])
    optim = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": float(tr["weight_decay"])},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=base_lr,
        betas=tuple(float(b) for b in tr["betas"]),
        fused=on_card,
    )
    n_steps, warmup = total_steps(tr), int(tr["warmup_steps"])
    say(f"student has {n_params:,} parameters; {n_steps} steps planned")

    texts = pg19_texts(Path(data["train_parquet_dir"]))
    order = np.random.default_rng(seed).permutation(len(texts))
    stream = BookStream(texts, order, teacher.tokenize, ctx)
    books_iter = iter(stream)
    buffer = RingBuffer(
        int(tr["buffer_books"]),
        len(layers),
        ctx,
        D,
        pin=pin,
    )
    # All slots now, so that a host that cannot hold (or pin) the buffer fails here and
    # not after an hour of teacher books.
    buffer.preallocate()
    say(f"buffer of {buffer.capacity} books allocated (pinned: {pin})")
    rng = np.random.default_rng(seed + 1)

    meta = {
        "status": "running",
        "seed": seed,
        "pid": os.getpid(),
        **_commit(),
        "dataset": data["dataset"],
        "dataset_revision": data["dataset_revision"],
        "n_train_rows": len(texts),
        "whitening_path": str(wpath),
        "whitening_sha256": _sha256(wpath),
        "teacher": getattr(teacher, "versions", None),
        "teacher_rel_err_vs_capture": rel,
        "gpu": gpu_meta,
        "n_params": n_params,
        "planned_steps": n_steps,
        "real_hubness": real_hub,
        "mean_predictor_loss_layers": whitening.mean_predictor_loss(
            plain_weight
        ).tolist(),
        "memory_limit_bytes": limit,
    }

    def write_meta(**more):
        meta.update(more)
        tmp = out_dir / "run_metadata.json.tmp"
        tmp.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        tmp.replace(out_dir / "run_metadata.json")

    write_meta()
    last, best = out_dir / "last_student.pt", out_dir / "best_student.pt"
    best_loss, best_books = math.inf, None
    step, rows_used = 0, []
    sync = torch.cuda.synchronize if on_card else (lambda: None)
    cum = {
        "teacher_forward": 0.0,
        "to_buffer": 0.0,
        "to_card": 0.0,
        "student_step": 0.0,
    }
    t_teacher = t_student = 0.0
    acc, acc_n, t_acc = torch.zeros(len(layers), dtype=torch.float64), 0, time.time()

    try:
        with (out_dir / "train_log.jsonl").open("a", encoding="utf-8") as log:

            def record(rec):
                log.write(json.dumps(rec) + "\n")
                log.flush()

            def validate(book):
                nonlocal best_loss, best_books
                with tf32(on_card):
                    ev = evaluate_books(
                        student,
                        table,
                        val_ids,
                        val_h,
                        wmats,
                        means,
                        n_sink=n_sink,
                        hub=hub,
                        hub_pos=hub_pos,
                        amp_dtype=amp_dtype,
                    )
                ev["real_hubness"] = real_hub
                save_student(
                    last, student, books=book, step=step, layers=list(layers), val=ev
                )
                if ev["loss"] < best_loss:
                    best_loss, best_books = ev["loss"], book
                    tmp = out_dir / "best_student.pt.tmp"
                    shutil.copyfile(last, tmp)
                    tmp.replace(best)
                record(
                    {"eval": ev, "books": book, "step": step, "best_books": best_books}
                )
                say(
                    f"eval books {book} step {step}: loss {ev['loss']:.4f} "
                    f"r2 {min(ev['r2_layers']):.3f}..{max(ev['r2_layers']):.3f} "
                    f"hubness {ev['hubness']} (best at {best_books})"
                )
                write_meta(best_val_loss=best_loss, best_books=best_books, books=book)

            validate(0)
            for book in range(1, n_books + 1):
                try:
                    row, ids = next(books_iter)
                except StopIteration:
                    raise RuntimeError(
                        f"the book stream ended after {book - 1} books of {n_books}: "
                        f"{stream.rows_read} rows read, too few have {ctx} tokens"
                    ) from None
                t = time.time()
                h = teacher.h(ids)
                sync()
                t_forward = time.time()
                buffer.add(ids, h)
                del h
                cum["teacher_forward"] += t_forward - t
                cum["to_buffer"] += time.time() - t_forward
                t_teacher += time.time() - t
                rows_used.append(row)
                if book >= warm_books:
                    t = time.time()
                    for _ in range(K):
                        lr = lr_at(step, base_lr, warmup, n_steps)
                        for group in optim.param_groups:
                            group["lr"] = lr
                        b_ids, b_h = buffer.sample(rng)
                        t_copy = time.time()
                        emb = F.embedding(b_ids.to(device), table)
                        h = b_h.to(device, non_blocking=True)
                        sync()
                        t_step = time.time()
                        optim.zero_grad(set_to_none=True)
                        with tf32(on_card):
                            losses = distill_backward(
                                student,
                                emb,
                                h,
                                wmats,
                                n_sink=n_sink,
                                amp_dtype=amp_dtype,
                            )
                        del h
                        torch.nn.utils.clip_grad_norm_(
                            student.parameters(), float(tr["grad_clip"])
                        )
                        optim.step()
                        step += 1
                        acc += losses.double().cpu()  # waits for the step to finish
                        acc_n += 1
                        cum["to_card"] += t_step - t_copy
                        cum["student_step"] += time.time() - t_step
                        if step % log_every == 0:
                            rec = {
                                "step": step,
                                "books": book,
                                "loss": float(acc.mean() / acc_n),
                                "loss_layers": (acc / acc_n).tolist(),
                                "lr": lr,
                                "sec_per_step_wall": (time.time() - t_acc) / acc_n,
                                "teacher_sec_per_book": t_teacher / book,
                                "elapsed": time.time() - t0,
                                # Cumulative seconds in each part of the loop.
                                "cum_seconds": dict(cum),
                            }
                            if on_card:
                                rec["gpu_peak_gib"] = (
                                    torch.cuda.max_memory_allocated() / 2**30
                                )
                                rec["gpu_reserved_gib"] = (
                                    torch.cuda.memory_reserved() / 2**30
                                )
                            record(rec)
                            say(
                                f"step {step}/{n_steps} books {book}/{n_books} "
                                f"loss {rec['loss']:.4f} lr {lr:.2e} "
                                f"{rec['sec_per_step_wall']:.2f} s/step incl. teacher"
                            )
                            acc.zero_()
                            acc_n, t_acc = 0, time.time()
                    t_student += time.time() - t
                if book % eval_every == 0 or book == n_books:
                    validate(book)
    finally:
        stream.close()
    write_meta(
        status="complete",
        steps=step,
        books=n_books,
        train_rows=rows_used,
        seconds=round(time.time() - t0, 1),
        teacher_seconds=round(t_teacher, 1),
        student_seconds=round(t_student, 1),
        gpu_peak_gib=(torch.cuda.max_memory_allocated() / 2**30 if on_card else None),
    )
    say("done; best validation loss", best_loss, "at books", best_books)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--config", type=str, required=True, help="Path to YAML config."
    )
    args = parser.parse_args()
    with Path(args.config).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    print(f"Training complete. Selected checkpoint: {train(config)}")


if __name__ == "__main__":
    main()
