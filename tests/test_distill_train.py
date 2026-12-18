import copy
import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
import yaml

from src.data.kv_capture import h_path, write_bf16_safetensor
from src.distill import train_distill as td
from src.distill.loss import whitened_loss
from src.distill.student import Student, load_student

CONFIGS = Path(__file__).resolve().parent.parent / "configs" / "scout_kv" / "distill"
CTX, LAYERS = 16, (3, 7)


class FakeTeacher:
    """A causal function of the tokens that a small student can learn: each layer's h is
    an RMSNorm output of a linear map of the token's embedding and the running mean of
    the embeddings so far."""

    def __init__(self, vocab=40, d_in=8, D=6):
        g = torch.Generator().manual_seed(0)
        self.layers = LAYERS
        self.embed_weight = torch.randn(vocab, d_in, generator=g)
        self.norm_weight = torch.rand(len(LAYERS), D, generator=g) + 0.5
        self.norm_eps, self.rope_theta = 1e-5, 500000.0
        self._a = torch.randn(len(LAYERS), d_in, D, generator=g)
        self._b = torch.randn(len(LAYERS), d_in, D, generator=g)
        self.calls = 0

    def tokenize(self, text):
        return torch.tensor([int(w) for w in text.split()])

    def h(self, ids):
        self.calls += 1
        e = self.embed_weight[ids]
        run = e.cumsum(0) / torch.arange(1, len(ids) + 1)[:, None]
        out = []
        for i in range(len(LAYERS)):
            y = e @ self._a[i] + run @ self._b[i]
            y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.norm_eps)
            out.append((y * self.norm_weight[i]).to(torch.bfloat16))
        return out


def _rows(rng, n, lo, hi):
    return [
        " ".join(map(str, rng.integers(0, 40, rng.integers(lo, hi)))) for _ in range(n)
    ]


def _setup(tmp_path, n_train=120):
    """A train shard, a 3-book capture written by the fake teacher, and a config."""
    rng = np.random.default_rng(0)
    teacher = FakeTeacher()
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    pq.write_table(
        pa.table({"text": _rows(rng, n_train, 10, 30)}),
        train_dir / "train-00000-of-00001-a.parquet",
    )
    held = _rows(rng, 3, CTX, 30)
    pq.write_table(pa.table({"text": held}), tmp_path / "test.parquet")
    capture = tmp_path / "capture"
    for b, text in enumerate(held):
        ids = teacher.tokenize(text)
        (capture / f"doc{b}").mkdir(parents=True)
        (capture / f"doc{b}" / "book.json").write_text(
            json.dumps({"row": b, "n_tokens_full": len(ids), "n_tokens": CTX})
        )
        for L, h in zip(LAYERS, teacher.h(ids[:CTX])):
            write_bf16_safetensor(h_path(capture, b, L), "h", h.float().numpy())
    config = {
        "seed": 0,
        "device": "cpu",
        "output_dir": str(tmp_path / "run"),
        "teacher": {"model_dir": "unused", "gpu_weights": "unused"},
        "data": {
            "train_parquet_dir": str(train_dir),
            "dataset": "fake",
            "dataset_revision": "r0",
            "capture_dir": str(capture),
            "capture_parquet": str(tmp_path / "test.parquet"),
            "val_books": [0, 1],
            "test_books": [2],
            "layers": list(LAYERS),
            "ctx": CTX,
            "n_sink": 1,
            "n_tail": 4,
        },
        "model": {"d_model": 16, "n_heads": 2, "n_blocks": 2, "mlp_hidden": 32},
        "loss": {
            "floor_index": 2,
            "plain_weight": 0.5,
            "whitening_path": str(tmp_path / "whitening.pt"),
        },
        "training": {
            "n_books": 60,
            "steps_per_book": 4,
            "buffer_books": 8,
            "warm_books": 2,
            "pin_memory": True,
            "lr": 3.0e-3,
            "betas": [0.9, 0.95],
            "warmup_steps": 5,
            "weight_decay": 0.1,
            "grad_clip": 1.0,
            "eval_every_books": 20,
            "log_every_steps": 10,
            "hub_layers": [7],
            "hub_rows": 20,
            "hub_seed": 42,
            "gpu_lock_timeout_s": 0,
        },
    }
    return config, teacher


def meta_layers(run):
    return json.loads((run / "run_metadata.json").read_text())[
        "mean_predictor_loss_layers"
    ]


def first_baseline(config, i):
    from src.distill.loss import Whitening

    return float(
        Whitening.load(config["loss"]["whitening_path"]).mean_predictor_loss(0.5)[i]
    )


def _log(run):
    return [json.loads(x) for x in (run / "train_log.jsonl").read_text().splitlines()]


def test_run_lowers_the_validation_loss_and_keeps_the_best_checkpoint(tmp_path):
    config, teacher = _setup(tmp_path)
    best = td.train(config, teacher=teacher)
    run = Path(config["output_dir"])
    for name in (
        "run_config.yaml",
        "last_student.pt",
        "best_student.pt",
        "run_metadata.json",
    ):
        assert (run / name).exists(), name
    assert best == run / "best_student.pt" and (tmp_path / "whitening.pt").exists()

    evals = [r for r in _log(run) if "eval" in r]
    assert [r["books"] for r in evals] == [0, 20, 40, 60]
    first, final = evals[0]["eval"], evals[-1]["eval"]
    assert final["loss"] < 0.7 * first["loss"]
    # The readouts start at the mean of h, so the untrained student is already near
    # R2 = 0; a random readout starts far below (catches the mean not passed in).
    assert min(first["r2_layers"]) > -0.6
    assert meta_layers(run) == pytest.approx(
        [first_baseline(config, i) for i in (0, 1)]
    )
    assert min(final["r2_layers"]) > max(first["r2_layers"])
    assert set(final["hubness"]) == set(final["real_hubness"]) == {"7"}

    steps = [r for r in _log(run) if "eval" not in r]
    assert [r["step"] for r in steps] == list(range(10, 237, 10))
    assert steps[0]["lr"] > steps[-1]["lr"] > 0
    parts = ("teacher_forward", "to_buffer", "to_card", "student_step")
    assert set(steps[0]["cum_seconds"]) == set(parts)
    for part in parts:
        series = [r["cum_seconds"][part] for r in steps]
        assert series[0] > 0 and series == sorted(series), part

    meta = json.loads((run / "run_metadata.json").read_text())
    assert meta["status"] == "complete" and meta["steps"] == 4 * (60 - 2 + 1) == 236
    assert len(meta["train_rows"]) == 60 == len(set(meta["train_rows"]))
    assert meta["dataset_revision"] == "r0" and len(meta["whitening_sha256"]) == 64
    assert teacher.calls == 3 + 1 + 60  # capture setup, the start-up check, the run

    # best_student.pt is the evaluation with the lowest loss, and reloads to that loss.
    losses = {r["books"]: r["eval"]["loss"] for r in evals}
    student, ckpt = load_student(best)
    assert ckpt["books"] == meta["best_books"] == min(losses, key=losses.get)
    assert ckpt["val"]["loss"] == pytest.approx(min(losses.values()))
    assert yaml.safe_load((run / "run_config.yaml").read_text()) == config

    with pytest.raises(FileExistsError):
        td.train(config, teacher=teacher)


def test_a_teacher_that_does_not_reproduce_the_capture_is_refused(tmp_path):
    config, teacher = _setup(tmp_path)
    teacher._a = teacher._a.flip(0)  # the layers swapped: the wrong h
    with pytest.raises(RuntimeError, match="differs from the capture"):
        td.train(config, teacher=teacher)


def test_a_stream_with_too_few_books_raises(tmp_path):
    config, teacher = _setup(tmp_path, n_train=12)
    with pytest.raises(RuntimeError, match="book stream ended"):
        td.train(config, teacher=teacher)


def test_layers_must_be_the_teachers(tmp_path):
    config, teacher = _setup(tmp_path)
    config["data"]["layers"] = [3, 11]
    config["training"]["hub_layers"] = [11]
    with pytest.raises(ValueError, match="global layers"):
        td.train(config, teacher=teacher)


def test_per_layer_backward_gives_the_single_graph_gradient():
    """Catches a term dropped by the layer-at-a-time backward."""
    torch.manual_seed(0)
    s = Student(
        d_in=8,
        d_model=16,
        n_heads=2,
        n_blocks=2,
        mlp_hidden=32,
        n_out=3,
        d_out=6,
        rope_theta=500000.0,
        norm_eps=1e-5,
    )
    emb, h = torch.randn(10, 8), torch.randn(3, 10, 6)
    wmats = torch.randn(3, 6, 6)
    losses = td.distill_backward(s, emb, h, wmats, n_sink=1, amp_dtype=None)
    got = {n: p.grad.clone() for n, p in s.named_parameters()}
    s.zero_grad()
    out = s(emb)
    each = [whitened_loss(out[i, 1:], h[i, 1:], wmats[i]) for i in range(3)]
    torch.stack(each).mean().backward()
    assert torch.allclose(losses, torch.stack(each).detach(), atol=1e-6)
    for n, p in s.named_parameters():
        assert torch.allclose(got[n], p.grad, atol=1e-6, rtol=1e-4), n
    # The sink row is outside the loss: a different target there changes nothing.
    h2 = h.clone()
    h2[:, 0] += 5.0
    s.zero_grad()
    assert torch.equal(
        td.distill_backward(s, emb, h2, wmats, n_sink=1, amp_dtype=None), losses
    )


def test_lr_schedule():
    assert td.lr_at(0, 1.0, 10, 100) == pytest.approx(0.1)
    assert td.lr_at(9, 1.0, 10, 100) == pytest.approx(1.0)
    assert td.lr_at(10, 1.0, 10, 100) == pytest.approx(1.0)
    assert td.lr_at(55, 1.0, 10, 100) == pytest.approx(0.5)
    assert 0 < td.lr_at(99, 1.0, 10, 100) < 1e-3
    assert td.lr_at(0, 1.0, 0, 100) == pytest.approx(1.0)  # no warmup is legitimate


def test_total_steps_counts_from_the_warm_buffer():
    tr = {"n_books": 2000, "warm_books": 16, "steps_per_book": 4}
    assert td.total_steps(tr) == 4 * 1985


@pytest.mark.parametrize(
    "path, value, match",
    [
        (("data", "val_books"), [0, 2], "both val_books and test_books"),
        (("data", "val_books"), [], "empty"),
        (("training", "hub_layers"), [11], "hub_layers"),
        (("training", "warmup_steps"), 236, "warmup_steps"),
        (("training", "n_books"), 1, "below warm_books"),
        (("training", "warm_books"), 9, "exceeds buffer_books"),
        (("training", "steps_per_book"), 0, "at least 1"),
        (("data", "n_tail"), 15, "no body"),
        (("loss", "plain_weight"), -0.1, "plain_weight"),
    ],
)
def test_validate_config_refuses(tmp_path, path, value, match):
    config, _ = _setup(tmp_path)
    td.validate_config(config)
    config[path[0]][path[1]] = value
    with pytest.raises(ValueError, match=match):
        td.validate_config(config)


def test_validate_config_names_a_missing_key(tmp_path):
    config, _ = _setup(tmp_path)
    del config["loss"]["floor_index"]
    with pytest.raises(ValueError, match="floor_index"):
        td.validate_config(config)


def test_check_memory(tmp_path):
    limit = tmp_path / "memory.max"
    limit.write_text("1000\n")
    assert td.check_memory(700, limit) == 1000
    with pytest.raises(MemoryError, match="buffer_books"):
        td.check_memory(701, limit)
    limit.write_text("max\n")
    assert td.check_memory(10**15, limit) is None
    assert td.check_memory(10**15, tmp_path / "absent") is None


def test_embed_rms():
    table = torch.tensor([[3.0, 4.0], [0.0, 0.0]])
    assert td.embed_rms(table, chunk=1) == pytest.approx(math.sqrt(25 / 4))


def _shipped(name):
    return yaml.safe_load((CONFIGS / name).read_text())


def test_shipped_configs_are_valid_and_the_pilot_only_shortens_the_run():
    main, pilot = _shipped("main.yaml"), _shipped("pilot.yaml")
    td.validate_config(main)
    td.validate_config(pilot)
    assert sorted(p.name for p in CONFIGS.glob("*.yaml")) == ["main.yaml", "pilot.yaml"]
    same = copy.deepcopy(pilot)
    same["output_dir"] = main["output_dir"]
    for key in ("n_books", "warmup_steps", "eval_every_books", "log_every_steps"):
        assert pilot["training"][key] < main["training"][key], key
        same["training"][key] = main["training"][key]
    assert same == main


def test_shipped_config_keeps_the_specs_values():
    c = _shipped("main.yaml")
    assert c["data"]["val_books"] == list(range(12))
    assert c["data"]["test_books"] == list(range(12, 20))
    assert c["data"]["layers"] == list(range(3, 48, 4))
    assert (c["data"]["ctx"], c["data"]["n_sink"], c["data"]["n_tail"]) == (
        32768,
        1,
        1024,
    )
    assert c["model"] == {
        "d_model": 2048,
        "n_heads": 16,
        "n_blocks": 2,
        "mlp_hidden": 8192,
    }
    assert c["loss"]["floor_index"] == 1024 and c["loss"]["plain_weight"] == 0.5
    tr = c["training"]
    assert (tr["steps_per_book"], tr["lr"], tr["weight_decay"], tr["grad_clip"]) == (
        4,
        3.0e-4,
        0.1,
        1.0,
    )
    assert tr["hub_layers"] == [11, 15, 43] and tr["hub_rows"] == 20000
    assert c["data"]["dataset_revision"] == "d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4"
    # 128 books of 4.03 GB fit the box's 858 GiB container limit with the share to spare.
    # A pinned slot is counted at the next power of two (4 GiB for a 3.75 GiB book).
    need = tr["buffer_books"] * 2**32 + 12 * 12 * 32768 * 5120 * 2
    assert need <= td.MEMORY_SHARE * 921548357632


def test_best_checkpoint_is_the_lowest_validation_loss_not_the_last(
    tmp_path, monkeypatch
):
    """Catches a selection that always overwrites: the scripted loss rises after the
    second evaluation, so the best and the last checkpoint must differ."""
    config, teacher = _setup(tmp_path)
    scripted = iter([5.0, 3.0, 4.0, 6.0])

    def fake_eval(*args, **kwargs):
        return {
            "loss": next(scripted),
            "loss_layers": [0.0, 0.0],
            "r2_layers": [0.0, 0.0],
            "hubness": {"7": 0.0},
        }

    monkeypatch.setattr(td, "evaluate_books", fake_eval)
    best = td.train(config, teacher=teacher)
    run = Path(config["output_dir"])
    _, kept = load_student(best)
    _, last = load_student(run / "last_student.pt")
    assert (kept["books"], kept["val"]["loss"]) == (20, 3.0)
    assert (last["books"], last["val"]["loss"]) == (60, 6.0)
    meta = json.loads((run / "run_metadata.json").read_text())
    assert (meta["best_books"], meta["best_val_loss"]) == (20, 3.0)


def test_tf32_is_scoped_and_restored():
    """The teacher must never run under TF32 (its RoPE positions would be rounded), so
    the flag is on only inside the block, also when the block raises."""
    before = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        with td.tf32(True):
            assert torch.backends.cuda.matmul.allow_tf32 is True
            with td.tf32(False):
                assert torch.backends.cuda.matmul.allow_tf32 is False
            assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cuda.matmul.allow_tf32 is False
        with pytest.raises(RuntimeError), td.tf32(True):
            raise RuntimeError("inside")
        assert torch.backends.cuda.matmul.allow_tf32 is False
    finally:
        torch.backends.cuda.matmul.allow_tf32 = before


def test_the_teacher_never_runs_under_tf32(tmp_path, monkeypatch):
    """Catches a process-wide flag: on a card the trainer turns TF32 on for the
    student, so here the student's scope is forced on and the teacher records the flag."""
    config, teacher = _setup(tmp_path)
    config["training"]["n_books"] = 6
    seen = []
    plain_h = teacher.h

    def recording_h(ids):
        seen.append(torch.backends.cuda.matmul.allow_tf32)
        return plain_h(ids)

    real_tf32 = td.tf32
    monkeypatch.setattr(teacher, "h", recording_h)
    monkeypatch.setattr(td, "tf32", lambda enabled: real_tf32(True))
    before = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        td.train(config, teacher=teacher)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = before
    assert len(seen) == 1 + 6 and not any(seen)


def test_the_trained_loss_includes_the_plain_term(tmp_path):
    """Catches the trainer ignoring loss.plain_weight: the logged validation loss is
    the whitened error plus 0.5 * (1 - R2), recomputed here from the last checkpoint."""
    from src.data.kv_capture import read_bf16_tensor
    from src.distill.books import capture_book_ids
    from src.distill.loss import Whitening

    config, teacher = _setup(tmp_path)
    config["training"]["n_books"] = 12
    td.train(config, teacher=teacher)
    run, capture = Path(config["output_dir"]), Path(config["data"]["capture_dir"])
    final = [r for r in _log(run) if "eval" in r][-1]["eval"]

    w = Whitening.load(config["loss"]["whitening_path"])
    ids = capture_book_ids(
        capture, config["data"]["capture_parquet"], teacher.tokenize, [0, 1], CTX
    )
    h = [
        torch.stack([read_bf16_tensor(h_path(capture, b, L), "h") for L in LAYERS])
        for b in (0, 1)
    ]
    student, _ = load_student(run / "last_student.pt")
    kw = dict(
        n_sink=1, hub={}, hub_pos=[np.array([], dtype=np.int64)] * 2, amp_dtype=None
    )
    table = teacher.embed_weight
    pure = td.evaluate_books(student, table, ids, h, w.matrices(), w.mean, **kw)
    both = td.evaluate_books(student, table, ids, h, w.matrices(0.5), w.mean, **kw)
    assert final["loss_layers"] == pytest.approx(both["loss_layers"], rel=1e-4)
    for i in range(len(LAYERS)):
        want = pure["loss_layers"][i] + 0.5 * (1.0 - pure["r2_layers"][i])
        assert both["loss_layers"][i] == pytest.approx(want, rel=1e-3)
        assert both["loss_layers"][i] > 1.05 * pure["loss_layers"][i]
