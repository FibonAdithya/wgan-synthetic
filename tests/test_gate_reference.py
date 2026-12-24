"""`training.gate_reference_path`: `select_on: gate` aims at the statistics a
gate measurement reports for real, measured on the gate's own rows, and not at
the holdout's. Each test names the mutation it catches."""

import numpy as np
import pytest

from src.train import selection
from src.train import train_wgan_gp as trainer
from src.train.train_wgan_gp import train

DIM = 16
ROWS = 150  # stands in for the gate's 20,000


def make_config(tmp_path, name="run", steps=4):
    rng = np.random.default_rng(0)
    data = tmp_path / "train.npy"
    if not data.exists():
        np.save(data, rng.standard_normal((400, DIM)).astype(np.float32))
    return {
        "seed": 5,
        "device": "cpu",
        "output_dir": str(tmp_path / name),
        "data": {
            "real_path": str(data),
            "format": "npy",
            "metric": "angular",
            "descriptor_dim": DIM,
            "holdout_fraction": 0.3,
            "synthetic_if_missing": False,
            "synthetic_num_vectors": 0,
            "preprocess": {"center": False, "whiten": False, "l2_normalize": True},
        },
        "model": {
            "latent_dim": 8,
            "generator_hidden_dims": [16, 16],
            "generator_type": "mlp",
            "critic_hidden_dims": [16, 16],
            "negative_slope": 0.2,
        },
        "training": {
            "batch_size": 32,
            "num_gen_steps": steps,
            "n_critic": 2,
            "lr_g": 1.0e-4,
            "lr_d": 1.0e-4,
            "betas": [0.0, 0.9],
            "lambda_gp": 5.0,
            "ema_decay": 0.9,
            "num_workers": 0,
            "amp": False,
            "log_every": 1,
            "eval_every": 2,
            "save_every": 4,
            "select_on": "gate",
        },
    }


@pytest.fixture
def small_gate(monkeypatch):
    """The gate's row counts, cut down so that a CPU test measures them."""
    for module in (selection, trainer):
        monkeypatch.setattr(module, "GATE_ROWS", ROWS)
        monkeypatch.setattr(module, "GATE_MAX_VECTORS", 300)


def reference_file(tmp_path, rows=500, seed=9):
    path = tmp_path / "gate_file.npy"
    # Not unit norm, and a different distribution from the training rows, so
    # that its statistics cannot be mistaken for the holdout's.
    x = np.random.default_rng(seed).standard_normal((rows, DIM)).astype(np.float32)
    x[:, :4] *= 6.0
    np.save(path, x)
    return path, x


def test_the_target_is_the_gates_real_and_the_fake_side_has_its_row_count(
    tmp_path, small_gate
):
    """Catches: still scoring against the holdout; measuring holdout-many
    generated rows; using the run's seed in place of the gate's."""
    path, x = reference_file(tmp_path)
    cfg = make_config(tmp_path)
    cfg["training"]["gate_reference_path"] = str(path)
    _, meta = train(cfg)

    want = selection.gate_reference_statistics(x, metric="angular")
    assert meta["gate_reference"] == {
        "path": str(path),
        "max_vectors": 300,
        "rows": ROWS,
        "seed": 42,
        "real": want,
    }
    holdout_rows = meta["data"]["num_holdout"]
    assert holdout_rows == 120 and holdout_rows != ROWS
    for entry in meta["eval"]:
        for key in (
            "lid_median",
            "relative_contrast_median",
            "hubness_skew",
            "ivf_gini",
        ):
            assert entry[f"gate_real_{key}"] == want[key], key
        assert entry["gate_real_measured_rows"] == ROWS
        assert entry["gate_fake_measured_rows"] == ROWS
        gaps = sum(
            abs(entry[f"gate_fake_{k}"] - want[k]) / abs(want[k])
            for k in ("lid_median", "relative_contrast_median")
        )
        assert entry["selection_score"] == pytest.approx(gaps)


def test_without_the_key_the_target_is_the_holdout(tmp_path, small_gate):
    """Catches: the reference path leaking into runs that did not ask for it."""
    _, meta = train(make_config(tmp_path))
    assert "gate_reference" not in meta
    for entry in meta["eval"]:
        assert entry["gate_real_measured_rows"] == meta["data"]["num_holdout"]
        assert entry["gate_fake_measured_rows"] == meta["data"]["num_holdout"]


def test_the_reference_changes_the_target_and_not_the_training(tmp_path, small_gate):
    """The key moves what selection aims at. The first evaluation's moment
    statistics, which read the holdout, are the same with and without it.
    Catches: the reference replacing the holdout for the other statistics."""
    path, _ = reference_file(tmp_path)
    plain = make_config(tmp_path, "plain", steps=2)
    keyed = make_config(tmp_path, "keyed", steps=2)
    keyed["training"]["gate_reference_path"] = str(path)
    _, a = train(plain)
    _, b = train(keyed)
    first_a, first_b = a["eval"][0], b["eval"][0]
    for key in ("mean_l2", "var_l2", "cov_fro"):
        assert first_a[key] == first_b[key], key
    assert first_a["gate_real_lid_median"] != first_b["gate_real_lid_median"]
    assert [m["g_loss"] for m in a["metrics"]] == [m["g_loss"] for m in b["metrics"]]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (
            lambda c: c["training"].update(select_on="cov_fro"),
            "needs training.select_on",
        ),
        (
            lambda c: c["data"]["preprocess"].update(l2_normalize=False),
            "l2_normalize true",
        ),
        (
            lambda c: c["data"]["preprocess"].update(center=True),
            "center and whiten false",
        ),
        (
            lambda c: c["data"]["preprocess"].update(whiten=True),
            "center and whiten false",
        ),
        (
            lambda c: c["model"].update(output_normalize=False),
            "normalised generator output",
        ),
    ],
)
def test_the_key_is_refused_where_the_two_sides_would_not_compare(
    tmp_path, small_gate, change, message
):
    """Catches: any of the five guards removed."""
    path, _ = reference_file(tmp_path)
    cfg = make_config(tmp_path)
    cfg["training"]["gate_reference_path"] = str(path)
    change(cfg)
    with pytest.raises(ValueError, match=message):
        train(cfg)


def test_the_key_is_refused_for_a_flagged_run(tmp_path):
    """Catches: the flagged guard removed. Checked on the function, because a
    flagged run needs a KV corpus the trainer test does not build."""
    cfg = make_config(tmp_path)
    cfg["training"]["gate_reference_path"] = "unused.npy"
    with pytest.raises(ValueError, match="model.n_flags"):
        trainer.gate_reference(cfg, flagged=True, distance_floor=0.01)
    cfg["training"].pop("gate_reference_path")
    assert trainer.gate_reference(cfg, flagged=True, distance_floor=0.01) is None


def test_a_file_of_another_dimension_is_refused(tmp_path, small_gate):
    """Catches: the dimension check removed (faiss would fail far from the cause)."""
    path = tmp_path / "wrong.npy"
    np.save(path, np.ones((300, DIM + 1), dtype=np.float32))
    cfg = make_config(tmp_path)
    cfg["training"]["gate_reference_path"] = str(path)
    with pytest.raises(ValueError, match="data.descriptor_dim is 16"):
        train(cfg)


def test_a_file_with_zero_rows_is_refused(tmp_path, small_gate):
    """Catches: pointing the key at the as-shipped NYTimes corpus, whose zero
    rows the gate's cleaned file does not have."""
    # No more rows than the first draw takes, so the zero row is among them.
    path, x = reference_file(tmp_path, rows=300)
    x[3] = 0.0
    np.save(path, x)
    cfg = make_config(tmp_path)
    cfg["training"]["gate_reference_path"] = str(path)
    with pytest.raises(ValueError, match="exact-zero rows"):
        train(cfg)


def test_the_fake_side_is_measured_with_the_gates_seed(
    tmp_path, small_gate, monkeypatch
):
    """The gate measures every sample with seed 42, whatever the run's seed,
    and the seed sets the contrast pairs and the k-means start. Catches: the
    run's seed (5 here) used for the generated rows when the key is set, and
    the gate's seed leaking into a run without the key."""
    seen = []
    real_half = trainer.half_gate_stats

    def spy(fake, real_gate, **kwargs):
        seen.append((fake.shape[0], kwargs["seed"]))
        return real_half(fake, real_gate, **kwargs)

    monkeypatch.setattr(trainer, "half_gate_stats", spy)
    path, _ = reference_file(tmp_path)
    keyed = make_config(tmp_path, "keyed", steps=2)
    keyed["training"]["gate_reference_path"] = str(path)
    train(keyed)
    assert seen == [(ROWS, 42)]

    seen.clear()
    train(make_config(tmp_path, "plain", steps=2))
    assert seen == [(120, 5)]
