"""Sampling a run with its EMA weights, and the copy share. Each test names
the mutation it catches."""

import json

import numpy as np
import pytest
import torch
import yaml
from tests.test_train_generic import make_config

from src.eval.generic_measure import (
    copy_flag,
    copy_share,
    load_generator,
    main,
    nearest_distance,
)
from src.train.train_wgan_gp import train

CPU = torch.device("cpu")


def _unit(seed, n, dim):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, dim)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@pytest.mark.parametrize("query_chunk,base_chunk", [(3, 5), (11, 17), (64, 4)])
def test_nearest_distance_matches_brute_force(query_chunk, base_chunk):
    """Catches a chunk boundary that drops rows, and a running minimum that
    is reset per base chunk: neither chunk size divides its row count."""
    queries, base = _unit(0, 11, 6), _unit(1, 17, 6)
    got = nearest_distance(
        queries, base, CPU, query_chunk=query_chunk, base_chunk=base_chunk
    )
    want = torch.cdist(torch.from_numpy(queries), torch.from_numpy(base)).min(dim=1)
    assert got.shape == (11,)
    assert np.allclose(got, want.values.numpy(), atol=1e-5)


def test_nearest_distance_of_a_copy_is_inside_the_threshold():
    """Catches an unclamped root of a slightly negative squared distance,
    which would be NaN and never count as a copy."""
    base = _unit(2, 50, 16)
    d = nearest_distance(base[:7], base, CPU)
    assert np.isfinite(d).all()
    assert (d <= 0.01).all()


def test_copy_share_counts_copies_only():
    """Catches the threshold compared the wrong way round."""
    distances = np.array([0.0] * 3 + [0.05] * 7)
    assert copy_share(distances) == pytest.approx(0.3)
    assert copy_share(distances, threshold=0.1) == 1.0


def test_copy_flag_rule():
    """Catches `and` written as `or`, and a zero holdout share treated as missing."""
    assert copy_flag(0.02, 0.005) is True
    assert copy_flag(0.02, 0.015) is False  # above 1%, not above twice the holdout
    assert copy_flag(0.005, 0.0) is False  # above twice the holdout, not above 1%
    assert copy_flag(0.011, 0.0) is True
    assert copy_flag(0.01, 0.0) is False  # the 1% bound is exclusive


def _trained(tmp_path, arm="t", ema=True):
    cfg = make_config(tmp_path, arm, steps=6)
    cfg["training"]["save_every"] = 6
    if not ema:
        del cfg["training"]["ema_decay"]
    ckpt_path, meta = train(cfg)
    return ckpt_path.parent, cfg, meta


def test_ema_weights_are_the_bias_corrected_shadow(tmp_path):
    """Catches the last step measured with its live weights: every parameter
    must be the shadow divided by 1 - decay**steps."""
    run_dir, cfg, _ = _trained(tmp_path)
    last = run_dir / "checkpoint_step_6.pt"
    ckpt = torch.load(last, weights_only=False)
    assert ckpt["generator_weights"] == "live" and ckpt["ema_step"] == 6
    generator, info = load_generator(cfg, last, "ema", CPU)
    assert info == {"step": 6, "stored_weights": "live", "weights": "ema"}
    correction = 1.0 / (1.0 - 0.9**6)
    differs = False
    for name, p in generator.named_parameters():
        assert torch.allclose(p, ckpt["ema_params"][name] * correction, atol=1e-6)
        differs |= not torch.allclose(p, ckpt["generator_state_dict"][name], atol=1e-6)
    assert differs
    stored, stored_info = load_generator(cfg, last, "stored", CPU)
    assert stored_info["weights"] == "live"
    for name, p in stored.named_parameters():
        assert torch.equal(p, ckpt["generator_state_dict"][name])


def test_ema_refused_without_a_shadow(tmp_path):
    """Catches a silent fall back to live weights."""
    run_dir, cfg, _ = _trained(tmp_path, ema=False)
    with pytest.raises(ValueError, match="EMA shadow"):
        load_generator(cfg, run_dir / "checkpoint_step_6.pt", "ema", CPU)
    # And the report refuses a run whose selected checkpoint is not EMA.
    with pytest.raises(ValueError, match="EMA weights"):
        main(["--run-dir", str(run_dir), "--num-samples", "8"])


def test_cli_refuses_rows_that_are_not_unit_norm(tmp_path):
    """Catches the 0.01 threshold applied on a scale it was not defined for."""
    run_dir, _, _ = _trained(tmp_path)
    path = run_dir / "run_config.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["data"]["preprocess"]["l2_normalize"] = False
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="unit-norm"):
        main(["--run-dir", str(run_dir), "--num-samples", "8"])


def test_cli_names_a_missing_last_checkpoint(tmp_path):
    """Catches a bare load error hours after a run whose save_every did not
    divide its length."""
    run_dir, _, _ = _trained(tmp_path)
    (run_dir / "checkpoint_step_6.pt").unlink()
    with pytest.raises(FileNotFoundError, match="checkpoint_step_6.pt"):
        main(["--run-dir", str(run_dir), "--num-samples", "8"])


def test_cli_writes_samples_and_report(tmp_path):
    """Catches a file written to the wrong place, a split that is not the
    trainer's, and two samples drawn from different latents."""
    run_dir, _, meta = _trained(tmp_path, arm="tt")
    main(["--run-dir", str(run_dir), "--num-samples", "64", "--seed", "7"])
    best = np.load(run_dir / "synthetic_best.npy")
    last = np.load(run_dir / "synthetic_last.npy")
    assert best.shape == last.shape == (64, 16)
    assert best.dtype == np.float32
    assert np.allclose(np.linalg.norm(best, axis=1), 1.0, atol=1e-5)
    report = json.loads((run_dir / "copy_share.json").read_text())
    assert report["train_rows"] == meta["data"]["num_train"]
    assert report["holdout_rows"] == meta["data"]["num_holdout"]
    assert report["threshold"] == 0.01
    assert report["num_samples"] == 64 and report["seed"] == 7
    assert report["holdout_share"] == 0.0  # Gaussian rows: no near copies
    for label in ("best", "last"):
        assert set(report[label]) == {"share", "flagged", "step", "weights"}
        assert report[label]["weights"] == "ema"
        assert report[label]["share"] == 0.0 and report[label]["flagged"] is False
    assert report["last"]["step"] == 6
    # Deterministic in the seed.
    main(["--run-dir", str(run_dir), "--num-samples", "64", "--seed", "7"])
    assert np.array_equal(best, np.load(run_dir / "synthetic_best.npy"))


def test_report_counts_a_generator_that_copies(tmp_path, monkeypatch):
    """Catches a copy share computed against the wrong rows: a sampler that
    returns training rows must score 1.0 and be flagged."""
    import src.eval.generic_measure as gm

    run_dir, cfg, _ = _trained(tmp_path)
    x_train, _ = gm.load_split(cfg)

    def copying_sampler(generator, num_samples, **kwargs):
        return x_train[:num_samples].copy()

    monkeypatch.setattr(gm, "sample_generator", copying_sampler)
    report = gm.measure(run_dir, num_samples=32, seed=0)
    assert report["best"]["share"] == 1.0 and report["best"]["flagged"] is True
    assert report["holdout_share"] == 0.0
