"""The trainer with the transformer generator and the set-transformer critic:
the data check on `model.output_nonneg`, the critic readouts, and the timing
record. Each test names the mutation it catches."""

import math

import numpy as np
import pytest
import torch
import yaml
from torch import nn

from src.models.generator import build_generator
from src.train.train_wgan_gp import critic_gap, critic_readouts, train

SET_CRITIC = {
    "critic_type": "neighbourhood_set",
    "critic_k": 3,
    "critic_edge_dim": 8,
    "critic_edge_pool": "max",
}
TRANSFORMER = {
    "latent_dim": 8,
    "generator_type": "transformer",
    "transformer_tokens": 4,
    "transformer_width": 8,
    "transformer_depth": 1,
    "transformer_heads": 2,
    "transformer_mlp_dim": 16,
    "output_nonneg": False,
}
ARMS = {
    "c": {
        "latent_dim": 8,
        "generator_hidden_dims": [16, 16],
        "generator_type": "mlp",
        **SET_CRITIC,
    },
    "t": {**TRANSFORMER, **SET_CRITIC},
    "tt": {
        **TRANSFORMER,
        "critic_type": "set_transformer",
        "critic_width": 8,
        "critic_depth": 1,
        "critic_heads": 2,
        "critic_mlp_dim": 16,
        "critic_gp_alpha": "batch",
    },
}


def make_config(tmp_path, arm, steps=4, name=None):
    return {
        "seed": 0,
        "device": "cpu",
        "output_dir": str(tmp_path / (name or arm)),
        "data": {
            "real_path": None,
            "format": "npy",
            "descriptor_dim": 16,
            "holdout_fraction": 0.2,
            "synthetic_if_missing": True,
            "synthetic_num_vectors": 256,
            "preprocess": {"center": False, "whiten": False, "l2_normalize": True},
        },
        "model": {"critic_hidden_dims": [16, 16], "negative_slope": 0.2, **ARMS[arm]},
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
        },
    }


def use_nonneg_data(cfg, tmp_path):
    rng = np.random.default_rng(0)
    path = tmp_path / "nonneg.npy"
    np.save(path, np.abs(rng.normal(size=(256, 16))).astype(np.float32))
    cfg["data"]["real_path"] = str(path)
    cfg["data"]["synthetic_if_missing"] = False


@pytest.mark.parametrize("arm", ["c", "t", "tt"])
def test_all_three_arms_train(tmp_path, arm):
    """Catches a new type that does not fit the unchanged loop."""
    ckpt_path, meta = train(make_config(tmp_path, arm))
    assert ckpt_path.exists()
    assert len(meta["metrics"]) == 4
    for entry in meta["metrics"]:
        assert math.isfinite(entry["g_loss"])
        assert math.isfinite(entry["d_loss"])
        assert math.isfinite(entry["gp"])


def test_nonneg_true_refused_on_signed_data(tmp_path):
    """Catches the missing first direction: a ReLU cannot make negative entries."""
    cfg = make_config(tmp_path, "t")
    cfg["model"]["output_nonneg"] = True
    with pytest.raises(ValueError, match="output_nonneg is true"):
        train(cfg)


def test_nonneg_false_refused_on_nonneg_data(tmp_path):
    """Catches the missing second direction, which is what stops the key
    from being a per-family choice."""
    cfg = make_config(tmp_path, "t")
    use_nonneg_data(cfg, tmp_path)
    with pytest.raises(ValueError, match="output_nonneg is false"):
        train(cfg)


def test_nonneg_check_leaves_other_generators_alone(tmp_path):
    """Catches the check firing for arm C, whose MLP has no ReLU by design."""
    cfg = make_config(tmp_path, "c")
    use_nonneg_data(cfg, tmp_path)
    ckpt_path, _ = train(cfg)
    assert ckpt_path.exists()


def test_nonneg_run_reloads_from_run_config(tmp_path):
    """Catches a key that is not written to the run config: a checkpoint is
    rebuilt from that file alone."""
    cfg = make_config(tmp_path, "tt")
    cfg["model"]["output_nonneg"] = True
    use_nonneg_data(cfg, tmp_path)
    ckpt_path, _ = train(cfg)
    run_cfg = yaml.safe_load((ckpt_path.parent / "run_config.yaml").read_text())
    generator = build_generator(run_cfg["model"], output_dim=16)
    ckpt = torch.load(ckpt_path, weights_only=False)
    generator.load_state_dict(ckpt["generator_state_dict"])
    out = generator(torch.randn(64, 8, generator=torch.Generator().manual_seed(0)))
    assert out.shape == (64, 16)
    assert out.min() >= 0 and (out == 0).any()


def test_critic_gap_values():
    """Catches swapped operands and a division by a zero separation."""
    assert critic_gap(1.0, 0.5, 0.0) == 0.5
    assert critic_gap(2.0, 2.0, 0.0) == 0.0
    assert critic_gap(1.0, 1.5, 0.0) == -0.5
    assert critic_gap(1.0, 1.0, 1.0) is None
    assert critic_gap(0.0, 0.5, 1.0) is None
    assert critic_gap(float("nan"), 0.5, 0.0) is None


class FirstCoordinate(nn.Module):
    def forward(self, x):
        return x[:, 0]


class Zeros(nn.Module):
    def forward(self, z):
        return torch.zeros(z.shape[0], 3)


def test_readouts_score_each_population_over_every_batch():
    """Catches the train and holdout rows swapped, and a mean over the first
    batch only: the second batch of training rows scores 3, not 1."""
    rows_train = torch.cat([torch.ones(4, 3), torch.full((4, 3), 3.0)])
    rows_holdout = torch.full((8, 3), 0.5)
    out = critic_readouts(
        FirstCoordinate(),
        Zeros(),
        rows_train,
        rows_holdout,
        torch.zeros(8, 2),
        batch_size=4,
        device=torch.device("cpu"),
        normalize=False,
    )
    assert out == {
        "critic_score_train": 2.0,
        "critic_score_holdout": 0.5,
        "critic_score_fake": 0.0,
        "critic_gap": 0.75,
    }


def test_readout_keys_are_logged(tmp_path):
    """Catches a readout that is computed but not merged into the eval entry,
    and entropy keys on a critic that has no attention."""
    entropy_keys = {
        "critic_attn_entropy_real",
        "critic_attn_entropy_fake",
        "critic_attn_entropy_max",
    }
    for arm in ("c", "tt"):
        cfg = make_config(tmp_path, arm)
        cfg["training"]["critic_gap_batches"] = 1
        _, meta = train(cfg)
        assert len(meta["eval"]) == 2
        for entry in meta["eval"]:
            for key in ("train", "holdout", "fake"):
                assert math.isfinite(entry[f"critic_score_{key}"])
            assert "critic_gap" in entry
            if arm == "tt":
                assert entry["critic_attn_entropy_max"] == pytest.approx(math.log(32))
                for key in ("critic_attn_entropy_real", "critic_attn_entropy_fake"):
                    assert 0.0 <= entry[key] <= math.log(32) + 1e-6
            else:
                assert not entropy_keys & set(entry)


def test_no_readout_without_the_key(tmp_path):
    """Catches the readout running for a config that did not ask for it."""
    _, meta = train(make_config(tmp_path, "tt"))
    assert "critic_gap" not in meta["eval"][0]
    assert "critic_score_train" not in meta["eval"][0]


@pytest.mark.parametrize("arm", ["c", "tt"])
def test_readout_does_not_change_training(tmp_path, arm):
    """Catches the readout drawing from the global random stream, which
    would make a run with the key a different run."""
    plain = make_config(tmp_path, arm, steps=6, name=f"{arm}_plain")
    with_key = make_config(tmp_path, arm, steps=6, name=f"{arm}_key")
    with_key["training"]["critic_gap_batches"] = 1
    _, meta_plain = train(plain)
    _, meta_key = train(with_key)
    for a, b in zip(meta_plain["metrics"], meta_key["metrics"], strict=True):
        assert a["g_loss"] == pytest.approx(b["g_loss"], rel=1e-6, abs=1e-9)
        assert a["d_loss"] == pytest.approx(b["d_loss"], rel=1e-6, abs=1e-9)


@pytest.mark.parametrize("batches", [2, 0])
def test_readout_refuses_a_count_it_cannot_serve(tmp_path, batches):
    """Catches sampling with replacement when a split is too small (the
    holdout has 51 rows, two batches need 64), and a count of zero."""
    cfg = make_config(tmp_path, "c")
    cfg["training"]["critic_gap_batches"] = batches
    with pytest.raises(ValueError, match="critic_gap_batches"):
        train(cfg)


def test_timing_and_peak_are_recorded(tmp_path):
    """Catches timing that is not written, and a step count that is off by one."""
    _, meta = train(make_config(tmp_path, "t"))
    assert meta["timing"]["steps"] == 4
    assert meta["timing"]["train_seconds"] > 0
    assert meta["gpu_peak"] is None  # this test runs on the CPU


def test_resume_continues_a_transformer_run(tmp_path):
    """Catches a new type that cannot be resumed after a job dies, and steps
    counted from zero on a resume."""
    cfg = make_config(tmp_path, "tt")
    cfg["training"]["critic_gap_batches"] = 1
    ckpt_path, _ = train(cfg)
    cfg["training"]["num_gen_steps"] = 8
    _, meta = train(cfg, resume=str(ckpt_path.parent / "checkpoint_step_4.pt"))
    assert meta["resumed_from_step"] == 4
    assert meta["timing"]["steps"] == 4
    assert [m["step"] for m in meta["metrics"]] == [5, 6, 7, 8]
    assert all(math.isfinite(m["g_loss"]) for m in meta["metrics"])
