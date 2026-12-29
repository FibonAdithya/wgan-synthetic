"""The generator's learning-rate schedule: `training.lr_g_warmup_steps` and `lr_g_decay`."""

import copy
import math

import pytest
import torch
import yaml
from tests.test_resume import _smoke_config

from src.train.train_wgan_gp import critic_lr, generator_lr, train, warmup_lr


def test_the_ramp_is_linear_and_then_flat():
    assert warmup_lr(1.0, 1, 4) == 0.25
    assert warmup_lr(1.0, 3, 4) == 0.75
    assert warmup_lr(1.0, 4, 4) == 1.0
    assert warmup_lr(1.0, 5, 4) == 1.0
    assert warmup_lr(1.0, 1, 0) == 1.0


def _config(tmp_path, steps, warmup, lr_g=1e-3):
    cfg = _smoke_config(tmp_path, num_gen_steps=steps, save_every=2)
    cfg["training"]["lr_g"] = lr_g
    if warmup is not None:
        cfg["training"]["lr_g_warmup_steps"] = warmup
    return cfg


def _checkpoint(tmp_path, step):
    return torch.load(
        tmp_path / "run" / f"checkpoint_step_{step}.pt", weights_only=False
    )


def _record_lrs(monkeypatch):
    """Every (first parameter's id, lr) an Adam step was taken with."""
    seen = []
    original = torch.optim.Adam.step

    def step(self, *args, **kwargs):
        seen.append((id(self), self.param_groups[0]["lr"]))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", step)
    return seen


def test_each_generator_step_uses_the_ramped_rate(tmp_path, monkeypatch):
    seen = _record_lrs(monkeypatch)
    train(_config(tmp_path, steps=6, warmup=4))
    # n_critic is 1, so critic and generator steps alternate, critic first.
    assert [lr for _, lr in seen[1::2]] == pytest.approx(
        [2.5e-4, 5e-4, 7.5e-4, 1e-3, 1e-3, 1e-3]
    )
    assert [lr for _, lr in seen[0::2]] == pytest.approx([1e-4] * 6)


def test_a_resumed_run_continues_the_ramp(tmp_path, monkeypatch):
    train(_config(tmp_path, steps=2, warmup=4))
    ckpt = tmp_path / "run" / "checkpoint_step_2.pt"
    seen = _record_lrs(monkeypatch)
    train(_config(tmp_path, steps=5, warmup=4), resume=str(ckpt))
    assert [lr for _, lr in seen[1::2]] == pytest.approx([7.5e-4, 1e-3, 1e-3])


def test_without_the_key_nothing_changes(tmp_path):
    train(_config(tmp_path / "a", steps=2, warmup=None))
    train(_config(tmp_path / "b", steps=2, warmup=0))
    a = _checkpoint(tmp_path / "a", 2)["generator_state_dict"]
    b = _checkpoint(tmp_path / "b", 2)["generator_state_dict"]
    assert all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("bad", [-1, 1.5, True])
def test_a_bad_value_is_refused(tmp_path, bad):
    with pytest.raises(ValueError, match="lr_g_warmup_steps"):
        train(_config(tmp_path, steps=2, warmup=bad))


def test_the_sift_pilot_differs_from_arm_t_only_in_what_it_tests():
    with open("configs/generic/t_sift_s42.yaml", encoding="utf-8") as f:
        expected = copy.deepcopy(yaml.safe_load(f))
    with open("configs/generic-pilots/t_sift_lr_s42.yaml", encoding="utf-8") as f:
        pilot = yaml.safe_load(f)
    expected["output_dir"] = "runs/generic-pilots/t_sift_lr_s42"
    expected["training"].update(
        num_gen_steps=30000, lr_g=2.5e-5, lr_g_warmup_steps=2000
    )
    assert pilot == expected


# ------------------------------------------------------------------ cosine decay


def test_the_cosine_falls_from_the_end_of_the_warmup_to_zero():
    """Catches a decay that starts at step 0, one that jumps at the end of the
    warmup, and one that does not reach zero at the last step."""

    def rate(step):
        return generator_lr(1.0, step, 2, 10, "cosine")

    assert rate(1) == 0.5
    assert rate(2) == 1.0
    assert rate(4) == pytest.approx(0.5 * (1 + math.cos(math.pi / 4)))
    assert rate(6) == pytest.approx(0.5)
    assert rate(10) == pytest.approx(0.0, abs=1e-12)
    # A run resumed past its schedule must not climb back up.
    assert rate(11) == pytest.approx(0.0, abs=1e-12)
    assert generator_lr(1.0, 5, 0, 10, "cosine") == pytest.approx(0.5)
    assert generator_lr(1.0, 6, 2, 10, None) == 1.0


def test_each_generator_step_uses_the_decayed_rate(tmp_path, monkeypatch):
    """Catches a decay that is validated and never applied, one that needs a
    warmup to switch on, and one that also moves the critic's rate."""
    seen = _record_lrs(monkeypatch)
    cfg = _config(tmp_path, steps=4, warmup=None)
    cfg["training"]["lr_g_decay"] = "cosine"
    train(cfg)
    expected = [5e-4 * (1 + math.cos(math.pi * s / 4)) for s in (1, 2, 3, 4)]
    assert [lr for _, lr in seen[1::2]] == pytest.approx(expected, abs=1e-12)
    assert [lr for _, lr in seen[0::2]] == pytest.approx([1e-4] * 4)


def test_a_resumed_run_continues_the_decay(tmp_path, monkeypatch):
    def cfg():
        c = _config(tmp_path, steps=4, warmup=1)
        c["training"]["lr_g_decay"] = "cosine"
        return c

    train(cfg())
    ckpt = tmp_path / "run" / "checkpoint_step_2.pt"
    seen = _record_lrs(monkeypatch)
    train(cfg(), resume=str(ckpt))
    expected = [5e-4 * (1 + math.cos(math.pi * p / 3)) for p in (2, 3)]
    assert [lr for _, lr in seen[1::2]] == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("bad", ["linear", True, 0.5, ""])
def test_an_unknown_decay_is_refused(tmp_path, bad):
    cfg = _config(tmp_path, steps=2, warmup=None)
    cfg["training"]["lr_g_decay"] = bad
    with pytest.raises(ValueError, match="lr_g_decay"):
        train(cfg)


def test_a_warmup_as_long_as_the_run_leaves_nothing_to_decay(tmp_path):
    cfg = _config(tmp_path, steps=2, warmup=2)
    cfg["training"]["lr_g_decay"] = "cosine"
    with pytest.raises(ValueError, match="lr_g_decay"):
        train(cfg)


@pytest.mark.parametrize("seed", [42, 1])
def test_the_decay_pilot_differs_from_round_3_in_the_decay_alone(seed):
    name = f"t_sift_s{seed}.yaml"
    with open(f"configs/generic-r3/{name}", encoding="utf-8") as f:
        expected = yaml.safe_load(f)
    with open(f"configs/generic-decay-pilot/{name}", encoding="utf-8") as f:
        pilot = yaml.safe_load(f)
    expected["training"]["lr_g_decay"] = "cosine"
    assert pilot == expected


# ------------------------------------------------------------ the critic's decay


def test_the_critics_rate_keeps_its_ratio_to_the_generators_after_the_warmup():
    """Catches a critic that decays from step 0, one that is ramped with the
    generator, and a curve that is not the generator's."""
    for step in (3, 6, 9):
        ratio = critic_lr(4.0, step, 2, 10, "cosine") / generator_lr(
            1.0, step, 2, 10, "cosine"
        )
        assert ratio == pytest.approx(4.0)
    assert critic_lr(4.0, 1, 2, 10, "cosine") == 4.0
    assert critic_lr(4.0, 2, 2, 10, "cosine") == 4.0
    assert critic_lr(4.0, 6, 2, 10, "cosine") == pytest.approx(2.0)
    assert critic_lr(4.0, 6, 2, 10, None) == 4.0


@pytest.mark.parametrize("resume_from", [None, 2])
def test_each_critic_step_uses_the_decayed_rate(tmp_path, monkeypatch, resume_from):
    """Catches a decay that is validated and never applied, one applied after
    the critic's steps of that generator step, and one lost on resume."""

    def cfg():
        c = _config(tmp_path, steps=4, warmup=1)
        c["training"].update(lr_g_decay="cosine", lr_d_decay="cosine", n_critic=2)
        return c

    resume = None
    if resume_from:
        train(cfg())
        resume = str(tmp_path / "run" / f"checkpoint_step_{resume_from}.pt")
    seen = _record_lrs(monkeypatch)
    train(cfg(), resume=resume)
    steps = range((resume_from or 0) + 1, 5)
    factor = {s: 0.5 * (1 + math.cos(math.pi * max(0, s - 1) / 3)) for s in steps}
    critic = [lr for i, (_, lr) in enumerate(seen) if i % 3 != 2]
    assert critic == pytest.approx(
        [1e-4 * factor[s] for s in steps for _ in range(2)], abs=1e-12
    )
    assert [lr for _, lr in seen[2::3]] == pytest.approx(
        [1e-3 * factor[s] for s in steps], abs=1e-12
    )


@pytest.mark.parametrize("bad", ["linear", True, ""])
def test_an_unknown_critic_decay_is_refused(tmp_path, bad):
    cfg = _config(tmp_path, steps=2, warmup=None)
    cfg["training"]["lr_d_decay"] = bad
    with pytest.raises(ValueError, match="lr_d_decay"):
        train(cfg)


@pytest.mark.parametrize(
    "name", ["pilot_t_nytimes_s42", "t_glove_s42", "t_nytimes_s42", "t_sift_s42"]
)
def test_the_both_decay_probe_differs_from_round_4_in_the_critics_decay_alone(name):
    with open(f"configs/generic-r4/{name}.yaml", encoding="utf-8") as f:
        expected = yaml.safe_load(f)
    with open(f"configs/generic-both-decay/{name}.yaml", encoding="utf-8") as f:
        probe = yaml.safe_load(f)
    expected["training"]["lr_d_decay"] = "cosine"
    assert probe == expected
