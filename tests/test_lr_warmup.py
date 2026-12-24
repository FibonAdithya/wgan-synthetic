"""`training.lr_g_warmup_steps`: a linear ramp of the generator's learning rate."""

import copy

import pytest
import torch
import yaml
from tests.test_resume import _smoke_config

from src.train.train_wgan_gp import train, warmup_lr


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
