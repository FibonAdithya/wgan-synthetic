"""The set-transformer critic: self-attention across the rows of a batch,
then the per-vector MLP on each row and its output token. Each test names
the mutation it catches."""

import math

import numpy as np
import pytest
import torch

from src.models.critic import CRITIC_TYPES, SetTransformerCritic, build_critic
from src.train.train_wgan_gp import gradient_penalty

CFG = {
    "critic_type": "set_transformer",
    "critic_hidden_dims": [12, 6],
    "negative_slope": 0.2,
    "critic_width": 8,
    "critic_depth": 2,
    "critic_heads": 2,
    "critic_mlp_dim": 16,
}
KEYS = ["critic_width", "critic_depth", "critic_heads", "critic_mlp_dim"]


def _unit(seed, n, dim):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, dim)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return torch.from_numpy(x)


def _critic(dim=5):
    torch.manual_seed(0)
    return SetTransformerCritic(
        input_dim=dim, hidden_dims=[12, 6], width=8, depth=2, heads=2, mlp_dim=16
    )


@pytest.mark.parametrize("n", [1, 2, 7])
def test_one_score_per_row_for_any_batch_size(n):
    """Catches an assumed batch size: a sampler may hand it any number of rows."""
    scores = _critic()(_unit(1, n, 5))
    assert scores.shape == (n,)
    assert torch.isfinite(scores).all()


def test_scores_follow_a_permutation_of_the_rows():
    """Catches positional information: the rows of a corpus have no order."""
    critic = _critic()
    x = _unit(2, 9, 5)
    perm = torch.randperm(9, generator=torch.Generator().manual_seed(3))
    assert torch.allclose(critic(x[perm]), critic(x)[perm], atol=1e-5)


def test_a_score_depends_on_the_other_rows():
    """Catches the attention path being dropped from the head's input."""
    critic = _critic()
    x = _unit(4, 9, 5)
    moved = x.clone()
    moved[0] = _unit(5, 1, 5)[0]
    assert (critic(x)[5] - critic(moved)[5]).abs() > 1e-5


def test_head_reads_the_row_and_its_token():
    """Catches a head fed the token alone, which loses the row itself."""
    critic = _critic(dim=5)
    assert critic.mlp.net[0].in_features == 5 + 8
    assert critic.tokens(_unit(6, 4, 5)).shape == (4, 8)


def test_gradient_penalty_backward_reaches_the_attention():
    """Catches an attention implementation with no second derivative: the
    penalty differentiates the gradient of the scores."""
    critic = _critic()
    real, fake = _unit(7, 8, 5), _unit(8, 8, 5)
    gp = gradient_penalty(critic, real, fake, device=torch.device("cpu"))
    assert torch.isfinite(gp)
    gp.backward()
    for name, p in critic.blocks[0].attn.named_parameters():
        if name == "out.bias":
            # A constant added after the attention: its second derivative is zero.
            continue
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_attention_entropy_is_log_n_for_identical_rows():
    """Catches an entropy that is averaged over the attended rows instead of
    summed, or has the wrong sign: identical rows attend uniformly, which is
    log(n) nats."""
    critic = _critic()
    same = _unit(9, 1, 5).repeat(6, 1)
    assert critic.attention_entropy(same) == pytest.approx(math.log(6), abs=1e-5)
    other = critic.attention_entropy(_unit(10, 6, 5))
    assert 0.0 <= other <= math.log(6) + 1e-6


def test_factory_builds_and_lists_the_type():
    critic = build_critic(dict(CFG), input_dim=5)
    assert isinstance(critic, SetTransformerCritic)
    assert "set_transformer" in CRITIC_TYPES
    assert len(critic.blocks) == 2
    assert critic.embed.in_features == 5 and critic.embed.out_features == 8
    assert critic.blocks[0].attn.heads == 2
    assert critic.blocks[0].mlp[0].out_features == 16
    assert critic.mlp.net[0].out_features == 12


@pytest.mark.parametrize("key", KEYS)
def test_factory_requires_every_key(key):
    """Catches a silent default: a run config must record every size."""
    cfg = dict(CFG)
    del cfg[key]
    with pytest.raises(ValueError, match=key):
        build_critic(cfg, input_dim=5)


def test_depth_must_be_positive():
    with pytest.raises(ValueError, match="depth"):
        build_critic(dict(CFG, critic_depth=0), input_dim=5)
