"""The transformer generator: noise tokens of one row attend to each other,
and one linear readout maps all of them to the row. Each test names the
mutation it catches."""

import pytest
import torch

from src.models.generator import build_generator
from src.models.transformer import TransformerGenerator
from src.train.train_wgan_gp import normalize_l2

CFG = {
    "generator_type": "transformer",
    "latent_dim": 24,
    "transformer_tokens": 4,
    "transformer_width": 8,
    "transformer_depth": 2,
    "transformer_heads": 2,
    "transformer_mlp_dim": 16,
    "output_nonneg": False,
}
KEYS = [k for k in CFG if k != "generator_type"]


def _generator(output_nonneg=False, output_dim=10):
    torch.manual_seed(0)
    return TransformerGenerator(
        latent_dim=24,
        output_dim=output_dim,
        num_tokens=4,
        width=8,
        depth=2,
        heads=2,
        mlp_dim=16,
        output_nonneg=output_nonneg,
    )


def test_row_depends_on_its_own_noise_only():
    """Catches attention run across the rows of the batch."""
    g = _generator()
    z = torch.randn(6, 24, generator=torch.Generator().manual_seed(1))
    out = g(z)
    z2 = z.clone()
    z2[3] += 1.0
    out2 = g(z2)
    others = [i for i in range(6) if i != 3]
    assert torch.allclose(out[others], out2[others], atol=1e-6)
    assert (out[3] - out2[3]).abs().max() > 1e-3


def test_readout_reads_every_token():
    """Catches pooling the tokens, or reading one of them."""
    g = _generator()
    assert g.readout.in_features == 4 * 8
    z = torch.randn(5, 24, generator=torch.Generator().manual_seed(2))
    z.requires_grad_(True)
    g(z).sum().backward()
    per_token = z.grad.view(5, 4, 6).abs().sum(dim=(0, 2))
    assert (per_token > 0).all()


def test_output_nonneg_gives_exact_zeros():
    """Catches a missing ReLU, or one applied whatever the key says."""
    z = torch.randn(64, 24, generator=torch.Generator().manual_seed(3))
    clipped = _generator(output_nonneg=True)(z)
    assert clipped.min() >= 0
    assert (clipped == 0).any()
    signed = _generator(output_nonneg=False)(z)
    assert (signed < 0).any()
    # Same weights (same seed), so the clipped output is the ReLU of the signed.
    assert torch.equal(clipped, torch.relu(signed))


def test_all_negative_row_normalises_to_finite():
    """Catches a division by a zero norm: the ReLU makes such a row zero."""
    g = _generator(output_nonneg=True)
    with torch.no_grad():
        g.readout.weight.zero_()
        g.readout.bias.fill_(-1.0)
    out = normalize_l2(g(torch.randn(4, 24)))
    assert torch.isfinite(out).all()
    assert (out == 0).all()


def test_factory_builds_the_configured_sizes():
    """Catches a key read under the wrong name."""
    g = build_generator(dict(CFG), output_dim=10)
    assert isinstance(g, TransformerGenerator)
    assert len(g.blocks) == 2
    assert g.embed.in_features == 6 and g.embed.out_features == 8
    assert g.pos.shape == (4, 8) and g.pos.requires_grad
    assert g.blocks[0].attn.heads == 2
    assert g.blocks[0].mlp[0].out_features == 16
    assert g.readout.out_features == 10
    assert g.output_nonneg is False
    assert g(torch.randn(3, 24)).shape == (3, 10)


@pytest.mark.parametrize("key", KEYS)
def test_factory_requires_every_key(key):
    """Catches a silent default: a run config must record every size."""
    cfg = dict(CFG)
    del cfg[key]
    with pytest.raises(ValueError, match=key):
        build_generator(cfg, output_dim=10)


@pytest.mark.parametrize("value", [0, 1, "false", None])
def test_factory_refuses_non_bool_output_nonneg(value):
    """Catches bool("false") being read as true."""
    with pytest.raises(ValueError, match="output_nonneg"):
        build_generator(dict(CFG, output_nonneg=value), output_dim=10)


@pytest.mark.parametrize("kind", ["mlp", "spherical", None])
def test_factory_refuses_output_nonneg_on_other_types(kind):
    """Catches the key being ignored by a generator that has no ReLU."""
    cfg = {
        "latent_dim": 16,
        "generator_hidden_dims": [8],
        "negative_slope": 0.2,
        "output_nonneg": False,
    }
    if kind is not None:
        cfg["generator_type"] = kind
    with pytest.raises(ValueError, match="output_nonneg"):
        build_generator(cfg, output_dim=10)


def test_token_count_must_divide_latent_dim():
    with pytest.raises(ValueError, match="transformer_tokens"):
        build_generator(dict(CFG, latent_dim=25), output_dim=10)


def test_heads_must_divide_width():
    with pytest.raises(ValueError, match="heads"):
        build_generator(dict(CFG, transformer_heads=3), output_dim=10)


def test_depth_must_be_positive():
    with pytest.raises(ValueError, match="depth"):
        build_generator(dict(CFG, transformer_depth=0), output_dim=10)


def _mixture(**changes):
    torch.manual_seed(0)
    cfg = dict(CFG, latent_dim=28, transformer_components=4, **changes)
    return build_generator(cfg, output_dim=10)


def _noise(n=6, seed=1):
    return torch.randn(n, 28, generator=torch.Generator().manual_seed(seed))


def test_component_is_the_largest_of_the_first_noise_entries():
    """Catches a component read from the wrong entries, or from their values:
    entries that change without changing which is largest must not matter."""
    g = _mixture()
    z = _noise()
    c = z[:, :4].argmax(dim=1)
    same = z.clone()
    same[:, :4] = torch.nn.functional.one_hot(c, 4).float()
    assert torch.equal(g(z), g(same))
    other = z.clone()
    other[:, :4] = torch.nn.functional.one_hot((c + 1) % 4, 4).float()
    assert ((g(z) - g(other)).abs().amax(dim=1) > 1e-3).all()


def test_mixture_tokens_read_the_rest_of_the_noise():
    """Catches the within-component noise being dropped or overlapping."""
    g = _mixture()
    assert g.embed.in_features == 6
    z = _noise().requires_grad_(True)
    g(z).sum().backward()
    assert (z.grad[:, :4] == 0).all()
    assert (z.grad[:, 4:].abs().sum(dim=0) > 0).all()


def test_only_drawn_components_get_a_gradient():
    """Catches an embedding that is a buffer, or one shared by all rows."""
    g = _mixture()
    z = _noise()
    z[:, :4] = torch.tensor([0.0, 0.0, 1.0, 0.0])
    g(z).sum().backward()
    per_component = g.components.grad.abs().sum(dim=(1, 2))
    assert per_component[2] > 0
    assert (per_component[[0, 1, 3]] == 0).all()


def test_without_the_key_the_generator_is_unchanged():
    """Catches a new parameter that would stop old checkpoints loading."""
    names = dict(build_generator(dict(CFG), output_dim=10).named_parameters())
    assert "components" not in names


@pytest.mark.parametrize("value", [0, 1, -4, True, 4.0, "4"])
def test_component_count_must_be_an_int_of_at_least_two(value):
    with pytest.raises(ValueError, match="transformer_components"):
        build_generator(dict(CFG, transformer_components=value), output_dim=10)


@pytest.mark.parametrize("value", [5, 24, 28])
def test_components_must_leave_noise_the_tokens_divide(value):
    with pytest.raises(ValueError, match="transformer_components"):
        build_generator(dict(CFG, transformer_components=value), output_dim=10)


def test_factory_refuses_components_on_other_types():
    """Catches the key being ignored by a generator without components."""
    cfg = {
        "latent_dim": 16,
        "generator_hidden_dims": [8],
        "negative_slope": 0.2,
        "transformer_components": 4,
    }
    with pytest.raises(ValueError, match="transformer_components"):
        build_generator(cfg, output_dim=10)
