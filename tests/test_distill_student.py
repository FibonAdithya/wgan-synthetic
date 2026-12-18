import pytest
import torch

from src.distill.student import (
    Student,
    load_student,
    rope_rotate,
    rope_tables,
    save_student,
)

SIZES = dict(
    d_in=12, d_model=16, n_heads=2, n_blocks=2, mlp_hidden=32, n_out=3, d_out=10
)


def _student(**kw):
    torch.manual_seed(0)
    base = SIZES | dict(
        rope_theta=500000.0,
        norm_eps=1e-5,
        embed_scale=2.0,
        norm_weight=torch.rand(3, 10) + 0.5,
    )
    return Student(**(base | kw))


def test_outputs_are_causal():
    """Catches is_causal=False: a later token would change earlier rows."""
    s = _student()
    emb = torch.randn(9, 12)
    changed = emb.clone()
    changed[5] += 1.0
    a, b = s(emb), s(changed)
    assert torch.allclose(a[:, :5], b[:, :5], atol=1e-6)
    assert not torch.allclose(a[:, 5:], b[:, 5:], atol=1e-4)


def test_readout_is_an_rmsnorm_output_with_the_frozen_weight():
    """Catches a missing RMSNorm or weight: real h has mean square 1 before the weight."""
    s = _student()
    with torch.no_grad():
        # At these sizes the pre-norm values are small enough for eps to show; scale
        # them up so that the mean square is 1 to 1e-4, as it is at the real sizes.
        s.readout_weight.mul_(50.0)
    out = s(torch.randn(7, 12))
    unit = out / s.norm_weight[:, None, :]
    assert torch.allclose(unit.pow(2).mean(-1), torch.ones(3, 7), atol=1e-4)
    assert not torch.allclose(out.pow(2).mean(-1), torch.ones(3, 7), atol=1e-2)


def test_rope_dot_products_depend_only_on_offset():
    cos, sin = rope_tables(40, 8, 500000.0)
    torch.manual_seed(1)
    q, k = torch.randn(8), torch.randn(8)
    Q = rope_rotate(q.expand(40, 8), cos, sin)
    K = rope_rotate(k.expand(40, 8), cos, sin)
    assert torch.allclose(Q[3] @ K[1], Q[30] @ K[28], atol=1e-4)
    assert not torch.allclose(Q[3] @ K[1], Q[3] @ K[2], atol=1e-3)
    assert torch.allclose(Q[0], q)


def test_one_block_sees_token_order():
    """Catches RoPE not applied: without it, one causal block's last row is the same
    for any order of the earlier tokens."""
    s = _student(n_blocks=1)
    emb = torch.randn(6, 12)
    swapped = emb.clone()
    swapped[[0, 1]] = emb[[1, 0]]
    assert not torch.allclose(s(emb)[:, -1], s(swapped)[:, -1], atol=1e-5)


def test_embed_scale_multiplies_the_input():
    emb = torch.randn(5, 12)
    assert torch.allclose(
        _student(embed_scale=2.0)(emb), _student(embed_scale=1.0)(2.0 * emb), atol=1e-6
    )


def test_parameter_count_matches_the_formula():
    """The same formula gives 270,604,288 at the spec's sizes."""
    c = SIZES
    d, mlp = c["d_model"], c["mlp_hidden"]
    want = (
        c["d_in"] * d
        + c["n_blocks"] * (4 * d * d + 3 * d * mlp + 2 * d)
        + d
        + c["n_out"] * (c["d_out"] * d + c["d_out"])
    )
    assert sum(p.numel() for p in _student().parameters()) == want


def test_checkpoint_round_trip(tmp_path):
    s = _student().eval()
    emb = torch.randn(6, 12)
    save_student(tmp_path / "s.pt", s, books=3)
    s2, ckpt = load_student(tmp_path / "s.pt")
    assert ckpt["books"] == 3
    assert torch.equal(s2(emb), s(emb))
    assert float(s2.embed_scale) == 2.0
    assert torch.equal(s2.norm_weight, s.norm_weight)
    assert not (tmp_path / "s.pt.tmp").exists()


def test_bad_shapes_are_refused():
    with pytest.raises(ValueError, match="norm_weight"):
        _student(norm_weight=torch.ones(2, 10))
    with pytest.raises(ValueError, match="heads"):
        _student(n_heads=3)


def test_attention_depends_on_relative_position_only():
    """Catches RoPE applied to keys but not queries (or the reverse): the scores would
    then depend on absolute position, and a common offset would change the output."""
    from src.distill.student import Block

    torch.manual_seed(0)
    block = Block(16, 2, 32, 1e-5)
    cos, sin = rope_tables(30, 8, 500000.0)
    x = torch.randn(6, 16)
    assert torch.allclose(
        block(x, cos[:6], sin[:6]), block(x, cos[20:26], sin[20:26]), atol=1e-5
    )


def test_readout_bias_starts_at_zero():
    """It is (n_out, d_out), so a by-dimension init rule would draw it at random."""
    assert float(_student().readout_bias.detach().abs().max()) == 0.0


def test_readout_initialised_at_the_mean_predicts_it_for_every_token():
    """Catches the mean left out of the readout's start: every token's prediction is
    then the mean rescaled to an RMSNorm output, whatever the token."""
    w = torch.rand(3, 10) + 0.5
    mean = torch.randn(3, 10)
    s = _student(norm_weight=w, out_mean=mean)
    out = s(torch.randn(7, 12))
    rms = (mean / w).pow(2).mean(-1, keepdim=True).sqrt()
    want = (mean / rms)[:, None, :].expand(3, 7, 10)
    assert torch.allclose(out, want, atol=1e-4)
    # The weights still receive a gradient, so the readout can leave the mean.
    out.pow(2).sum().backward()
    assert float(s.readout_weight.grad.abs().max()) > 0
    with pytest.raises(ValueError, match="mean is"):
        _student(out_mean=torch.zeros(2, 10))
    with pytest.raises(ValueError, match="no direction"):
        _student(out_mean=torch.zeros(3, 10))
