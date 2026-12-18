import numpy as np
import pytest
import torch

from src.data.kv_capture import h_path, read_safetensor, write_bf16_safetensor
from src.distill.loss import Whitening, fit_whitening, r2_sums, whitened_loss

VAR = [9.0, 4.0, 1.0, 0.25, 0.04, 0.01]


def _whitening(floor_index=2):
    g = torch.Generator().manual_seed(0)
    q, _ = torch.linalg.qr(torch.randn(6, 6, generator=g))
    return Whitening(
        (3,), (0, 1), torch.zeros(1, 6), q[None], torch.tensor([VAR]), floor_index
    )


def test_loss_is_the_explicit_sum_over_components():
    w = _whitening()
    torch.manual_seed(1)
    e, h = torch.randn(5, 6), torch.randn(5, 6)
    want = sum(
        float((e @ w.basis[0][:, j]).pow(2).mean()) / max(VAR[j], VAR[2])
        for j in range(6)
    )
    assert float(whitened_loss(h + e, h, w.matrices()[0])) == pytest.approx(
        want / 6, rel=1e-4
    )


def test_components_below_the_floor_share_its_weight():
    """Catches a dropped max(): the smallest component would weigh 1 / 0.01."""
    w = _whitening()
    e = w.basis[0][:, 5][None, :]  # unit error along the smallest component
    got = float(whitened_loss(e, torch.zeros(1, 6), w.matrices()[0]))
    assert got == pytest.approx(1.0 / VAR[2] / 6, rel=1e-4)


def test_components_above_the_floor_use_their_own_variance():
    w = _whitening()
    e = w.basis[0][:, 0][None, :]
    got = float(whitened_loss(e, torch.zeros(1, 6), w.matrices()[0]))
    assert got == pytest.approx(1.0 / VAR[0] / 6, rel=1e-4)


def test_floor_index_zero_is_a_plain_scaled_squared_error():
    """floor_index 0 is legitimate: every component gets the top variance."""
    w = _whitening(floor_index=0)
    torch.manual_seed(2)
    e = torch.randn(4, 6)
    got = float(whitened_loss(e, torch.zeros(4, 6), w.matrices()[0]))
    assert got == pytest.approx(float(e.pow(2).mean()) / VAR[0], rel=1e-4)


def test_bad_floor_is_refused():
    with pytest.raises(ValueError, match="floor_index"):
        _whitening(floor_index=6)
    with pytest.raises(ValueError, match="not positive"):
        Whitening(
            (3,),
            (0,),
            torch.zeros(1, 2),
            torch.eye(2)[None],
            torch.tensor([[1.0, 0.0]]),
            1,
        )


def test_r2_sums():
    torch.manual_seed(3)
    h, mean = torch.randn(8, 6), torch.randn(6)
    sse, sst = r2_sums(h, h, mean)
    assert float(sse) == 0.0 and float(sst) == pytest.approx(
        float((h - mean).pow(2).sum()), rel=1e-6
    )
    sse, sst = r2_sums(mean.expand(8, 6), h, mean)
    assert float(sse) == pytest.approx(float(sst), rel=1e-6)


def _write_capture(tmp_path, layer=3, T=60, D=4):
    rng = np.random.default_rng(0)
    for b in range(2):
        x = rng.normal(size=(T, D)).astype(np.float32) * np.array([3.0, 2.0, 1.0, 0.5])
        x += np.array([1.0, -2.0, 0.5, 0.0], dtype=np.float32)
        x[0] = 1000.0  # the sink row
        p = h_path(tmp_path, b, layer)
        p.parent.mkdir(parents=True, exist_ok=True)
        write_bf16_safetensor(p, "h", x)
    return np.vstack(
        [read_safetensor(h_path(tmp_path, b, layer), "h")[1:] for b in range(2)]
    )


def test_fit_whitening_matches_the_non_sink_rows(tmp_path):
    """Catches n_sink ignored: the sink row of 1000 would dominate mean and variance."""
    x = torch.from_numpy(_write_capture(tmp_path)).double()
    w = fit_whitening(tmp_path, [3], [0, 1], n_sink=1, floor_index=1, device="cpu")
    assert w.layers == (3,) and w.books == (0, 1) and w.floor_index == 1
    assert torch.allclose(w.mean[0].double(), x.mean(0), atol=1e-4)
    cov = (x - x.mean(0)).T @ (x - x.mean(0)) / len(x)
    assert torch.allclose(
        w.var[0].double(), torch.linalg.eigvalsh(cov).flip(0), rtol=1e-4, atol=1e-5
    )
    assert bool((w.var[0][:-1] >= w.var[0][1:]).all())
    assert torch.allclose(w.basis[0].T @ w.basis[0], torch.eye(4), atol=1e-4)


def test_mean_predictor_scores_the_mean_floored_variance_ratio(tmp_path):
    x = torch.from_numpy(_write_capture(tmp_path))
    w = fit_whitening(tmp_path, [3], [0, 1], n_sink=1, floor_index=1, device="cpu")
    got = float(whitened_loss(w.mean[0].expand_as(x), x, w.matrices()[0]))
    want = float(torch.clamp(w.var[0] / w.var[0][1], max=1.0).mean())
    assert got == pytest.approx(want, rel=1e-3)


def test_save_load_round_trip(tmp_path):
    w = _whitening()
    w.save(tmp_path / "sub" / "w.pt")
    w2 = Whitening.load(tmp_path / "sub" / "w.pt")
    assert w2.layers == (3,) and w2.books == (0, 1) and w2.floor_index == 2
    assert torch.equal(w2.basis, w.basis) and torch.equal(w2.var, w.var)
    assert torch.equal(w2.matrices(), w.matrices())


def test_mean_predictor_loss_is_the_floored_variance_ratio():
    w = _whitening()  # variances 9, 4, 1, 0.25, 0.04, 0.01 with the floor at 1
    want = (1 + 1 + 1 + 0.25 + 0.04 + 0.01) / 6
    assert float(w.mean_predictor_loss()[0]) == pytest.approx(want, rel=1e-6)


def test_plain_weight_adds_the_error_over_the_total_variance():
    """Catches the plain term dropped or scaled by the wrong total: with weight c the
    loss is the whitened error plus c * ||e||^2 / trace per token."""
    w = _whitening()
    torch.manual_seed(4)
    e, h = torch.randn(5, 6), torch.randn(5, 6)
    whitened = float(whitened_loss(h + e, h, w.matrices()[0]))
    plain = float(e.pow(2).sum(-1).mean()) / sum(VAR)
    got = float(whitened_loss(h + e, h, w.matrices(0.5)[0]))
    assert got == pytest.approx(whitened + 0.5 * plain, rel=1e-5)
    assert 0.5 * plain > 0.05 * whitened  # the term is not negligible in this case
    assert torch.equal(w.matrices(0.0), w.matrices())


def test_mean_predictor_loss_with_the_plain_term(tmp_path):
    """On the fitted rows the plain term of the mean predictor is exactly the weight."""
    x = torch.from_numpy(_write_capture(tmp_path))
    w = fit_whitening(tmp_path, [3], [0, 1], n_sink=1, floor_index=1, device="cpu")
    got = float(whitened_loss(w.mean[0].expand_as(x), x, w.matrices(0.5)[0]))
    assert got == pytest.approx(float(w.mean_predictor_loss(0.5)[0]), rel=1e-3)
    assert float(w.mean_predictor_loss(0.5)[0]) == pytest.approx(
        float(w.mean_predictor_loss()[0]) + 0.5
    )
