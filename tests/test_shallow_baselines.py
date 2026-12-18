"""Tests for the shallow density baselines (src/baselines/shallow.py).

Each test names the mutation of the implementation it exists to catch; see
docs/ai/specs/2026-12-18-shallow-baselines-design.md.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from src.baselines import shallow


def two_cluster_data(n: int = 20000, seed: int = 0) -> tuple[np.ndarray, dict]:
    """Rows from a known 2-cluster, rank-1 PPCA model in 8 dimensions."""
    rng = np.random.default_rng(seed)
    d = 8
    weights = np.array([0.3, 0.7])
    means = np.zeros((2, d))
    means[0, 0], means[1, 0] = -10.0, 10.0
    dirs = np.zeros((2, d))
    dirs[0, 1], dirs[1, 2] = 1.0, 1.0
    scale, noise = 3.0, 0.1
    labels = rng.choice(2, size=n, p=weights)
    z = rng.standard_normal(n)
    eps = rng.standard_normal((n, d))
    x = means[labels] + scale * z[:, None] * dirs[labels] + noise * eps
    truth = dict(weights=weights, means=means, dirs=dirs, scale=scale, noise=noise)
    return x.astype(np.float32), truth


def test_sampling_is_reproducible_for_a_seed_and_differs_across_seeds():
    # Catches: a sampler that ignores its seed.
    x, _ = two_cluster_data(4000)
    model = shallow.fit_mppca(x, n_clusters=2, rank=1, seed=0)
    a = shallow.sample(model, 500, seed=7)
    b = shallow.sample(model, 500, seed=7)
    c = shallow.sample(model, 500, seed=8)
    assert a.shape == (500, 8)
    assert a.dtype == np.float32
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)

    g = shallow.fit_gaussian(x)
    np.testing.assert_array_equal(
        shallow.sample(g, 100, seed=1), shallow.sample(g, 100, seed=1)
    )
    assert not np.array_equal(
        shallow.sample(g, 100, seed=1), shallow.sample(g, 100, seed=2)
    )


def test_mppca_recovers_a_known_two_cluster_rank_one_model():
    # Catches: uniform cluster weights; components left unscaled (unit norm);
    # noise taken from the top eigenvalue instead of the discarded ones.
    x, truth = two_cluster_data()
    model = shallow.fit_mppca(x, n_clusters=2, rank=1, seed=0)
    order = np.argsort(model.means[:, 0])  # cluster at -10 first
    np.testing.assert_allclose(model.weights[order], truth["weights"], atol=0.02)
    np.testing.assert_allclose(model.means[order], truth["means"], atol=0.15)
    for fitted, true_dir in zip(model.components[order], truth["dirs"]):
        w = fitted[:, 0]
        assert abs(np.dot(w / np.linalg.norm(w), true_dir)) > 0.99
        # sqrt(lambda - sigma^2) with lambda = 9 + 0.01, sigma^2 = 0.01.
        assert np.linalg.norm(w) == pytest.approx(truth["scale"], rel=0.05)
    np.testing.assert_allclose(model.noise_std[order], truth["noise"], rtol=0.1)


def test_rank_caps_the_directions_above_the_noise():
    # Catches: the rank argument being ignored (all eigenvectors kept).
    rng = np.random.default_rng(3)
    n, d = 20000, 16
    x = 0.05 * rng.standard_normal((n, d))
    x[:, :4] += rng.standard_normal((n, 4)) * np.array([5.0, 4.0, 3.0, 2.0])
    model = shallow.fit_mppca(x.astype(np.float32), n_clusters=1, rank=2, seed=0)
    assert model.components.shape == (1, d, 2)
    s = shallow.sample(model, 20000, seed=0)
    eig = np.linalg.eigvalsh(np.cov(s, rowvar=False))[::-1]
    noise_var = model.noise_std[0] ** 2
    assert (eig > 3.0 * noise_var).sum() == 2


def test_gaussian_reproduces_a_correlated_covariance():
    # Catches: the Cholesky factor applied transposed (z @ L instead of z @ L.T).
    rng = np.random.default_rng(4)
    d = 5
    a = rng.standard_normal((d, d))
    cov = a @ a.T + 0.1 * np.eye(d)
    mean = rng.standard_normal(d)
    x = rng.multivariate_normal(mean, cov, size=50000).astype(np.float32)
    model = shallow.fit_gaussian(x)
    s = shallow.sample(model, 50000, seed=0)
    np.testing.assert_allclose(
        np.cov(s, rowvar=False), cov, atol=0.08 * np.abs(cov).max()
    )
    np.testing.assert_allclose(
        s.mean(axis=0), mean, atol=0.05 * np.sqrt(np.diag(cov)).max()
    )


def test_a_one_row_cluster_gets_nonzero_noise():
    # Catches: zero noise for degenerate clusters, which would emit exact
    # duplicate rows and distort LID and hubness.
    rng = np.random.default_rng(5)
    x = 0.1 * rng.standard_normal((2000, 4))
    x = np.vstack([x, [[100.0, 100.0, 100.0, 100.0]]]).astype(np.float32)
    model = shallow.fit_mppca(x, n_clusters=2, rank=2, seed=0)
    lone = int(np.argmax(model.means[:, 0]))
    assert model.weights[lone] == pytest.approx(1 / 2001)
    assert model.noise_std[lone] > 0
    np.testing.assert_array_equal(model.components[lone], 0.0)


def test_cli_writes_samples_and_metadata_with_the_input_hash(tmp_path):
    # Catches: metadata that hashes the wrong file or drops the fit settings.
    x, _ = two_cluster_data(3000)
    src = tmp_path / "real.npy"
    np.save(src, x)
    out = tmp_path / "out" / "mppca.npy"
    shallow.main(
        [
            "--real-path",
            str(src),
            "--model",
            "mppca",
            "--clusters",
            "2",
            "--rank",
            "1",
            "--fit-seed",
            "0",
            "--sample-seed",
            "42",
            "--num-samples",
            "300",
            "--preprocess",
            "l2",
            "--out",
            str(out),
        ]
    )
    samples = np.load(out)
    assert samples.shape == (300, 8)
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["input_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert meta["model"] == "mppca"
    assert (meta["clusters"], meta["rank"], meta["fit_seed"], meta["sample_seed"]) == (
        2,
        1,
        0,
        42,
    )
    assert meta["preprocess"] == "l2"
    assert meta["fit_rows"] == 3000
    # Fitted on the unit sphere, so samples sit near it.
    assert np.median(np.linalg.norm(samples, axis=1)) == pytest.approx(1.0, abs=0.2)
