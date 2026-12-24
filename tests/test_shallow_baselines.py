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


# ------------------------------------------------------------ tier-2 twin --


def twin_data(seed: int = 0) -> tuple[np.ndarray, list[np.ndarray]]:
    """3,000 and 7,000 rows of two 4-d Gaussians, 20 apart, with different
    non-diagonal covariances."""
    rng = np.random.default_rng(seed)
    d = 4
    a = rng.standard_normal((d, d))
    b = rng.standard_normal((d, d))
    covs = [a @ a.T + 0.5 * np.eye(d), 0.5 * (b @ b.T) + 0.2 * np.eye(d)]
    m0 = np.zeros(d)
    m1 = np.full(d, 10.0)  # 20 apart
    x = np.vstack(
        [
            rng.multivariate_normal(m0, covs[0], size=3000),
            rng.multivariate_normal(m1, covs[1], size=7000),
        ]
    )
    return x.astype(np.float32), covs


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def test_twin_recovers_two_full_covariance_clusters():
    # Catches: diagonal-only covariance; weights not from row shares.
    x, covs = twin_data()
    model = shallow.fit_twin(x, n_clusters=2, seed=0, ridge_frac=0.0)
    order = np.argsort(model.means[:, 0])  # the cluster at the origin first
    np.testing.assert_allclose(model.weights[order], [0.3, 0.7], atol=0.02)
    for c, true_cov in zip(order, covs):
        fitted = model.chols[c] @ model.chols[c].T
        assert _rel(fitted, true_cov) < 0.10


def test_twin_ridge_is_five_percent_of_the_cluster_mean_eigenvalue():
    # The whole matrix, not its diagonal: catches a ridge added to every entry,
    # dropping the / d, and an unbiased (n - 1) covariance.
    x, _ = twin_data()
    x = x[:3000]  # one cluster
    d = x.shape[1]
    model = shallow.fit_twin(x, n_clusters=1, seed=0, ridge_frac=0.05)
    cov_fit = model.chols[0] @ model.chols[0].T
    cov_emp = np.cov(x.astype(np.float64), rowvar=False, bias=True)
    ridge = 0.05 * np.trace(cov_emp) / d
    np.testing.assert_allclose(
        cov_fit - cov_emp, ridge * np.eye(d), rtol=1e-6, atol=1e-9
    )


def test_twin_one_row_cluster_gets_the_median_ridge():
    # A one-row cluster has zero covariance, so its own ridge is zero and the
    # Cholesky factorisation would fail. Catches: the 1e-12 floor used as the
    # fallback instead of the other clusters' median ridge.
    rng = np.random.default_rng(5)
    d = 4
    x = 0.1 * rng.standard_normal((2000, d))
    x = np.vstack([x, [[100.0] * d]]).astype(np.float32)
    model = shallow.fit_twin(x, n_clusters=2, seed=0, ridge_frac=0.05)
    lone = int(np.argmax(model.means[:, 0]))
    other = 1 - lone
    assert model.weights[lone] == pytest.approx(1 / 2001)
    cov_other = np.cov(x[:2000].astype(np.float64), rowvar=False, bias=True)
    r_other = 0.05 * np.trace(cov_other) / d
    np.testing.assert_allclose(
        model.chols[lone] @ model.chols[lone].T, r_other * np.eye(d), rtol=1e-6
    )
    assert np.all(np.isfinite(model.chols[other]))


def test_twin_samples_have_the_fitted_covariance():
    # Catches: z @ chol instead of z @ chol.T, a sample branch that ignores
    # chols, and clusters drawn with the wrong weights.
    x, _ = twin_data()
    model = shallow.fit_twin(x, n_clusters=2, seed=0, ridge_frac=0.0)
    s = shallow.sample(model, 200_000, seed=0)
    dist = ((s[:, None, :] - model.means[None, :, :].astype(np.float32)) ** 2).sum(-1)
    near = dist.argmin(axis=1)
    for c in range(2):
        sc = s[near == c].astype(np.float64)
        assert len(sc) / len(s) == pytest.approx(model.weights[c], abs=0.01)
        assert _rel(np.cov(sc, rowvar=False), model.chols[c] @ model.chols[c].T) < 0.05


def test_twin_sampling_is_reproducible_for_a_seed():
    x, _ = twin_data()
    model = shallow.fit_twin(x, n_clusters=2, seed=0)
    a = shallow.sample(model, 500, seed=1)
    b = shallow.sample(model, 500, seed=1)
    c = shallow.sample(model, 500, seed=2)
    assert a.shape == (500, 4) and a.dtype == np.float32
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_cli_writes_twin_metadata(tmp_path):
    # Catches: twin settings dropped from the metadata (they are written only
    # for mppca today), or the ridge fraction not recorded.
    x, _ = two_cluster_data(3000)
    src = tmp_path / "real.npy"
    np.save(src, x)
    out = tmp_path / "out" / "twin.npy"
    shallow.main(
        [
            "--real-path",
            str(src),
            "--model",
            "twin",
            "--clusters",
            "2",
            "--fit-seed",
            "3",
            "--num-samples",
            "300",
            "--out",
            str(out),
        ]
    )
    assert np.load(out).shape == (300, 8)
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["model"] == "twin"
    assert (meta["clusters"], meta["clusters_nonempty"], meta["fit_seed"]) == (2, 2, 3)
    assert meta["ridge_frac"] == 0.05
    assert meta["rank"] is None
