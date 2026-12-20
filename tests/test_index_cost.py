"""Tests for src.eval.index_cost: seeded base/query draws and faiss work counts."""

from __future__ import annotations

import hashlib
import json

import faiss
import numpy as np
import pytest

from src.eval import index_cost
from src.eval.index_cost import (
    COST_NAMES,
    disjoint_draws,
    draw_corpus,
    exact_topk,
    label_seed,
    measure,
    normalise_rows,
)


@pytest.fixture(scope="module")
def small():
    """A 3,000-row base and 100 queries in 16 dims, both non-unit."""
    rng = np.random.default_rng(0)
    base = rng.standard_normal((3000, 16)).astype(np.float32)
    queries = rng.standard_normal((100, 16)).astype(np.float32)
    return base, queries


@pytest.fixture(scope="module")
def small_result(small):
    base, queries = small
    return measure(base, queries, seed=0)


def test_cost_names():
    assert COST_NAMES == (
        "ivf_scan@0.90",
        "ivf_scan@0.95",
        "hnsw_ndis@0.90",
        "hnsw_ndis@0.95",
    )


def test_label_seed_is_stable_and_purpose_dependent():
    assert label_seed("v1_s42", "draw") == label_seed("v1_s42", "draw")
    assert label_seed("v1_s42", "draw") != label_seed("v1_s42", "ivf")
    assert label_seed("v1_s42", "draw") != label_seed("v1_s43", "draw")
    # Pinned value: catches a switch to Python's hash() or to another digest.
    assert label_seed("real_d0", "draw") == 843747220


def test_normalise_rows_rejects_zero_and_nonfinite():
    with pytest.raises(ValueError):
        normalise_rows(np.array([[1.0, 0.0], [0.0, 0.0]]))
    with pytest.raises(ValueError):
        normalise_rows(np.array([[np.nan, 1.0]]))
    with pytest.raises(ValueError):
        normalise_rows(np.array([[np.inf, 1.0]]))


def test_normalise_rows_gives_unit_float32_rows():
    x = normalise_rows(np.array([[3.0, 4.0], [0.0, 2.0]]))
    assert x.dtype == np.float32 and x.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(x, [[0.6, 0.8], [0.0, 1.0]], rtol=1e-6)


def test_draw_corpus_sizes_disjoint_and_reproducible():
    rng = np.random.default_rng(1)
    # Rows are distinct, so equal bytes mean the same source row.
    x = rng.standard_normal((50_000, 8)).astype(np.float32)
    base, q = draw_corpus(x, "a")
    assert base.shape == (20_000, 8) and q.shape == (1_000, 8)
    assert not {r.tobytes() for r in q} & {r.tobytes() for r in base}
    b2, q2 = draw_corpus(x, "a")
    assert np.array_equal(base, b2) and np.array_equal(q, q2)
    b3, _ = draw_corpus(x, "b")
    assert not np.array_equal(base, b3)
    assert np.allclose(np.linalg.norm(base, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(q, axis=1), 1.0, atol=1e-5)


def test_draw_corpus_refuses_short_input():
    with pytest.raises(ValueError):
        draw_corpus(np.ones((20_999, 4), np.float32), "a")


def test_disjoint_draws_share_no_row_and_refuse_overflow():
    idx = disjoint_draws(217_854, 10, 21_000, seed=0)
    assert len(idx) == 10 and all(len(i) == 21_000 for i in idx)
    assert len(np.unique(np.concatenate(idx))) == 210_000
    with pytest.raises(ValueError, match="231000"):
        disjoint_draws(217_854, 11, 21_000, seed=0)


def test_exact_topk_matches_brute_force():
    rng = np.random.default_rng(2)
    # Non-unit rows with varied norms: inner product would order them differently.
    base = rng.standard_normal((500, 16)) * rng.uniform(0.2, 5.0, (500, 1))
    queries = rng.standard_normal((20, 16))
    ids = exact_topk(base.astype(np.float32), queries.astype(np.float32), k=10)
    d = ((queries[:, None, :] - base[None, :, :]) ** 2).sum(-1)
    assert ids.shape == (20, 10) and ids.dtype == np.int64
    assert np.array_equal(ids, np.argsort(d, axis=1)[:, :10])


def test_ivf_at_full_probe_is_exact_and_scans_everything(small_result):
    last = small_result["ivf_curve"][-1]
    assert last[0] == 256 and last[1] == 1.0 and last[2] == pytest.approx(1.0)


def test_hnsw_work_grows_with_ef_and_reaches_high_recall(small_result):
    curve = small_result["hnsw_curve"]
    nd = [p[2] for p in curve]
    assert nd == sorted(nd) and curve[-1][1] >= 0.99
    assert curve[0][0] == 10  # ef < k skipped


def test_measure_record_shape(small_result):
    assert set(small_result["costs"]) == set(COST_NAMES)
    assert set(small_result["reached"]) == set(COST_NAMES)
    c = small_result["conditions"]
    assert (c["nlist"], c["hnsw_m"], c["ef_construction"], c["k"]) == (256, 32, 200, 10)
    assert (c["n_base"], c["n_queries"]) == (3000, 100)


def test_measure_is_deterministic(small):
    base, queries = small
    assert measure(base, queries, seed=3) == measure(base, queries, seed=3)


def test_measure_passes_the_seed_to_kmeans(small):
    # faiss's default cp.seed (1234) is also deterministic, so the test above
    # cannot see a dropped seed.
    base, queries = small
    a = measure(base, queries, seed=3)["ivf_curve"]
    b = measure(base, queries, seed=4)["ivf_curve"]
    assert a != b


def test_measure_normalises_its_input(small):
    # Powers of two, so the scaled rows normalise to bit-identical values.
    base, queries = small
    scaled = measure(base * 8.0, queries * 0.5, seed=3)
    unit = measure(normalise_rows(base), normalise_rows(queries), seed=3)
    assert scaled["costs"] == unit["costs"]
    assert scaled["ivf_curve"] == unit["ivf_curve"]


def test_measure_restores_the_thread_count(small):
    base, queries = small
    old = faiss.omp_get_max_threads()
    try:
        faiss.omp_set_num_threads(2)
        measure(base, queries, seed=0)
        assert faiss.omp_get_max_threads() == 2
    finally:
        faiss.omp_set_num_threads(old)


def test_measure_runs_single_threaded(small, monkeypatch):
    # Catches a measure that restores the count but never sets it to one.
    base, queries = small
    old = faiss.omp_get_max_threads()
    real = faiss.omp_set_num_threads
    calls = []

    def spy(n):
        calls.append(n)
        real(n)

    try:
        real(2)
        monkeypatch.setattr(index_cost.faiss, "omp_set_num_threads", spy)
        measure(base, queries, seed=0)
        assert calls[0] == 1 and calls[-1] == 2
    finally:
        real(old)


def test_measure_records_unreached_target(small, monkeypatch):
    # Recall can never exceed 1.0, so a 1.01 target is never reached.
    base, queries = small
    monkeypatch.setattr(index_cost, "TARGETS", (0.90, 1.01))
    r = measure(base, queries, seed=0)
    assert r["costs"]["ivf_scan@1.01"] is None
    assert r["reached"]["ivf_scan@1.01"] is False
    assert r["costs"]["hnsw_ndis@1.01"] is None
    assert r["reached"]["hnsw_ndis@1.01"] is False
    assert r["reached"]["ivf_scan@0.90"] is True
    assert r["costs"]["ivf_scan@0.90"] > 0


# --------------------------------------------------------------------- CLI --


def _save(path, rows, dim=8, seed=5):
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.random.default_rng(seed).standard_normal((rows, dim)).astype(np.float32)
    np.save(path, x)
    return path


def test_prepare_writes_base_queries_and_metadata(tmp_path):
    src = _save(tmp_path / "in.npy", 21_500)
    out = tmp_path / "c"
    index_cost.main(
        ["prepare", "--input", str(src), "--label", "v1_s42", "--out-dir", str(out)]
    )
    base = np.load(out / "v1_s42_base.npy")
    queries = np.load(out / "v1_s42_queries.npy")
    assert base.shape == (20_000, 8) and queries.shape == (1_000, 8)
    expect_b, expect_q = draw_corpus(np.load(src), "v1_s42")
    assert np.array_equal(base, expect_b) and np.array_equal(queries, expect_q)
    meta = json.loads((out / "v1_s42.json").read_text())
    assert meta["input_sha256"] == hashlib.sha256(src.read_bytes()).hexdigest()
    assert meta["label"] == "v1_s42" and meta["input_rows"] == 21_500
    assert meta["draw_seed"] == label_seed("v1_s42", "draw")


@pytest.mark.parametrize(
    "bad", ["a=b", "a/b", "a b", "A1", "", "real", "_a", "real_d0", "real_dedup"]
)
def test_prepare_rejects_bad_labels(tmp_path, bad):
    src = _save(tmp_path / "in.npy", 100)
    with pytest.raises(SystemExit) as e:
        index_cost.main(
            [
                "prepare",
                "--input",
                str(src),
                "--label",
                bad,
                "--out-dir",
                str(tmp_path / "c"),
                "--n-base",
                "50",
                "--n-queries",
                "10",
            ]
        )
    assert e.value.code == 2
    assert not (tmp_path / "c").exists() or not any((tmp_path / "c").iterdir())


def test_prepare_real_draws_are_disjoint_across_labels(tmp_path):
    src = _save(tmp_path / "in.npy", 63_000)
    out = tmp_path / "c"
    index_cost.main(
        [
            "prepare-real",
            "--input",
            str(src),
            "--count",
            "3",
            "--prefix",
            "real_d",
            "--out-dir",
            str(out),
        ]
    )
    rows = np.concatenate(
        [
            np.load(out / f"real_d{i}_{part}.npy")
            for i in range(3)
            for part in ("base", "queries")
        ]
    )
    assert len(rows) == 63_000 and len({r.tobytes() for r in rows}) == 63_000
    for i in range(3):
        assert np.load(out / f"real_d{i}_base.npy").shape == (20_000, 8)
        meta = json.loads((out / f"real_d{i}.json").read_text())
        assert meta["draw_index"] == i and meta["label"] == f"real_d{i}"
    assert np.allclose(np.linalg.norm(rows, axis=1), 1.0, atol=1e-5)


def test_prepare_real_refuses_too_many_draws(tmp_path):
    src = _save(tmp_path / "in.npy", 62_999)
    with pytest.raises(ValueError, match="63000"):
        index_cost.main(
            [
                "prepare-real",
                "--input",
                str(src),
                "--count",
                "3",
                "--prefix",
                "real_d",
                "--out-dir",
                str(tmp_path / "c"),
            ]
        )


def test_measure_appends_one_record_per_label(tmp_path):
    out = tmp_path / "c"
    for label, seed in (("a", 6), ("b", 7)):
        src = _save(tmp_path / f"{label}.npy", 3_200, dim=16, seed=seed)
        index_cost.main(
            [
                "prepare",
                "--input",
                str(src),
                "--label",
                label,
                "--out-dir",
                str(out),
                "--n-base",
                "3000",
                "--n-queries",
                "100",
            ]
        )
    costs = tmp_path / "costs.jsonl"
    index_cost.main(
        [
            "measure",
            "--corpus-dir",
            str(out),
            "--label",
            "a",
            "--label",
            "b",
            "--out",
            str(costs),
        ]
    )
    lines = costs.read_text().splitlines()
    recs = [json.loads(line) for line in lines]
    assert [r["label"] for r in recs] == ["a", "b"]
    assert set(recs[0]["costs"]) == set(COST_NAMES)
    assert recs[0]["conditions"]["ivf_seed"] == label_seed("a", "ivf")
    assert (
        recs[0]["base_sha256"]
        == hashlib.sha256((out / "a_base.npy").read_bytes()).hexdigest()
    )
    assert recs[0]["seconds"] >= 0
    direct = measure(
        np.load(out / "a_base.npy"),
        np.load(out / "a_queries.npy"),
        seed=label_seed("a", "ivf"),
    )
    assert recs[0]["costs"] == direct["costs"]


def test_prepare_names_the_label_on_a_bad_row(tmp_path):
    x = np.random.default_rng(8).standard_normal((60, 4)).astype(np.float32)
    x[17, 2] = np.nan
    np.save(tmp_path / "in.npy", x)
    with pytest.raises(ValueError, match="mppca_c64_r8_s0"):
        index_cost.main(
            [
                "prepare",
                "--input",
                str(tmp_path / "in.npy"),
                "--label",
                "mppca_c64_r8_s0",
                "--out-dir",
                str(tmp_path / "c"),
                "--n-base",
                "50",
                "--n-queries",
                "10",
            ]
        )


def test_prepare_real_names_the_draw_on_a_bad_row(tmp_path):
    x = np.random.default_rng(9).standard_normal((42_000, 4)).astype(np.float32)
    x[:, :] = np.where(np.arange(42_000)[:, None] == 5, 0.0, x)  # one zero row
    np.save(tmp_path / "in.npy", x)
    with pytest.raises(ValueError, match=r"real_d\d"):
        index_cost.main(
            [
                "prepare-real",
                "--input",
                str(tmp_path / "in.npy"),
                "--count",
                "2",
                "--prefix",
                "real_d",
                "--out-dir",
                str(tmp_path / "c"),
            ]
        )
