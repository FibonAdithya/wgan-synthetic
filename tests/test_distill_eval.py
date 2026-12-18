"""Writing the student's h in the capture layout, and scoring it against real."""

import json

import numpy as np
import pytest
import torch

from src.data.kv_capture import h_path, read_safetensor, write_bf16_safetensor
from src.distill.evaluate import evaluate_capture
from src.distill.loss import fit_whitening
from src.distill.student import Student
from src.distill.write_h import write_student_h
from src.eval import kv_gate

LAYERS, T, D = (3, 7), 40, 6
SMALL = dict(k=5, k_hub=3, nlist=2, max_rows=2000)


def _capture(root, books, seed=0, noise=0.0):
    """Books of rows with a decaying spectrum; `noise` perturbs every row."""
    rng = np.random.default_rng(seed)
    scale = np.array([3.0, 2.0, 1.5, 1.0, 0.5, 0.2], dtype=np.float32)
    for b in books:
        (root / f"doc{b}").mkdir(parents=True)
        (root / f"doc{b}" / "book.json").write_text(
            json.dumps(
                {"row": b, "title": f"t{b}", "n_tokens_full": T + 5, "n_tokens": T}
            )
        )
        for L in LAYERS:
            x = rng.normal(size=(T, D)).astype(np.float32) * scale + L
            x += noise * rng.normal(size=(T, D)).astype(np.float32)
            write_bf16_safetensor(h_path(root, b, L), "h", x)
    (root / "weights").mkdir(exist_ok=True)
    (root / "weights" / "layer03.safetensors").write_bytes(b"w")


def _student():
    torch.manual_seed(0)
    return Student(
        d_in=8,
        d_model=16,
        n_heads=2,
        n_blocks=2,
        mlp_hidden=32,
        n_out=2,
        d_out=D,
        rope_theta=500000.0,
        norm_eps=1e-5,
        norm_weight=torch.rand(2, D) + 0.5,
    ).eval()


def test_write_student_h_is_readable_as_a_capture(tmp_path):
    real, out = tmp_path / "real", tmp_path / "student"
    _capture(real, [0, 1])
    student, table = _student(), torch.randn(30, 8)
    ids = torch.randint(0, 30, (2, T), generator=torch.Generator().manual_seed(1))
    write_student_h(
        student, table, ids, [0, 1], LAYERS, real, out, meta={"checkpoint": "c"}
    )

    want = student(table[ids[1]])  # (n_out, T, D)
    for i, L in enumerate(LAYERS):
        got = kv_gate.load_books(out, L, [0, 1])[1]
        assert got.shape == (T, D)
        # bf16 keeps 8 significant bits: equal to the forward pass within rounding.
        assert torch.allclose(got, want[i], rtol=1e-2, atol=1e-3)
        assert not torch.allclose(got, want[1 - i], rtol=1e-2, atol=1e-3)
    assert (out / "weights" / "layer03.safetensors").read_bytes() == b"w"
    book = json.loads((out / "doc1" / "book.json").read_text())
    assert book == {
        "row": 1,
        "title": "t1",
        "n_tokens_full": T + 5,
        "n_tokens": T,
        "source": "distill",
    }
    meta = json.loads((out / "meta.json").read_text())
    assert meta["global_layers"] == [3, 7] and meta["checkpoint"] == "c"
    assert meta["books"] == [0, 1]

    with pytest.raises(FileExistsError, match="doc1"):
        write_student_h(student, table, ids[1:], [1], LAYERS, real, out)


def _evaluate(tmp_path, noise):
    real, student = tmp_path / "real", tmp_path / "student"
    _capture(real, [0, 1, 2, 3])
    _capture(student, [2, 3], noise=noise)  # the same draws as real's books 2 and 3...
    for b in (2, 3):  # ...so overwrite with real + noise to control the error exactly
        rng = np.random.default_rng(100 + b)
        for L in LAYERS:
            x = read_safetensor(h_path(real, b, L), "h")
            x = x + noise * rng.normal(size=x.shape).astype(np.float32)
            write_bf16_safetensor(h_path(student, b, L), "h", x)
    w = fit_whitening(real, LAYERS, [0, 1], n_sink=1, floor_index=2, device="cpu")
    report = evaluate_capture(
        student,
        real,
        w,
        [2, 3],
        intrinsic_layers=[7],
        n_sink=1,
        n_tail=8,
        intrinsic_kw=SMALL,
    )
    return report, w, real, student


def test_a_perfect_student_scores_r2_one(tmp_path):
    report, *_ = _evaluate(tmp_path, noise=0.0)
    assert [r["layer"] for r in report["layers"]] == [3, 7]
    for r in report["layers"]:
        assert r["r2"] == pytest.approx(1.0, abs=1e-9)
        assert r["whitened_loss"] == pytest.approx(0.0, abs=1e-9)
        assert r["n_rows"] == 2 * (T - 1)
    three, seven = report["layers"]
    assert "body_real" not in three  # intrinsic statistics only where asked
    assert seven["body_real"] == seven["body_student"]
    assert seven["body_real"]["n_rows"] == 2 * (T - 1 - 8)
    assert seven["body_real"]["hubness_skew"] is not None
    assert report["books"] == [2, 3] and report["whitening_books"] == [0, 1]


def test_r2_matches_the_definition_on_the_non_sink_rows(tmp_path):
    """Catches the sink row left in, and R2 taken about the wrong mean."""
    report, w, real, student = _evaluate(tmp_path, noise=0.7)
    for i, L in enumerate(LAYERS):
        h = np.vstack([read_safetensor(h_path(real, b, L), "h")[1:] for b in (2, 3)])
        p = np.vstack([read_safetensor(h_path(student, b, L), "h")[1:] for b in (2, 3)])
        mean = w.mean[i].numpy()
        want = 1.0 - ((p - h) ** 2).sum() / ((h - mean) ** 2).sum()
        assert report["layers"][i]["r2"] == pytest.approx(float(want), rel=1e-5)
        assert 0.0 < report["layers"][i]["r2"] < 0.99
        assert report["layers"][i]["whitened_loss"] > 0.01


def test_scoring_the_books_that_fitted_the_statistics_is_refused(tmp_path):
    real = tmp_path / "real"
    _capture(real, [0, 1])
    w = fit_whitening(real, LAYERS, [0, 1], n_sink=1, floor_index=2, device="cpu")
    with pytest.raises(ValueError, match="held-out"):
        evaluate_capture(real, real, w, [1], intrinsic_layers=[])


def _cov_script():
    import importlib.util
    from pathlib import Path

    path = (
        Path(__file__).parent.parent
        / "docs"
        / "results"
        / "scout-kv"
        / "distill"
        / "cov_compare.py"
    )
    spec = importlib.util.spec_from_file_location("distill_cov_compare", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cov_compare_reads_the_student_rows_from_a_capture(tmp_path):
    """Catches the student directory ignored (real compared with itself) and the sink
    or tail rows left in."""
    cc = _cov_script()
    real, student = tmp_path / "real", tmp_path / "student"
    _capture(real, [0, 1])
    _capture(student, [0, 1], seed=5)
    out = tmp_path / "cov" / "cov.npz"
    cc.main(
        [
            "--capture-dir",
            str(real),
            "--student-dir",
            str(student),
            "--layers",
            "7",
            "--books",
            "0,1",
            "--n-tail",
            "8",
            "--top",
            "4",
            "--block",
            "2",
            "--out",
            str(out),
        ]
    )
    arrays = np.load(out)
    meta = json.loads(out.with_suffix(".json").read_text())["7"]

    def rows(d):
        books = [read_safetensor(h_path(d, b, 7), "h")[1 : T - 8] for b in (0, 1)]
        return np.vstack(books).astype(np.float64)

    c_real, c_fake = (
        np.cov(rows(real), rowvar=False),
        np.cov(rows(student), rowvar=False),
    )
    assert meta["n_rows"] == 2 * (T - 1 - 8)
    assert meta["trace_real"] == pytest.approx(np.trace(c_real), rel=1e-6)
    assert meta["trace_fake"] == pytest.approx(np.trace(c_fake), rel=1e-6)
    assert meta["rel_fro_fake_vs_real"] == pytest.approx(
        np.linalg.norm(c_fake - c_real) / np.linalg.norm(c_real), rel=1e-6
    )
    assert meta["rel_fro_fake_vs_real"] > 0.05
    lam = np.linalg.eigvalsh(c_real)[::-1]
    assert np.allclose(arrays["L07_lam_real"], lam, rtol=1e-5)
    # Variance along real's axes sums to the student's trace, whatever the basis.
    assert arrays["L07_fake_var_on_real_axes"].sum() == pytest.approx(
        np.trace(c_fake), rel=1e-5
    )
    assert arrays["L07_corr_fake_top"].shape == (4, 4)
    assert arrays["L07_blk_real"].shape == (D // 2, D // 2)
    with pytest.raises(SystemExit, match="exists"):
        cc.main(
            [
                "--capture-dir",
                str(real),
                "--student-dir",
                str(student),
                "--out",
                str(out),
            ]
        )


def test_embed_key_finds_the_text_table_only():
    from src.distill.write_h import embed_key

    text = "language_model.model.embed_tokens.weight"
    assert embed_key({text: "a", "vision_model.embed.weight": "b"}) == text
    assert embed_key({"model." + text: "a"}) == "model." + text
    with pytest.raises(KeyError, match="expected one"):
        embed_key({"vision_model.embed.weight": "b"})
