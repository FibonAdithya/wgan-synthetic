"""The generic-generator report must say what the result files say.

The report is read in place of the runs, so a wrong cell status or a band
bound read as exclusive would put a wrong verdict in front of the reader.
The expected strings and numbers are written out here.
"""

import base64
import importlib.util
import json
import math
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "generic_report", REPO_ROOT / "scripts" / "generic_report.py"
)
report = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(report)

STAT_KEYS = ("lid_median", "relative_contrast_median", "hubness_skew", "ivf_gini")


def metric(step: int, w: float) -> dict:
    return {"step": step, "g_loss": 0.1, "d_loss": 0.2, "gp": 0.01, "wasserstein": w}


def evaluation(
    step: int, lid: float, gap: float | None = None, entropy: bool = False
) -> dict:
    e = {
        "step": step,
        "selection_score": 0.5,
        "gate_fake_lid_median": lid,
        "gate_fake_relative_contrast_median": 1.3,
        "gate_fake_hubness_skew": 1.0,
        "gate_fake_ivf_gini": 0.4,
        "gate_real_lid_median": 59.0,
        "gate_real_relative_contrast_median": 1.24,
        "gate_real_hubness_skew": 2.3,
        "gate_real_ivf_gini": 0.8,
        "critic_score_train": 0.1,
        "critic_score_holdout": 0.1,
        "critic_score_fake": 0.2,
        "critic_gap": gap,
    }
    if entropy:
        e.update(
            {
                "critic_attn_entropy_real": 6.2,
                "critic_attn_entropy_fake": 6.2,
                "critic_attn_entropy_max": 6.238,
            }
        )
    return e


def gate_report(values: dict[str, float | None], verdict: str | None = None) -> dict:
    bands = {
        "lid_median": (53.0, 58.0),
        "relative_contrast_median": (1.2, 1.33),
        "hubness_skew": (2.0, 3.5),
        "ivf_gini": (0.76, 0.84),
    }
    stats = []
    for key in STAT_KEYS:
        lo, hi = bands[key]
        v = values[key]
        ok = v is not None and lo <= v <= hi
        stats.append(
            {
                "statistic": key,
                "value": v,
                "band": {"min": lo, "max": hi},
                "status": "pass" if ok else "fail",
            }
        )
    if verdict is None:
        verdict = "pass" if all(s["status"] == "pass" for s in stats) else "fail"
    return {"verdict": verdict, "statistics": stats}


INSIDE = {
    "lid_median": 55.0,
    "relative_contrast_median": 1.25,
    "hubness_skew": 2.5,
    "ivf_gini": 0.8,
}
ONE_OUT = dict(INSIDE, lid_median=40.0)


def write_run(
    root: Path, name: str, best: dict, real: dict = INSIDE, flagged: bool = False
) -> None:
    d = root / "finished" / name
    (d / "gate").mkdir(parents=True)
    meta = {
        "metrics": [metric(1, 0.001), metric(250, -0.2), metric(500, 0.1)],
        "eval": [evaluation(1000, 30.0), evaluation(2000, 35.0, gap=0.01)],
        "timing": {"train_seconds": 100.0, "steps": 2000},
    }
    (d / "run_metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    (d / "gate" / "real.json").write_text(
        json.dumps(gate_report(real)), encoding="utf-8"
    )
    (d / "gate" / "best.json").write_text(
        json.dumps(gate_report(best)), encoding="utf-8"
    )
    (d / "gate" / "last.json").write_text(
        json.dumps(gate_report(best)), encoding="utf-8"
    )
    copy = {
        "holdout_share": 0.2,
        "best": {"share": 0.5 if flagged else 0.0, "flagged": flagged, "step": 2000},
        "last": {"share": 0.0, "flagged": False, "step": 2000},
    }
    (d / "copy_share.json").write_text(json.dumps(copy), encoding="utf-8")
    (d / "eda").mkdir()
    stats = [
        {"name": "real", "effective_rank": 247.42, "median_5nn_distance": 1.2049},
        {"name": "best", "effective_rank": 101.04, "median_5nn_distance": 1.0907},
    ]
    (d / "eda" / "summary.json").write_text(
        json.dumps({"stats": stats}), encoding="utf-8"
    )


def write_pilot(root: Path, name: str, passed: bool = True) -> None:
    d = root / "pilots" / name
    d.mkdir(parents=True)
    meta = {
        "metrics": [metric(250, -0.1)],
        "eval": [evaluation(1000, 20.0, entropy=True)],
        "timing": {"train_seconds": 10.0, "steps": 1000},
    }
    (d / "run_metadata.recovered.json").write_text(json.dumps(meta), encoding="utf-8")
    (d / "pilot.json").write_text(
        json.dumps({"pass": passed, "step": 3000}), encoding="utf-8"
    )


def write_preview(root: Path, name: str, evals: list[dict]) -> None:
    d = root / "cpu-preview" / name
    d.mkdir(parents=True)
    history = {
        "name": name,
        "note": "CPU",
        "as_of": "2026-12-23T17:00:00Z",
        "train_start": "2026-12-23T16:00:00Z",
        "train_end": None,
        "metrics": [metric(250, -0.1), metric(900, -0.2)],
        "eval": evals,
    }
    (d / "history.json").write_text(json.dumps(history), encoding="utf-8")


# ------------------------------------------------------------------ parsing


def test_parse_log_keeps_steps_and_evaluations_and_skips_the_rest() -> None:
    log = "\n".join(
        [
            "/data/sift_1m.npy: OK",
            "train start 2026-12-23T15:56:06Z",
            json.dumps(metric(1, -0.0005)),
            json.dumps(metric(250, -0.21)),
            json.dumps({"eval": evaluation(1000, 31.0)}),
            "UserWarning: something on stderr that reached stdout",
            json.dumps({"threshold": 0.01, "train_rows": 10}),
            '{"step": 500, "g_loss": 0.1, "wasser',
        ]
    )
    parsed = report.parse_log(log)
    assert [m["step"] for m in parsed["metrics"]] == [1, 250]
    assert [e["step"] for e in parsed["eval"]] == [1000]
    assert parsed["eval"][0]["gate_fake_lid_median"] == 31.0
    assert parsed["train_start"] == "2026-12-23T15:56:06Z"
    assert parsed["train_end"] is None


def test_parse_log_reads_the_end_time() -> None:
    parsed = report.parse_log("train start A\ntrain end B\n")
    assert (parsed["train_start"], parsed["train_end"]) == ("A", "B")


def test_parse_name_splits_arm_family_seed_and_pilot() -> None:
    assert report.parse_name("tt_nytimes_s42") == {
        "pilot": False,
        "arm": "tt",
        "family": "nytimes",
        "seed": 42,
    }
    assert report.parse_name("pilot_t_nytimes_s1") == {
        "pilot": True,
        "arm": "t",
        "family": "nytimes",
        "seed": 1,
    }
    with pytest.raises(ValueError):
        report.parse_name("x_nytimes_s42")


# ------------------------------------------------------------------ bands


@pytest.mark.parametrize(
    ("value", "lo", "hi", "expected"),
    [
        (53.0, 53.0, 58.0, "inside"),
        (58.0, 53.0, 58.0, "inside"),
        (52.9999, 53.0, 58.0, "below"),
        (58.0001, 53.0, 58.0, "above"),
        (0.0, None, 1.0, "inside"),
        (2.0, None, 1.0, "above"),
        (0.0, 1.0, None, "below"),
        (None, 53.0, 58.0, "not measured"),
    ],
)
def test_miss_direction_treats_bounds_as_inclusive(value, lo, hi, expected) -> None:
    assert report.miss_direction(value, lo, hi) == expected


def test_gate_values_carries_value_band_and_direction() -> None:
    rows = report.gate_values(gate_report(ONE_OUT))
    assert rows["lid_median"] == {
        "value": 40.0,
        "min": 53.0,
        "max": 58.0,
        "status": "fail",
        "where": "below",
    }
    assert rows["ivf_gini"]["where"] == "inside"
    assert rows["ivf_gini"]["status"] == "pass"


# ------------------------------------------------------------------ cells


def test_cell_status_says_what_we_hold(tmp_path: Path) -> None:
    write_run(tmp_path, "c_nytimes_s42", ONE_OUT)
    write_run(tmp_path, "c_sift_s42", INSIDE)
    write_run(tmp_path, "c_glove_s42", INSIDE, real=ONE_OUT)
    write_run(tmp_path, "t_sift_s42", INSIDE, flagged=True)
    write_pilot(tmp_path, "pilot_t_nytimes_s42")
    write_pilot(tmp_path, "pilot_tt_nytimes_s42", passed=False)
    write_preview(
        tmp_path, "t_glove_s42", [evaluation(1000, 20.0), evaluation(2000, 22.0)]
    )
    write_preview(tmp_path, "tt_glove_s42", [])
    (tmp_path / "text.json").write_text(
        json.dumps({"cell_notes": {"t_nytimes_s42": "queued"}}), encoding="utf-8"
    )
    res = report.load_results(tmp_path)

    assert report.cell_status(res, "c", "nytimes", 42) == "fails: 3 of 4 bands pass"
    assert report.cell_status(res, "c", "sift", 42) == "passes all 4 bands"
    assert (
        report.cell_status(res, "c", "glove", 42)
        == "measured, but real fails its own gate there, so no verdict"
    )
    assert (
        report.cell_status(res, "t", "sift", 42)
        == "passes all 4 bands, flagged for copying"
    )
    assert (
        report.cell_status(res, "t", "nytimes", 42)
        == "pilot passed at step 3,000; queued"
    )
    assert (
        report.cell_status(res, "tt", "nytimes", 42)
        == "pilot failed at step 3,000; not collected"
    )
    assert (
        report.cell_status(res, "t", "glove", 42)
        == "CPU preview, evaluated to step 2,000; not collected"
    )
    assert (
        report.cell_status(res, "tt", "glove", 42)
        == "CPU preview, evaluated to step 0; not collected"
    )
    assert report.cell_status(res, "tt", "sift", 42) == "not collected"


def test_family_series_draws_a_run_alone_and_otherwise_what_we_hold(
    tmp_path: Path,
) -> None:
    write_run(tmp_path, "c_nytimes_s42", ONE_OUT)
    write_preview(tmp_path, "c_nytimes_s42", [evaluation(1000, 20.0)])
    write_pilot(tmp_path, "pilot_t_nytimes_s42")
    write_preview(tmp_path, "t_nytimes_s42", [evaluation(1000, 21.0)])
    write_pilot(tmp_path, "pilot_tt_nytimes_s42")
    write_preview(tmp_path, "tt_nytimes_s42", [])
    series = report.family_series(report.load_results(tmp_path), "nytimes")
    assert [(s["arm"], s["kind"]) for s in series] == [
        ("c", "run"),
        ("t", "preview"),
        ("t", "pilot"),
        ("tt", "pilot"),
    ]
    assert series[1]["eval"][0]["gate_fake_lid_median"] == 21.0
    # An earlier run named in reference_runs.json is drawn after the arms, and
    # only for a family that has an arm to draw.
    refs = {
        "nytimes": [{"label": "v3 (admitted rung)", "eval": [evaluation(9000, 54.4)]}],
        "glove": [{"label": "v1", "eval": [evaluation(1000, 30.0)]}],
    }
    (tmp_path / "reference_runs.json").write_text(json.dumps(refs), encoding="utf-8")
    res = report.load_results(tmp_path)
    series = report.family_series(res, "nytimes")
    assert [(s["arm"], s["kind"], s["label"]) for s in series][-1] == (
        None,
        "reference",
        "v3 (admitted rung)",
    )
    assert len(series) == 5
    assert report.family_series(res, "glove") == []
    assert report.trajectory_figure("nytimes", series)
    assert report.family_series(report.load_results(tmp_path), "sift") == []


def test_critic_rows_count_negative_estimates_after_the_first_step(
    tmp_path: Path,
) -> None:
    write_run(tmp_path, "c_nytimes_s42", ONE_OUT)
    write_pilot(tmp_path, "pilot_tt_nytimes_s42")
    rows = {
        r[0] + "/" + r[1]: r for r in report.critic_rows(report.load_results(tmp_path))
    }
    # Step 1 is left out: the networks are untrained there. Of steps 250 and
    # 500 one estimate is negative; one of the two evaluations has a gap.
    assert rows["c_nytimes_s42/run"][2:] == [
        "500",
        "1 of 2",
        "0.200",
        "1 of 2",
        "no attention",
    ]
    assert rows["tt_nytimes_s42/pilot"][2:] == [
        "250",
        "1 of 1",
        "0.100",
        "0 of 1",
        "6.200 of 6.238",
    ]


def test_timing_rows_give_steps_per_second(tmp_path: Path) -> None:
    write_run(tmp_path, "c_nytimes_s42", ONE_OUT)
    write_preview(tmp_path, "t_glove_s42", [evaluation(1000, 20.0)])
    rows = {r[0]: r for r in report.timing_rows(report.load_results(tmp_path))}
    assert rows["c_nytimes_s42"][2:] == ["2,000", "0.03 h", "20.00"]
    # 900 steps logged, one hour after training started.
    assert rows["t_glove_s42"][2:] == [
        "900 at the last reading",
        "1.00 h to the last reading",
        "at least 0.25",
    ]


# ------------------------------------------------------------------ figures


def test_spread_labels_separates_labels_that_end_together() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    fig.canvas.draw()
    together = report.spread_labels(
        ax, [(5.0, 5.0, "a"), (5.0, 5.0, "b"), (5.0, 5.01, "c")], min_gap=10.0
    )
    placed = sorted(
        o + ax.transData.transform((5.0, y))[1] * 72.0 / fig.dpi
        for o, y in zip(together, (5.0, 5.0, 5.01))
    )
    assert placed[1] - placed[0] >= 10.0 - 1e-6
    assert placed[2] - placed[1] >= 10.0 - 1e-6
    apart = report.spread_labels(ax, [(1.0, 5.0, "a"), (9.0, 5.0, "b")], min_gap=10.0)
    assert apart == [0.0, 0.0]
    far_in_y = report.spread_labels(
        ax, [(5.0, 1.0, "a"), (5.0, 9.0, "b")], min_gap=10.0
    )
    assert far_in_y == [0.0, 0.0]
    plt.close(fig)


def test_render_writes_one_page_with_its_figures_inline(tmp_path: Path) -> None:
    write_run(tmp_path, "c_nytimes_s42", ONE_OUT)
    write_pilot(tmp_path, "pilot_t_nytimes_s42")
    write_preview(
        tmp_path, "t_sift_s42", [evaluation(1000, 12.0), evaluation(2000, 14.0)]
    )
    (tmp_path / "text.json").write_text(
        json.dumps(
            {
                "as_of": "Interim",
                "summary": ["First <b>paragraph</b>."],
                "missing": ["Eight runs."],
            }
        ),
        encoding="utf-8",
    )
    refs = {
        "nytimes": {
            "admitted rung": {
                "values": dict(INSIDE, ivf_gini="not stated"),
                "source": "gates",
            }
        }
    }
    (tmp_path / "references.json").write_text(json.dumps(refs), encoding="utf-8")
    out = tmp_path / "report.html"

    report.main(["render", "--results", str(tmp_path), "--out", str(out)])
    page = out.read_text(encoding="utf-8")

    assert "fails: 3 of 4 bands pass" in page
    assert "First <b>paragraph</b>." in page
    assert '40.00 <span class="fail">&#10007; below the band</span>' in page
    assert '1.2500 <span class="pass">&#10003; inside</span>' in page
    assert "not stated" in page
    # Statistics without a band, real beside the arm; a key the summary lacks
    # (the pairwise distance here) gets no row.
    assert "<td>Effective rank</td><td>247.4</td><td>101.0</td>" in page
    assert "<td>1.2049</td><td>1.0907</td>" in page
    assert "Median pairwise distance" not in page
    assert "<h2>SIFT</h2>" in page and "<h2>GloVe</h2>" not in page
    images = re.findall(r'src="data:image/png;base64,([^"]+)"', page)
    # NYTimes band figure and training figure, SIFT training figure, critic figure.
    assert len(images) == 4
    for b64 in images:
        assert base64.b64decode(b64)[:8] == b"\x89PNG\r\n\x1a\n"
    assert "http://" not in page and "https://" not in page


def test_history_command_writes_the_parsed_log(tmp_path: Path) -> None:
    log = tmp_path / "job.out"
    log.write_text(
        "train start T0\n"
        + json.dumps(metric(250, -0.2))
        + "\n"
        + json.dumps({"eval": evaluation(1000, 30.0)})
        + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "cpu-preview" / "t_sift_s42" / "history.json"
    report.main(
        [
            "history",
            "--log",
            str(log),
            "--name",
            "t_sift_s42",
            "--as-of",
            "T1",
            "--note",
            "CPU",
            "--out",
            str(out),
        ]
    )
    history = json.loads(out.read_text(encoding="utf-8"))
    assert (
        history["name"] == "t_sift_s42"
        and history["as_of"] == "T1"
        and history["note"] == "CPU"
    )
    assert history["train_start"] == "T0"
    assert [m["step"] for m in history["metrics"]] == [250]
    assert [e["step"] for e in history["eval"]] == [1000]
    with pytest.raises(ValueError):
        report.main(
            ["history", "--log", str(log), "--name", "bogus", "--out", str(out)]
        )


# ------------------------------------------------------------------ spectrum


def test_variance_spectrum_counts_the_directions_that_carry_variance() -> None:
    import numpy as np

    rng = np.random.default_rng(0)
    even = rng.standard_normal((4000, 8))
    ratio, rank = report.variance_spectrum(even)
    assert len(ratio) == 8
    assert ratio == sorted(ratio, reverse=True)
    assert sum(ratio) == pytest.approx(1.0)
    assert rank == pytest.approx(8.0, abs=0.05)
    # Two directions carry everything, and the rows sit far from the origin:
    # the mean must be removed, or it would count as a third direction.
    flat = np.zeros((4000, 8))
    flat[:, :2] = rng.standard_normal((4000, 2))
    _ratio, rank = report.variance_spectrum(flat + 100.0)
    assert rank == pytest.approx(2.0, abs=0.01)
    # One direction with nine times the variance of the other: entropy of
    # (0.9, 0.1), which is exp(0.3251) = 1.384.
    skew = np.zeros((20000, 2))
    skew[:, 0] = 3.0 * rng.standard_normal(20000)
    skew[:, 1] = rng.standard_normal(20000)
    _ratio, rank = report.variance_spectrum(skew)
    assert rank == pytest.approx(1.384, abs=0.02)


def test_spectrum_command_subsamples_and_render_draws_it(tmp_path: Path) -> None:
    import numpy as np

    rng = np.random.default_rng(1)
    np.save(tmp_path / "real.npy", rng.standard_normal((3000, 6)).astype(np.float32))
    low = np.zeros((500, 6), dtype=np.float32)
    low[:, :2] = rng.standard_normal((500, 2))
    np.save(tmp_path / "c.npy", low)
    out = tmp_path / "res" / "spectrum" / "nytimes.json"
    report.main([
        "spectrum", "--family", "nytimes", "--set", f"real={tmp_path / 'real.npy'}",
        "--set", f"c@step 5={tmp_path / 'c.npy'}", "--max-rows", "1000", "--out", str(out),
    ])  # fmt: skip
    spectrum = json.loads(out.read_text(encoding="utf-8"))
    real, arm = spectrum["sets"]
    assert (real["key"], real["rows"], real["note"]) == ("real", 1000, "")
    assert (arm["key"], arm["rows"], arm["note"]) == ("c", 500, "step 5")
    assert real["effective_rank"] == pytest.approx(6.0, abs=0.1)
    assert arm["effective_rank"] == pytest.approx(2.0, abs=0.05)
    assert report.spectrum_label(arm) == "arm C, step 5 (effective rank 2)"
    with pytest.raises(ValueError):
        report.main(
            [
                "spectrum",
                "--family",
                "nytimes",
                "--set",
                f"x={tmp_path / 'c.npy'}",
                "--out",
                str(out),
            ]
        )

    write_run(tmp_path / "res", "c_nytimes_s42", ONE_OUT)
    page_out = tmp_path / "report.html"
    report.main(["render", "--results", str(tmp_path / "res"), "--out", str(page_out)])
    page = page_out.read_text(encoding="utf-8")
    assert "variance held by the first principal directions" in page
    # Band figure, spectrum, training figure, critic figure.
    assert len(re.findall(r'src="data:image/png;base64,', page)) == 4


# ------------------------------------------------------------------ gate checks of a CPU run


def test_preview_gate_table_lists_each_measured_step(tmp_path: Path) -> None:
    write_preview(tmp_path, "t_nytimes_s42", [evaluation(1000, 30.0)])
    checks = [
        {
            "step": 1000,
            "real": dict(gate_report(INSIDE), effective_rank=247.42),
            "best": dict(gate_report(ONE_OUT), effective_rank=71.9),
        },
        {
            "step": 5000,
            "real": dict(gate_report(INSIDE), effective_rank=247.42),
            "best": dict(gate_report(INSIDE), effective_rank=200.0),
            "copy": {"share": 0.015, "holdout_share": 0.002, "flagged": True},
        },
        {
            "step": 10000,
            "selected": False,
            "real": dict(gate_report(INSIDE), effective_rank=247.42),
            "best": dict(gate_report(ONE_OUT), effective_rank=150.0),
        },
    ]
    (tmp_path / "cpu-preview" / "t_nytimes_s42" / "gate_checks.json").write_text(
        json.dumps(checks), encoding="utf-8"
    )
    write_preview(tmp_path, "t_sift_s42", [evaluation(1000, 12.0)])
    res = report.load_results(tmp_path)

    table = report.preview_gate_table(res, "nytimes")
    assert "<th>arm T, step</th>" in table
    assert "<td>band</td><td>53.00 to 58.00</td>" in table
    assert (
        "<td>real</td><td>55.00</td>" in table
        and "<td>passes</td><td>247.4</td>" in table
    )
    assert '<td>1,000</td><td>40.00 <span class="fail">&#10007;</span></td>' in table
    assert "<td>3 of 4</td><td>71.9</td><td>not measured</td>" in table
    assert '<td>5,000</td><td>55.00 <span class="pass">&#10003;</span></td>' in table
    assert (
        "<td>4 of 4</td><td>200.0</td><td>1.50% (held-out real 0.20%), flagged</td>"
        in table
    )
    # A checkpoint saved on the fixed interval that the trainer did not select.
    assert "<td>10,000 (not selected)</td><td>40.00 " in table
    assert "<td>1,000</td>" in table and "<td>1,000 (not selected)</td>" not in table
    clean = {"share": 0.0, "holdout_share": 0.0, "flagged": False}
    assert report.copy_cell(clean) == "0.00% (held-out real 0.00%)"
    # A run with no check, and a family with no run, give no table.
    assert report.preview_gate_table(res, "sift") == ""
    assert report.preview_gate_table(res, "glove") == ""


# ------------------------------------------------------------------ seeds and rounds


def test_run_label_and_order_tell_the_seeds_apart() -> None:
    assert report.run_label("c_sift_s42") == "arm C"
    assert report.run_label("tt_glove_s1") == "arm TT, seed 1"
    names = ["tt_sift_s42", "c_sift_s1", "t_sift_s42", "c_sift_s42"]
    assert sorted(names, key=report.run_order) == [
        "c_sift_s42",
        "c_sift_s1",
        "t_sift_s42",
        "tt_sift_s42",
    ]


def test_admission_needs_both_seeds(tmp_path: Path) -> None:
    """The reading fixed before the runs: admitted means all bands at seeds 42
    and 1; a pass at one seed is seed-dependent; a flagged run does not count."""
    write_run(tmp_path, "c_sift_s42", INSIDE)
    write_run(tmp_path, "c_sift_s1", INSIDE)
    write_run(tmp_path, "c_glove_s42", INSIDE)
    write_run(tmp_path, "c_glove_s1", ONE_OUT)
    write_run(tmp_path, "t_glove_s42", ONE_OUT)
    write_run(tmp_path, "t_sift_s42", INSIDE)
    write_run(tmp_path, "tt_sift_s42", INSIDE)
    write_run(tmp_path, "tt_sift_s1", INSIDE, flagged=True)
    write_run(tmp_path, "tt_glove_s42", INSIDE, real=ONE_OUT)
    write_run(tmp_path, "tt_glove_s1", INSIDE)
    notes = {"cell_notes": {"t_sift_s1": "queued"}}
    (tmp_path / "text.json").write_text(json.dumps(notes), encoding="utf-8")
    res = report.load_results(tmp_path)

    assert report.passes(res, "c", "sift", 42) is True
    assert report.passes(res, "c", "glove", 1) is False
    assert report.passes(res, "tt", "sift", 1) is False  # flagged for copying
    assert report.passes(res, "tt", "glove", 42) is False  # real fails there
    assert report.passes(res, "c", "nytimes", 42) is None

    assert report.admission(res, "c", "sift") == "admitted"
    assert report.admission(res, "c", "glove") == "seed-dependent: passes at one seed"
    assert report.admission(res, "t", "glove") == "not admitted"  # seed 42 settles it
    assert report.admission(res, "t", "sift") is None  # seed 1 still to come
    assert report.admission(res, "tt", "sift") == "seed-dependent: passes at one seed"
    assert report.admission(res, "c", "nytimes") is None

    assert report.cell_summary(res, "c", "sift") == (
        "seed 42: passes all 4 bands<br>seed 1: passes all 4 bands<br><b>admitted</b>"
    )
    assert report.cell_summary(res, "t", "sift") == (
        "seed 42: passes all 4 bands<br>seed 1: queued"
    )
    # A cell with nothing at seed 1 keeps its one line.
    assert report.cell_summary(res, "t", "glove") == "fails: 3 of 4 bands pass"
    table = report.verdict_table(
        "sift", {n: res["runs"][n] for n in ("c_sift_s42", "c_sift_s1")}, {}
    )
    assert "<th>arm C, selected (step 2,000)</th>" in table
    assert "<th>arm C, seed 1, selected (step 2,000)</th>" in table


def test_round_2_is_shown_beside_round_1(tmp_path: Path) -> None:
    write_run(tmp_path, "t_nytimes_s42", ONE_OUT)
    write_run(tmp_path / "round2", "t_nytimes_s42", INSIDE)
    write_pilot(tmp_path / "round2", "pilot_t_nytimes_s42")
    text = {
        "family_notes": {"nytimes": ["Round one note."]},
        "round2": {
            "grid_intro": ["Round two intro."],
            "family_notes": {"nytimes": ["Round two note."]},
            "trajectory_caption": "Measured at the gate's conditions.",
        },
    }
    (tmp_path / "text.json").write_text(json.dumps(text), encoding="utf-8")
    refs = {"nytimes": {"admitted rung": {"values": INSIDE, "source": "gates"}}}
    (tmp_path / "references.json").write_text(json.dumps(refs), encoding="utf-8")
    out = tmp_path / "report.html"
    report.main(["render", "--results", str(tmp_path), "--out", str(out)])
    page = out.read_text(encoding="utf-8")

    res = report.load_results(tmp_path)
    assert report.cell_status(res, "t", "nytimes", 42) == "fails: 3 of 4 bands pass"
    assert report.cell_status(res["round2"], "t", "nytimes", 42) == "passes all 4 bands"
    # Both grids, in order, and each round's own prose and sections.
    assert page.index("<h3>Round 1</h3>") < page.index("fails: 3 of 4 bands pass")
    assert page.index("fails: 3 of 4 bands pass") < page.index("<h3>Round 2</h3>")
    assert page.index("<h3>Round 2</h3>") < page.index("Round two intro.")
    assert page.index("Round two intro.") < page.index("passes all 4 bands")
    assert page.index("Round one note.") < page.index("<h3>Gate verdicts</h3>")
    assert page.index("<h3>Gate verdicts</h3>") < page.index("Round two note.")
    assert page.index("Round two note.") < page.index("<h3>Round 2: Gate verdicts</h3>")
    assert "Measured at the gate&#x27;s conditions." in page
    assert "admitted rung" in page.split("<h3>Round 2: Gate verdicts</h3>")[1]
    # Round 2's run and pilot in the critic table, and its run in the timing table.
    assert page.count("<td>round 2: t_nytimes_s42</td><td>run</td>") == 1
    assert page.count("<td>round 2: t_nytimes_s42</td><td>pilot</td>") == 1
    assert page.count("<td>round 2: t_nytimes_s42</td><td>GPU run</td>") == 1
    # Per round: band figure, training figure, critic figure.
    assert len(re.findall(r'src="data:image/png;base64,', page)) == 6


def test_one_round_alone_has_no_round_headings(tmp_path: Path) -> None:
    write_run(tmp_path, "c_sift_s42", INSIDE)
    out = tmp_path / "report.html"
    report.main(["render", "--results", str(tmp_path), "--out", str(out)])
    page = out.read_text(encoding="utf-8")
    assert "Round 1" not in page and "Round 2" not in page
    assert "<h2>The nine cells</h2>" in page


# ------------------------------------------------------------------ round 3 and the loss


def test_gate_loss_is_the_mean_absolute_log_ratio() -> None:
    """Catches a signed mean (the two misses would cancel), a sum in place of
    the mean, and a missing or non-positive value read as a loss."""

    def gate(lid, contrast, hub, gini):
        values = dict(
            zip([k for k, _t, _f in report.STATS], (lid, contrast, hub, gini))
        )
        band = {"min": 0.0, "max": 100.0}
        rows = [
            {"statistic": k, "value": v, "band": band, "status": "pass"}
            for k, v in values.items()
        ]
        return {"statistics": rows}

    real = gate(10.0, 2.0, 4.0, 0.5)
    run = {"gate": {"real": real, "best": gate(20.0, 1.0, 4.0, 0.5), "last": real}}
    assert report.gate_loss(run, "best") == pytest.approx(100 * math.log(2) / 2)
    assert report.gate_loss(run, "last") == 0.0
    run["gate"]["last"] = gate(10.0, 2.0, -0.1, 0.5)
    assert report.gate_loss(run, "last") is None
    run["gate"]["last"] = gate(10.0, 2.0, None, 0.5)
    assert report.gate_loss(run, "last") is None
    del run["gate"]["last"]
    assert report.gate_loss(run, "last") is None


def test_three_rounds_are_shown_and_ranked_together(tmp_path: Path) -> None:
    """Catches a round left out of a section, and a ranking that is not sorted
    or that mixes up the rounds."""
    write_run(tmp_path, "t_sift_s42", ONE_OUT)
    write_run(tmp_path / "round2", "t_sift_s42", ONE_OUT)
    write_run(tmp_path / "round3", "t_sift_s42", INSIDE)
    write_pilot(tmp_path / "round3", "pilot_t_nytimes_s42")
    text = {
        "ranking_notes": ["How to read the loss."],
        "round3": {
            "grid_intro": ["Round three intro."],
            "family_notes": {"sift": ["Round three note."]},
        },
    }
    (tmp_path / "text.json").write_text(json.dumps(text), encoding="utf-8")
    out = tmp_path / "report.html"
    report.main(["render", "--results", str(tmp_path), "--out", str(out)])
    page = out.read_text(encoding="utf-8")
    assert page.index("<h3>Round 2</h3>") < page.index("<h3>Round 3</h3>")
    assert page.index("<h3>Round 3</h3>") < page.index("Round three intro.")
    assert page.index("Round three note.") < page.index(
        "<h3>Round 3: Gate verdicts</h3>"
    )
    assert page.count("<td>round 3: t_sift_s42</td><td>run</td>") == 1
    assert page.count("<td>round 3: t_nytimes_s42</td><td>pilot</td>") == 1
    assert page.count("<td>round 3: t_sift_s42</td><td>GPU run</td>") == 1
    ranking = page.split("<h2>Ranking by loss</h2>")[1].split("<h2>")[0]
    assert "How to read the loss." in ranking
    first_row = ranking.split("<tbody>")[1].split("</tr>")[0]
    assert "<td>arm T</td><td>3</td>" in first_row
    rows = report.ranking_rows(report.load_results(tmp_path), "sift")
    assert [r[1] for r in rows] == ["3", "1", "2"]
    assert report.ranking_rows(report.load_results(tmp_path), "glove") == []
