"""The pilot's four criteria. Each test breaks one criterion in an otherwise
passing record and checks that it, and only it, fails: a pilot must never
pass by default."""

import copy
import json

import pytest

from src.eval.pilot_check import main, pilot_verdict

STEP = 3000
GIB = 1024**3
MIB = 1024**2


def record():
    return {
        "metrics": [
            {"step": s, "g_loss": -0.1, "d_loss": -0.2, "gp": 0.003, "wasserstein": 0.2}
            for s in (1, *range(250, STEP + 1, 250))
        ],
        "eval": [
            {
                "step": s,
                "selection_score": 0.4,
                "gate_fake_lid_median": 30.0,
                "gate_real_lid_median": 56.0,
            }
            for s in (1000, 2000, 3000)
        ],
        "timing": {"train_seconds": 600.0, "steps": 3000},
        "gpu_peak": {
            "max_memory_allocated_bytes": 2 * GIB,
            "max_memory_reserved_bytes": 3 * GIB,
        },
    }


def failed(verdict):
    return [c["name"] for c in verdict["criteria"] if not c["pass"]]


def test_a_healthy_record_passes():
    verdict = pilot_verdict(record(), STEP)
    assert verdict["pass"] is True
    assert failed(verdict) == []
    assert [c["name"] for c in verdict["criteria"]] == [
        "losses_finite",
        "selection_finite",
        "lid_at_least_a_quarter",
        "memory_below_limit",
    ]
    assert verdict["steps_per_second"] == pytest.approx(5.0)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), None])
def test_a_non_finite_loss_fails(value):
    """Catches a check that only looks at the last entry, or skips None."""
    meta = record()
    meta["metrics"][4]["d_loss"] = value
    verdict = pilot_verdict(meta, STEP)
    assert verdict["pass"] is False and failed(verdict) == ["losses_finite"]


def test_a_log_that_stops_early_fails():
    """Catches a truncated log passing because what it holds is finite."""
    meta = record()
    meta["metrics"] = [m for m in meta["metrics"] if m["step"] <= 2750]
    assert failed(pilot_verdict(meta, STEP)) == ["losses_finite"]
    meta["metrics"] = []
    assert failed(pilot_verdict(meta, STEP)) == ["losses_finite"]


def test_a_bad_loss_after_the_pilot_step_is_not_this_pilots_business():
    """Catches the step bound being ignored."""
    meta = record()
    meta["metrics"].append({"step": STEP + 250, "g_loss": float("nan")})
    assert pilot_verdict(meta, STEP)["pass"] is True


def test_no_evaluation_at_the_step_fails_both_eval_criteria():
    """Catches reading the last evaluation instead of the one at the step."""
    meta = record()
    meta["eval"] = [e for e in meta["eval"] if e["step"] != STEP]
    assert failed(pilot_verdict(meta, STEP)) == [
        "selection_finite",
        "lid_at_least_a_quarter",
    ]


@pytest.mark.parametrize("score", [float("inf"), float("nan"), None])
def test_a_non_finite_selection_score_fails(score):
    meta = record()
    meta["eval"][-1]["selection_score"] = score
    assert failed(pilot_verdict(meta, STEP)) == ["selection_finite"]


def test_the_evaluation_read_is_the_one_at_the_step():
    """Catches the first evaluation being read: only the last one is bad here."""
    meta = record()
    meta["eval"][0]["selection_score"] = float("inf")
    assert pilot_verdict(meta, STEP)["pass"] is True


def test_lid_boundary_is_a_quarter_inclusive():
    """Catches > for >=, and the fake and real sides swapped."""
    meta = record()
    meta["eval"][-1]["gate_fake_lid_median"] = 14.0  # exactly a quarter of 56
    assert pilot_verdict(meta, STEP)["pass"] is True
    meta["eval"][-1]["gate_fake_lid_median"] = 13.99
    assert failed(pilot_verdict(meta, STEP)) == ["lid_at_least_a_quarter"]
    meta["eval"][-1]["gate_fake_lid_median"] = 300.0  # far above real still passes
    assert pilot_verdict(meta, STEP)["pass"] is True


@pytest.mark.parametrize("key", ["gate_fake_lid_median", "gate_real_lid_median"])
@pytest.mark.parametrize("value", [None, float("nan")])
def test_a_missing_lid_fails(key, value):
    meta = record()
    meta["eval"][-1][key] = value
    assert failed(pilot_verdict(meta, STEP)) == ["lid_at_least_a_quarter"]


def test_memory_limit_is_exclusive_and_counts_the_context():
    """Catches <= for <, and the context allowance left out."""
    meta = record()
    meta["gpu_peak"]["max_memory_reserved_bytes"] = 8 * GIB - 512 * MIB
    assert failed(pilot_verdict(meta, STEP)) == ["memory_below_limit"]
    meta["gpu_peak"]["max_memory_reserved_bytes"] = 8 * GIB - 512 * MIB - 1
    assert pilot_verdict(meta, STEP)["pass"] is True


def test_a_run_without_a_gpu_peak_fails():
    """Catches a CPU run passing the memory criterion by default."""
    meta = record()
    meta["gpu_peak"] = None
    assert failed(pilot_verdict(meta, STEP)) == ["memory_below_limit"]
    del meta["gpu_peak"]
    assert failed(pilot_verdict(meta, STEP)) == ["memory_below_limit"]


def test_cli_writes_the_verdict_and_exits_by_it(tmp_path):
    """Catches an exit code that does not follow the verdict: the job script
    and the grid runs both read it."""
    good = record()
    (tmp_path / "run_metadata.json").write_text(json.dumps(good))
    out = tmp_path / "pilot.json"
    with pytest.raises(SystemExit) as exit_info:
        main(["--run-dir", str(tmp_path), "--step", str(STEP), "--output", str(out)])
    assert exit_info.value.code == 0
    assert json.loads(out.read_text())["pass"] is True

    bad = copy.deepcopy(good)
    bad["eval"][-1]["gate_fake_lid_median"] = 5.0
    # json.dumps writes NaN and Infinity as the trainer's json.dump does.
    bad["metrics"][0]["gp"] = float("nan")
    (tmp_path / "run_metadata.json").write_text(json.dumps(bad))
    with pytest.raises(SystemExit) as exit_info:
        main(["--run-dir", str(tmp_path), "--step", str(STEP), "--output", str(out)])
    assert exit_info.value.code == 1
    verdict = json.loads(out.read_text())
    assert verdict["pass"] is False
    assert failed(verdict) == ["losses_finite", "lid_at_least_a_quarter"]
