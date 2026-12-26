"""The pilot's four criteria. Each test breaks one criterion in an otherwise
passing record and checks that it, and only it, fails: a pilot must never
pass by default."""

import copy
import json
from pathlib import Path

import pytest
import yaml

from src.eval.pilot_check import (
    config_fingerprint,
    main,
    pilot_covers,
    pilot_verdict,
)

GENERIC = Path(__file__).resolve().parent.parent / "configs" / "generic"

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


def load(name):
    return yaml.safe_load((GENERIC / f"{name}.yaml").read_text())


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
        "critic_bounded",
    ]
    assert verdict["steps_per_second"] == pytest.approx(5.0)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), None])
def test_a_non_finite_loss_fails(value):
    """Catches a check that only looks at the last entry, or skips None."""
    meta = record()
    meta["metrics"][4]["d_loss"] = value
    verdict = pilot_verdict(meta, STEP)
    assert verdict["pass"] is False and failed(verdict) == ["losses_finite"]


def test_a_runaway_critic_fails_while_every_loss_is_finite():
    """Catches the failure the first four criteria miss: on 2026-12-21 the
    set-transformer critic's estimate reached 211,201 by step 300 with every
    loss finite and the generated LID near real."""
    meta = record()
    meta["metrics"][3]["wasserstein"] = 211201.45
    verdict = pilot_verdict(meta, STEP)
    assert verdict["pass"] is False and failed(verdict) == ["critic_bounded"]
    meta["metrics"][3]["wasserstein"] = -11.0  # the bound is on the magnitude
    assert failed(pilot_verdict(meta, STEP)) == ["critic_bounded"]


def test_critic_bound_is_inclusive_and_reads_every_entry():
    """Catches < for <=, and a check of the last entry only."""
    meta = record()
    meta["metrics"][0]["wasserstein"] = 10.0
    assert pilot_verdict(meta, STEP)["pass"] is True
    meta["metrics"][0]["wasserstein"] = 10.01
    assert failed(pilot_verdict(meta, STEP)) == ["critic_bounded"]
    assert pilot_verdict(meta, STEP, wasserstein_bound=20.0)["pass"] is True


def test_a_log_without_the_estimate_fails_the_critic_criterion():
    """Catches a missing key passing by default."""
    meta = record()
    del meta["metrics"][2]["wasserstein"]
    assert failed(pilot_verdict(meta, STEP)) == ["critic_bounded"]
    meta["metrics"] = []
    assert failed(pilot_verdict(meta, STEP)) == ["losses_finite", "critic_bounded"]


def test_a_log_that_stops_early_fails():
    """Catches a truncated log passing because what it holds is finite."""
    meta = record()
    meta["metrics"] = [m for m in meta["metrics"] if m["step"] <= 2750]
    assert failed(pilot_verdict(meta, STEP)) == ["losses_finite"]
    meta["metrics"] = []
    assert failed(pilot_verdict(meta, STEP)) == ["losses_finite", "critic_bounded"]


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
    config = load("pilot_tt_nytimes_s42")
    (tmp_path / "run_config.yaml").write_text(yaml.safe_dump(config))
    out = tmp_path / "pilot.json"
    with pytest.raises(SystemExit) as exit_info:
        main(["--run-dir", str(tmp_path), "--step", str(STEP), "--output", str(out)])
    assert exit_info.value.code == 0
    written = json.loads(out.read_text())
    assert written["pass"] is True
    assert written["fingerprint"] == config_fingerprint(load("tt_sift_s42"))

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


def test_fingerprint_is_shared_by_an_arm_and_separates_the_arms():
    """Catches a fingerprint that takes in the family, the seed or the run
    length (no pilot could then cover a grid run), and one that leaves the
    model out (any pilot would cover any arm)."""
    pilot_t = config_fingerprint(load("pilot_t_nytimes_s42"))
    for name in ("t_sift_s42", "t_glove_s1", "t_nytimes_s42"):
        assert config_fingerprint(load(name)) == pilot_t, name
    pilot_tt = config_fingerprint(load("pilot_tt_nytimes_s42"))
    assert config_fingerprint(load("tt_sift_s1")) == pilot_tt
    assert len({pilot_t, pilot_tt, config_fingerprint(load("c_sift_s42"))}) == 3


@pytest.mark.parametrize(
    "block,key,value",
    [
        ("model", "transformer_depth", 3),
        ("model", "critic_depth", 2),
        ("model", "critic_hidden_dims", [512, 256]),
        ("training", "lr_g", 2.0e-4),
        ("training", "lambda_gp", 10.0),
        ("training", "batch_size", 256),
    ],
)
def test_fingerprint_changes_with_the_model_and_the_training(block, key, value):
    """Catches a changed size or learning rate still being covered by the
    pilot that ran before the change."""
    config = load("tt_nytimes_s42")
    before = config_fingerprint(config)
    assert config[block][key] != value
    config[block][key] = value
    assert config_fingerprint(config) != before


def test_round_2_pilot_covers_its_arm_on_every_family_and_round_1_does_not():
    """The gate reference names a different file per family, as the data block
    does, so it counts by its presence. Catches: a fingerprint that takes in
    the path (the NYTimes pilot would cover no SIFT or GloVe run of round 2),
    and one that ignores the key (a round-1 pilot would cover round 2, whose
    evaluations measure other rows)."""
    r2 = GENERIC.parent / "generic-r2"

    def load2(name):
        return yaml.safe_load((r2 / f"{name}.yaml").read_text())

    for arm in ("t", "tt"):
        pilot = config_fingerprint(load2(f"pilot_{arm}_nytimes_s42"))
        paths = set()
        for name in (f"{arm}_nytimes_s42", f"{arm}_sift_s42", f"{arm}_glove_s1"):
            config = load2(name)
            paths.add(config["training"]["gate_reference_path"])
            assert config_fingerprint(config) == pilot, name
        assert len(paths) == 3
        assert pilot != config_fingerprint(load(f"pilot_{arm}_nytimes_s42"))
        assert pilot != config_fingerprint(load(f"{arm}_nytimes_s42"))


def test_pilot_covers():
    """Catches a pass that is not the JSON true, a missing fingerprint and a
    stale one each being read as cover."""
    config = load("t_glove_s42")
    fp = config_fingerprint(config)
    assert pilot_covers({"pass": True, "fingerprint": fp}, config)[0] is True
    assert pilot_covers({"pass": False, "fingerprint": fp}, config)[0] is False
    assert pilot_covers({"pass": "true", "fingerprint": fp}, config)[0] is False
    assert pilot_covers({"pass": 1, "fingerprint": fp}, config)[0] is False
    assert pilot_covers({"pass": True}, config)[0] is False
    assert pilot_covers({"pass": True, "fingerprint": None}, config)[0] is False
    stale = config_fingerprint(load("tt_glove_s42"))
    assert pilot_covers({"pass": True, "fingerprint": stale}, config)[0] is False
    assert pilot_covers([], config)[0] is False
    assert pilot_covers(None, config)[0] is False


def test_require_mode_exits_by_the_cover(tmp_path):
    """Catches the job script's check passing on an unreadable or stale file."""
    config_path = str(GENERIC / "t_sift_s42.yaml")
    verdict_path = tmp_path / "pilot.json"

    def code():
        with pytest.raises(SystemExit) as exit_info:
            main(["--require", str(verdict_path), "--config", config_path])
        return exit_info.value.code

    assert code() == 1  # no file
    verdict_path.write_text("not json")
    assert code() == 1
    fp = config_fingerprint(load("pilot_t_nytimes_s42"))
    verdict_path.write_text(json.dumps({"pass": True, "fingerprint": fp}))
    assert code() == 0
    verdict_path.write_text(json.dumps({"pass": False, "fingerprint": fp}))
    assert code() == 1


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--run-dir", "x"],
        ["--require", "x"],
        ["--run-dir", "x", "--step", "1", "--require", "y", "--config", "z"],
        ["--require", "y", "--config", "z", "--output", "o"],
    ],
)
def test_cli_takes_one_mode_at_a_time(argv):
    """Catches a half-given mode judging or checking with a missing argument."""
    with pytest.raises(SystemExit) as exit_info:
        main(argv)
    assert exit_info.value.code == 2


def test_round_3_pilot_covers_arm_t_and_round_2_does_not():
    """Catches round 3's arm T starting on the pilot of the old learning rate,
    and a round-3 pilot that leaves one family uncovered."""

    def load_round(directory, name):
        return yaml.safe_load((GENERIC.parent / directory / f"{name}.yaml").read_text())

    pilot = config_fingerprint(load_round("generic-r3", "pilot_t_nytimes_s42"))
    old = config_fingerprint(load_round("generic-r2", "pilot_t_nytimes_s42"))
    assert pilot != old
    for name in ("t_nytimes_s42", "t_sift_s42", "t_glove_s42"):
        assert config_fingerprint(load_round("generic-r3", name)) == pilot, name
