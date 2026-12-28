"""The generic-generator job script.

Each job holds the card for hours, so the checks that decide whether it may
start are run here, by executing the script and reading its exit code. They
come before the corpus hash check, so they need no data: with an empty data
directory a run that passes them stops at the hash check instead.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from src.eval.pilot_check import config_fingerprint

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "generic_job.sh"
HASHES = {
    "sift_1m.npy": "4921953796bc066d3a4be1c6b26e32a27b8931080f21afe30824a63e65cb768d",
    "glove_250k.npy": "98aa691a5b6df501ffa9e07b72ccc97e59db8cfe436c345347bb1604894c19d4",
    "nytimes_250k.npy": "ba8e8d512cc465e983661cbbabba64ead8251c3f313de86c3b1c3abe56c03428",
    "nytimes_250k_l2_clean.npy": "edcff7ab374bc345b2340ee5cd3f1186a3c48d6502b69dde59e336c34e354809",
}
# Exit codes that mean one of the script's own early checks stopped the run.
EARLY = {2, 4, 5, 6, 7}


def run(name, tmp_path, allow_cpu=True, **env):
    """Run the script from the repo root with an empty data directory."""
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "keep").mkdir(exist_ok=True)
    full_env = {
        **os.environ,
        "WGAN_PYTHON": sys.executable,
        "GENERIC_DATA_DIR": str(tmp_path / "data"),
        "GENERIC_KEEP_ROOT": str(tmp_path / "keep"),
        "GENERIC_ALLOW_CPU": "1" if allow_cpu else "0",
        **env,
    }
    return subprocess.run(
        ["bash", str(SCRIPT), name],
        cwd=ROOT,
        env=full_env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def fingerprint(name):
    config = yaml.safe_load((ROOT / "configs" / "generic" / f"{name}.yaml").read_text())
    return config_fingerprint(config)


def write_pilot(tmp_path, arm, verdict):
    pilot_dir = tmp_path / "keep" / f"pilot_{arm}_nytimes_s42"
    pilot_dir.mkdir(parents=True, exist_ok=True)
    text = verdict if isinstance(verdict, str) else json.dumps(verdict)
    (pilot_dir / "pilot.json").write_text(text)


def stops_at_the_hash_check(result, file_name):
    return (
        result.returncode not in EARLY
        and result.returncode != 0
        and file_name in result.stderr
    )


@pytest.mark.parametrize(
    "name",
    [
        "x_sift_s42",
        "t_mnist_s42",
        "t_sift",
        "t_sift_s42.yaml",
        "c_sift_s7",
        "pilot_c_sift_s42",
    ],
)
def test_unknown_name_exits_2(tmp_path, name):
    """Catches a typo training something else: a name must match the pattern
    and have a config file (seed 7 and a pilot of arm c have none)."""
    result = run(name, tmp_path)
    assert result.returncode == 2, result.stderr
    assert "unknown run" in result.stderr


def test_existing_results_exit_5(tmp_path):
    """Catches a finished run being written over by a resubmitted job."""
    (tmp_path / "keep" / "c_sift_s42").mkdir(parents=True)
    result = run("c_sift_s42", tmp_path)
    assert result.returncode == 5, result.stderr


@pytest.mark.parametrize("name,arm", [("t_sift_s42", "t"), ("tt_glove_s1", "tt")])
def test_transformer_arms_need_a_passed_pilot(tmp_path, name, arm):
    """Catches the requirement being dropped, and a text match on
    '"pass": true', which a failed verdict contains for each criterion that held."""
    assert run(name, tmp_path).returncode == 4

    failed = {
        "pass": False,
        "criteria": [{"pass": True}],
        "fingerprint": fingerprint(name),
    }
    write_pilot(tmp_path, arm, failed)
    result = run(name, tmp_path)
    assert result.returncode == 4, result.stderr
    assert f"pilot_{arm}_nytimes_s42" in result.stderr


@pytest.mark.parametrize("value", ['"true"', "1", "null"])
def test_a_truthy_pass_is_not_a_pass(tmp_path, value):
    """Catches a truthy value read as a pass: only the JSON `true` is one."""
    fp = fingerprint("t_sift_s42")
    write_pilot(tmp_path, "t", f'{{"pass": {value}, "fingerprint": "{fp}"}}')
    assert run("t_sift_s42", tmp_path).returncode == 4


@pytest.mark.parametrize("text", ["[]", "not json", ""])
def test_an_unreadable_pilot_verdict_is_not_a_pass(tmp_path, text):
    write_pilot(tmp_path, "t", text)
    assert run("t_sift_s42", tmp_path).returncode == 4


def test_a_pilot_of_other_settings_is_not_a_pass(tmp_path):
    """Catches a stale verdict starting a model that was never piloted: a
    pass counts only with the fingerprint of this config's model and
    training blocks."""
    write_pilot(tmp_path, "t", {"pass": True})
    assert run("t_sift_s42", tmp_path).returncode == 4
    write_pilot(
        tmp_path, "t", {"pass": True, "fingerprint": fingerprint("tt_sift_s42")}
    )
    result = run("t_sift_s42", tmp_path)
    assert result.returncode == 4
    assert "run the pilot again" in result.stderr


@pytest.mark.parametrize(
    "name,arm,file_name",
    [("t_sift_s42", "t", "sift_1m.npy"), ("tt_nytimes_s42", "tt", "nytimes_250k.npy")],
)
def test_a_passed_pilot_lets_the_run_reach_the_hash_check(
    tmp_path, name, arm, file_name
):
    """Catches a pilot check that blocks whatever the verdict says, and one
    arm's pilot standing in for the other's. The verdict is the pilot
    config's own, as the pilot job writes it."""
    other = "tt" if arm == "t" else "t"
    other_pilot = fingerprint(f"pilot_{other}_nytimes_s42")
    write_pilot(tmp_path, other, {"pass": True, "fingerprint": other_pilot})
    assert run(name, tmp_path).returncode == 4
    own_pilot = fingerprint(f"pilot_{arm}_nytimes_s42")
    write_pilot(tmp_path, arm, {"pass": True, "fingerprint": own_pilot})
    assert stops_at_the_hash_check(run(name, tmp_path), file_name)


@pytest.mark.parametrize(
    "name,file_name",
    [
        ("c_sift_s42", "sift_1m.npy"),
        ("c_glove_s1", "glove_250k.npy"),
        ("pilot_t_nytimes_s42", "nytimes_250k.npy"),
        ("pilot_tt_nytimes_s42", "nytimes_250k.npy"),
    ],
)
def test_control_arm_and_pilots_need_no_pilot(tmp_path, name, file_name):
    """Catches arm c, or a pilot itself, blocked on a pilot it does not need."""
    assert stops_at_the_hash_check(run(name, tmp_path), file_name)


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without CUDA")
def test_cpu_is_refused_without_the_override(tmp_path):
    """Catches a 100,000-step run starting on the CPU under device: auto."""
    result = run("c_sift_s42", tmp_path, allow_cpu=False)
    assert result.returncode == 6, result.stderr


def test_measure_only_needs_a_finished_run(tmp_path):
    """Catches measure-only training after all, or measuring nothing: it
    exits 7 with no run, and for a pilot, which has no measurement."""
    assert run("tt_sift_s42", tmp_path, GENERIC_MEASURE_ONLY="1").returncode == 7
    (tmp_path / "keep" / "tt_sift_s42").mkdir(parents=True)
    assert run("tt_sift_s42", tmp_path, GENERIC_MEASURE_ONLY="1").returncode == 7
    pilot = tmp_path / "keep" / "pilot_t_nytimes_s42"
    pilot.mkdir(parents=True)
    (pilot / "run_config.yaml").write_text("seed: 42\n")
    assert (
        run("pilot_t_nytimes_s42", tmp_path, GENERIC_MEASURE_ONLY="1").returncode == 7
    )


def test_measure_only_skips_the_start_checks_and_the_training(tmp_path):
    """Catches measure-only refusing the very directory it is meant to read
    (exit 5), asking a finished run for a pilot (exit 4), or training again."""
    run_dir = tmp_path / "keep" / "tt_sift_s42"
    run_dir.mkdir(parents=True)
    (run_dir / "run_config.yaml").write_text("seed: 42\n")
    result = run("tt_sift_s42", tmp_path, allow_cpu=False, GENERIC_MEASURE_ONLY="1")
    assert stops_at_the_hash_check(result, "sift_1m.npy")
    code = SCRIPT.read_text()
    train = code.index('"$P" -m src.train.train_wgan_gp')
    assert 'if [ "$MEASURE_ONLY" != 1 ]; then' in code[train - 120 : train]


def test_a_wrong_corpus_stops_the_run_before_training(tmp_path):
    """Catches a lost hash check: a file of the right name and the wrong
    bytes must stop the job, and nothing may be linked or trained."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "glove_250k.npy").write_bytes(b"not the corpus")
    result = run("c_glove_s42", tmp_path)
    assert result.returncode == 1
    assert "FAILED" in result.stdout + result.stderr
    assert "train start" not in result.stdout
    assert not (tmp_path / "keep" / "c_glove_s42").exists()
    link = ROOT / "data" / "glove_250k.npy"
    assert not (link.is_symlink() and str(tmp_path) in os.readlink(link))


def test_script_text():
    """Catches a lost or swapped hash, a flag that breaks the card lock, and
    a label that is sampled but never checked against the gate."""
    assert subprocess.run(["bash", "-n", str(SCRIPT)]).returncode == 0
    text = SCRIPT.read_text()
    for file_name, sha in HASHES.items():
        lines = [line for line in text.splitlines() if sha in line]
        assert len(lines) == 1 and file_name in lines[0], file_name
    code = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("#")
    )
    assert "--vram-mb" not in code
    assert 'LABELS="real best last"' in code
    assert "for label in $LABELS; do" in code
    assert '--stats-name "$label"' in code
    assert "--ann-max-rows 20000 --ann-k 100 --ann-hub-k 10 --ivf-seeds 20" in code
    assert code.index("sha256sum -c -") < code.index("src.train.train_wgan_gp")
