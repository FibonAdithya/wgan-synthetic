"""Tests for scripts/ranking_transfer_job.sh: it refuses bad inputs before any work."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "ranking_transfer_job.sh"
MANIFEST = REPO / "scripts" / "ranking_transfer_samples.sha256"


def run_job(family, data_dir, samples_dir, out_root):
    env = {
        **os.environ,
        "PY": sys.executable,
        "OUT_ROOT": str(out_root),
        "WORK_ROOT": str(out_root.parent / "work"),
    }
    env.pop("KEEP_DIR", None)
    return subprocess.run(
        ["bash", str(SCRIPT), family, str(data_dir), str(samples_dir)],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_job_refuses_a_sample_with_a_wrong_hash(tmp_path):
    samples = tmp_path / "samples"
    (samples / "glove").mkdir(parents=True)
    (samples / "glove" / "v0_s42.npy").write_bytes(b"not the sample")
    out_root = tmp_path / "out"
    r = run_job("glove", tmp_path / "data", samples, out_root)
    # The sample's own line, not bare "FAILED": the missing real corpus also prints
    # "<path>: FAILED open or read", so bare "FAILED" passes with the sample check deleted.
    assert r.returncode != 0
    assert "glove/v0_s42.npy: FAILED\n" in r.stdout
    assert (
        "glove_250k.npy" not in r.stdout + r.stderr
    )  # stopped before the real-file check
    assert not (out_root / "glove").exists()  # stopped before any work


def test_job_skips_the_sample_check_for_a_family_without_samples(tmp_path):
    # The copy's manifest has no sift lines (see job_copy), so the job must get past
    # the sample check and reach the first fit, the stub's exit 7. Catches grep
    # killing the script under pipefail when a family has no samples.
    root, data, stub = job_copy(tmp_path)
    assert (
        " sift/"
        not in (root / "scripts" / "ranking_transfer_samples.sha256").read_text()
    )
    r = run_copy(root, data, stub)
    assert r.returncode == 7, r.stderr


def test_job_refuses_an_unknown_family(tmp_path):
    r = run_job("deep", tmp_path / "data", tmp_path, tmp_path / "out")
    assert r.returncode == 2 and "unknown family" in r.stderr


def test_manifest_has_the_spec_labels():
    lines = [line for line in MANIFEST.read_text().split("\n") if line]
    labels = {line.split("  ")[1] for line in lines}
    nytimes = [
        "v0_best",
        "v0_step26k",
        "v0_step30k",
        "v0_step100k",
        "v0r_step30k",
        "v0r_step100k",
        "v1_best",
        "v1_step30k",
        "v1_step100k",
        "v3_best",
        "v3_step30k",
    ]
    assert labels == (
        {f"glove/v0_s{s}.npy" for s in range(42, 47)}
        | {f"glove/v1_s{s}.npy" for s in range(42, 47)}
        | {f"nytimes/{label}.npy" for label in nytimes}
        | {f"sift/v4_s{s}_{c}.npy" for s in (42, 43) for c in ("best", "step100k")}
        # Generic arm C at seeds 42 and 1. NYTimes has one file at seed 42 only:
        # its best checkpoint is its last, so the two samples are byte-identical
        # and count once.
        | {
            f"{f}/c_s{s}_{c}.npy"
            for f in ("sift", "glove")
            for s in (42, 1)
            for c in ("best", "last")
        }
        | {"nytimes/c_s42_best.npy"}
    )
    assert len(lines) == 34
    assert all(re.fullmatch(r"[0-9a-f]{64}", line.split("  ")[0]) for line in lines)
    hashes = [line.split("  ")[0] for line in lines]
    assert len(set(hashes)) == len(hashes)  # no corpus counted twice under two names


# ------------------------------------------------------- the job's own state --
# These run a copy of the script in a temp layout, with the sift SHA swapped for
# that of a fake real file and PY replaced by a stub that exits with a chosen code
# at its first call (the first fit). That reaches the code after the input checks
# without a real corpus, and writes nothing in the repo.

SIFT_SHA = "4921953796bc066d3a4be1c6b26e32a27b8931080f21afe30824a63e65cb768d"


def job_copy(tmp_path, manifest=True, py_exit=7):
    import hashlib

    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    data = tmp_path / "data"
    data.mkdir()
    (data / "sift_1m.npy").write_bytes(b"fake real corpus")
    sha = hashlib.sha256(b"fake real corpus").hexdigest()
    (root / "scripts" / "ranking_transfer_job.sh").write_text(
        SCRIPT.read_text().replace(SIFT_SHA, sha)
    )
    if manifest:
        # Without the sift lines: these tests run the sift family with no samples
        # staged, to reach the code after the input checks.
        lines = MANIFEST.read_text().splitlines(keepends=True)
        (root / "scripts" / "ranking_transfer_samples.sha256").write_text(
            "".join(line for line in lines if " sift/" not in line)
        )
    stub = tmp_path / "py"
    stub.write_text(f"#!/bin/sh\nexit {py_exit}\n")
    stub.chmod(0o755)
    return root, data, stub


def run_copy(root, data, stub, family="sift", **env):
    full = {
        **os.environ,
        "PY": str(stub),
        "OUT_ROOT": "out",
        "WORK_ROOT": "work",
        **env,
    }
    if "KEEP_DIR" not in env:
        full.pop("KEEP_DIR", None)
    return subprocess.run(
        [
            "bash",
            "scripts/ranking_transfer_job.sh",
            family,
            str(data),
            str(root / "samples"),
        ],
        cwd=root,
        env=full,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_a_crashed_rerun_keeps_the_previous_results(tmp_path):
    root, data, stub = job_copy(tmp_path)
    keep = tmp_path / "keep"
    (keep / "sift").mkdir(parents=True)
    (keep / "sift" / "costs.jsonl").write_text("full results\n")
    r = run_copy(root, data, stub, KEEP_DIR=str(keep))
    assert r.returncode == 7, r.stderr
    assert (keep / "sift" / "costs.jsonl").read_text() == "full results\n"
    assert (keep / "sift.partial").is_dir()  # what the crashed run had, kept apart


def test_the_exit_code_survives_a_failing_copy(tmp_path):
    root, data, stub = job_copy(tmp_path)
    blocker = tmp_path / "not-a-dir"
    blocker.write_text("")
    r = run_copy(root, data, stub, KEEP_DIR=str(blocker / "keep"))
    assert r.returncode == 7, r.stderr
    assert "keep failed" in r.stderr


def test_stale_results_are_cleared_before_a_run(tmp_path):
    root, data, stub = job_copy(tmp_path)
    stale = root / "out" / "sift" / "gate" / "mppca_c9_r9_s9.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}")
    r = run_copy(root, data, stub)
    assert r.returncode == 7, r.stderr
    assert not stale.exists()


def test_job_refuses_a_missing_manifest(tmp_path):
    root, data, stub = job_copy(tmp_path, manifest=False)
    r = run_copy(root, data, stub, family="glove")
    assert r.returncode == 2
    assert "ranking_transfer_samples.sha256" in r.stderr


# A stub PY for the shallow fits: it logs its argv, writes the .npy and .json a
# shallow call names with --out and exits 0, and exits 5 at any other module (the
# first `index_cost prepare`), which ends the job after the fits.
LOGGING_STUB = """#!/bin/sh
echo "$*" >> "$STUB_LOG"
case "$*" in
  *src.baselines.shallow*)
    out=""; prev=""
    for a in "$@"; do [ "$prev" = "--out" ] && out=$a; prev=$a; done
    mkdir -p "$(dirname "$out")"
    : > "$out"; echo "{}" > "${out%.npy}.json"
    exit 0 ;;
esac
exit 5
"""


def logging_job(tmp_path):
    root, data, stub = job_copy(tmp_path)
    stub.write_text(LOGGING_STUB)
    log = tmp_path / "py.log"
    env = {"STUB_LOG": str(log), "CLUSTERS": "64", "RANKS": "8", "SEEDS": "0"}
    return root, data, stub, log, env


def test_job_fits_the_twin_at_three_seeds(tmp_path):
    # Catches: the twin loop missing, a wrong cluster count, TWIN_SEEDS ignored.
    root, data, stub, log, env = logging_job(tmp_path)
    r = run_copy(root, data, stub, **env)
    assert r.returncode == 5, r.stderr
    twin = [line for line in log.read_text().splitlines() if "--model twin" in line]
    assert len(twin) == 3
    for s, line in zip((0, 1, 2), twin):
        assert "--clusters 64" in line
        assert f"--fit-seed {s}" in line
        assert line.endswith(f"twin_k64_s{s}.npy")
    assert (root / "out" / "sift" / "fits" / "twin_k64_s2.json").exists()


def test_job_records_its_commit(tmp_path):
    # Catches: no COMMIT file, or one written before `rm -rf "$OUT"` clears it.
    root, data, stub, log, env = logging_job(tmp_path)
    git = ["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "scripts"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "copy"], check=True)
    head = subprocess.run(
        [*git, "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    r = run_copy(root, data, stub, **env)
    assert r.returncode == 5, r.stderr
    assert (root / "out" / "sift" / "COMMIT").read_text().strip() == head
