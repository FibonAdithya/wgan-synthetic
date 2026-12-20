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
    # sift has no manifest lines, so the job must get past the sample check and fail on
    # the missing real corpus instead. Catches grep killing the script under pipefail.
    samples = tmp_path / "samples"
    samples.mkdir()
    out_root = tmp_path / "out"
    r = run_job("sift", tmp_path / "data", samples, out_root)
    assert r.returncode != 0
    assert "sift_1m.npy: FAILED open or read" in r.stdout
    assert not (out_root / "sift").exists()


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
    )
    assert len(lines) == 21
    assert all(re.fullmatch(r"[0-9a-f]{64}", line.split("  ")[0]) for line in lines)
    hashes = [line.split("  ")[0] for line in lines]
    assert len(set(hashes)) == len(hashes)  # no corpus counted twice under two names
