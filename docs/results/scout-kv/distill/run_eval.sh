#!/usr/bin/env bash
# Evaluate a distilled student on the box, after its training run has finished.
# Run from the repo root:
#
#     PY=/venv/main/bin/python bash docs/results/scout-kv/distill/run_eval.sh [RUN_DIR] [OUT_DIR]
#
# Writes OUT_DIR/capture (the student's h for books 0-19, about 80 GB), eval.json, cov.npz and
# cov.json, distill.jsonl and distill_check.json. Each step refuses to overwrite its output, so
# a rerun after a failure starts by removing the failed step's partial output by hand.
set -euo pipefail
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONPATH=.
RUN=${1:-runs/scout_kv/distill/main}
OUT=${2:-/workspace/kv/distill}
PY=${PY:-python}
CAPTURE=/workspace/kv/capture
PARQUET=/workspace/data/pg19-test/data/test-00000-of-00001-29a571947c0b5ccc.parquet

step() { echo "== $1 $(date -u +%FT%TZ)"; }

step write_h
$PY -m src.distill.write_h --checkpoint "$RUN/best_student.pt" --model-dir /workspace/models/scout \
    --capture-dir "$CAPTURE" --parquet "$PARQUET" --books 0-19 --out-dir "$OUT/capture"

step evaluate
$PY -m src.distill.evaluate --student-dir "$OUT/capture" --capture-dir "$CAPTURE" \
    --whitening "$OUT/whitening.pt" --books 12-19 --out "$OUT/eval.json"

step cov_compare
$PY docs/results/scout-kv/distill/cov_compare.py --capture-dir "$CAPTURE" \
    --student-dir "$OUT/capture" --layers 11,15,43 --out "$OUT/cov.npz"

step gate
$PY -m src.eval.kv_gate measure-real --capture-dir "$OUT/capture" --books 12-19 --seed 0 \
    --source distill --out "$OUT/distill.jsonl"

step check
# `check` exits 1 on a fail verdict, which is a result and not an error of this script.
set +e
$PY -m src.eval.kv_gate check --records "$OUT/distill.jsonl" > "$OUT/distill_check.json"
rc=$?
set -e
echo "kv_gate check exit code: $rc (0 pass, 1 fail, 2 unset)"
[ "$rc" -le 2 ]

step done
echo EVAL_COMPLETE
