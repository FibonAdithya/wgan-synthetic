#!/usr/bin/env bash
# Reproduce docs/results/generic-generator/relu-probe/: sample, then measure at the
# SIFT gate's locked conditions (the flags of scripts/generic_job.sh step 8).
#
#   bash docs/results/generic-generator/relu-probe/run.sh PYTHON OUT RUNS REAL
#
# RUNS holds the hash-verified copies of the round-2 runs c_sift_s42, t_sift_s42 and
# tt_sift_s42 (best_generator.pt and run_config.yaml); REAL is data/sift_1m.npy.
set -euo pipefail
P=$1 OUT=$2 RUNS=$3 REAL=$4
HERE=$(cd "$(dirname "$0")" && pwd)
"$P" "$HERE/probe.py" "$OUT" "$RUNS" "$REAL"
args=()
for name in real_draw tt_post tt_pre tt_shift t_post t_pre t_shift c_best c_relu real_sparse; do
  args+=(--synthetic-path "$name=$OUT/$name.npy")
done
"$P" -m src.eval.eda_report --real-path "$REAL" "${args[@]}" \
  --output-dir "$OUT/eda" --ann-max-rows 20000 --ann-k 100 --ann-hub-k 10 \
  --no-png --plotlyjs cdn
cp "$OUT/probe.json" "$OUT/eda/summary.json" "$HERE/"
