#!/usr/bin/env bash
# One family's shallow-baseline grid through its gate, as a gpuq CPU-lane job.
# Design: docs/ai/specs/2026-12-18-shallow-baselines-design.md.
#
#     scripts/shallow_baselines_job.sh <sift|glove|nytimes> <data-dir>
#
# <data-dir> holds the family's corpus, staged once on the box. The job checks
# its sha256 before using it, because each gpuq job runs in a fresh worktree
# with no gitignored files, and a wrong corpus would silently move every
# number. Samples go to runs/ (gitignored); what is kept goes to
# docs/results/shallow-baselines/<family>/:
#   summary.json   eda_report's statistics for real and every set
#   gate/<label>.json   check_gate's verdict for each set, and for real
#   samples/<label>.json   fit settings, input hash and timings
#   verdicts.tsv   one line per set
# Exit 0 when real passes its own gate, whatever the baselines score: a
# failing baseline is a result. Exit 3 when real fails, because then the
# conditions differ from the gate's and no baseline number can be read.
set -euo pipefail

FAMILY=${1:?family: sift, glove or nytimes}
DATA_DIR=${2:?data dir holding the staged corpus}
PY=${PY:-python}
# Grid overrides, for a smoke run only; the committed results use the defaults.
CLUSTERS=${CLUSTERS:-"64 256 1024"}
RANKS=${RANKS:-"8 32"}
SEEDS=${SEEDS:-"0 1 2"}
OUT_ROOT=${OUT_ROOT:-docs/results/shallow-baselines}

case "$FAMILY" in
  sift)    FILE=sift_1m.npy;               METRIC=l2
           SHA=4921953796bc066d3a4be1c6b26e32a27b8931080f21afe30824a63e65cb768d ;;
  glove)   FILE=glove_250k.npy;            METRIC=angular
           SHA=98aa691a5b6df501ffa9e07b72ccc97e59db8cfe436c345347bb1604894c19d4 ;;
  nytimes) FILE=nytimes_250k_l2_clean.npy; METRIC=angular
           SHA=edcff7ab374bc345b2340ee5cd3f1186a3c48d6502b69dde59e336c34e354809 ;;
  *) echo "unknown family $FAMILY" >&2; exit 2 ;;
esac

REAL="$DATA_DIR/$FILE"
echo "$SHA  $REAL" | sha256sum -c -
mkdir -p data && ln -sf "$REAL" "data/$FILE"

WORK=runs/shallow/$FAMILY
OUT=$OUT_ROOT/$FAMILY
mkdir -p "$WORK" "$OUT/gate" "$OUT/samples"

fit() {  # label, then shallow.py arguments
  local label=$1; shift
  echo "== fit $label $(date -u +%FT%TZ)"
  "$PY" -m src.baselines.shallow --real-path "data/$FILE" "$@" --out "$WORK/$label.npy"
  cp "$WORK/$label.json" "$OUT/samples/$label.json"
  LABELS+=("$label")
}

LABELS=()
fit gaussian --model gaussian
for C in $CLUSTERS; do
  for R in $RANKS; do
    for S in $SEEDS; do
      fit "mppca_c${C}_r${R}_s${S}" --model mppca --clusters "$C" --rank "$R" --fit-seed "$S"
    done
  done
done

SYN=()
for l in "${LABELS[@]}"; do SYN+=(--synthetic-path "$l=$WORK/$l.npy"); done
echo "== eda_report $(date -u +%FT%TZ)"
"$PY" -m src.eval.eda_report --real-path "data/$FILE" "${SYN[@]}" \
  --output-dir "$WORK/eda" --ann-max-rows 20000 --ann-k 100 --ann-hub-k 10 \
  --metric "$METRIC" --plotlyjs cdn
cp "$WORK/eda/summary.json" "$OUT/summary.json"

printf 'label\tverdict\tlid_median\trelative_contrast_median\thubness_skew\tivf_gini\n' > "$OUT/verdicts.tsv"
for l in real "${LABELS[@]}"; do
  # check_gate exits 1 on a failing verdict, which is a result here.
  "$PY" -m src.eval.check_gate --dataset "$FAMILY" --run-dir "$WORK/eda" --stats-name "$l" \
    > "$OUT/gate/$l.json" || true
  "$PY" - "$OUT/gate/$l.json" "$l" >> "$OUT/verdicts.tsv" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
v = {s["statistic"]: f'{s["value"]:.4f}({s["status"]})' for s in d["statistics"]}
order = ["lid_median", "relative_contrast_median", "hubness_skew", "ivf_gini"]
print("\t".join([sys.argv[2], d["verdict"]] + [v.get(k, "missing") for k in order]))
EOF
done
cat "$OUT/verdicts.tsv"

# The job's worktree is removed when it ends. KEEP_DIR, when set, is a
# directory outside it that the results are also copied to, so they survive
# whether or not the box's project block commits artifacts.
if [ -n "${KEEP_DIR:-}" ]; then
  mkdir -p "$KEEP_DIR" && cp -r "$OUT" "$KEEP_DIR/"
  (cd "$KEEP_DIR/$FAMILY" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
  echo "copied to $KEEP_DIR/$FAMILY"
fi

real_verdict=$("$PY" -c "import json;print(json.load(open('$OUT/gate/real.json'))['verdict'])")
if [ "$real_verdict" != pass ]; then
  echo "real fails its own gate ($real_verdict): conditions differ, read nothing" >&2
  exit 3
fi
echo "== done $(date -u +%FT%TZ)"
