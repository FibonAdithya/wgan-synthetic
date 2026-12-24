#!/usr/bin/env bash
# One family's corpora through the gate and the index-cost sweep, as a gpuq CPU-lane job.
# Design: docs/ai/specs/2026-12-20-ranking-transfer-design.md.
#
#     scripts/ranking_transfer_job.sh <sift|glove|nytimes> <data-dir> <samples-dir>
#
# <data-dir> holds the family's real corpus and <samples-dir> the GAN samples as
# <family>/<label>.npy, both staged once on the box. The job checks every
# sample against scripts/ranking_transfer_samples.sha256 and the real corpus
# against the table below before doing any work, because each gpuq job runs in
# a fresh worktree and the transfer to the box has truncated files with exit 0.
#
# Every corpus (real draws, GAN samples, shallow baselines) is drawn into a
# 20,000-row base and 1,000 queries by `src.eval.index_cost prepare`. The gate
# statistics are measured on the base files, and the index costs on base and
# queries. What is kept goes to $OUT_ROOT/<family>/:
#   summary.json        eda_report's statistics for real and every corpus
#   gate/<label>.json   check_gate's verdict for each corpus, and for real
#   corpora/<label>.json  how each corpus was drawn (input hash, seed)
#   fits/<label>.json   shallow fit settings and timings
#   COMMIT              the commit of the checkout the job ran in
#   costs.jsonl         index cost per corpus
#   analysis.json       src.eval.ranking_transfer's analysis
# Exit 0 when real passes its own gate and the analysis ran. Exit 3 when real
# fails or its verdict is unreadable, because then the conditions differ from
# the gate's. Exit 4 when the analysis failed; its inputs are kept and it can
# be rerun locally. With KEEP_DIR set, a finished run is kept in
# $KEEP_DIR/<family> and an interrupted one in $KEEP_DIR/<family>.partial.
set -euo pipefail

FAMILY=${1:?family: sift, glove or nytimes}
DATA_DIR=${2:?data dir holding the staged real corpus}
SAMPLES_DIR=${3:?samples dir holding <family>/<label>.npy}
PY=${PY:-python}
# Overrides for a smoke run only; the committed results use the defaults.
CLUSTERS=${CLUSTERS:-"64 256 1024"}
RANKS=${RANKS:-"8 32"}
SEEDS=${SEEDS:-"0 1 2"}
TWIN_SEEDS=${TWIN_SEEDS:-"0 1 2"}
REAL_DRAWS=${REAL_DRAWS:-10}
OUT_ROOT=${OUT_ROOT:-docs/results/ranking-transfer}
WORK_ROOT=${WORK_ROOT:-runs/ranking-transfer}
MANIFEST=scripts/ranking_transfer_samples.sha256

case "$FAMILY" in
  sift)    FILE=sift_1m.npy;               METRIC=l2
           SHA=4921953796bc066d3a4be1c6b26e32a27b8931080f21afe30824a63e65cb768d ;;
  glove)   FILE=glove_250k.npy;            METRIC=angular
           SHA=98aa691a5b6df501ffa9e07b72ccc97e59db8cfe436c345347bb1604894c19d4 ;;
  nytimes) FILE=nytimes_250k_l2_clean.npy; METRIC=angular
           SHA=edcff7ab374bc345b2340ee5cd3f1186a3c48d6502b69dde59e336c34e354809 ;;
  *) echo "unknown family $FAMILY" >&2; exit 2 ;;
esac

# 1. Inputs. The samples first, so a test can exercise the check without a real
# corpus. `|| true` because grep exits 1 on no match (sift), which pipefail and
# set -e would turn into a silent exit; the manifest's existence is checked
# first, so a missing file cannot pass as "no samples".
[ -f "$MANIFEST" ] || { echo "no sample manifest $MANIFEST" >&2; exit 2; }
LINES=$(grep " $FAMILY/" "$MANIFEST" || true)
GAN=()
if [ -n "$LINES" ]; then
  (cd "$SAMPLES_DIR" && printf '%s\n' "$LINES" | sha256sum -c -)
  while read -r _ path; do
    l=${path#"$FAMILY"/}; GAN+=("${l%.npy}")
  done <<< "$LINES"
fi
REAL="$DATA_DIR/$FILE"
echo "$SHA  $REAL" | sha256sum -c -
mkdir -p data && ln -sf "$(realpath "$REAL")" "data/$FILE"

WORK=$WORK_ROOT/$FAMILY
OUT=$OUT_ROOT/$FAMILY
# A fresh start: $OUT may hold committed results from an earlier run, which
# must not be mixed into this one's.
rm -rf "$WORK" "$OUT"
mkdir -p "$WORK/fits" "$WORK/corpora" "$OUT/gate" "$OUT/corpora" "$OUT/fits"
# Recorded so the paper build can check that every family ran at one commit.
git rev-parse HEAD > "$OUT/COMMIT" 2>/dev/null || echo unknown > "$OUT/COMMIT"

# The job's worktree is removed when it ends. KEEP_DIR, when set, is a
# directory outside it that the results survive in. On every exit after this
# point, whatever $OUT holds is copied to $KEEP_DIR/$FAMILY.partial, so a crash
# does not lose what was measured. Only a run that got through its analysis
# step replaces $KEEP_DIR/$FAMILY, so a crashed rerun never overwrites an
# earlier complete copy. errexit does not apply inside a function called
# from `||`, hence the explicit && chains.
keep_partial() {
  [ -n "${KEEP_DIR:-}" ] && [ -d "$OUT" ] || return 0
  local dest="$KEEP_DIR/$FAMILY.partial"
  mkdir -p "$KEEP_DIR" && rm -rf "$dest" && cp -r "$OUT" "$dest" \
    && (cd "$dest" && find . -type f ! -name SHA256SUMS -print0 | sort -z \
      | xargs -0 sha256sum > SHA256SUMS) \
    && echo "copied to $dest"
}
promote() {
  [ -n "${KEEP_DIR:-}" ] || return 0
  rm -rf "${KEEP_DIR:?}/$FAMILY" && mv "$KEEP_DIR/$FAMILY.partial" "$KEEP_DIR/$FAMILY" \
    && echo "kept in $KEEP_DIR/$FAMILY"
}
on_exit() {
  local rc=$?
  keep_partial || echo "keep failed: results are only in $OUT" >&2
  exit "$rc"
}
trap on_exit EXIT

stamp() { echo "== $* $(date -u +%FT%TZ)"; }

# 2. Shallow baselines, refitted at the shallow-baselines grid.
FITS=()
fit() {  # label, then shallow.py arguments
  local label=$1; shift
  stamp "fit $label"
  "$PY" -m src.baselines.shallow --real-path "data/$FILE" "$@" --num-samples 21000 \
    --out "$WORK/fits/$label.npy"
  cp "$WORK/fits/$label.json" "$OUT/fits/$label.json"
  FITS+=("$label")
}
fit gaussian --model gaussian
for C in $CLUSTERS; do
  for R in $RANKS; do
    for S in $SEEDS; do
      fit "mppca_c${C}_r${R}_s${S}" --model mppca --clusters "$C" --rank "$R" --fit-seed "$S"
    done
  done
done
# The tier-2 twin following Herman: k = 64, full covariance, 5% ridge.
for S in $TWIN_SEEDS; do
  fit "twin_k64_s${S}" --model twin --clusters 64 --fit-seed "$S"
done

# 3. Draw every corpus into base and queries.
prepare() {  # label, input
  "$PY" -m src.eval.index_cost prepare --input "$2" --label "$1" --out-dir "$WORK/corpora"
}
stamp prepare
for l in "${GAN[@]}"; do prepare "$l" "$SAMPLES_DIR/$FAMILY/$l.npy"; done
for l in "${FITS[@]}"; do prepare "$l" "$WORK/fits/$l.npy"; done
"$PY" -m src.eval.index_cost prepare-real --input "data/$FILE" --count "$REAL_DRAWS" \
  --prefix real_d --out-dir "$WORK/corpora"
REALS=()
for ((i = 0; i < REAL_DRAWS; i++)); do REALS+=("real_d$i"); done
LABELS=("${REALS[@]}" "${GAN[@]}" "${FITS[@]}")
cp "$WORK"/corpora/*.json "$OUT/corpora/"

# 4. Gate statistics on the base files, at the gate's conditions.
SYN=()
for l in "${LABELS[@]}"; do SYN+=(--synthetic-path "$l=$WORK/corpora/${l}_base.npy"); done
stamp eda_report
"$PY" -m src.eval.eda_report --real-path "data/$FILE" "${SYN[@]}" \
  --output-dir "$WORK/eda" --ann-max-rows 20000 --ann-k 100 --ann-hub-k 10 \
  --metric "$METRIC" --plotlyjs cdn --no-png
cp "$WORK/eda/summary.json" "$OUT/summary.json"
for l in real "${LABELS[@]}"; do
  # check_gate exits 1 on a failing verdict, which is a result here.
  "$PY" -m src.eval.check_gate --dataset "$FAMILY" --run-dir "$WORK/eda" --stats-name "$l" \
    > "$OUT/gate/$l.json" || true
done

# 5. Index cost per corpus, appended to the kept file as each one finishes.
stamp index_cost
MEAS=()
for l in "${LABELS[@]}"; do MEAS+=(--label "$l"); done
"$PY" -m src.eval.index_cost measure --corpus-dir "$WORK/corpora" "${MEAS[@]}" \
  --out "$OUT/costs.jsonl"
keep_partial || echo "keep failed: results are only in $OUT" >&2

# 6. The analysis. A crash here must not end the job before the copy above,
# so it is tolerated and reported in the exit code.
stamp analysis
ANALYSIS_FAILED=0
if ! "$PY" -m src.eval.ranking_transfer --family-dir "$OUT" --out "$OUT/analysis.json"; then
  echo "analysis failed; its inputs are kept in $OUT" >&2
  ANALYSIS_FAILED=1
fi

trap - EXIT
if keep_partial; then
  promote || echo "promote failed: the results are in $KEEP_DIR/$FAMILY.partial" >&2
else
  echo "keep failed: results are only in $OUT" >&2
fi
real_verdict=$("$PY" -c "import json;print(json.load(open('$OUT/gate/real.json'))['verdict'])") \
  || real_verdict="unreadable"
if [ "$real_verdict" != pass ]; then
  echo "real fails its own gate ($real_verdict): conditions differ, read nothing" >&2
  exit 3
fi
[ "$ANALYSIS_FAILED" = 0 ] || exit 4
stamp done
