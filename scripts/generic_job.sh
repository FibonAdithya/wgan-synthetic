#!/usr/bin/env bash
# One gpuq job of the generic-generator test: train one config, then either
# check it as a pilot, or sample it and measure it against its family's gate.
# Spec: docs/ai/specs/2026-12-20-generic-generator-design.md.
#
#   gpuq submit --project wgan-synthetic --commit <sha> --branch generic-generator \
#     --lane gpu --timeout-s 43200 -- bash scripts/generic_job.sh tt_nytimes_s42
#
# NAME is a file of configs/generic/ without its extension:
#   <arm>_<family>_s<seed>         a grid run: arm c, t or tt; family sift,
#                                  glove or nytimes
#   pilot_<arm>_nytimes_s42        the 3,000-step pilot of arm t or tt
#
# Do NOT pass --vram-mb: declaring VRAM lets the scheduler admit a second job
# onto the card, which train_wgan_gp's per-card lock then blocks until it dies
# with GpuBusyError.
#
# Every file is written under GENERIC_KEEP_ROOT (runs/generic is a symlink to
# it), outside the job's checkout, which the queue removes when the job ends.
# Nothing is declared as a --artifact.
#
# GENERIC_MEASURE_ONLY=1 skips the training and measures a run that is already
# under GENERIC_KEEP_ROOT, for a run whose training finished and whose
# measurement did not.
#
# Exit codes:
#   0  done. For a grid run a failing gate is a result, not an error.
#   1  a step failed; for a pilot, the pilot's verdict is "fail".
#   2  NAME is not a run of this test.
#   3  real fails its own gate on this machine, so the conditions differ from
#      the gate's and the run's verdicts cannot be read here.
#   4  a transformer arm whose pilot has not passed.
#   5  the results directory exists; an earlier run is never written over.
#   6  no CUDA device. device: auto would otherwise train on the CPU until
#      the job's timeout.
#   7  GENERIC_MEASURE_ONLY=1 for a pilot, or with no finished run to measure.
#
# The first four checks need no data, so tests/test_generic_job.py runs them.
set -euo pipefail

NAME=${1:?config name, for example tt_nytimes_s42}
P=${WGAN_PYTHON:-python}
CONFIG_DIR=${GENERIC_CONFIG_DIR:-configs/generic}
DATA_DIR=$(realpath -m "${GENERIC_DATA_DIR:-/workspace/data-cache}")
KEEP_ROOT=$(realpath -m "${GENERIC_KEEP_ROOT:-/workspace/generic-generator}")
MEASURE_ONLY=${GENERIC_MEASURE_ONLY:-0}
PILOT_STEP=3000

# 1. The name.
if [[ ! "$NAME" =~ ^(pilot_)?(c|t|tt)_(sift|glove|nytimes)_s[0-9]+$ ]]; then
  echo "unknown run $NAME: expected [pilot_]<c|t|tt>_<sift|glove|nytimes>_s<seed>" >&2
  exit 2
fi
PILOT=${BASH_REMATCH[1]}
ARM=${BASH_REMATCH[2]}
FAMILY=${BASH_REMATCH[3]}
if [ ! -f "$CONFIG_DIR/$NAME.yaml" ]; then
  echo "unknown run $NAME: no $CONFIG_DIR/$NAME.yaml" >&2
  exit 2
fi
KEEP=$KEEP_ROOT/$NAME
RUN=runs/generic/$NAME

if [ "$MEASURE_ONLY" = 1 ]; then
  # Nothing is trained, so checks 2 to 4 do not apply; the run must be there.
  if [ -n "$PILOT" ] || [ ! -f "$KEEP/run_config.yaml" ]; then
    echo "nothing to measure: $NAME is a pilot, or $KEEP holds no finished run" >&2
    exit 7
  fi
else
  # 2. Never write over an earlier run.
  if [ -e "$KEEP" ]; then
    echo "$KEEP exists; refusing to write over an earlier run" >&2
    exit 5
  fi

  # 3. A transformer arm's grid run needs a pilot that passed with this
  # config's model and training settings. The verdict is parsed, not matched
  # as text (a failed verdict still contains '"pass": true' for each
  # criterion that held), and its fingerprint is compared, so a pilot that
  # passed before a size was changed does not let the changed model start.
  if [ -z "$PILOT" ] && [ "$ARM" != c ]; then
    VERDICT=$KEEP_ROOT/pilot_${ARM}_nytimes_s42/pilot.json
    if ! "$P" -m src.eval.pilot_check --require "$VERDICT" --config "$CONFIG_DIR/$NAME.yaml"; then
      echo "arm $ARM has no passed pilot for this config at $VERDICT; not starting $NAME" >&2
      exit 4
    fi
  fi

  # 4. A card to train on.
  if [ "${GENERIC_ALLOW_CPU:-0}" != 1 ]; then
    if ! "$P" -c 'import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)'; then
      echo "no CUDA device; set GENERIC_ALLOW_CPU=1 only for a smoke run" >&2
      exit 6
    fi
  fi
fi

# 5. The corpora, by hash: a wrong file would silently move every number.
sha_of() {
  case "$1" in
    sift_1m.npy)               echo 4921953796bc066d3a4be1c6b26e32a27b8931080f21afe30824a63e65cb768d ;;
    glove_250k.npy)            echo 98aa691a5b6df501ffa9e07b72ccc97e59db8cfe436c345347bb1604894c19d4 ;;
    nytimes_250k.npy)          echo ba8e8d512cc465e983661cbbabba64ead8251c3f313de86c3b1c3abe56c03428 ;;
    nytimes_250k_l2_clean.npy) echo edcff7ab374bc345b2340ee5cd3f1186a3c48d6502b69dde59e336c34e354809 ;;
  esac
}
# REAL is the file the family's gate is measured against. NYTimes trains on
# nytimes_250k.npy (zero rows dropped at load) and is measured against the
# cleaned file, as its admitted rung is.
case "$FAMILY" in
  sift)    FILES="sift_1m.npy";                                REAL=data/sift_1m.npy;               METRIC_ARGS="" ;;
  glove)   FILES="glove_250k.npy";                             REAL=data/glove_250k.npy;            METRIC_ARGS="--metric angular" ;;
  nytimes) FILES="nytimes_250k.npy nytimes_250k_l2_clean.npy"; REAL=data/nytimes_250k_l2_clean.npy; METRIC_ARGS="--metric angular" ;;
esac
mkdir -p data
for f in $FILES; do
  echo "$(sha_of "$f")  $DATA_DIR/$f" | sha256sum -c -
  ln -sfn "$DATA_DIR/$f" "data/$f"
done

# 6. Write straight to the results root.
if [ -e runs/generic ] && [ ! -L runs/generic ]; then
  echo "runs/generic exists and is not a symlink; move it away first" >&2
  exit 1
fi
mkdir -p runs "$KEEP_ROOT"
ln -sfn "$KEEP_ROOT" runs/generic

# 7. Train.
if [ "$MEASURE_ONLY" != 1 ]; then
  date -u +"train start %FT%TZ"
  "$P" -m src.train.train_wgan_gp --config "$CONFIG_DIR/$NAME.yaml"
  date -u +"train end %FT%TZ"
fi

if [ -n "$PILOT" ]; then
  # Exits 1 on a failing verdict, which fails this job and, through check 3,
  # stops the arm's grid runs from starting.
  "$P" -m src.eval.pilot_check --run-dir "$RUN" --step "$PILOT_STEP" --output "$RUN/pilot.json"
  date -u +"done %FT%TZ"
  exit 0
fi

# 8. Sample both checkpoints with EMA weights, measure the copy share, then
# the gate at the family's locked conditions, with real measured beside them.
"$P" -m src.eval.generic_measure --run-dir "$RUN" --num-samples 50000 --seed 42
eda() {
  # shellcheck disable=SC2086
  "$P" -m src.eval.eda_report --real-path "$REAL" "$@" \
    --output-dir "$RUN/eda" --ann-max-rows 20000 --ann-k 100 --ann-hub-k 10 --ivf-seeds 20 \
    $METRIC_ARGS --no-png --plotlyjs cdn
}
# If the last step's sample cannot be measured (a run that diverged late),
# the selected checkpoint still gets its verdict.
LABELS="real best last"
if ! eda --synthetic-path "best=$RUN/synthetic_best.npy" --synthetic-path "last=$RUN/synthetic_last.npy"; then
  echo "eda_report failed with both samples; measuring the selected checkpoint alone" >&2
  LABELS="real best"
  eda --synthetic-path "best=$RUN/synthetic_best.npy"
fi

mkdir -p "$RUN/gate"
printf 'label\tverdict\tlid_median\trelative_contrast_median\thubness_skew\tivf_gini\n' > "$RUN/verdicts.tsv"
for label in $LABELS; do
  # check_gate exits 1 on a failing verdict, which is a result here. If the
  # check could not run at all it prints nothing, and the next step fails.
  "$P" -m src.eval.check_gate --dataset "$FAMILY" --run-dir "$RUN/eda" --stats-name "$label" \
    > "$RUN/gate/$label.json" || true
  "$P" - "$RUN/gate/$label.json" "$label" >> "$RUN/verdicts.tsv" <<'EOF'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    report = json.load(f)
cells = {}
for s in report["statistics"]:
    value = "none" if s["value"] is None else f'{s["value"]:.4f}'
    cells[s["statistic"]] = f'{value}({s["status"]})'
order = ["lid_median", "relative_contrast_median", "hubness_skew", "ivf_gini"]
print("\t".join([sys.argv[2], report["verdict"]] + [cells.get(k, "missing") for k in order]))
EOF
done
cat "$RUN/verdicts.tsv"
cat "$RUN/copy_share.json"

(cd "$KEEP" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)

real_verdict=$("$P" -c 'import json, sys; print(json.load(open(sys.argv[1]))["verdict"])' "$RUN/gate/real.json")
if [ "$real_verdict" != pass ]; then
  echo "real fails its own gate here ($real_verdict): measure the samples on tig-adi instead" >&2
  exit 3
fi
date -u +"done %FT%TZ"
