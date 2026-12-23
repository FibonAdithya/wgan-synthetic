# One generator and critic for every corpus: results (interim)

Spec: `docs/ai/specs/2026-12-20-generic-generator-design.md`. The report is
`report.html` in this directory: one self-contained file, figures inlined.

## Status on 2026-12-23

One of the nine seed-42 runs is measured. We queued the nine runs on the GPU box
`tig-gpu-vast` on 2026-12-21 and collected the two pilots and the first run (arm C on
NYTimes) that day. On 2026-12-23 the box answers with the host key we know and refuses the
ssh key that worked two days earlier, so we cannot read the other eight runs and do not know
whether they finished. The box has no persistent volume.

What the data in hand say:

- **Arm C fails all four NYTimes bands at 100,000 steps.** The existing set critic with a
  plain MLP generator is therefore not enough on NYTimes. Its LID stopped rising early
  (36.1 at step 5,000 and 38.4 at step 100,000 on the trainer's evaluation, against 59.4 for
  real), so more steps would not close the gap.
- **Arm T's pilot moves towards real faster than arm C.** After 3,000 steps it reads LID
  46.5 where arm C reads 35.2. Its hubness skew does not move. A pilot is not a verdict.
- **Arm TT's pilot passes its five criteria and moves away from real** between steps 1,000
  and 3,000 (LID 41.0 to 19.0). Its critic's attention is almost uniform over the batch.
- **We cannot yet say whether T or TT is admitted on any corpus.**

While the box is unreachable, arm T trains on CPUs with the unchanged configs: on NYTimes on
the laptop (8 threads) and on SIFT and GloVe on `tig-adi` (4 threads each). These runs cannot
reach 100,000 steps on a CPU. They are previews and decide nothing.

## Claim table

Every number is MEASURED unless the row says otherwise. Paths are relative to this
directory. Times are UTC.

| claim | value | MEASURED / ESTIMATED | command or file that produced it | when |
|---|---|---|---|---|
| Arm C, NYTimes, seed 42, selected checkpoint (step 100,000): bands passed | 0 of 4 | MEASURED | `finished/c_nytimes_s42/gate/best.json`, `verdicts.tsv`; job `wgan-synthetic-20261221T123622Z-22c044` on `tig-gpu-vast` at `04fc303` | 2026-12-21 18:41 |
| Same sample: LID, contrast, hubness skew, IVF Gini | 39.58, 1.3355, 0.84, 0.3968 | MEASURED | `finished/c_nytimes_s42/gate/best.json` | 2026-12-21 18:41 |
| Real in the same job: the four statistics; passes all four bands | 55.97, 1.2705, 2.53, 0.7767 | MEASURED | `finished/c_nytimes_s42/gate/real.json` | 2026-12-21 18:41 |
| Arm C: share of 50,000 generated rows within 0.01 of a training row; same share for held-out real rows | 0.00%; 20.74% | MEASURED | `finished/c_nytimes_s42/copy_share.json` | 2026-12-21 18:40 |
| Arm C: LID on the trainer's evaluation at steps 3,000, 5,000 and 100,000; real | 35.18, 36.11, 38.43; 59.44 | MEASURED | `finished/c_nytimes_s42/run_metadata.json` | 2026-12-21 |
| Arm C: logged steps with a negative Wasserstein estimate; largest size | 300 of 400; 0.415 | MEASURED | `finished/c_nytimes_s42/run_metadata.json` | 2026-12-21 |
| Arm C: evaluations where the critic scores real above generated; largest difference between its means on training and held-out rows | 19 of 100; 0.0035 | MEASURED | `finished/c_nytimes_s42/run_metadata.json` | 2026-12-21 |
| Arm C's sample against real: effective rank; principal directions that hold nine tenths of the variance | 101.0 against 247.4; 77 against 221 | MEASURED | `finished/c_nytimes_s42/eda/summary.json` (box); `spectrum/nytimes.json` (laptop, sample regenerated from the copied checkpoint, effective rank 100.98) | 2026-12-21; 2026-12-23 |
| Arm C: training rate and time on the GTX 1080 | 8.62 steps/s, 3.22 h | MEASURED | `finished/c_nytimes_s42/run_metadata.json` (`timing`) | 2026-12-21 |
| Pilot T, NYTimes: verdict; LID at steps 1,000, 2,000, 3,000; rate; peak reserved memory | passes 5 of 5; 29.56, 37.83, 46.49; 5.66 steps/s; 798 MiB | MEASURED on the box, recovered from the session transcript | `pilots/pilot_t_nytimes_s42/`; job `wgan-synthetic-20261221T123618Z-7e28c8` | 2026-12-21 15:13 |
| Pilot TT, NYTimes: verdict; LID at the same steps (criterion needs 14.86); rate; peak reserved memory | passes 5 of 5; 41.03, 19.01, 18.95; 3.91 steps/s; 834 MiB | MEASURED on the box, recovered from the session transcript | `pilots/pilot_tt_nytimes_s42/`; job `wgan-synthetic-20261221T123620Z-e615e3` | 2026-12-21 15:26 |
| Pilot TT: critic attention entropy at step 3,000, and its maximum | 6.212, 6.238 | MEASURED on the box, recovered from the session transcript | `pilots/pilot_tt_nytimes_s42/run_metadata.recovered.json` | 2026-12-21 15:26 |
| Arm T on NYTimes during training, on the laptop's CPU | see the report | MEASURED, not the spec's run length | `cpu-preview/t_nytimes_s42/history.json`; working tree at `7becb87` (training code of `04fc303`), 8 threads | 2026-12-23, from 16:18 |
| Arm T on SIFT and GloVe during training, on CPU | see the report | MEASURED, not the spec's run length | `cpu-preview/*/history.json`; `tig-adi` jobs `wgan-synthetic-20261223T155602Z-d8ff93`, `wgan-synthetic-20261223T155604Z-0ccd89` | 2026-12-23, from 15:56 |
| `tig-gpu-vast` refuses our key | `Permission denied (publickey)` on every attempt | MEASURED | `ssh -o BatchMode=yes -o IdentitiesOnly=yes -i ~/.ssh/tig_id tig-gpu-vast 'date -u'` | 2026-12-23 15:42 to 16:04 |
| The batch's expected finish | 13:30 on 2026-12-23 | ESTIMATE (unverified) | from the measured NYTimes rates; the SIFT and GloVe rates were never measured | made 2026-12-21 |
| NYTimes admitted rung `v3` and `v0`: the four statistics | 55.69, 1.2183, 3.39, 0.7704; 26.00, 1.5984, 1.54, 0.2946 | QUOTED, not measured here | band comments in `gates/nytimes.yaml` | set 2026-09-17 |
| MPPCA on NYTimes: LID and contrast ranges over 19 cells | 68.45 to 78.49; 1.164 to 1.189 | QUOTED, not measured here | `docs/results/shallow-baselines/README.md` on branch `shallow-baselines` | 2026-12-18 |

## Files

- `finished/c_nytimes_s42/`: the run's small files, copied from the box by tar stream. Each
  matches `SHA256SUMS`, which the job wrote on the box. `SHA256SUMS` also lists the
  checkpoints and samples, which are not committed (hash-verified copies of
  `best_generator.pt`, `checkpoint_step_100000.pt` and `eda/eda_report.html` are in the main
  checkout under `runs/generic/c_nytimes_s42/`, which git ignores).
- `pilots/`: the two pilot verdicts and the logged steps and evaluations of each pilot,
  recovered from the session transcript (see `pilots/README.md`).
- `cpu-preview/`: `history.json` per CPU run, parsed from the job's log.
- `spectrum/`: the variance spectrum of real and of each measured sample, from the
  `spectrum` step of the report script.
- `text.json`, `references.json`: the report's prose and the values quoted from other work.

## Regenerating the report

```
python scripts/generic_report.py render \
    --results docs/results/generic-generator \
    --out docs/results/generic-generator/report.html
```

A CPU run's `history.json` comes from its job log:

```
python scripts/generic_report.py history --log <job>.out --name t_sift_s42 \
    --as-of <UTC time the log was read> --note "CPU, tig-adi, 4 threads" \
    --out docs/results/generic-generator/cpu-preview/t_sift_s42/history.json
```
