# One generator and critic for every corpus: results

Spec: `docs/ai/specs/2026-12-20-generic-generator-design.md`. The report is
`report.html` in this directory: one self-contained file, figures inlined.

## Result at seed 42 (2026-12-24)

All nine seed-42 runs are measured, on the GPU box `tig-gpu-vast` at the gate's conditions,
with real passing its own gate in every job. Bands passed of four at the gate-selected
checkpoint:

| arm | NYTimes | SIFT | GloVe |
|---|---|---|---|
| C: MLP generator, existing set critic | 0 of 4 | passes all 4 | passes all 4 |
| T: transformer generator, existing set critic | 1 of 4 | 0 of 4 | 3 of 4 |
| TT: transformer generator, set-transformer critic | 2 of 4 | 0 of 4 | 0 of 4 |

- **The transformer design is not supported.** Neither transformer arm passes its gate on
  any corpus, and a cell that fails at seed 42 cannot be admitted.
- **The control passes SIFT and GloVe.** With the same set critic the plain MLP passes where
  the transformer fails, so the transformer generator is not what was needed there. On SIFT
  arm C passes at its selected checkpoint and at its last step, with no regularizer and no
  structured generator.
- **No arm passes NYTimes.** Arm T comes closest. The trainer selected step 5,000, where its
  own evaluation matched real's LID; at the gate's conditions that checkpoint reads 61.76,
  above the band, because the trainer's real and the gate's real differ on this corpus.
- **Arm C is admitted on GloVe and nowhere else.** Admission needs seeds 42 and 1. On GloVe arm
  C passes all four bands at both seeds (selected steps 8,000 and 9,000; the last step fails
  hubness skew in both runs). On SIFT it fails the hubness band at seed 1 (2.17 against an upper
  bound of 2.05), so its pass there is seed-dependent. GloVe carries little weight alone,
  because MPPCA passes its bands too.
- **No run was flagged for copying.** In every run no generated row lies within 0.01 of a
  training row.

Decided by the owner on 2026-12-24: align the trainer's evaluation with the gate's. Round 2 runs the nine cells
again with `training.gate_reference_path` (configs in `configs/generic-r2/`, spec section "Round 2"), the three
NYTimes cells first. Round 2 is complete and is reported beside round 1, below and in the report.
Round 2 on NYTimes (all three cells measured by 2026-12-25 02:23 UTC), bands passed of four at the selected
checkpoint: arm C 1 (round 1: 0), arm T 2 (round 1: 1), arm TT 3 (round 1: 2). The alignment works: arm T's
selected checkpoint now reads LID 55.64 against 55.97 for real, where round 1's read 61.76. No arm passes.
Arm TT misses IVF Gini alone, by 0.028, and neither transformer run has an evaluation with all four
statistics inside their bands. No seed-1 run is queued for NYTimes.

Round 2 on SIFT (seed 42 measured by 2026-12-25 17:25 UTC, arm C's seed 1 at 2026-12-26 11:31 UTC): arm C
passes all four bands at seed 42, at its selected checkpoint and at its last step. At seed 1 it passes LID,
contrast and IVF Gini and fails hubness skew (2.07 against an upper bound of 2.05), so the cell is
seed-dependent and not admitted, as in round 1. Arm T fails all four, with the same selected checkpoint
(step 1,000) and the same numbers as in round 1. Arm TT fails all four.

Round 2 on GloVe (seed 42 measured by 2026-12-26 08:15 UTC, the seed-1 runs by 2026-12-26 19:20 UTC): arm C
passes all four bands at seed 42 (step 11,000) and at seed 1 (step 12,000), so it is admitted on GloVe in round
2, as in round 1. Arm T passes all four at seed 42 (step 4,000), the first pass of a transformer arm; the pass
rests on hubness skew, which read 3.10 at the same selected step in round 1 and reads 3.98 here, and the GloVe
hubness band is the range of eight real draws. At seed 1 arm T fails: its selected checkpoint (step 87,000)
passes LID and contrast and fails hubness skew (2.30 against a lower bound of 3.46) and IVF Gini (0.5105
against a lower bound of 0.534), so the cell is seed-dependent and not admitted. Arm TT fails all four bands.

## Result of round 2 (complete 2026-12-26 19:20 UTC)

Bands passed of four at the gate-selected checkpoint, seed 42, with seed 1 for the cells that pass:

| arm | NYTimes | SIFT | GloVe |
|---|---|---|---|
| C: MLP generator, existing set critic | 1 of 4 | passes all 4; seed 1 fails hubness skew: not admitted | passes all 4; seed 1 passes all 4: admitted |
| T: transformer generator, existing set critic | 2 of 4 | 0 of 4 | passes all 4; seed 1 passes 2 of 4: not admitted |
| TT: transformer generator, set-transformer critic | 3 of 4 | 0 of 4 | 0 of 4 |

- **The admissions are the same as in round 1.** Round 2 admits arm C on GloVe and nothing else, and no
  transformer arm is admitted on any corpus in either round.
- **The alignment fixed the selection and did not change a verdict that matters.** Each NYTimes arm gains one
  band and none passes; arm T's GloVe pass at seed 42 does not hold at seed 1.
- **Arm C on SIFT sits on the upper edge of the hubness band.** Its four runs read 1.93 and 2.00 at seed 42 and
  2.17 and 2.07 at seed 1, against an upper bound of 2.05.
- **No run was flagged for copying.** In every run no generated row lies within 0.01 of a training row.

## Result of round 3 (complete 2026-12-28 08:09 UTC)

Round 3 is round 2 for arms C and T with a lower generator learning rate (2.5e-5 in place of 1e-4) and a
warmup over the first 2,000 steps (spec section "Round 3"). Bands passed of four at the gate-selected
checkpoint, and the loss at the selected checkpoint and at the last step (the mean over the four statistics
of |ln(generated / real)|, times 100; lower is better), at seed 42:

| arm | NYTimes | SIFT | GloVe |
|---|---|---|---|
| C | 3 of 4; loss 3.8, 43.7 | 3 of 4; loss 4.3, 4.3 | passes all 4, loss 8.1, 10.7; seed 1 passes all 4: admitted |
| T | 2 of 4; loss 8.7, 10.6 | passes all 4, loss 1.3, 8.2; seed 1 passes all 4: admitted | passes all 4, loss 11.7, 5.9; seed 1 passes 3 of 4: not admitted |

- **Arm T is admitted on SIFT**, the first transformer arm admitted on any corpus. In rounds 1 and 2 it passed
  no SIFT band at its selected checkpoint. The admission rests on an early checkpoint (steps 10,000 and
  12,000), and the last step fails hubness skew at both seeds.
- **Arm T misses admission on GloVe by contrast alone**, at seed 1 (1.431 against an upper bound of 1.4243).
  Its last step passes all four bands at both seeds. We keep the verdict, because the rule was fixed before
  the runs. Its samples have an effective rank of 69 to 82 against 94.6 for real, which the gate does not
  measure.
- **Arm C is admitted on GloVe**, as in rounds 1 and 2, and its last step now passes too. On SIFT it fails
  hubness skew at seed 42 (2.057 against 2.0549).
- **No arm passes NYTimes.** Arm C misses IVF Gini alone and then degrades. Arm T no longer collapses, but its
  LID stays above the band throughout. Round 1's arm T ended at a loss of 8.7, so one seed does not show that
  the recipe is what improved this cell.
- **No run was flagged for copying.**

## Claim table

Every number is MEASURED unless the row says otherwise. Paths are relative to this
directory. Times are UTC. The four statistics are always in the order LID median, relative
contrast, hubness skew, IVF Gini.

| claim | value | MEASURED / ESTIMATED | command or file that produced it | when |
|---|---|---|---|---|
| Bands passed of 4 at the selected checkpoint, on NYTimes, SIFT, GloVe: arm C; arm T; arm TT | 0, 4, 4; 1, 0, 3; 2, 0, 0 | MEASURED | `finished/<run>/gate/best.json`, `verdicts.tsv`; nine GPU jobs on `tig-gpu-vast` at `04fc303`, named in each `provenance.json` | 2026-12-21 to 2026-12-23 |
| Bands passed of 4 at the last step (100,000), same order | 0, 4, 3; 2, 1, 0; 1, 0, 0 | MEASURED | `finished/<run>/gate/last.json` | 2026-12-21 to 2026-12-23 |
| NYTimes: real in the same jobs (passes all four bands): LID, contrast, hubness skew, IVF Gini | 55.97, 1.2705, 2.53, 0.7767 | MEASURED | `finished/*_nytimes_s42/gate/real.json` | same |
| NYTimes, arm C, selected checkpoint (step 100,000): the four statistics; effective rank; copy share (held-out real) | 39.58, 1.3355, 0.84, 0.3968; 101.0 (real 247.4); 0.00% (20.74%) | MEASURED | `finished/c_nytimes_s42/gate/best.json`, `eda/summary.json`, `copy_share.json`; job `wgan-synthetic-20261221T123622Z-22c044` | 2026-12-21 18:41 |
| NYTimes, arm T, selected checkpoint (step 5,000): the four statistics; effective rank; copy share (held-out real) | 61.76, 1.2160, 1.86, 0.7383; 179.0 (real 247.4); 0.00% (20.74%) | MEASURED | `finished/t_nytimes_s42/gate/best.json`, `eda/summary.json`, `copy_share.json`; job `wgan-synthetic-20261221T123624Z-049bbd` | 2026-12-21 23:36 |
| NYTimes, arm TT, selected checkpoint (step 81,000): the four statistics; effective rank; copy share (held-out real) | 57.34, 1.2190, 1.87, 0.7328; 214.5 (real 247.4); 0.00% (20.74%) | MEASURED | `finished/tt_nytimes_s42/gate/best.json`, `eda/summary.json`, `copy_share.json`; job `wgan-synthetic-20261221T123627Z-e5e633` | 2026-12-22 06:33 |
| SIFT: real in the same jobs (passes all four bands): LID, contrast, hubness skew, IVF Gini | 17.74, 2.2673, 1.88, 0.3040 | MEASURED | `finished/*_sift_s42/gate/real.json` | same |
| SIFT, arm C, selected checkpoint (step 97,000): the four statistics; effective rank; copy share (held-out real) | 17.39, 2.2615, 1.93, 0.2896; 27.7 (real 28.0); 0.00% (2.75%) | MEASURED | `finished/c_sift_s42/gate/best.json`, `eda/summary.json`, `copy_share.json`; job `wgan-synthetic-20261221T123629Z-dcd68a` | 2026-12-22 09:55 |
| SIFT, arm T, selected checkpoint (step 1,000): the four statistics; effective rank; copy share (held-out real) | 15.56, 2.7090, 1.26, 0.2110; 13.1 (real 28.0); 0.00% (2.75%) | MEASURED | `finished/t_sift_s42/gate/best.json`, `eda/summary.json`, `copy_share.json`; job `wgan-synthetic-20261221T123631Z-c1a0cf` | 2026-12-22 14:44 |
| SIFT, arm TT, selected checkpoint (step 100,000): the four statistics; effective rank; copy share (held-out real) | 10.74, 3.0963, 0.90, 0.2496; 25.7 (real 28.0); 0.00% (2.75%) | MEASURED | `finished/tt_sift_s42/gate/best.json`, `eda/summary.json`, `copy_share.json`; job `wgan-synthetic-20261221T123633Z-9321a7` | 2026-12-22 21:56 |
| GloVe: real in the same jobs (passes all four bands): LID, contrast, hubness skew, IVF Gini | 35.08, 1.3894, 5.64, 0.5807 | MEASURED | `finished/*_glove_s42/gate/real.json` | same |
| GloVe, arm C, selected checkpoint (step 8,000): the four statistics; effective rank; copy share (held-out real) | 35.96, 1.3726, 4.46, 0.6166; 94.2 (real 94.6); 0.00% (0.00%) | MEASURED | `finished/c_glove_s42/gate/best.json`, `eda/summary.json`, `copy_share.json`; job `wgan-synthetic-20261221T123635Z-7a81f6` | 2026-12-23 01:07 |
| GloVe, arm T, selected checkpoint (step 4,000): the four statistics; effective rank; copy share (held-out real) | 35.06, 1.3892, 3.10, 0.6064; 90.9 (real 94.6); 0.00% (0.00%) | MEASURED | `finished/t_glove_s42/gate/best.json`, `eda/summary.json`, `copy_share.json`; job `wgan-synthetic-20261221T123637Z-97607b` | 2026-12-23 05:37 |
| GloVe, arm TT, selected checkpoint (step 8,000): the four statistics; effective rank; copy share (held-out real) | 27.30, 1.5546, 3.30, 0.4309; 65.5 (real 94.6); 0.00% (0.00%) | MEASURED | `finished/tt_glove_s42/gate/best.json`, `eda/summary.json`, `copy_share.json`; job `wgan-synthetic-20261221T123639Z-8babc5` | 2026-12-23 12:49 |
| SIFT, arm C, seed 1, selected checkpoint (step 75,000): the four statistics (3 of 4 bands; hubness skew above the band, also at the last step, 2.28); effective rank; copy share (held-out real) | 17.38, 2.2506, 2.17, 0.2925; 27.9 (real 28.0); 0.00% (2.77%) | MEASURED | `finished/c_sift_s1/gate/best.json`, `gate/last.json`, `eda/summary.json`, `copy_share.json`; job `wgan-synthetic-20261224T022512Z-523d92` | 2026-12-24 05:54 |
| SIFT, arm C under the reading fixed before the runs | seed-dependent (passes at seed 42, fails hubness skew at seed 1): not admitted | MEASURED | the two rows above for seeds 42 and 1 | 2026-12-24 |
| GloVe, arm C, seed 1, selected checkpoint (step 9,000): the four statistics (4 of 4 bands; the last step fails hubness skew, 3.28); effective rank; copy share (held-out real) | 35.86, 1.3770, 4.35, 0.5983; 94.1 (real 94.6); 0.00% (0.00%) | MEASURED | `finished/c_glove_s1/gate/best.json`, `gate/last.json`, `eda/summary.json`, `copy_share.json`; job `wgan-synthetic-20261224T022514Z-e48415` | 2026-12-24 09:05 |
| GloVe, arm C under the reading fixed before the runs | admitted: passes all four bands at seeds 42 and 1, no run flagged | MEASURED | the rows for seeds 42 and 1 | 2026-12-24 |
| Arm C: training rate on the GTX 1080 on NYTimes, SIFT, GloVe | 8.62 steps/s (3.22 h); 8.32 steps/s (3.34 h); 8.78 steps/s (3.16 h) | MEASURED | `finished/<run>/run_metadata.json` (`timing`) | 2026-12-21 to 2026-12-23 |
| Arm T: training rate on the GTX 1080 on NYTimes, SIFT, GloVe | 5.67 steps/s (4.90 h); 5.79 steps/s (4.80 h); 6.18 steps/s (4.50 h) | MEASURED | `finished/<run>/run_metadata.json` (`timing`) | 2026-12-21 to 2026-12-23 |
| Arm TT: training rate on the GTX 1080 on NYTimes, SIFT, GloVe | 4.01 steps/s (6.92 h); 3.88 steps/s (7.17 h); 3.87 steps/s (7.17 h) | MEASURED | `finished/<run>/run_metadata.json` (`timing`) | 2026-12-21 to 2026-12-23 |
| CPU stand-in run of arm T on NYTimes: bands passed of 4 at steps 1,000, 2,000, 3,000, 4,000, 5,000, 6,000, 7,000, 8,000, 10,000*, 15,000* (* not selected by the trainer) | 0, 2, 1, 2, 2, 3, 2, 1, 2, 2 | MEASURED on CPU; a partial run, superseded by the GPU run | `cpu-preview/t_nytimes_s42/gate_checks.json` | 2026-12-23 17:26 to 2026-12-24 01:24 |
| CPU stand-in run of arm T on SIFT: bands passed of 4 at steps 1,000 (* not selected by the trainer) | 2 | MEASURED on CPU; a partial run, superseded by the GPU run | `cpu-preview/t_sift_s42/gate_checks.json` | 2026-12-23 18:27 to 2026-12-23 18:27 |
| CPU stand-in run of arm T on GloVe: bands passed of 4 at steps 1,000, 4,000 (* not selected by the trainer) | 4, 3 | MEASURED on CPU; a partial run, superseded by the GPU run | `cpu-preview/t_glove_s42/gate_checks.json` | 2026-12-23 18:30 to 2026-12-24 00:54 |
| Arm C's NYTimes checkpoint sampled and measured again on the laptop: the four statistics | 39.56, 1.3358, 0.79, 0.4024 (0 of 4 bands); real reads the same four numbers as on the box | MEASURED | `eda_report` and `check_gate` on 50,000 rows from the copied `best_generator.pt`; main checkout `runs/generic/laptop-measure/c_nytimes_s42/`, not committed | 2026-12-23 17:22 |
| NYTimes: principal directions that hold nine tenths of the variance: real; arms C, T, TT | 221; 77, 155, 185 | MEASURED | `spectrum/nytimes.json` (laptop; samples regenerated from the copied checkpoints) | 2026-12-23 |
| NYTimes: the trainer's LID target at the gate's conditions, against the band's upper bound | 59.1 to 61.3 against 58.81 | MEASURED | CPU stand-in run: `cpu-preview/t_nytimes_s42/gate_checks.json` against `history.json` (ten checkpoints) | 2026-12-23 to 2026-12-24 |
| NYTimes, arm T, GPU run: LID of the selected step 5,000 in the trainer's evaluation and at the gate's conditions; trainer's real | 59.3 and 61.76; 59.44 | MEASURED | `finished/t_nytimes_s42/run_metadata.json`, `gate/best.json` | 2026-12-21 |
| GloVe, arm C: median critic gap over the first and the last 25,000 steps; largest difference between the critic's means on training and held-out rows in any run | 0.32 and 0.53; 0.0144 | MEASURED | `finished/c_glove_s42/run_metadata.json`; all nine `run_metadata.json` | 2026-12-21 to 2026-12-23 |
| Pilots of arms T and TT on NYTimes: both pass 5 of 5 criteria; LID at step 3,000; rates | 46.49 and 18.95 (needs 14.86); 5.66 and 3.91 steps/s | MEASURED | `pilots/*/pilot.json`, `pilots/*/run_metadata.json` | 2026-12-21 15:13, 15:26 |
| Seed 1 for arm C on SIFT and GloVe: queued; expected to finish | 02:25 on 2026-12-24; about 09:15 | queued: MEASURED; finish: ESTIMATE (unverified), from the seed-42 times of 3.34 h and 3.16 h | `gpuq submit` on `tig-gpu-vast`: jobs `wgan-synthetic-20261224T022512Z-523d92`, `wgan-synthetic-20261224T022514Z-e48415` | 2026-12-24 02:25 |
| Round 2 queued: two pilots and nine cells at commit `73ff28a`; expected finish of the NYTimes cells and of all nine | 03:13 on 2026-12-24; about 01:00 on 2026-12-25 and 07:30 on 2026-12-26 | queued: MEASURED; finishes: ESTIMATE (unverified), from round 1's run times | `gpuq submit` on `tig-gpu-vast`: jobs `wgan-synthetic-20261224T031320Z-eda4cc` to `...031341Z-37a190`, cancelled while pending and resubmitted unchanged at 06:22 as `...062231Z-3327ff` to `...062247Z-6bad4c`, behind the arm T SIFT pilot `...061155Z-0bc7eb` (finishes move by about 1.5 h, ESTIMATE (unverified)); results under `/workspace/generic-generator-r2/` | 2026-12-24 03:13 |
| Round 2's pilots of arms T and TT on NYTimes: verdict; LID at step 3,000 (needs 13.99); rates; the real they aim at | pass 5 of 5 each; 47.13 and 20.02; 5.53 and 3.89 steps/s; LID 55.9742, contrast 1.2705, hubness skew 2.5288, IVF Gini 0.7767, which is the gate's real | MEASURED | `round2/pilots/*/pilot.json`, `round2/pilots/*/run_metadata.json` (`gate_reference`); jobs `wgan-synthetic-20261224T062231Z-3327ff`, `wgan-synthetic-20261224T062233Z-6f87f0` | 2026-12-24 10:42, 10:55 |
| Round 2, NYTimes, arm C, selected checkpoint (step 99,000): the four statistics (1 of 4 bands: hubness skew inside); last step; effective rank; copy share (held-out real) | 39.87, 1.3348, 3.25, 0.3911; last step 39.81, 1.3342, 2.10, 0.4364 (1 of 4); 102.6 (real 247.4); 0.00% (20.74%) | MEASURED | `round2/finished/c_nytimes_s42/gate/best.json`, `gate/last.json`, `eda/summary.json`, `copy_share.json`; job `wgan-synthetic-20261224T062235Z-0f4cf2` at `73ff28a` | 2026-12-24 14:17 |
| Round 2, NYTimes, arm C: hubness skew on the trainer's evaluation from step 5,000 to 90,000 (median), at steps 99,000 and 100,000; round 1 over steps 85,000 to 100,000 | 0.87; 3.71 and 1.66; 0.73 to 0.85 | MEASURED | `round2/finished/c_nytimes_s42/run_metadata.json`; `finished/c_nytimes_s42/run_metadata.json` | 2026-12-24 |
| Round 2, NYTimes, arm T, selected checkpoint (step 4,000): the four statistics (2 of 4 bands: LID and contrast inside); last step; effective rank; copy share (held-out real) | 55.64, 1.2408, 1.59, 0.6512; last step 22.22, 1.4301, 1.66, 0.4454 (0 of 4); 155.6 (real 247.4); 0.00% (20.74%) | MEASURED | `round2/finished/t_nytimes_s42/gate/best.json`, `gate/last.json`, `eda/summary.json`, `copy_share.json`; job `wgan-synthetic-20261224T062236Z-f2001d` at `73ff28a` | 2026-12-24 19:16 |
| Round 2, NYTimes, arm T: the trainer's evaluation of step 4,000 against the measurement job's; evaluations of 100 with 0, 1, 2, 3, 4 statistics inside their bands; LID peak and its step; LID at step 50,000 | 55.72, 1.2403, 1.56, 0.6495 against 55.64, 1.2408, 1.59, 0.6512; 76, 13, 9, 2, 0; 69.9 at step 9,000; 18.6 | MEASURED | `round2/finished/t_nytimes_s42/run_metadata.json`, `gate/best.json` | 2026-12-24 |
| Round 2, NYTimes, arm TT, selected checkpoint (step 75,000): the four statistics (3 of 4 bands: IVF Gini 0.028 below); last step; effective rank; copy share (held-out real) | 56.38, 1.2224, 2.46, 0.7319; last step 47.70, 1.2620, 1.91, 0.6271 (1 of 4); 215.2 (real 247.4); 0.00% (20.74%) | MEASURED | `round2/finished/tt_nytimes_s42/gate/best.json`, `gate/last.json`, `eda/summary.json`, `copy_share.json`; job `wgan-synthetic-20261224T062238Z-e03e9e` at `73ff28a` | 2026-12-25 02:23 |
| Round 2, NYTimes, arm TT: evaluations of 100 with 0, 1, 2, 3, 4 statistics inside their bands; steps of those with 3; largest IVF Gini and its step | 53, 25, 14, 8, 0; 69,000 to 78,000; 0.7364 at step 70,000 | MEASURED | `round2/finished/tt_nytimes_s42/run_metadata.json` | 2026-12-25 |
| Round 2, SIFT, arm C, selected checkpoint (step 96,000): the four statistics (4 of 4 bands); last step (4 of 4); effective rank; copy share (held-out real) | 17.50, 2.2561, 2.00, 0.2909; last step 17.45, 2.2556, 2.05, 0.2853; 27.6 (real 28.0); 0.00% (2.75%) | MEASURED | `round2/finished/c_sift_s42/gate/best.json`, `gate/last.json`, `eda/summary.json`, `copy_share.json`; job `wgan-synthetic-20261224T062240Z-5c25df` at `73ff28a` | 2026-12-25 05:46 |
| Round 2, SIFT, arm C, seed 1: queued; expected to finish | 05:51 on 2026-12-25; about 12:00 on 2026-12-26 | queued: MEASURED; finish: ESTIMATE (unverified), behind the five remaining seed-42 cells | `gpuq submit` on `tig-gpu-vast`: job `wgan-synthetic-20261225T055134Z-dc00fd` | 2026-12-25 05:51 |
| Round 2, SIFT, arm C, seed 1, selected checkpoint (step 69,000): the four statistics (3 of 4 bands; hubness skew above the band, whose upper bound is 2.0549); last step (3 of 4, hubness skew above); effective rank; copy share (held-out real); finished (the row above estimated about 12:00) | 17.37, 2.2605, 2.07, 0.2936; last step 17.31, 2.2638, 2.10, 0.2867; 27.9 (real 28.0); 0.00% (2.77%); 11:31 on 2026-12-26 | MEASURED | `round2/finished/c_sift_s1/gate/best.json`, `gate/last.json`, `eda/summary.json`, `copy_share.json`, `provenance.json`; job `wgan-synthetic-20261225T055134Z-dc00fd` at `73ff28a` | 2026-12-26 11:31 |
| Round 2, SIFT, arm C under the reading fixed before the runs | seed-dependent (passes at seed 42, fails hubness skew at seed 1): not admitted, as in round 1 | MEASURED | the two round-2 rows for seeds 42 and 1 | 2026-12-26 |
| SIFT, arm C, hubness skew at the selected checkpoint in its four runs (round 1 seeds 42 and 1, round 2 seeds 42 and 1); the band's upper bound | 1.93, 2.17, 2.00, 2.07; 2.0549 | MEASURED | `finished/c_sift_s42/gate/best.json`, `finished/c_sift_s1/gate/best.json`, `round2/finished/c_sift_s42/gate/best.json`, `round2/finished/c_sift_s1/gate/best.json`; `gates/sift.yaml` | 2026-12-26 |
| Round 2, SIFT, arm C, seeds 42 and 1: evaluations of 100 with all four statistics inside their bands; with hubness skew above its band; hubness skew at the evaluation of seed 1's selected step | 61 and 48; 11 and 27; 2.12 | MEASURED | `round2/finished/c_sift_s42/run_metadata.json`, `round2/finished/c_sift_s1/run_metadata.json` | 2026-12-26 |
| Round 2, SIFT, arm T, selected checkpoint (step 1,000): the four statistics (0 of 4 bands; identical to round 1's selected sample); last step (1 of 4: IVF Gini inside); effective rank; copy share (held-out real) | 15.56, 2.7090, 1.26, 0.2110; last step 12.09, 2.9553, 1.21, 0.2951; 13.1 (real 28.0); 0.00% (2.75%) | MEASURED | `round2/finished/t_sift_s42/gate/best.json`, `gate/last.json`, `eda/summary.json`, `copy_share.json`; job `wgan-synthetic-20261224T062241Z-24db83` at `73ff28a` | 2026-12-25 10:24 |
| Round 2, SIFT, arm TT, selected checkpoint (step 29,000): the four statistics (0 of 4 bands); last step (0 of 4); effective rank; copy share (held-out real) | 11.06, 3.1923, 0.87, 0.2465; last step 10.21, 3.2956, 0.71, 0.2320; 21.1 (real 28.0); 0.00% (2.75%) | MEASURED | `round2/finished/tt_sift_s42/gate/best.json`, `gate/last.json`, `eda/summary.json`, `copy_share.json`; job `wgan-synthetic-20261224T062243Z-4ff5ce` at `73ff28a` | 2026-12-25 17:24 |
| Round 2, GloVe, arm C, selected checkpoint (step 11,000): the four statistics (4 of 4 bands); last step (3 of 4: hubness skew below); effective rank; copy share (held-out real) | 35.17, 1.3828, 4.44, 0.5965; last step 32.74, 1.4037, 3.04, 0.5402; 93.9 (real 94.6); 0.00% (0.00%) | MEASURED | `round2/finished/c_glove_s42/gate/best.json`, `gate/last.json`, `eda/summary.json`, `copy_share.json`; job `wgan-synthetic-20261224T062244Z-0a2871` at `73ff28a` | 2026-12-25 20:41 |
| Round 2, GloVe, arm T, selected checkpoint (step 4,000): the four statistics (4 of 4 bands; round 1's selected step 4,000 read 35.06, 1.3892, 3.10, 0.6064); last step (0 of 4); effective rank; copy share (held-out real) | 36.58, 1.3732, 3.98, 0.6306; last step 24.20, 1.5322, 1.73, 0.4648; 91.2 (real 94.6); 0.00% (0.00%) | MEASURED | `round2/finished/t_glove_s42/gate/best.json`, `gate/last.json`, `eda/summary.json`, `copy_share.json`; job `wgan-synthetic-20261224T062246Z-191259` at `73ff28a`; `finished/t_glove_s42/gate/best.json` | 2026-12-26 01:14 |
| Round 2, GloVe, arm TT, selected checkpoint (step 35,000): the four statistics (0 of 4 bands; round 1's selected sample read 27.30, 1.5546, 3.30, 0.4309); last step (0 of 4); evaluations of 100 with any statistic inside its band; effective rank; copy share (held-out real) | 25.72, 1.6024, 3.20, 0.4307; last step 9.56, 2.0702, 1.64, 0.3060; 0; 60.5 (real 94.6); 0.00% (0.00%) | MEASURED | `round2/finished/tt_glove_s42/gate/best.json`, `gate/last.json`, `run_metadata.json`, `eda/summary.json`, `copy_share.json`; job `wgan-synthetic-20261224T062247Z-6bad4c` at `73ff28a`; `finished/tt_glove_s42/gate/best.json` | 2026-12-26 08:15 |
| Round 2, GloVe: evaluations of 100 with all four statistics inside their bands, arm C and arm T; arm T's evaluations with none inside | 52 and 2 (steps 1,000 and 4,000); 93 | MEASURED | `round2/finished/c_glove_s42/run_metadata.json`, `round2/finished/t_glove_s42/run_metadata.json` | 2026-12-26 |
| Round 2, GloVe, seed 1 for arms C and T: queued; expected to finish | 03:39 on 2026-12-26; about 15:00 and 19:40 on 2026-12-26 | queued: MEASURED; finishes: ESTIMATE (unverified), behind arm TT on GloVe and arm C's seed 1 on SIFT | `gpuq submit` on `tig-gpu-vast`: jobs `wgan-synthetic-20261226T033926Z-9578a0`, `wgan-synthetic-20261226T033928Z-8d48a0` | 2026-12-26 03:39 |
| Round 2, GloVe, arm C, seed 1, selected checkpoint (step 12,000): the four statistics (4 of 4 bands); last step (3 of 4: hubness skew below the band, whose lower bound is 3.4630); effective rank; copy share (held-out real); finished (the row above estimated about 15:00) | 35.10, 1.3820, 3.75, 0.5943; last step 32.49, 1.4069, 2.99, 0.5602; 94.1 (real 94.6); 0.00% (0.00%); 14:48 on 2026-12-26 | MEASURED | `round2/finished/c_glove_s1/gate/best.json`, `gate/last.json`, `eda/summary.json`, `copy_share.json`, `provenance.json`; job `wgan-synthetic-20261226T033926Z-9578a0` at `73ff28a` | 2026-12-26 14:48 |
| Round 2, GloVe, arm C under the reading fixed before the runs | passes all four bands at seeds 42 and 1, not flagged: admitted, as in round 1 | MEASURED | the two round-2 rows for seeds 42 and 1 | 2026-12-26 |
| Round 2, GloVe, arm C, seeds 42 and 1: evaluations of 100 with all four statistics inside their bands; with hubness skew below its band; seed 1's last step with all four inside | 52 and 28; 45 and 70; 76,000 | MEASURED | `round2/finished/c_glove_s42/run_metadata.json`, `round2/finished/c_glove_s1/run_metadata.json` | 2026-12-26 |
| Round 2, GloVe, arm T, seed 1, selected checkpoint (step 87,000): the four statistics (2 of 4 bands: hubness skew below its lower bound of 3.4630, IVF Gini below its lower bound of 0.5339); last step (1 of 4: IVF Gini inside); effective rank; copy share (held-out real); finished (an earlier row estimated about 19:40) | 34.89, 1.3954, 2.30, 0.5105; last step 38.80, 1.3540, 3.17, 0.5943; 90.4 (real 94.6); 0.00% (0.00%); 19:20 on 2026-12-26 | MEASURED | `round2/finished/t_glove_s1/gate/best.json`, `gate/last.json`, `eda/summary.json`, `copy_share.json`, `provenance.json`; job `wgan-synthetic-20261226T033928Z-8d48a0` at `73ff28a` | 2026-12-26 19:20 |
| Round 2, GloVe, arm T under the reading fixed before the runs | seed-dependent (passes at seed 42, fails hubness skew and IVF Gini at seed 1): not admitted | MEASURED | the two round-2 rows for seeds 42 and 1 | 2026-12-27 |
| Round 2, GloVe, arm T, seed 1: evaluations of 100 with all four statistics inside their bands; with none inside; LID at the evaluations of steps 20,000 and 100,000 | 1 (step 4,000); 80; 19.5 and 38.9 | MEASURED | `round2/finished/t_glove_s1/run_metadata.json` | 2026-12-27 |
| Round 2's admissions (all four bands at seeds 42 and 1, not flagged) | arm C on GloVe only, the same as round 1 | MEASURED | the admission rows above for SIFT arm C, GloVe arm C and GloVe arm T; no other cell passes at seed 42 | 2026-12-27 |
| The SIFT pilot round 3 takes its recipe from (arm T, 30,000 steps), selected checkpoint (step 13,000); last step; loss at both | 17.29, 2.2804, 1.79, 0.2903 (4 of 4 bands); 16.07, 2.3415, 1.72, 0.2661 (1 of 4); 3.3 and 8.9 | MEASURED | `round3/recipe-pilot/t_sift_lr_s42/gate/*.json`; job `wgan-synthetic-20261224T061155Z-0bc7eb`, measured on the laptop | 2026-12-24 |
| Round 3's pilot of arm T on NYTimes: verdict; LID at step 3,000 (needs 13.99) | passes 5 of 5; 72.34 | MEASURED | `round3/pilots/pilot_t_nytimes_s42/pilot.json`; job `wgan-synthetic-20261226T065836Z-ef9b4b` at `878ca1b` | 2026-12-26 19:29 |
| Round 3, NYTimes, arm C, seed 42, selected checkpoint (step 19,000): the four statistics; last step; loss at both; evaluations of 100 with all four inside their bands; effective rank; copy share (held-out real) | 56.01, 1.2334, 2.42, 0.7173 (3 of 4 bands); 51.35, 1.2564, 11.51, 0.6773 (1 of 4); 3.8 and 43.7; 1; 192.5 and 172.3 (real 247.4); 0.00% and 0.00% (20.74%) | MEASURED | `round3/finished/c_nytimes_s42/gate/*.json`, `eda/summary.json`, `copy_share.json`, `run_metadata.json`; job `wgan-synthetic-20261226T065844Z-a001c6` at `878ca1b` | 2026-12-27 19:36 |
| Round 3, NYTimes, arm T, seed 42, selected checkpoint (step 26,000): the four statistics; last step; loss at both; evaluations of 100 with all four inside their bands; effective rank; copy share (held-out real) | 61.92, 1.2168, 2.24, 0.7144 (2 of 4 bands); 65.44, 1.2040, 2.13, 0.7446 (1 of 4); 8.7 and 10.6; 0; 184.2 and 197.5 (real 247.4); 0.00% and 0.00% (20.74%) | MEASURED | `round3/finished/t_nytimes_s42/gate/*.json`, `eda/summary.json`, `copy_share.json`, `run_metadata.json`; job `wgan-synthetic-20261226T065843Z-a57b55` at `878ca1b` | 2026-12-27 16:15 |
| Round 3, SIFT, arm C, seed 42, selected checkpoint (step 100,000): the four statistics; last step; loss at both; evaluations of 100 with all four inside their bands; effective rank; copy share (held-out real) | 17.77, 2.2305, 2.06, 0.2851 (3 of 4 bands); 17.77, 2.2305, 2.06, 0.2851 (3 of 4); 4.3 and 4.3; 43; 28.0 and 28.0 (real 28.0); 0.00% and 0.00% (2.75%) | MEASURED | `round3/finished/c_sift_s42/gate/*.json`, `eda/summary.json`, `copy_share.json`, `run_metadata.json`; job `wgan-synthetic-20261226T065839Z-156b53` at `878ca1b` | 2026-12-27 03:28 |
| Round 3, SIFT, arm T, seed 42, selected checkpoint (step 10,000): the four statistics; last step; loss at both; evaluations of 100 with all four inside their bands; effective rank; copy share (held-out real) | 17.90, 2.2578, 1.90, 0.3122 (4 of 4 bands); 16.21, 2.3403, 1.66, 0.2809 (3 of 4); 1.3 and 8.2; 8; 27.1 and 28.0 (real 28.0); 0.00% and 0.00% (2.75%) | MEASURED | `round3/finished/t_sift_s42/gate/*.json`, `eda/summary.json`, `copy_share.json`, `run_metadata.json`; job `wgan-synthetic-20261226T065837Z-00933c` at `878ca1b` | 2026-12-27 00:07 |
| Round 3, SIFT, arm T, seed 1, selected checkpoint (step 12,000): the four statistics; last step; loss at both; evaluations of 100 with all four inside their bands; effective rank; copy share (held-out real) | 17.66, 2.2667, 1.87, 0.2978 (4 of 4 bands); 16.25, 2.3347, 1.73, 0.3099 (3 of 4); 0.8 and 5.5; 10; 27.1 and 28.0 (real 28.0); 0.00% and 0.00% (2.77%) | MEASURED | `round3/finished/t_sift_s1/gate/*.json`, `eda/summary.json`, `copy_share.json`, `run_metadata.json`; job `wgan-synthetic-20261227T132951Z-946263` at `878ca1b` | 2026-12-28 00:14 |
| Round 3, GloVe, arm C, seed 42, selected checkpoint (step 78,000): the four statistics; last step; loss at both; evaluations of 100 with all four inside their bands; effective rank; copy share (held-out real) | 35.06, 1.3814, 4.14, 0.5873 (4 of 4 bands); 34.81, 1.3830, 3.86, 0.6028 (4 of 4); 8.1 and 10.7; 86; 94.3 and 94.3 (real 94.6); 0.00% and 0.00% (0.00%) | MEASURED | `round3/finished/c_glove_s42/gate/*.json`, `eda/summary.json`, `copy_share.json`, `run_metadata.json`; job `wgan-synthetic-20261226T065841Z-e7b566` at `878ca1b` | 2026-12-27 11:15 |
| Round 3, GloVe, arm C, seed 1, selected checkpoint (step 75,000): the four statistics; last step; loss at both; evaluations of 100 with all four inside their bands; effective rank; copy share (held-out real) | 35.01, 1.3834, 4.02, 0.6095 (4 of 4 bands); 34.46, 1.3894, 3.94, 0.5921 (4 of 4); 9.8 and 9.9; 85; 94.2 and 94.2 (real 94.6); 0.00% and 0.00% (0.00%) | MEASURED | `round3/finished/c_glove_s1/gate/*.json`, `eda/summary.json`, `copy_share.json`, `run_metadata.json`; job `wgan-synthetic-20261227T132953Z-cc76e2` at `878ca1b` | 2026-12-28 08:09 |
| Round 3, GloVe, arm T, seed 42, selected checkpoint (step 43,000): the four statistics; last step; loss at both; evaluations of 100 with all four inside their bands; effective rank; copy share (held-out real) | 35.32, 1.4177, 3.88, 0.5440 (4 of 4 bands); 38.23, 1.3809, 5.10, 0.6074 (4 of 4); 11.7 and 5.9; 60; 70.1 and 81.5 (real 94.6); 0.00% and 0.00% (0.00%) | MEASURED | `round3/finished/t_glove_s42/gate/*.json`, `eda/summary.json`, `copy_share.json`, `run_metadata.json`; job `wgan-synthetic-20261226T065840Z-4a7549` at `878ca1b` | 2026-12-27 08:02 |
| Round 3, GloVe, arm T, seed 1, selected checkpoint (step 72,000): the four statistics; last step; loss at both; evaluations of 100 with all four inside their bands; effective rank; copy share (held-out real) | 35.09, 1.4313, 6.49, 0.5967 (3 of 4 bands); 37.62, 1.3922, 5.22, 0.5845 (4 of 4); 4.9 and 3.9; 31; 69.2 and 76.6 (real 94.6); 0.00% and 0.00% (0.00%) | MEASURED | `round3/finished/t_glove_s1/gate/*.json`, `eda/summary.json`, `copy_share.json`, `run_metadata.json`; job `wgan-synthetic-20261227T132952Z-22ff92` at `878ca1b` | 2026-12-28 04:51 |
| Round 3's admissions (all four bands at seeds 42 and 1, not flagged) | arm T on SIFT and arm C on GloVe | MEASURED | the round-3 rows above; no other cell passes at both seeds | 2026-12-28 |
| Loss at the last step of arm T on NYTimes in rounds 1, 2 and 3 | 8.7, 50.4, 10.6 | MEASURED | the report's ranking table, from each run's `gate/last.json` and `gate/real.json` | 2026-12-28 |
| Round 2's selection target equals the gate's real on NYTimes, SIFT and GloVe | largest difference 0.0 over the four statistics | MEASURED | four-step runs of `configs/generic-r2/c_*_s42.yaml` on the laptop: `run_metadata.json` (`gate_reference.real`) against `finished/c_*_s42/gate/real.json` | 2026-12-24 03:05 |
| Round 1, steps 60,000 to 100,000: LID trend per 10,000 steps for arm T on NYTimes, SIFT, GloVe; for arm TT on NYTimes | -1.8, -0.21, -0.57; +0.9 (standard error 0.44) | MEASURED | least-squares fit over the 41 evaluations in each `finished/<run>/run_metadata.json` | 2026-12-24 |
| Our checks of `tig-gpu-vast` were refused; the owner's ordinary login worked | from 15:41 on 2026-12-23; at 02:23 on 2026-12-24 | MEASURED | `ssh -o IdentitiesOnly=yes -o IdentityAgent=none -i ~/.ssh/tig_id tig-gpu-vast` (refused); `ssh tig-gpu-vast` (worked) | 2026-12-23 to 2026-12-24 |
| Admitted rungs: NYTimes `v3` and `v0`; SIFT `v4`; GloVe `v1` over five seeds | see the report's tables | QUOTED, not measured here | band comments in `gates/nytimes.yaml`, `gates/sift.yaml`, `gates/glove.yaml` | set 2026-09-17 |
| MPPCA: ranges per corpus; 8 of 18 cells pass the GloVe bands | see the report's tables | QUOTED, not measured here | `docs/results/shallow-baselines/README.md` on branch `shallow-baselines` | 2026-12-18 |

## Files

- `finished/<run>/`: each run's small files, copied from the box by tar stream. Each matches
  `SHA256SUMS`, which the job wrote on the box. `SHA256SUMS` also lists the checkpoints and
  samples, which are not committed (hash-verified copies of each run's `best_generator.pt`,
  `checkpoint_step_100000.pt` and `eda/eda_report.html` are in the main checkout under
  `runs/generic/<run>/`, which git ignores).
- `pilots/`: the two pilots' verdicts, configs and metadata.
- `round2/`, `round3/`: the same layout for the later rounds. `round3/recipe-pilot/` is the SIFT pilot that round 3
  takes its recipe from.
- `cpu-preview/`: the CPU stand-in runs of arm T from 2026-12-23, when the box refused our
  key: `history.json` (parsed from the job's log) and `gate_checks.json` (checkpoints
  measured at the gate's conditions on the laptop). Superseded by `finished/` for every
  verdict.
- `spectrum/`: the variance spectrum of real and of each arm's selected sample, from the
  `spectrum` step of the report script.
- `reference_runs.json`: the admitted NYTimes rung's evaluation history, copied from
  `docs/results/nytimes-v3/` and `docs/results/nytimes-v3-seed42-100k/`, drawn in grey in the
  training figure.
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
