# Is the output ReLU why the transformer arms fail SIFT?

No. We built samples that change only the zeros and measured them at the SIFT gate's locked
conditions: each transformer arm fails all four bands with its ReLU, without it, and with the
share of zeros set to real's. Real SIFT with as many zeros as arm TT, and arm C with a ReLU
added, both still pass. So the transformer arms' SIFT samples are wrong before the ReLU acts,
and for arm TT the evidence points at the set-transformer critic.

Measured on the laptop on 2026-12-26 from the round-2, seed-42 selected checkpoints (round 2
at `73ff28a`; the copies in the main checkout's `runs/generic-r2/` pass their `SHA256SUMS`).

## Why we asked

On SIFT the transformer generator ends in a ReLU (`model.output_nonneg: true`, fixed by the
data) and arm C's MLP does not, so the step from arm C to arms T and TT changes the generator
and the output map together. Both transformer arms also produce more exact zeros than real
(TT 43%, T 36%, real 23%), so the ReLU was a candidate cause.

## What we did

`probe.py` samples each arm's selected checkpoint with EMA weights, 50,000 rows from latent
seed 42, on the CPU. The CPU draws different latents from the GPU job's, so the as-sampled
rows are new rows from the same generator; arm TT's read LID 11.08 here against 11.06 in the
job. From each transformer arm we take the readout before the ReLU and build three samples:
as the job samples it (`_post`), with the ReLU removed (`_pre`), and with the readout shifted
down so that its zero share equals real's (`_shift`). We also add a ReLU to arm C, and we zero
the smallest entries of 50,000 real rows until their zero share equals arm TT's
(`real_sparse`). Every sample is put back on the unit sphere. `run.sh` then measures all of
them with `src.eval.eda_report` under the flags of `scripts/generic_job.sh` step 8.

## Result

Bands are those of `gates/sift.yaml`; `y` marks a statistic inside its band, in the order
LID, contrast, hubness skew, IVF Gini.

| sample | zeros | negative | effective rank | LID | contrast | hubness | IVF Gini | bands |
|---|---|---|---|---|---|---|---|---|
| real (the report's draw) | 0.230 | 0 | 28.0 | 17.74 | 2.267 | 1.88 | 0.3040 | yyyy |
| real, our draw | 0.230 | 0 | 28.0 | 17.68 | 2.267 | 1.94 | 0.3065 | yyyy |
| real, zeroed to 43% | 0.431 | 0 | 28.2 | 17.85 | 2.254 | 1.97 | 0.2980 | yyyy |
| C as sampled (step 96,000) | 0 | 0.106 | 27.7 | 17.39 | 2.258 | 2.01 | 0.2929 | yyyy |
| C with a ReLU | 0.106 | 0 | 27.7 | 17.37 | 2.260 | 2.00 | 0.2984 | yyyy |
| TT as sampled (step 29,000) | 0.431 | 0 | 21.1 | 11.08 | 3.182 | 0.86 | 0.2345 | .... |
| TT, ReLU removed | 0 | 0.431 | 18.0 | 10.41 | 3.251 | 0.66 | 0.1831 | .... |
| TT, zeros matched to real | 0.230 | 0 | 18.8 | 10.84 | 3.206 | 0.62 | 0.1947 | .... |
| T as sampled (step 1,000) | 0.358 | 0 | 13.2 | 15.47 | 2.702 | 1.22 | 0.2218 | .... |
| T, ReLU removed | 0 | 0.358 | 11.7 | 15.34 | 2.644 | 1.01 | 0.1546 | .... |
| T, zeros matched to real | 0.230 | 0 | 12.2 | 15.59 | 2.676 | 1.11 | 0.1931 | .... |

- **Extra zeros alone do not move the gate statistics.** Real SIFT with 43% zeros, and arm C
  with a ReLU, pass all four bands, so a generator could carry the ReLU and still pass.
- **Both transformer arms are wrong before the ReLU.** Removing it, or shifting the readout so
  that the zero share is real's, leaves every statistic outside its band.
- **The extra zeros are spread over the coordinates.** Each arm has one coordinate that is
  zero in more than 99% of rows, and the per-coordinate zero shares correlate with real's
  (0.86 for TT, 0.83 for T), so the ReLU has not killed outputs.
- **The two arms fail in different ways.** Arm T's selected sample spans too few directions
  (effective rank 12 to 13 against real's 28), while arm TT's spans more (18 to 21) but its
  neighbours are far too close (LID about 11, contrast about 3.2).

## Arm TT's critic

These numbers come from the committed `round2/finished/<arm>_sift_s42/run_metadata.json`,
which are byte-identical to the copies the probe sampled from.

| arm | logged steps with a negative Wasserstein estimate | evaluations scoring generated above real training rows |
|---|---|---|
| C | 0 of 401 | 0 of 100 |
| T | 30 of 401 (7%) | 8 of 100 |
| TT | 338 of 401 (84%) | 93 of 100 |

The trainer logs the estimate as E[D(real)] − E[D(fake)] on the batch, before the critic step.
A negative value therefore means that the critic scores a fresh generated batch above a real
one, so arm TT's critic does not separate the two for almost the whole run. The entropy of its
first attention block stays between 5.72 and 6.15 nats against ln 512 = 6.24. This means that
each row attends to nearly the whole batch evenly, so the critic sees little of the neighbour
structure that LID, contrast and hubness measure. Arm C's critic is handed each row's 20
nearest neighbours instead. We have not tested this explanation by changing the critic.

## Files

- `probe.py`, `run.sh`: the probe; `bash run.sh PYTHON OUT RUNS REAL` from the repo root with
  the repo on `PYTHONPATH`. The samples are written to `OUT` and are not committed.
- `probe.json`: zero profiles of every sample, the readout shifts and the selected steps.
- `summary.json`: the `eda_report` summary of all eleven sets, with paths made relative.
