# One generator and critic for every corpus: the three-corpus test

Status: approved by the owner on 2026-12-21, with 100,000 steps for every run and
`tig-gpu-vast` as the box. The owner approved the direction in chat on 2026-12-20: a
transformer generator and a set critic used unchanged on every corpus, tested first on SIFT,
GloVe and NYTimes. A builder check read the draft on 2026-12-20; its seven questions are
answered in the text. Plan: `docs/ai/plans/2026-12-21-generic-generator.md`.

Branch `generic-generator`, from `origin/main` at `0764333`.

## Intent

Each family's admitted rung has its own generator, critic and regularizers:

| family, rung | generator | critic | regularizers |
|---|---|---|---|
| SIFT `v4` | `structured_gated` | `per_vector` | distance (0.1), log-ratio LID (0.015) |
| GloVe `v1` | `mlp` | `per_vector` | spectrum (5.0) |
| NYTimes `v3` | `spherical` | `neighbourhood_set` | none |
| scout_kv `v2` | `book_latent` | token critic and window critic | none |

Each of these parts was built after probing one corpus, so a new family (GIST and OpenAI
have no rung) needs the same work again. The owner wants one design that generalises, so
that a new corpus does not need a new architecture.

The per-family parts do two jobs. They fix the output's support (exact zeros on SIFT, unit
norm on the angular families), and they give training a view of a set of rows, which a
per-vector critic cannot see (the neighbourhood critics and the three regularizers all read
a batch). We therefore test a design that does both jobs in a general way: a transformer
generator whose output map follows from two facts about the data, and a critic that scores a
set of rows.

If the design is admitted by the three gates, the next step is scout_kv, where the same
generator would take the distilled student's features as context
(`docs/results/scout-kv/distill/README.md` on branch `scout-kv-distill`). That step is not
part of this spec.

## Goals

- A generator and a critic defined once, whose configs for SIFT, GloVe and NYTimes differ
  only in the `data` block, `output_dir` and one output-map key that the trainer checks
  against the data (`model.output_nonneg`, see Generator).
- Each arm trained on the three families at seed 42, and at seed 1 where seed 42 passes,
  measured with the family's gate and reported beside the admitted rung and the MPPCA
  baseline.
- A control arm that tells us whether the new generator is needed, or whether the existing
  set critic with a plain MLP generator is already enough.

## Non-goals

- scout_kv, OpenAI, GIST and DEEP.
- A context input (the student's features, a cluster code), a paired critic, and a diffusion
  sampler. The generator's token interface leaves room for a context token; we do not build it.
- A rung on any family's ladder. The configs are instruments. Whether a result becomes a
  rung is the owner's decision (`AGENTS.md`, "What requires a human").
- Beating the admitted rungs. Being admitted by the same bands is the test.

## Anti-goals

- A per-family value in the `model` or `training` block that we choose. That would bring the
  per-family design back under another name. The one `model` key that differs,
  `output_nonneg`, is fixed by the data and refused if it contradicts them.
- Any change to `gates/*.yaml`, to an existing config, or to what an existing
  `generator_type` or `critic_type` does.
- Tuning on the canonical gate. If we change a hyperparameter after seeing a gate result, the
  change applies to all three families and the runs are reported as a new round beside the
  first.
- Generated rows that depend on each other. On these corpora the rows have no order, and a
  generator whose rows attend to each other could arrange one batch to satisfy the set critic.
  That arrangement would not carry over to a corpus assembled from many batches.

## Constraints

- **The box is `tig-gpu-vast`** (the owner's choice, 2026-12-21): one GTX 1080 with 8 GB,
  no persistent volume, so results are copied off as each run finishes. On 2026-12-20 no GPU
  host answered. tig-adi has the corpora and a gpuq project but no GPU.
- **The design must fit an 8 GB card** (my call). SIFT `v4` at 100,000 steps ran on an
  RTX 3060 Ti in about 2 h 26 min (`docs/results/sift-v4-x100k-retrain/README.md`).
- **Corpora.** `sift_1m.npy`, `glove_250k.npy`, `nytimes_250k.npy` and
  `nytimes_250k_l2_clean.npy` are on the laptop under `~/TIG/wgan-synthetic/data/`. They are
  staged on the box by tar stream and checked with `sha256sum` before any run.
- **NYTimes trains and measures on different files.** `v3` trains on `nytimes_250k.npy` with
  `drop_zero_rows: true`, and the gate measures against `nytimes_250k_l2_clean.npy`
  (`gates/nytimes.yaml`). We keep both as they are.
- **`training.amp: false`.** The set critics require it (`PROJECT_DOCUMENTATION.md`,
  `critic_type`).
- **One training per card at a time.** The trainer takes a lock on the card, so the runs are
  queued, not launched in parallel.
- **k-means differs between machines** (GloVe real IVF Gini 0.6000 on tig-adi and 0.5807 on
  the laptop, `docs/results/shallow-baselines/README.md` on branch `shallow-baselines`). Each
  job therefore also measures real on its own machine.
- **The admitted rungs are compared through committed summaries.** We do not retrain them.
  No SIFT GAN samples survive (todo 7dcb5a).
- **`shallow-baselines` and `ranking-transfer` are not merged.** We read their committed
  results for the comparison and do not depend on their code.

## Approaches

- **A. Transformer generator with independent rows, and a set critic (chosen).** The
  transformer in the generator works inside one row. The critic is where rows meet.
- **B. The student's shape with noise as input:** a sequence of random vectors in, a sequence
  of rows out. Dropped for these corpora, because the rows have no order and the generator
  could coordinate a batch (see Anti-goals). It stays a candidate for scout_kv, where tokens
  have positions.
- **C. One set of weights for all corpora,** told which corpus to imitate by a few real rows
  given as context. Dropped: the context rows can be copied, and it is a much larger project.
- **D. A cluster code with a paired critic.** With a code this coarse the real and generated
  row are independent given the code, so a critic that sees both can do no better than the
  difference of two single-row scores, which is the WGAN loss. This reduces to a conditional
  WGAN and can be added later as a context token.

## Design

### What stays as it is

The loop of `src/train/train_wgan_gp.py`, the WGAN-GP loss, `gradient_penalty` (which bounds
the gradient of the batch's summed score per row for a batch-dependent critic),
`select_on: gate`, the samplers and `src/eval/check_gate.py`. The two new parts are a
`generator_type` and a `critic_type`, built by `build_generator` and `build_critic`. Every
existing type keeps its behaviour.

### Generator (my call, open to correction)

```
z, 512 per row  →  split into 16 tokens of 32
each token: Linear 32 → 256, plus a learned embedding of its index
4 pre-norm transformer blocks, self-attention among the 16 tokens of the same row
    (4 heads, MLP hidden 1,024, no dropout)
flatten 16 × 256 = 4,096  →  Linear 4,096 → D
output map (below)
```

- **Rows are independent.** Attention runs only among the tokens of one row, so row `i`
  depends on `z_i` alone.
- **One linear readout from all tokens to the whole row.** We do not split the row's
  coordinates into chunks, because the coordinates of GloVe and NYTimes have no order. The
  distilled student reads out in the same way.
- **Output map from two data facts.** If the corpus is non-negative (SIFT), the readout is
  followed by a ReLU inside the generator, which gives exact zeros. If the corpus is
  unit-norm, the trainer's existing `normalize_l2` follows, as it does today under
  `model.output_normalize`.
- **`model.output_nonneg` (name left to the builder) switches the ReLU.** It sits in the
  `model` block beside `output_normalize`, because `build_generator` receives only that block
  (`src/models/generator.py:624`, called from the trainer and two samplers) and a checkpoint
  is rebuilt from `run_config.yaml` (`AGENTS.md`, invariant 4). The samplers therefore need no
  change. The trainer checks the key against the training rows in both directions: it refuses
  `true` when a row has a negative entry, and `false` when no row has one. So the value is
  fixed by the data and is not ours to choose. The key is required with the new generator
  type and refused with every other, so existing configs are untouched. Arm C's `mlp`
  therefore has no ReLU on SIFT, as SIFT's dense rungs did not, and on SIFT the step from
  arm C to arm T includes the ReLU.
- **Size:** about 4 to 5 million parameters at D up to 256 (ESTIMATE, unverified).

Why this might cover the hand-built variants: each of them lets one quantity derived from
the noise modulate another. On SIFT a per-vector scalar shifts every gate, on NYTimes the
trunk shapes the tangent direction, and the linear skip adds a full-rank path from noise to
output. Attention between noise tokens is a general form of the modulation, and the linear
readout gives every token a direct path to the output. This is a hypothesis; the test is
what checks it.

### Critic (my call, open to correction)

```
a batch of n rows, all real or all generated
each row: Linear D → 256
3 pre-norm transformer blocks, self-attention across the n rows
    (4 heads, MLP hidden 1,024, no dropout, no positional information)
per row: the existing Critic MLP on [row, its output token]  →  one score per row
```

- **Same interface as `neighbourhood_set`:** one score per row that depends on the batch, so
  `score_population` and `gradient_penalty` are used unchanged.
- **No positional information,** so the scores do not depend on the order of the rows.
- **Why attention can see neighbourhoods:** for unit-norm rows the inner product is monotone
  in the distance, so dot-product attention on linear maps of the rows can weight near rows
  more. The trainer logs the mean attention entropy of the first block, so we can see whether
  the critic uses it.
- **The gradient penalty differentiates twice through the critic.** A unit test must show
  that this runs through the attention implementation chosen.
- **One mixing weight per batch in the gradient penalty (added 2026-12-21, approved by the
  owner).** `gradient_penalty` mixes each real row with a generated row using a random
  weight per row. Every mixed batch then holds rows at all weights, so all mixed batches
  have about the same batch-level statistics, and a critic that pools over the batch is
  never penalised on the path from an all-generated batch to an all-real one. On the
  laptop CPU (NYTimes, seed 42, one run each, MEASURED 2026-12-21) the Wasserstein
  estimate of arm TT reached 211,201 at step 300 with one weight per row, and stayed
  within 0.78 over 400 steps with one weight per batch. With one weight per batch the
  mixed batch moves along the whole path, so the score gap between the two batches is
  bounded by the mean distance between their paired rows. The key is
  `model.critic_gp_alpha: batch`, read by this critic only; every other critic keeps one
  weight per row and draws the same random stream as before.

### Arms

| arm | generator | critic | new code |
|---|---|---|---|
| C (control) | `mlp`, latent 128, hidden 512, 1,024, 1,024 | `neighbourhood_set`, k 20, edge 128, max pool | none |
| T | transformer | `neighbourhood_set`, as in C | generator |
| TT | transformer | set transformer | generator and critic |

No arm uses a regularizer. From C to T only the generator changes, and from T to TT only the
critic changes (with the way its gradient penalty mixes rows, see Critic), so a difference
between two arms has one cause. Arm C is my addition: it uses
only existing code, and without it a pass by T or TT could be the set critic's doing.

One `training` block for every arm and family. Where the three admitted configs agree we
take their value: batch 512, `n_critic` 3, learning rate 1e-4 for both networks, betas
(0, 0.9), `lambda_gp` 5, `amp: false`, `eval_every` 1,000, holdout fraction 0.05, critic MLP
1,024, 512, 256. Where they differ we fix one value (my calls): `select_on: gate` (NYTimes
`v3` uses it) and `ema_decay: 0.999` (SIFT `v4` sets it; GloVe `v1` and NYTimes `v3` do not
set the key).

Run length is 100,000 generator steps for every run (the owner's decision, 2026-12-21). The
admitted runs differ here: GloVe `v1` and NYTimes `v3` are 30,000-step runs, but SIFT's bands
admit `v4` only at 100,000 steps (`gates/sift.yaml`, `configs/sift/v4_sift1m_x100k.yaml`).
At 30,000 steps we could not tell a SIFT miss from undertraining. A longer run cannot lose a
good early checkpoint, because `select_on: gate` keeps the best evaluation of the whole run.

Each family's `data` block is copied from its admitted config: `configs/sift/v4_sift1m.yaml`
with the corpus path changed to `data/sift_1m.npy`, `configs/glove/v1.yaml` and
`configs/nytimes/v3.yaml`.

Seeds 42 and 1 (my call; scout_kv `v2` used the same pair). We run seed 42 for all nine
cells (3 arms × 3 families) first. We then run seed 1 only for the cells that passed at seed
42, because a cell that failed at seed 42 cannot be admitted (see Reading). That is 9 to 18
runs.

### Pilot, before the grid

Arms T and TT on NYTimes, seed 42, 3,000 steps each. NYTimes is where earlier rungs
collapsed (`v1` fell to LID 5 against 56 for real). Arm C uses existing code and needs no
pilot. A pilot run passes if all of the following hold, read from the training log and not from
the canonical gate:

1. Every logged loss is finite through step 3,000.
2. `selection_score` is finite at the step-3,000 evaluation.
3. `gate_fake_lid_median` at step 3,000 is at least a quarter of `gate_real_lid_median`.
4. Peak GPU memory is below 8 GB. We also record the steps per second.
5. (Added 2026-12-21, my call.) The logged Wasserstein estimate stays within 10 in
   magnitude. The rows are unit-norm, so two of them are at most 2 apart, and a critic
   that the gradient penalty holds to slope 1 cannot separate real from generated by much
   more. A 300-step run of arm TT on the laptop reached an estimate of 211,201 with every
   loss finite and the generated LID near real, so criteria 1 to 3 would have passed it.

The trainer logs `collapse_stats` but compares them with nothing, so these criteria are the
pilot's own rule.

If a pilot run fails, we may change the learning rate, `lambda_gp`, the depth or the width.
A change to the learning rate or `lambda_gp` applies to every arm, so arm C then departs from
the admitted configs' values, and we say so in the report. A change to the depth or width of
a part applies to every arm that uses the part. The values are fixed and committed before the
grid starts.

Time: SIFT `v4` took about 2 h 26 min for 100,000 steps on an 8 GB card. If arm C runs at
that rate and the transformer arms are 1 to 4 times slower, the nine seed-42 runs take 22 to
66 GPU-hours, and the seed-1 runs up to as much again (ESTIMATE, unverified). We replace
this figure with the pilot's before starting.

### Measurement

For each run we measure the gate-selected checkpoint (`best_generator.pt`) and the last
step, both with the EMA weights. `best_generator.pt` already holds them. The last-step
checkpoint holds the live weights and the EMA shadow (`ema_params`), and
`src/sample/generate.py` loads the live ones, so the measurement script loads the shadow
through the trainer's `load_ema_into_model`. The existing samplers are not changed.

1. Sample and measure at the family's locked conditions (N 20,000, k 100, hub k 10,
   `nlist` 256), then `python -m src.eval.check_gate --dataset <family> --run-dir <run_dir>`.
2. Measure real in the same job on the same machine. A verdict counts only if real passes all
   four bands there. If real fails a band on the training box, we copy the samples off by tar
   stream, check them with `sha256sum`, and measure on tig-adi, where real passed all three
   gates on 2026-12-18 (`docs/results/shallow-baselines/README.md`). We do not touch the
   bands.
3. Two memorisation readouts (my addition, since copying would pass any gate that compares
   statistics):
   - **Generator copy share (decides admission).** For the measured sample, the share of
     rows that lie within 0.01 of a training row, in L2 between unit-norm rows. 0.01 is the
     project's constant for an exact copy on that scale (`DEFAULT_DISTANCE_FLOOR` in
     `src/models/critic.py`). We compute the same share for the holdout rows. A run is
     flagged if the sample's share is above 1% and above twice the holdout's. The holdout
     comparison matters on NYTimes, whose training file keeps its exact duplicates, so real
     holdout rows also sit on training rows.
   - **Critic gap (reported, decides nothing).** At each evaluation, the critic's mean score
     over 8 batches of training rows and over 8 batches of holdout rows, and their difference
     divided by the difference between the real and generated scores. A critic that
     recognises training rows shows a gap that grows. We plot it and do not threshold it,
     because its effect on the generator is what the copy share measures.

   The gate's `near_duplicate_fraction` looks for duplicates inside the measured set, so it
   does not cover either case.

Each job copies its results to a directory outside the job's checkout and writes a
`SHA256SUMS` file, as the shallow-baseline jobs did.

### Reading, fixed before the runs

- An arm is **admitted on a family** if its gate-selected checkpoint passes all four bands at
  both seeds. A pass at one seed is reported as seed-dependent.
- **The design is supported** if arm T or TT is admitted on SIFT, GloVe and NYTimes. GloVe
  carries little weight on its own, because MPPCA also passes the GloVe bands and the owner
  decided on 2026-12-19 to claim less for GloVe.
- **If arm C is admitted wherever T or TT is,** the transformer generator is not what was
  needed, and the general design is the MLP with the existing set critic.
- **If no arm is admitted on a family,** we report each statistic against its band, beside
  the admitted rung (the values in `gates/<family>.yaml`) and the nearest MPPCA cell, and say
  in which direction each failing statistic misses.
- A run flagged by the generator copy share is reported as such and does not count as
  admitted.
- We claim gate admission only. Todo 7dcb5a records that NYTimes `v3_best` passes its bands
  and is still easier than real for HNSW (branch `ranking-transfer`, not checked here), so a
  pass says nothing yet about index cost.

## Decided by the owner, 2026-12-21

- **Run length:** 100,000 steps for every run.
- **The box:** `tig-gpu-vast`.

## Left to the builder

- The names of the two types and their config keys, and the module layout.
- Where the instrument configs live (suggested: `configs/generic/<arm>_<family>.yaml`, with a
  test that the configs of one arm differ only in `data`, `output_dir` and
  `model.output_nonneg`, as
  `tests/test_scout_kv_configs.py` does for scout_kv).
- CPU tests with tiny shapes. At least: the generator's row `i` does not change when `z_j`
  changes; the critic's scores are permuted when its rows are permuted; the non-negative flag
  is refused when the data contradict it; the gradient penalty's backward pass runs through
  the new critic; a checkpoint reloads from `run_config.yaml`.
- The job script for one family's runs, and how the queue on the chosen box is used.
- The report: one self-contained HTML file with a README holding the claim table.
- Updating `PROJECT_DOCUMENTATION.md` (`generator_type`, `critic_type`) when the code lands.

## Round 2: the trainer's evaluation at the gate's conditions

Approved by the owner on 2026-12-24, after the nine seed-42 runs of round 1 were read
(`docs/results/generic-generator/README.md`).

### Why

`select_on: gate` keeps the checkpoint whose LID and contrast are closest to real in the
trainer's own evaluation. That evaluation measures the run's held-out rows, and the gate
measures something else:

| | trainer, round 1 | gate |
|---|---|---|
| real rows | the held-out 5% of the training file | 20,000 rows of the family's gate file |
| NYTimes real file | as shipped, exact duplicates kept | the cleaned corpus |
| rows measured | 12,490 (NYTimes), 50,000 (SIFT), 12,500 (GloVe) | 20,000 |

On NYTimes the trainer's real therefore reads LID 59.44 where the gate's reads 55.97, and
the trainer's target corresponds to an LID above the band. In round 1 the trainer selected
step 5,000 of arm T on NYTimes, where its own evaluation read 59.3, and that checkpoint
reads 61.76 at the gate's conditions (band 53.21 to 58.81).

### What changes

One optional key, `training.gate_reference_path`: the family's gate file. When it is set:

- **The real side is the gate's own real rows.** We pick them the way `eda_report` does for
  a gate measurement: 50,000 rows of the file drawn with seed 42, L2-normalised, then cut
  to 20,000 with seed 42 inside `ann_difficulty.compute`. We measured on 2026-12-24 that
  this reproduces the gate's real statistics exactly on all three corpora (largest
  difference 0.0 against the nine jobs' `gate/real.json`).
- **The generated side is 20,000 rows** at each evaluation, measured with the same seed.
- **The score is unchanged**: the relative gaps of LID and contrast, summed. Scoring
  hubness skew and IVF Gini as well would bring selection closer to choosing by the gate
  itself, and hubness skew swings between evaluations (1.3 to 3.1 in one run), so we do
  not.

Nothing else changes: the training rows, the holdout, the critic readouts and the other
evaluation statistics are as before, and so is `select_on: gate` without the key. The bands
and every existing config are untouched.

The trainer refuses the key unless `select_on` is `gate`, the run is unflagged, the rows are
L2-normalised and neither centred nor whitened, and the generator's output is normalised:
under any other setting the generated rows and the gate's rows are not in the same space.

### Runs

- Configs in `configs/generic-r2/`, with the same names as round 1 and differing from them
  in that key alone. Results under `/workspace/generic-generator-r2/`.
- The two pilots are run again, because a pilot's verdict covers a model and training
  block and the training block has changed.
- The nine cells at seed 42 and 100,000 steps, the three NYTimes cells first. Seed 1 for
  the cells that pass, as in round 1.
- The reading is the one fixed before round 1. Round 2 is reported beside round 1, as the
  anti-goal on tuning requires for a change made after seeing a gate result.

### Not part of round 2

Run length stays 100,000 steps. Over the last 40,000 steps of round 1 arm T moves away from
real on all three corpora, so a longer run would not help it; arm TT on NYTimes is the one
cell still improving at step 100,000.

## Round 3: a lower generator learning rate with a warmup

Approved by the owner on 2026-12-26, after a pilot of arm T on SIFT and after round 2's
seed-42 cells for arms C and T were read.

### Why

In rounds 1 and 2 arm T moves away from real during training. On SIFT we ran a 30,000-step
pilot (`configs/generic-pilots/t_sift_lr_s42.yaml`) with a lower generator learning rate and
a warmup. Its selected checkpoint, step 13,000, passes all four SIFT bands, where arm T
passed none in either round. However, its last step passes one of four, so we do not know
whether the new recipe holds for a full run.

### What changes

`training.lr_g` goes from 1e-4 to 2.5e-5, and `training.lr_g_warmup_steps` is 2,000. The
critic's learning rate stays at 1e-4. The change applies to all three families and to arm C
as well as arm T, so that a gain for arm T can be told apart from a gain that any generator
gets from this recipe. Everything else is as in round 2.

### Runs

- Configs in `configs/generic-r3/`, with the same names as round 2 and differing from them
  in those two keys alone. Results under `/workspace/generic-generator-r3/`.
- Arm T's NYTimes pilot again, because its verdict covers one training block. Then arms T
  and C on SIFT, GloVe and NYTimes at seed 42 and 100,000 steps. Seed 1 only for a cell that
  passes, as before.

### Reading, fixed before the runs

- The gate reading is the one fixed before round 1.
- Beside it we rank the cells by loss: the mean over the four statistics of
  |ln(generated / real)| x 100, at the gate's conditions, for the selected checkpoint and for
  the last step. We compare each cell with its round-2 namesake.
- The recipe helps arm T on a corpus if both losses are lower than in round 2. If only the
  selected checkpoint improves, arm T still drifts, and the next thing to test is decaying
  the learning rate after the warmup.

### Not part of round 3

- Arm TT, because the pilot tested the recipe on arm T only.
- Separating the lower rate from the warmup. The two change together, so round 3 cannot say
  which of them matters.

## Pilot: decaying the generator's learning rate

Approved by the owner on 2026-12-28, after round 3 was read. One run, not a round.

### Why

In round 3 arm T passes SIFT's bands near step 10,000 and then settles off target: LID stays near
16.2 against 17.7 for real, and the last step fails hubness skew at both seeds. On GloVe arm T
missed admission at seed 1 because of which checkpoint was selected, while its last step passed. If
the last step were reliable, we could judge it and the selection would not matter.

### What changes

`training.lr_g_decay: cosine`: after the 2,000-step warmup the generator's learning rate falls from
2.5e-5 to zero at step 100,000. The critic's rate stays at 1e-4. Everything else is
`configs/generic-r3/t_sift_s42.yaml`. The config is `configs/generic-decay-pilot/t_sift_s42.yaml`,
and the results go to `/workspace/generic-decay-pilot/`.

### Reading, fixed before the run

We judge the last step at the gate's conditions, and the median loss of the trainer's ten
evaluations from step 91,000 to 100,000. Round 3's same run reads 8.2 at the last step (3 of 4
bands) and 7.0 for that median; round 3's arm C reads 4.3 and 4.4.

- **Decay works on SIFT**: the last step passes all four bands and the median is at or below 4.4.
  We then propose a round with decay on all three corpora, judged at the last step.
- **Decay helps in part**: the median is below 7.0 but one of the two conditions fails.
- **Decay does not help**: the median is 7.0 or higher.

This is one seed, so any of these readings needs seed 1 before it is a result.

### Result, 2026-12-28

By the rule above, **decay helps in part**. The median loss is 2.6 (bound 4.4), but the last step
passes three of the four bands: LID 16.88, contrast 2.294 and hubness skew 1.863 pass, and IVF Gini
reads 0.2561 against a lower bound of 0.2796. The last step's loss is 6.1. Every trainer evaluation
from step 81,000 on has all four statistics inside the bands. LID ends at 16.8 against 17.7 for real,
so the drift is smaller but not gone. No copying is flagged.

The Gini miss is mostly the clustering seed. The gate clusters the rows once, with k-means seed 42.
We clustered the same 20,000 generated rows with seeds 0 to 19 as well: the mean is 0.296 (standard
deviation 0.012, range 0.274 to 0.323) and 18 of 20 are inside the band. Real SIFT, measured the same
way, has mean 0.304 (0.015) and 19 of 20 inside, so real rows can fail this band too. With the mean
Gini on both sides the last step's loss would be 2.5. We looked at this after seeing the verdict, so
it does not change the verdict. It does mean that a single clustering is too noisy to decide a run.

### Seed 1, and averaging IVF Gini over clustering seeds

Approved by the owner on 2026-12-28, after the result above. We run the same config at seed 1
(`configs/generic-decay-pilot/t_sift_s1.yaml`), and from this run on we take the gate's IVF Gini as
the mean over 20 k-means seeds (0 to 19) on the same 20,000 rows, for real and generated rows alike.
The bands do not change: each is centred on the mean of ten draws of real, and averaging moves the
spread and not the centre. We report the single-seed value (seed 42) beside the mean. The trainer's
own evaluations keep one clustering, so seed 1 trains exactly as seed 42 did.

We submitted seed 1 at `87f3755`, before `--ivf-seeds` existed, so the job itself writes the
single-seed gate. We then measure its last sample again with `--ivf-seeds 20`, and that is the reading
the rule uses.

Reading for seed 1, fixed before the run. Round 3's arm T at seed 1 reads 5.5 at the last step and
6.6 for the median over steps 91,000 to 100,000.

- **Decay works at seed 1**: the last step passes all four bands with the averaged Gini, and the
  median is at or below 4.4. We then propose the round with decay on all three corpora.
- **Decay helps in part**: the median is below 6.6 but one of the two conditions fails.
- **Decay does not help**: the median is 6.6 or higher.

Seed 42's verdict stays "helps in part". Its last step would pass with the averaged Gini (0.296), but
we changed the measurement after seeing that run, so only seed 1 tests the new rule.

### Result of seed 1, 2026-12-29

By the rule above, **decay works at seed 1**. The last step passes all four bands: LID 16.85, contrast
2.297, hubness skew 1.793, and averaged IVF Gini 0.295 (0.331 with the single clustering, which would
have failed the upper bound of 0.3283). The median loss is 3.0 (bound 4.4; round 3 reads 6.6). No
copying is flagged. The single clustering failed seed 42 for a low Gini and seed 1 for a high one,
while the two averages agree to within 0.001.

LID still ends about 5% below real at both seeds, so a small part of the drift remains.

## Round 4: decaying the generator's learning rate, on all three corpora

Prepared on 2026-12-28 while the decay pilot's seed 1 was training. The owner's instruction that day:
"if it works queue the other runs, keep running experiments w the gpu until I stop you to review
progress". So we queue this round only if seed 1 reads "decay works" by the rule above.

- **What changes**: `training.lr_g_decay: cosine`, for arms C and T. Configs in `configs/generic-r4/`
  differ from their round-3 namesakes in that key alone. Results go to
  `/workspace/generic-generator-r4/`.
- **Runs**: arm T's NYTimes pilot, then arms T and C at seed 42 on all three corpora, and seed 1 for a
  cell whose last step passes. Arm T on SIFT is not run again: the decay pilot's two runs have the same
  configs. The NYTimes pilot decays over its own 3,000 steps, so it checks that the arm trains and
  says nothing about the full schedule.

Reading, fixed before the runs:

- We judge the **last step**, with IVF Gini averaged over 20 clustering seeds. A cell is admitted when
  its last step passes all four bands at seeds 42 and 1 and is not flagged for copying. The selected
  checkpoint is reported beside it and decides nothing.
- We rank the cells by the last step's loss and by the median loss of the trainer's evaluations from
  step 91,000 to 100,000, against their round-3 namesakes. Decay helps an arm on a corpus if both are
  lower. Round 3's last steps were measured with one clustering, so we measure them again with 20
  before comparing.

Queued on 2026-12-29 at commit `6107122`. We queued seed 1 of every cell behind the seed-42 runs, and
not only of the cells that pass, so that the card does not stand idle between readings. The admission
rule is unchanged. A pending seed-1 run may be cancelled if its cell fails at seed 42.

### First cell of round 4: arm T on GloVe, seed 42

Read on 2026-12-29. The last step fails three of four bands: LID 44.55, contrast 1.318 and averaged
IVF Gini 0.668 miss, hubness skew 6.09 passes. Its loss is 12.6 and the late median is 12.1, against 5.8
and 5.2 in round 3. So decay hurts arm T on GloVe at this seed, and the cell is not admitted. LID is
38 to 39 until step 60,000 and then climbs as the generator's rate falls. On SIFT LID also rose in that
stretch, from 16.4 to 16.8, but there it started below real, so the rise helped.

### Second cell of round 4: arm C on SIFT, seed 42

Read on 2026-12-29. The last step passes all four bands: LID 17.91, contrast 2.227, hubness skew 1.938
and averaged IVF Gini 0.3015. Nothing is flagged for copying. Its loss is 1.63 and the late median is
3.02, against 2.87 and 4.43 in round 3, where the last step missed hubness. So decay helps arm C on SIFT
at this seed, and seed 1 decides whether we admit the cell. LID ends 1% above real and rises only from
17.7 to 17.8 after step 40,000, so we do not see the climb that arm T shows on GloVe.

### Third cell of round 4: arm T on NYTimes, seed 42

Read on 2026-12-29. The last step fails all four bands: LID 82.25, contrast 1.158, hubness skew 1.079
and averaged IVF Gini 0.857. Nothing is flagged for copying. Its loss is 34.9 and the late median is
35.1, against 11.3 and 12.6 in round 3, so decay hurts arm T on NYTimes at this seed and the cell is
not admitted. The selected checkpoint, from step 12,000, also fails (hubness and Gini).

The two failures of arm T look alike. In both, the critic's Wasserstein estimate is mostly negative
until step 80,000 and turns positive after it (medians over the last 10,000 steps: 0.067 on GloVe and
0.070 on NYTimes, against -0.025 and -0.060 in round 3), and LID climbs over the same steps. This is
what we would see if the critic outruns the slowed generator, but it does not prove it. On NYTimes
the loss was already above round 3 by step 20,000, when the rate had barely fallen, and one run cannot
tell whether decay or the spread between runs caused that part.

We cancel the cell's seed-1 run, because the cell can no longer be admitted, and use the slot for the
both-decay probe on NYTimes below.

### Fourth and fifth cells of round 4: arm C on GloVe and NYTimes, seed 42

Read on 2026-12-30. Nothing is flagged for copying in either run.

- **GloVe**: the last step passes all four bands. Its loss is 5.98 and the late median is 8.92, against
  9.96 and 11.74 in round 3, so decay helps at this seed and seed 1 decides whether we admit the cell.
  LID ends at 38.19, close to the band's upper end of 38.64.
- **NYTimes**: the last step passes IVF Gini only (LID 66.36, contrast 1.189, hubness skew 6.25). Its
  loss is 28.6 and the late median is 33.0, against 44.9 and 37.1 in round 3. So decay helps at this
  seed, but the cell is not admitted.

At seed 42 decay therefore helps arm C on all three corpora, and arm T on SIFT only. We cancel the
seed-1 runs of arm C on NYTimes and arm T on GloVe, because neither cell can be admitted any more, and
use the slots for the weight-average probe below.

### Arm C on GloVe, seed 1

Read on 2026-12-30. The last step fails one band: contrast is 1.3539 and the band starts at 1.3547. LID
(38.38), hubness skew (4.61) and averaged IVF Gini (0.616) pass, and nothing is flagged for copying. The
rule asks for all four bands at both seeds, so **round 4 does not admit arm C on GloVe**, although the
miss is small. The loss is 9.29 and the late median 9.66, against 9.53 and 10.35 in round 3, so decay
helps at this seed too by the rule, but by far less than at seed 42 (5.98 against 9.96). At both seeds
LID climbs from about 37.2 at mid-run to 38.3 at the end, just inside the band's upper end of 38.64.

### The box was replaced on 2026-12-30

The GTX 1080 box stopped answering at about 14:00 UTC, while arm C's seed-1 run on SIFT was training or
being measured. Nothing from that run had been copied off, so we run it again from the start. The
replacement is an RTX 3060 with the same torch build (2.13.0+cu126) and the same corpora, checked by
hash. These runs use the new card: arm C on SIFT at seed 1, the both-decay run on NYTimes, and the whole
weight-average probe, each after a new pilot where one is required. Their rules compare them with runs
from the GTX 1080. Two runs with one seed already differ on one card, so we do not expect the card to
matter more than that, but we have not measured it.

### Arm C on SIFT, seed 1, and the state of round 4

Read on 2026-12-30, on the RTX 3060. The last step fails one band: hubness skew is 2.0599 and the band
ends at 2.0549. LID (17.78), contrast (2.235) and averaged IVF Gini (0.3028) pass, and nothing is flagged
for copying. So **round 4 does not admit arm C on SIFT**. The loss is 2.77 and the late median 2.84. We
have no round-3 run of this cell at seed 1, so we cannot yet say whether decay helped it.

By the rule, round 4 therefore admits **arm T on SIFT** and nothing else: the decay pilot's two runs, which
stand for that cell, pass all four bands at the last step at both seeds with averaged Gini. Arm C misses by
0.0008 of contrast on GloVe and by 0.005 of hubness on SIFT, each at one seed of two. By loss the two arms
are level on SIFT: the last-step losses are 1.63 and 2.77 for arm C and 2.53 and 3.57 for arm T, and the
late medians are 3.02 and 2.84 against 2.55 and 2.98.

### Seed 1 of the decay comparison, and a check of the new card

Fixed on 2026-12-30, before the runs, under the owner's instruction to keep experiments running. Outside
arm T on SIFT and arm C on GloVe, what we say about decay rests on seed 42. We complete the pairs at seed 1:

- round 3 of arm C on SIFT, and rounds 3 and 4 of arms C and T on NYTimes. The round-4 runs of NYTimes
  and of arm T on GloVe were cancelled earlier because they cannot be admitted. That still holds; they are
  run here only for the comparison.
- round 4 of arm T on GloVe, compared with round 3's 4.08 and 4.75.

Decay **helps** an arm on a corpus if the last-step loss and the late median are both lower than round
3's at both seeds, and **hurts** it if both are higher at both seeds. Anything else is undecided.

We also repeat round 4 of arm C on SIFT at seed 42 on the new card. On the GTX 1080 its last-step loss is
1.63 and its late median 3.02. If either number moves by more than 1.2, which is about the gap between
seeds 42 and 1 in the last-step loss, we stop comparing runs across the two cards and rerun the baselines
we need. Results go to `/workspace/generic-card-check/`. The other runs go to the roots of their rounds.

**The card check passes.** Read on 2026-12-31. On the RTX 3060 the last-step loss is 2.30 and the late
median 2.68, so they move by 0.67 up and 0.34 down, both within 1.2. We therefore keep comparing runs
across the two cards. This is one run of one arm on SIFT, so it does not show that the card is harmless
for arm T or on the other corpora. The rerun also passes all four bands at the last step.

**Arm C on SIFT is undecided.** Read on 2026-12-31. Both seed-1 runs are from the RTX 3060.

| arm C on SIFT | last-step loss, round 3 | last-step loss, round 4 | late median, round 3 | late median, round 4 |
|---|---|---|---|---|
| seed 42 | 2.87 | 1.63 | 4.43 | 3.02 |
| seed 1 | 2.24 | 2.77 | 3.91 | 2.84 |

Three of the four comparisons favour decay, but the last-step loss at seed 1 does not, so the rule leaves it
undecided. That difference is 0.53, which is smaller than the 0.67 that the last-step loss moved in the card
check. The round-3 run at seed 1 passes all four bands at the last step and is not flagged for copying.
Round 3 still does not admit the cell, because its seed-42 run misses hubness (2.057 against 2.0549).

**Decay hurts arm T on GloVe.** Read on 2026-12-31. All four numbers are higher than round 3's.

| arm T on GloVe | last-step loss, round 3 | last-step loss, round 4 | late median, round 3 | late median, round 4 |
|---|---|---|---|---|
| seed 42 | 5.78 | 12.58 | 5.15 | 12.07 |
| seed 1 | 4.08 | 10.72 | 4.75 | 11.38 |

At seed 1 the last step passes hubness skew and IVF Gini and misses LID (44.19) and contrast (1.318).
Nothing is flagged for copying. The loss is lowest near mid-run, at 3.33 around step 50,000, and then rises
as LID climbs from 36.5 to 44.0 while the learning rate falls. The round-4 run at seed 1 is from the
RTX 3060 and the round-3 one from the GTX 1080, but the gap of more than 6 is well above what the
card check moved.

**Round 3 of arm T on NYTimes, seed 1.** Read on 2026-12-31. The last-step loss is 6.99 and the late median
5.83, against 11.25 and 12.56 at seed 42. The last step passes contrast and hubness skew and misses LID
(59.80, the band ends at 58.81) and IVF Gini (0.711, the band starts at 0.760). Nothing is flagged for
copying. The two seeds differ by 4 to 7 points of loss with one recipe, so on this corpus one seed cannot
show a gain of that size.

**Decay hurts arm T on NYTimes, and arm C is undecided.** Read on 2027-01-01.

| NYTimes | last-step loss, round 3 | last-step loss, round 4 | late median, round 3 | late median, round 4 |
|---|---|---|---|---|
| arm T, seed 42 | 11.25 | 34.94 | 12.56 | 35.05 |
| arm T, seed 1 | 6.99 | 29.05 | 5.83 | 31.09 |
| arm C, seed 42 | 44.9 | 28.6 | 37.11 | 33.0 |
| arm C, seed 1 | 11.91 | 30.01 | 13.17 | 28.18 |

Arm T is worse at both seeds. Its seed-1 run has a loss of 6 to 9 until step 80,000, and then LID climbs from
62.6 to 76.8. Arm C is better with decay at seed 42 and worse at seed 1. Both arms' round-4 runs end with LID
between 66 and 82 at both seeds, so the rule is undecided for arm C because round 3's seed-42 run is itself
so poor. Round 3 of arm C at seed 1 passes three bands at the last step and misses IVF Gini (0.724). Nothing
is flagged for copying. With this the decay comparison is complete: decay helps arm T on SIFT and arm C on GloVe,
hurts arm T on GloVe and NYTimes, and is undecided for arm C on SIFT and NYTimes.

## Probe: decaying both rates

Fixed on 2026-12-29, before the runs, under the owner's instruction to keep experiments running.

The critic's rate is constant while the generator's falls to zero, so the ratio of the two goes from 4
to 1 upwards without bound. We ask whether that ratio is what drives LID up. `training.lr_d_decay:
cosine` puts the critic on the generator's curve, so the ratio stays 4 to 1 after the warmup. Configs
in `configs/generic-both-decay/` differ from their round-4 namesakes in that key alone: arm T at seed
42 on GloVe and on SIFT, after the usual NYTimes pilot, which the job script requires for new training
settings. Results go to `/workspace/generic-both-decay/`.

Reading, at the last step with averaged Gini:

- **The ratio drives the climb** if GloVe's median LID over steps 91,000 to 100,000 is at or below
  41.3, halfway between round 3 (38.2) and round 4 (44.4). Otherwise it does not, and the climb comes
  from the generator's own slowing.
- **Decaying both is the better recipe for arm T** if both runs pass all four bands at the last step
  and both late medians are at or below the better of rounds 3 and 4 plus 1 (6.2 on GloVe, 3.6 on
  SIFT). We then run seed 1 of both, and NYTimes.
- One seed each, so neither reading is a result before seed 1.

Added on 2026-12-29, before any both-decay run had started: arm T at seed 42 on NYTimes, run now and not
only after GloVe and SIFT pass, because round 4 failed there in the same way as on GloVe. The ratio
drives the climb on NYTimes too if its median LID over steps 91,000 to 100,000 is at or below 73.8,
halfway between round 3 (65.5) and round 4 (82.1). Its late median loss is compared with 13.6, round 3's
plus 1. Round 3 fails three bands on NYTimes, so we do not expect a pass, and this run does not enter
the "better recipe" rule above.

### Both rates decayed: arm T on GloVe, seed 42

Read on 2026-12-30. The median LID over steps 91,000 to 100,000 is 41.93, above the limit of 41.3, so by
the rule the ratio does not drive the climb. The result is close to the limit: LID ends 2.4 lower than
in round 4 and 3.8 higher than in round 3. The critic's Wasserstein estimate no longer turns positive
at the end (-0.019 over the last 10,000 steps, against 0.067), so that sign change is not needed for LID
to climb. The last step misses LID (41.85) and contrast (1.348), its loss is 11.8 and the late median is
11.1, so decaying both rates is not the better recipe for arm T, whatever the SIFT run gives.

### Both rates decayed: arm T on SIFT, seed 42

Read on 2026-12-30. The last step passes all four bands (LID 16.43, contrast 2.325, hubness skew 1.794,
averaged IVF Gini 0.2926) and nothing is flagged for copying. Its loss is 4.73 and the late median is
6.00, above the limit of 3.6, so on SIFT too decaying both rates is not the better recipe. With the
generator's rate alone decayed the two numbers are 2.53 and 2.55, and in round 3 they are 7.25 and 7.04.

Most of decay's gain on SIFT disappears when the critic slows down as well. The late median LID is 16.33,
against 16.83 with the generator's decay alone and 16.27 in round 3. So on SIFT the rise in LID, and most
of the gain, needs the critic to keep its rate while the generator slows. We set no rule for this before
the run, so it is an observation at one seed. On GloVe the ratio accounts for only part of the rise.

This lowers what we expect from the probe below, before any of its runs has started: decaying both rates
also quietens the generator's final weights, and that gave little on SIFT.

### Both rates decayed: arm T on NYTimes, seed 42

Read on 2026-12-31, on the RTX 3060. The median LID over steps 91,000 to 100,000 is 78.21, above the
limit of 73.8, so by the rule the ratio does not drive the climb on NYTimes. LID jumps from 64 to 78
between steps 20,000 and 40,000, long before either rate is small, and then stays there. The last step
passes IVF Gini only, its loss is 21.9 and the late median is 30.0, against a limit of 13.6. Nothing is
flagged for copying.

## Probe: a longer weight average

Fixed on 2026-12-30, before the runs, under the owner's instruction to keep experiments running.

Decay does two things: it changes training, and it removes the step-to-step noise from the generator's
final weights. A longer weight average removes that noise too, but leaves training as it is. We
therefore rerun round 3's arm T, with its constant rate, and raise `training.ema_decay` from 0.999 to
0.9999, so that the sampled weights average about 10,000 steps in place of 1,000. Configs in
`configs/generic-ema/` differ from their round-3 namesakes in that key alone: seeds 42 and 1 on SIFT and
GloVe, after the usual NYTimes pilot. Results go to `/workspace/generic-ema/`.

Reading, at the last step with averaged Gini, against round 3's last-step loss and late median
(SIFT 7.25 and 7.04 at seed 42, 6.50 and 6.61 at seed 1; GloVe 5.78 and 5.15, 4.08 and 4.75):

- **The average helps arm T on a corpus** if both numbers are lower than round 3's at both seeds.
- **Weight noise explains decay's gain on SIFT** if the late median is at or below the decay pilot's plus
  1 at both seeds (3.55 at seed 42, 3.98 at seed 1).
- **Weight noise explains the LID climb on GloVe** if the median LID over steps 91,000 to 100,000 is at
  or above 41.3 at seed 42. The generator then has a high LID that the noise hides, and slowing it only
  reveals this.
- **It is the better recipe for arm T** if all four runs pass all four bands at the last step. We then
  run NYTimes at both seeds.

### The weight average at seed 42

Read on 2026-12-31, on the RTX 3060. Nothing is flagged for copying in either run.

| arm T, seed 42 | last-step loss, round 3 | last-step loss, longer average | late median, round 3 | late median, longer average | bands passed |
|---|---|---|---|---|---|
| SIFT | 7.25 | 9.77 | 7.04 | 9.06 | 0 of 4 |
| GloVe | 5.78 | 8.36 | 5.15 | 6.72 | 3 of 4 (LID 39.09 misses) |

- The longer average does not help arm T on either corpus: all four numbers are higher than round 3's.
- Weight noise does not explain decay's gain on SIFT: the late median is 9.06 and the limit was 3.55.
- Weight noise does not explain the LID climb on GloVe: the late median LID is 39.26 and the limit was
  41.3.
- It is not the better recipe for arm T.

Each of these rules needed seed 42 to hold, so seed 1 cannot change them. The seed-1 run on SIFT had
already started, so we let it finish. We cancel the one on GloVe.

The seed-1 run on SIFT finished on 2026-12-31 and agrees: its last-step loss is 17.72 and its late median
17.71, against 6.50 and 6.61 in round 3. It passes none of the four bands, and nothing is flagged for
copying. The longer average is therefore worse on SIFT at both seeds.

## Probe: a larger batch

Fixed on 2026-12-31, before the runs, under the owner's instruction to keep experiments running.

No run passes NYTimes at the last step, and the errors there are in the local statistics. The critic
sees each row's 20 nearest neighbours within its batch of 512, which is about 4% of the rows, while the
gate measures LID over the nearest 100 of 20,000, which is 0.5%. So the critic judges neighbourhoods at a
coarser scale than the gate does. We double `training.batch_size` to 1024 and keep the 20 neighbours, so
that they cover about 2%. Configs in `configs/generic-batch/` differ from their round-3 namesakes in that
key alone: arms C and T on NYTimes at seed 42, after the usual pilot. Results go to
`/workspace/generic-batch/`.

Reading, at the last step with averaged Gini, against round 3 (last-step loss and late median 11.25 and
12.56 for arm T, 44.9 and 37.1 for arm C):

- **The larger batch helps an arm** if both numbers are lower than round 3's.
- **It acts through the local scale** if, as well, the median LID over steps 91,000 to 100,000 is closer to
  the real 55.97 than round 3's (65.54 for arm T, 51.28 for arm C). A larger batch also makes the
  gradients less noisy and shows the model twice as many rows, so a lower loss without this says nothing
  about scale.
- If it helps either arm we run seed 1 of that arm, and the same arm on SIFT and GloVe at seed 42.

**Changed on 2026-12-31, before either run of this probe had started.** Round 3's two seeds of arm T on
NYTimes turned out to differ by 4 to 7 points of loss, so we do not read this probe at one seed. We run
seed 1 of both arms whatever seed 42 shows, and compare each seed with round 3 at the same seed (arm T
at seed 1: 6.99 and 5.83, late LID 60.12; arm C at seed 1 is still queued):

- The larger batch **helps** an arm if both numbers are lower than round 3's at both seeds, and **hurts**
  it if both are higher at both seeds. Anything else is undecided.
- It acts through the local scale if it helps and the late LID is also closer to 55.97 at both seeds.
- If it helps an arm, we run that arm on SIFT and GloVe at seed 42.

### The larger batch, arm T at seed 42

Read on 2027-01-01. The last-step loss is 8.94 and the late median 7.11, against 11.25 and 12.56 in round 3,
and the late LID is 59.65 against 65.54. So this seed points to a gain through the local scale, and seed 1
decides. The last step passes LID (58.18), contrast and hubness skew and misses IVF Gini: 0.697, where the
band starts at 0.760 and round 3 had 0.747. Nothing is flagged for copying. The run took 6.3 hours in
place of about 3.2.

### The larger batch, arm C at seed 42

Read on 2027-01-01. The last-step loss is 14.72 and the late median 11.48, against 44.9 and 37.11 in round 3,
and the late LID is 56.58 against 51.28. So this seed also points to a gain through the local scale. Round
3's run at this seed was unusually poor, so seed 1 is the harder comparison: 11.91 and 13.17, with a late
LID of 56.96. The last step passes LID (56.66) and contrast and misses hubness skew (1.686, the band starts
at 2.006) and IVF Gini (0.699, against 0.667 in round 3). Nothing is flagged for copying.

### The larger batch, arm T at seed 1

Read on 2027-01-01. The last-step loss is 8.94 and the late median 11.46, against 6.99 and 5.83 in round 3,
and the late LID is 66.89 against 60.12. Both losses are higher here and both were lower at seed 42, so **the
larger batch is undecided for arm T**, and arm T does not go to SIFT and GloVe with it. The last step
passes hubness skew (2.34) and IVF Gini (0.763) and misses LID (66.56) and contrast (1.1996). Nothing is
flagged for copying.

### The larger batch, arm C at seed 1

Read on 2027-01-01. The last-step loss is 14.40 and the late median 10.04, against 11.91 and 13.17 in round 3.
One is higher and one lower, so **the larger batch is undecided for arm C too**, and the probe ends here: it
takes neither arm to SIFT and GloVe. The last step passes LID (54.81) and contrast and misses hubness skew
(1.737) and IVF Gini (0.688). Nothing is flagged for copying.

### On NYTimes, arm T's Gini follows its LID

This is an observation made on 2027-01-01 after seeing the results, not a rule fixed before them. Over all
seven 100,000-step runs of arm T on NYTimes (two seeds each of rounds 3 and 4 and of the larger batch, and the
both-decay run at seed 42), the last step's averaged Gini is almost a straight line in its LID:

    Gini = 0.3140 + 0.006641 x LID        r = 0.997, largest miss 0.007

So the seed, the decay and the batch size move the model along one line, and real is not on it. At real's LID of
55.97 the line gives a Gini of 0.686, and real has 0.800. To reach the Gini band the line needs a LID of 67.2,
and the LID band ends at 58.81. Where LID is at the top of its band the line gives 0.705, which is 0.056 below
the Gini band. **No run on this line can pass both bands**, so more seeds of these recipes cannot solve
NYTimes. We need a change that moves the model off the line.

## Probe: the critic's neighbourhood size

Fixed on 2027-01-01, before the runs, under the owner's instruction to keep experiments running.

Doubling the batch changes three things at once: the 20 neighbours cover a smaller share of the rows, the
gradients are less noisy, and the model sees twice as many rows. Here we change the share alone, by changing
`model.critic_k` at round 3's batch of 512. With 10 neighbours they cover about 2% of the batch, as in the
larger-batch probe, at about half its cost. We also run 40 neighbours, about 8%, because IVF Gini is too low
in every NYTimes run with a constant rate. Gini measures how unevenly the rows fill k-means cells, which is
about density differences between regions, and a wider neighbourhood may show the critic more of them.
Configs in `configs/generic-k10/` and `configs/generic-k40/` differ from their round-3 namesakes in that key
alone: arm T on NYTimes at seeds 42 and 1, each after its own pilot. Results go to `/workspace/generic-k10/`
and `/workspace/generic-k40/`.

Reading, at the last step with averaged Gini, against round 3 at the same seed (last-step loss and late median
11.25 and 12.56 at seed 42, 6.99 and 5.83 at seed 1; late LID 65.54 and 60.12; Gini 0.7473 and 0.7107):

- A neighbourhood size **helps** if both loss numbers are lower at both seeds, and **hurts** if both are
  higher at both seeds. Anything else is undecided.
- **The share of the batch explains the larger batch's effect** if that probe helps arm T and 10
  neighbours help too, with a late LID closer to 55.97 at both seeds. If the larger batch helps and 10
  neighbours do not, the gain comes from the less noisy gradients or the extra rows.
- **The neighbourhood size controls the clustering error** if Gini at the last step is higher than round
  3's at both seeds for one of the two sizes, and lower at both seeds for the other.
- A size that helps goes to SIFT and GloVe at seed 42, because we want one recipe for all three corpora.

**Added on 2027-01-01, before any run of this probe had started.** A higher Gini can come from a higher LID alone
(see "On NYTimes, arm T's Gini follows its LID"), so the clustering rule above does not show that a size
controls the clustering. We therefore also read each run against the line:

- A size **moves arm T off the line** if the last step's averaged Gini is more than 0.03 above
  0.3140 + 0.006641 x LID at both seeds. The seven earlier runs lie within 0.007 of it. We claim better
  clustering only if this holds.

## Probe: mean pooling in the critic

Fixed on 2027-01-01, before the runs, under the owner's instruction to keep experiments running.

For each row the critic passes its 20 neighbours through an edge network and keeps the maximum of each feature
over them. The maximum depends on one neighbour per feature, so it says little about how far away the
neighbours are on average. That average is what tells a dense region from a sparse one, and a generator whose
regions are too alike in density has too low a Gini. We change `model.critic_edge_pool` from max to mean.
Configs in `configs/generic-meanpool/` differ from their round-3 namesakes in that key alone: arm T on
NYTimes at seeds 42 and 1, after a pilot. Results go to `/workspace/generic-meanpool/`.

Reading, at the last step with averaged Gini, against round 3 at the same seed (the numbers are in the
neighbour probe above):

- Mean pooling **helps** if the last-step loss and the late median are both lower at both seeds, and **hurts** if
  both are higher at both seeds. Anything else is undecided.
- It **moves arm T off the line** if the last step's Gini is more than 0.03 above the line at both seeds.
- If it helps, it goes to SIFT and GloVe at seed 42. If it moves arm T off the line but does not help, we
  combine it with whatever setting lowers the late LID.

### Seed 1 only where it can change the reading

Added on 2027-01-01, before any run of the neighbour or mean-pooling probes had finished. Each of these probes
needs both seeds to show that a change helps or that it moves arm T off the line. If seed 42 shows neither (at
least one of the two losses is not below round 3's, and the last step's Gini is not more than 0.03 above the
line), seed 1 cannot give a positive reading, so we cancel it and report that the change is not shown to
help. We queue the seed-1 runs after all the seed-42 runs, so that there is time to decide.

### The neighbour and mean-pooling probes at seed 42

Read on 2027-01-02. Nothing is flagged for copying. Round 3's numbers at this seed are 11.25 and 12.56.

| arm T on NYTimes, seed 42 | last-step loss | late median | LID, last step | Gini, last step | Gini on the line at that LID |
|---|---|---|---|---|---|
| 10 neighbours | 10.60 | 9.66 | 66.66 | 0.761 | 0.757 |
| 40 neighbours | 10.46 | 10.39 | 64.49 | 0.745 | 0.742 |
| mean pooling | 82.67 | 75.3 | 24.22 | 0.215 | 0.475 |

- **Neither neighbourhood size moves arm T off the line.** Both runs land within 0.005 of a line we fixed before
  they ran, and the rule asked for 0.03 at both seeds. So the line held on two runs it was not fitted to.
- Both sizes have both losses below round 3's at this seed, so seed 1 decides whether either helps.
- **Mean pooling collapses.** LID falls from step 10,000 to the end and the effective rank ends at 46 of 247.
  It neither helps nor raises Gini, so seed 1 cannot change the reading. It had already started when we read
  this, so we let it finish.

Seed 1 of mean pooling finished on 2027-01-02 and collapses in the same way: the last-step loss is 79.75 and
the late median 80.21, against 6.99 and 5.83 in round 3, with LID 24.70 and Gini 0.223. So **mean pooling hurts
arm T on NYTimes**. Nothing is flagged for copying.

Seed 1 with 10 neighbours also finished on 2027-01-02. The last-step loss is 5.99 and the late median 6.67,
against 6.99 and 5.83 in round 3. One is lower and one higher, so **10 neighbours are undecided**, and they do not
go to SIFT and GloVe. The last step has LID 63.06 and Gini 0.746, which is 0.013 above the line, so this size does
not move arm T off it. Gini is above round 3's at both seeds (0.761 against 0.747, and 0.746 against 0.711). The
rule on the clustering error also needs 40 neighbours to be below round 3 at both seeds, so it waits for that
size's seed-1 run. Contrast and hubness pass, LID and Gini miss, and nothing is flagged for copying.

## Probe: mixture noise

Fixed on 2027-01-02, before the runs, under the owner's instruction to keep experiments running.

Six changes to the training and the critic have left arm T on the line or made it worse, so we now change the
generator. Arm T maps one Gaussian to the corpus by a continuous function, and a continuous function cannot tear
one blob into separate clusters. It can only stretch it, which costs LID. This may be why Gini rises only when
LID does. We therefore give the generator a discrete choice: `model.transformer_components` set to 64 makes the
largest of the first 64 noise entries pick one of 64 components, each equally likely, and we add that
component's learned embedding to the tokens. The other 448 entries are the noise within a component. Components
may still overlap, and the model can ignore them. Equal shares do not rule out a high Gini, because tight and
loose components fill k-means cells unevenly. Configs in `configs/generic-mixture/` differ from their round-3
namesakes in that key alone: arm T on NYTimes at seeds 42 and 1, after a pilot. Results go to
`/workspace/generic-mixture/`.

Reading, at the last step with averaged Gini, against round 3 at the same seed:

- Mixture noise **helps** if the last-step loss and the late median are both lower at both seeds, and **hurts** if
  both are higher at both seeds. Anything else is undecided.
- It **moves arm T off the line** if the last step's Gini is more than 0.03 above 0.3140 + 0.006641 x LID at both
  seeds. If it does not, one Gaussian's continuity is not what holds the model on the line.
- We run seed 1 only if seed 42 shows one of the two, as for the other probes. It runs before the seed-1 runs of
  the neighbour probe if there is time to choose, because it tests the line and they no longer can.
- If it helps or moves arm T off the line, it goes to SIFT and GloVe at seed 42, because we want one recipe.

### Seed 42: off the line, with LID too low

Read on 2027-01-02. The last step has a loss of 13.34 and a late median of 13.62, against 11.25 and 12.56 in
round 3. Both are higher, so mixture noise **cannot be read as helping**, and seed 1 decides between "hurts" and
undecided. The last step has LID 38.53, contrast 1.303, hubness skew 2.566 and IVF Gini 0.7099. Contrast and
hubness pass, and LID and Gini miss low. Nothing is flagged for copying.

The line gives a Gini of 0.570 at that LID, so this run lies 0.140 above it, and the rule asks for 0.03. Seed 42
therefore moves arm T off the line, and seed 1 has to run. It goes ahead of the seed-1 run with 40 neighbours.
The run with 10 neighbours had already started.

The seven runs that gave the line have LIDs from 58 to 82, so 38.5 is an extrapolation. Arm T's round-2 run has
the same model and critic at a higher learning rate, and a low LID. It has LID 22.22 and Gini 0.445 (from one
k-means seed), which is 0.016 below the line, so the line roughly holds there too.

We then looked for what lowers LID. We estimate LID from the nearest k rows among 20,000, as the gate does with
k = 100, on one draw of the saved samples and of real (the median over 4,000 queries):

| k | 10 | 20 | 50 | 100 | 200 |
|---|---:|---:|---:|---:|---:|
| mixture noise, seed 42, last step | 53.4 | 48.4 | 42.5 | 38.3 | 35.5 |
| real | 36.2 | 40.2 | 49.3 | 55.8 | 60.1 |

The mixture's LID falls as the neighbourhood grows and real's rises. Among 50,000 generated rows, 90% of a row's 20
nearest neighbours come from its own component, so the components are separate clusters. With 64 equal components, one
holds about 312 of the 20,000 rows, so 100 neighbours take in a third of it. We think this is why LID at k = 100
is low. This is an explanation made after seeing the run, and the next probe tests it.

### Seed 1: off the line again, and a worse loss

Read on 2027-01-02. The last step has a loss of 12.95 and a late median of 13.10, against 6.99 and 5.83 in
round 3. It has LID 42.32, contrast 1.278, hubness skew 2.279 and IVF Gini 0.7039. Contrast and hubness pass, LID
and Gini miss low, and nothing is flagged for copying.

- Both losses are higher than round 3's at both seeds, so **64 components hurt arm T on NYTimes**.
- The line gives 0.595 at that LID, so the run lies 0.109 above it, after 0.140 at seed 42. So **mixture noise
  moves arm T off the line**, which no change to the training or the critic did.

By the rule above, moving off the line sends 64 components to SIFT and GloVe at seed 42, although the loss on
NYTimes is worse. Fixed before those runs: we read each against round 3 at seed 42 (last-step loss and late
median 7.25 and 7.04 on SIFT, 5.78 and 5.15 on GloVe). If both are lower we run seed 1 on that corpus. If not,
64 components are not shown to help there, and we stop. They run after the probe below.

LID is still rising when both runs end. The trainer's ten-evaluation median goes from 26.5 at its lowest to 40.9
at the end of seed 1, and from 31.6 to 38.4 at seed 42. So part of the gap may be unfinished training. We do not
test that yet, because the number of components may matter more.

## Probe: the number of components

Fixed on 2027-01-02, before the runs, under the owner's instruction to keep experiments running.

If LID is low because 100 neighbours fill much of a component, larger components should raise it. We therefore
change `model.transformer_components` alone: 16 components hold about 1,250 of the gate's 20,000 rows each, and
256 hold about 78, fewer than the 100 neighbours. Configs are in `configs/generic-mixture16/` and
`configs/generic-mixture256/`, for arm T on NYTimes, each after its own pilot. Results go to
`/workspace/generic-mixture16/` and `/workspace/generic-mixture256/`.

Reading, at the last step with averaged Gini, at seed 42 first:

- **The size of the components sets LID** if LID at 16 components is at least 5 above the 38.53 of 64
  components. If it is not, the explanation above is wrong. We make no prediction for 256, because there the
  neighbourhood always spans several components.
- Each count is read against round 3 at the same seed and against the line, by the same rules as 64 components.
- We run seed 1 of a count only if its seed-42 run has both loss numbers below round 3's (11.25 and 12.56), or
  lies more than 0.03 above the line with a last-step loss below the 13.34 of 64 components. Being off the line
  is not enough here, because 64 components already show that.
- A count that helps at both seeds goes to SIFT and GloVe at seed 42.
