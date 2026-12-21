# Generic generator and set critic: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a transformer generator and a set-transformer critic to the existing WGAN-GP
trainer, and queue the three-arm test on SIFT, GloVe and NYTimes at 100,000 steps.

**Architecture:** Two new model types built by the existing factories
(`generator_type: transformer`, `critic_type: set_transformer`); the training loop is
unchanged. The trainer gains one data check and three logged readouts, each behind a new key,
so existing configs train exactly as before. A measurement module samples a run with EMA
weights and computes the copy share; a job script runs one config end to end on the box.

**Tech Stack:** Python 3.12, torch 2.13.0, numpy, scikit-learn, faiss-cpu (all pinned in
`requirements.txt`; no new dependency), pytest, ruff, gpuq on `tig-gpu-vast`.

**Spec:** `docs/ai/specs/2026-12-20-generic-generator-design.md`. The owner approved it on
2026-12-21 with 100,000 steps for every run and `tig-gpu-vast` as the box.

**Execution:** native (the tasks share the trainer and the factories, and a mistake costs
GPU-days, so one session holds all of it), with one fresh review of the branch before the
grid's transformer arms start.

## Global Constraints

- No change to `gates/*.yaml`, to any existing config, or to what an existing
  `generator_type` or `critic_type` does. Every new behaviour sits behind a new type or key.
- A run under an existing config must draw the same random stream as before. New readouts
  use their own generators.
- `training.amp: false` for every new config. No regularizer in any arm.
- One `training` block for all arms and families: batch 512, `num_gen_steps` 100000,
  `n_critic` 3, `lr_g` and `lr_d` 1.0e-4, betas [0.0, 0.9], `lambda_gp` 5.0,
  `ema_decay` 0.999, `eval_every` 1000, `log_every` 250, `save_every` 5000,
  `select_on: gate`, `critic_gap_batches` 8, `num_workers` 0.
- `save_every` 5000 is my call (the admitted configs use 2000 and 5000). It affects no
  number; it keeps a run's checkpoints under about 3 GB (ESTIMATE, unverified).
- `make check` passes before any commit that is pushed for a job.
- gpuq jobs are submitted without `--vram-mb`, because the trainer locks the card.
- Stage explicit paths; never `git add -A`.

## Names fixed by this plan

| thing | name |
|---|---|
| generator type | `generator_type: transformer` |
| generator keys | `latent_dim`, `transformer_tokens`, `transformer_width`, `transformer_depth`, `transformer_heads`, `transformer_mlp_dim`, `output_nonneg` (all required, no defaults) |
| critic type | `critic_type: set_transformer` |
| critic keys | `critic_width`, `critic_depth`, `critic_heads`, `critic_mlp_dim` (required), plus the existing `critic_hidden_dims`, `negative_slope` |
| readout key | `training.critic_gap_batches` (absent: no readout) |
| configs | `configs/generic/<arm>_<family>_s<seed>.yaml`, arm in `c`, `t`, `tt`; pilots `pilot_<arm>_nytimes_s42.yaml` |
| results on the box | `/workspace/generic-generator/<config name>/` |

## Review Focus

1. **A job dies mid-run and is resumed.** A resume from a live-weights checkpoint must work
   for the new types. Test in Task 3 (`test_resume_continues_a_transformer_run`).
2. **A row whose readout is all negative under `output_nonneg`.** The ReLU makes it the zero
   vector, and `normalize_l2` must return finite values. Test in Task 1.
3. **A batch of another size.** Training always sees `batch_size` rows (the loader has
   `drop_last=True`), but a sampler or a later readout may not. The set critic must score
   any `n >= 1`. Test in Task 2.
4. **The last-step checkpoint measured with live weights by mistake.** The measurement must
   load the EMA shadow with its bias correction. Test in Task 4.
5. **A pilot log with no evaluation at the pilot step,** or with a loss that is `NaN`. The
   check must fail, not pass by default. Tests in Task 5.

---

### Task 0: Record the decisions

- [ ] Update the spec's status line and its "Open for the owner" section: approved
  2026-12-21, 100,000 steps, `tig-gpu-vast` (GTX 1080, 8 GB).
- [ ] Commit `docs/ai/specs/2026-12-20-generic-generator-design.md` and this plan.

### Task 1: Transformer blocks and generator

**Files:**
- Create: `src/models/transformer.py`
- Modify: `src/models/generator.py` (`build_generator`)
- Test: `tests/test_transformer_generator.py`

**Interfaces (produces):**
- `SelfAttention(width: int, heads: int)`; `.weights(x: Tensor) -> Tensor` returns the
  attention probabilities `(b, heads, t, t)`; `.forward(x) -> Tensor` `(b, t, width)`.
  Written with matmul and softmax, not `F.scaled_dot_product_attention`, so the second
  derivative exists and the weights can be read.
- `TransformerBlock(width: int, heads: int, mlp_dim: int)`: pre-norm, attributes `norm1`,
  `attn`, `norm2`, `mlp` (Linear, GELU, Linear); no dropout.
- `TransformerGenerator(latent_dim, output_dim, num_tokens, width, depth, heads, mlp_dim,
  output_nonneg: bool)`; `forward(z: (n, latent_dim)) -> (n, output_dim)`. Attributes
  `embed` (Linear `latent_dim // num_tokens` to `width`, shared by all tokens), `pos`
  (Parameter `(num_tokens, width)`, normal init std 0.02), `blocks`, `norm`, `readout`
  (Linear `num_tokens * width` to `output_dim`). ReLU after the readout when
  `output_nonneg`. `ValueError` if `latent_dim % num_tokens` or `width % heads` is not 0.
- `build_generator`: `transformer` is handled before the `common` dict is built (it has no
  `generator_hidden_dims`). Every key in the table above is required; a missing key or a
  non-bool `output_nonneg` raises `ValueError` naming the key. `output_nonneg` present with
  any other `generator_type` raises `ValueError`.

- [ ] **Step 1: write the failing tests**

| test | asserts | mutation it catches |
|---|---|---|
| `test_row_depends_on_its_own_noise_only` | change `z[3]`; rows other than 3 are equal to 1e-6, row 3 differs by more than 1e-3 | attention run across rows of the batch |
| `test_readout_reads_every_token` | `readout.in_features == num_tokens * width`; the gradient of `out.sum()` with respect to each token slice of `z` is non-zero | pooling the tokens, or reading one token |
| `test_output_nonneg_gives_exact_zeros` | with `True`: `out.min() >= 0` and `(out == 0).any()`; with `False` and the same seed: `(out < 0).any()` | ReLU missing, or applied regardless of the key |
| `test_all_negative_row_normalises_to_finite` | set `readout.weight` to 0 and `readout.bias` to -1; `normalize_l2(out)` is finite and all zero | division by a zero norm |
| `test_factory_builds_the_configured_sizes` | type, `len(blocks) == depth`, `embed.in_features == latent_dim // tokens`, `pos.shape` | a key read under the wrong name |
| `test_factory_requires_every_key` (parametrised over the 7 keys) | `ValueError` matching the key name | a silent default |
| `test_factory_refuses_non_bool_output_nonneg` (`0`, `"false"`, `None`) | `ValueError` | `bool("false")` read as true |
| `test_factory_refuses_output_nonneg_on_other_types` (`mlp`, `spherical`) | `ValueError` matching `output_nonneg` | the key silently ignored |
| `test_token_count_must_divide_latent_dim`, `test_heads_must_divide_width` | `ValueError` | silent truncation |

- [ ] **Step 2:** run `pytest tests/test_transformer_generator.py -q`; expect import errors.
- [ ] **Step 3:** implement `src/models/transformer.py` and the `build_generator` branch.
- [ ] **Step 4:** run the file again, then `pytest tests/test_generator_factory.py tests/test_generator.py -q`; expect all pass.
- [ ] **Step 5:** commit `src/models/transformer.py src/models/generator.py tests/test_transformer_generator.py`.

### Task 2: Set-transformer critic

**Files:**
- Modify: `src/models/critic.py` (new class, `CRITIC_TYPES`, `build_critic`)
- Test: `tests/test_set_transformer_critic.py`

**Interfaces:**
- Consumes: `TransformerBlock` from Task 1; `Critic` (existing).
- Produces: `SetTransformerCritic(input_dim, hidden_dims, width, depth, heads, mlp_dim,
  negative_slope=0.2)`; `forward(x: (n, D)) -> (n,)`; `tokens(x) -> (n, width)` (the rows
  after the blocks and the final norm); `attention_entropy(x) -> float`, the mean over heads
  and rows of the entropy in nats of the first block's attention. Attributes `embed`,
  `blocks`, `norm`, `mlp` (`Critic(input_dim + width, hidden_dims)` on `[x, tokens(x)]`).
  No positional information. `build_critic` requires the four `critic_*` keys.

- [ ] **Step 1: write the failing tests**

| test | asserts | mutation it catches |
|---|---|---|
| `test_one_score_per_row_for_any_batch_size` (n in 1, 2, 7) | shape `(n,)`, finite | a batch-size assumption (Review Focus 3) |
| `test_scores_follow_a_permutation_of_the_rows` | `critic(x[p])` equals `critic(x)[p]` to 1e-5 | positional information |
| `test_a_score_depends_on_the_other_rows` | changing row 0 changes the score of row 5 | the attention path dropped from the head |
| `test_head_reads_the_row_and_its_token` | `mlp.net[0].in_features == D + width` | head fed the token alone |
| `test_gradient_penalty_backward_reaches_the_attention` | `gradient_penalty(...)` then `.backward()`; `blocks[0].attn` parameters have finite, non-zero gradients | an attention implementation with no second derivative |
| `test_attention_entropy_is_log_n_for_identical_rows` | identical rows give `log(n)` to 1e-5; any input gives a value in `[0, log(n)]` | entropy over the wrong axis |
| `test_factory_builds_and_lists_the_type`, `test_factory_requires_every_key` | type; `"set_transformer" in CRITIC_TYPES`; `ValueError` per missing key | a silent default |

- [ ] **Step 2:** run the file; expect import errors.
- [ ] **Step 3:** implement.
- [ ] **Step 4:** run the file, then `pytest tests/test_critic_factory.py tests/test_set_critic.py -q`.
- [ ] **Step 5:** commit `src/models/critic.py tests/test_set_transformer_critic.py`.

### Task 3: Trainer: data check, critic readouts, timing

**Files:**
- Modify: `src/train/train_wgan_gp.py`
- Test: `tests/test_train_generic.py`

**Interfaces (produces):**
- `check_output_nonneg(model_cfg: Mapping, x_train: np.ndarray) -> None`. For
  `generator_type: transformer` only: `ValueError` when `output_nonneg` is true and a
  training entry is negative, and when it is false and no entry is negative. Called in
  `train` after `build_generator`.
- `critic_gap(train: float, holdout: float, fake: float) -> float | None`:
  `(train - holdout) / (train - fake)`, or `None` when `train - fake <= 1e-12`.
- `critic_readouts(critic, generator, rows_train, rows_holdout, latents, batch_size, device,
  normalize) -> dict` with keys `critic_score_train`, `critic_score_holdout`,
  `critic_score_fake`, `critic_gap`, and for a critic that has `attention_entropy`:
  `critic_attn_entropy_real`, `critic_attn_entropy_fake` (first batch of each),
  `critic_attn_entropy_max` (`log(batch_size)`). Runs under `no_grad`.
- In `train`, when `training.critic_gap_batches` is set: `ValueError` if it is below 1, if
  the run is flagged or uses the bank critic, or if either split has fewer than
  `critic_gap_batches * batch_size` rows. The rows are drawn once with
  `np.random.default_rng(seed)` and the latents with a CPU `torch.Generator` seeded with
  `seed`, so the global stream is untouched. The readout is computed at each evaluation
  with the live generator, before the EMA swap, and merged into the eval entry.
- `run_meta["timing"] = {"train_seconds": float, "steps": int}` (steps run in this call) and
  `run_meta["gpu_peak"] = {"max_memory_allocated_bytes", "max_memory_reserved_bytes"}` on
  CUDA, `None` on CPU.

- [ ] **Step 1: write the failing tests** (tiny shapes: D 16, latent 8, 4 tokens, width 8,
  1 block, 2 heads; 256 synthetic rows; CPU)

| test | asserts | mutation it catches |
|---|---|---|
| `test_all_three_arms_train` (C, T, TT) | finite `g_loss`, `d_loss` at every logged step; checkpoint exists | a type that does not fit the loop |
| `test_nonneg_true_refused_on_signed_data`, `test_nonneg_false_refused_on_nonneg_data` | `ValueError` matching `output_nonneg` | one direction of the check missing |
| `test_nonneg_run_reloads_from_run_config` | rebuild from `run_config.yaml`, load `best_generator.pt`, output `>= 0`, shape `(n, D)` | a key not written to the run config |
| `test_critic_gap_values` | `critic_gap(1.0, 0.5, 0.0) == 0.5`; `critic_gap(1.0, 1.0, 1.0) is None`; `critic_gap(0.0, 0.5, 1.0) is None` | swapped operands; division by zero |
| `test_readout_keys_are_logged` | every eval entry has the four keys; the TT arm also has the three entropy keys, and C does not | readout not wired in |
| `test_readout_does_not_change_training` | logged `g_loss` and `d_loss` agree to 1e-6 (relative) at every step with and without `critic_gap_batches`, for arm C | the readout drawing from the global stream |
| `test_readout_refuses_too_few_holdout_rows` | `ValueError` matching `critic_gap_batches` | sampling with replacement by accident |
| `test_timing_and_peak_are_recorded` | `timing["steps"] == num_gen_steps`, `train_seconds > 0`, `gpu_peak is None` on CPU | timing not written; the step count off by one |
| `test_resume_continues_a_transformer_run` | train 4 steps, resume `checkpoint_step_4.pt` to 8; `timing["steps"] == 4`; finite losses | Review Focus 1; steps counted from 0 on a resume |

- [ ] **Step 2:** run the file; expect failures.
- [ ] **Step 3:** implement.
- [ ] **Step 4:** run the file, then the whole suite (`pytest -q`): existing tests must be unchanged and green.
- [ ] **Step 5:** commit `src/train/train_wgan_gp.py tests/test_train_generic.py`.

### Task 4: Measurement: EMA sampling and copy share

**Files:**
- Create: `src/eval/generic_measure.py`
- Test: `tests/test_generic_measure.py`

**Interfaces (produces):**
- `load_generator(config: dict, checkpoint: Path, weights: str, device) -> tuple[nn.Module, dict]`.
  `weights="stored"` loads `generator_state_dict` as saved. `weights="ema"` then overwrites
  with `load_ema_into_model(ckpt["ema_params"], generator, decay=training.ema_decay,
  ema_step=ckpt["ema_step"])`, and raises `ValueError` if the shadow is empty. Returns the
  generator in eval mode and `{"step", "stored_weights", "weights"}`.
- `nearest_distance(queries, base, device, query_chunk=1024, base_chunk=131072) -> np.ndarray`:
  L2 distance from each query to its nearest base row, by expanded squares clamped at 0.
- `copy_share(distances, threshold=DEFAULT_DISTANCE_FLOOR) -> float`: share `<= threshold`.
- `copy_flag(sample_share: float, holdout_share: float) -> bool`:
  `sample_share > 0.01 and sample_share > 2 * holdout_share`.
- CLI `python -m src.eval.generic_measure --run-dir RUN [--num-samples 50000] [--seed 42]`:
  reads `RUN/run_config.yaml`; samples `best_generator.pt` (`stored`, and refuses unless its
  `generator_weights` is `ema`) and `checkpoint_step_<num_gen_steps>.pt` (`ema`); writes
  `synthetic_best.npy`, `synthetic_last.npy`, and `copy_share.json` with `threshold`,
  `train_rows`, `holdout_rows`, `holdout_share`, and for `best` and `last`: `share`,
  `flagged`, `step`. The training split is rebuilt with `build_training_data` from the run's
  config and seed, with the same arguments the trainer passes. The holdout share uses every
  holdout row. The CLI raises `ValueError` unless `data.preprocess.l2_normalize` and
  `model.output_normalize` are both true (the threshold is defined between unit-norm rows),
  and names the file when the last-step checkpoint is missing.

- [ ] **Step 1: write the failing tests**

| test | asserts | mutation it catches |
|---|---|---|
| `test_nearest_distance_matches_brute_force` (chunks of 3 and 5 over 11 queries, 17 base rows) | equals the `torch.cdist` minimum to 1e-5 | a chunk boundary dropped; a running minimum reset |
| `test_copy_share_counts_copies_only` | 3 exact copies and 7 rows at distance 0.05 give 0.3 | threshold compared the wrong way |
| `test_copy_flag_rule` | `(0.02, 0.005)` true; `(0.02, 0.015)` false; `(0.005, 0.0)` false; `(0.011, 0.0)` true | `and` written as `or`; a zero holdout share treated as missing |
| `test_ema_weights_are_the_bias_corrected_shadow` | after a 6-step run with `ema_decay` 0.9, every parameter of `load_generator(..., "ema")` equals `ema_params / (1 - 0.9**ema_step)`, and differs from the stored live weights | Review Focus 4 |
| `test_ema_refused_without_a_shadow` | `ValueError` on a run trained with no EMA | silently measuring live weights |
| `test_cli_refuses_rows_that_are_not_unit_norm` | `ValueError` with `l2_normalize: false` | a threshold applied on another scale |
| `test_cli_writes_samples_and_report` | both `.npy` files have shape `(64, D)`; the JSON has the keys above; `train_rows` and `holdout_rows` equal the trainer's `num_train` and `num_holdout` | a file written to the wrong place |

- [ ] **Step 2:** run the file; expect import errors.
- [ ] **Step 3:** implement.
- [ ] **Step 4:** run the file.
- [ ] **Step 5:** commit `src/eval/generic_measure.py tests/test_generic_measure.py`.

### Task 5: Pilot check

**Files:**
- Create: `src/eval/pilot_check.py`
- Test: `tests/test_pilot_check.py`

**Interfaces (produces):**
- `pilot_verdict(run_meta: dict, step: int, memory_limit_bytes: int = 8 * 1024**3,
  context_bytes: int = 512 * 1024**2) -> dict` with `pass: bool` and `criteria`, a list of
  `{name, pass, detail}` for: `losses_finite` (every numeric value of every `metrics` entry
  up to `step` is finite, and an entry at `step` itself exists, so a truncated log fails), `selection_finite` (the eval entry whose `step`
  equals `step` exists and has a finite `selection_score`), `lid_at_least_a_quarter`
  (`gate_fake_lid_median >= 0.25 * gate_real_lid_median`, both present and not `None`),
  `memory_below_limit` (`gpu_peak.max_memory_reserved_bytes + context_bytes <
  memory_limit_bytes`; fails when `gpu_peak` is `None`). A `NaN` on either side of a
  comparison fails it. Also `steps_per_second` from `timing` (it includes the evaluations).
  The 512 MiB allowance for the CUDA context is my call.
- CLI `python -m src.eval.pilot_check --run-dir RUN --step 3000 --output RUN/pilot.json`;
  exit 0 on pass, 1 on fail.

- [ ] **Step 1: write the failing tests:** one passing record; then one test per criterion
  that breaks only that criterion (`NaN` loss; no metrics; a log that stops at step 2750; no eval at the step; infinite
  score; LID at 0.2499 of real fails and at exactly 0.25 passes; `None` LID; memory at the
  limit fails; `gpu_peak` `None` fails), each asserting the overall `pass` is false and the
  named criterion is the one that failed. A CLI test checks the exit code and the file.
- [ ] **Step 2:** run; expect import errors. **Step 3:** implement. **Step 4:** run.
- [ ] **Step 5:** commit `src/eval/pilot_check.py tests/test_pilot_check.py`.

### Task 6: Configs

**Files:**
- Create: `scripts/make_generic_configs.py`, `configs/generic/*.yaml` (20 files: 3 arms x 3
  families x seeds 42 and 1, and two pilots)
- Test: `tests/test_generic_configs.py`

**Values (from the spec):**
- Arm C model: `latent_dim` 128, `generator_hidden_dims` [512, 1024, 1024],
  `generator_type: mlp`, `critic_hidden_dims` [1024, 512, 256], `negative_slope` 0.2,
  `critic_type: neighbourhood_set`, `critic_k` 20, `critic_edge_dim` 128,
  `critic_edge_pool: max`, `critic_distance_floor` 0.01.
- Arm T model: `latent_dim` 512, `generator_type: transformer`, `transformer_tokens` 16,
  `transformer_width` 256, `transformer_depth` 4, `transformer_heads` 4,
  `transformer_mlp_dim` 1024, `output_nonneg`; critic keys as in C.
- Arm TT model: generator keys as in T; `critic_type: set_transformer`, `critic_width` 256,
  `critic_depth` 3, `critic_heads` 4, `critic_mlp_dim` 1024, `critic_hidden_dims`,
  `negative_slope`.
- `output_nonneg`: SIFT true, GloVe false, NYTimes false. MEASURED 2026-12-21 on the laptop:
  `sift_1m.npy` has no negative entry; `glove_250k.npy` and `nytimes_250k.npy` have them.
- Data blocks: read at generation time from `configs/sift/v4_sift1m.yaml` (with `real_path`
  set to `data/sift_1m.npy`), `configs/glove/v1.yaml` and `configs/nytimes/v3.yaml`.
- `device: auto`; `output_dir: runs/generic/<name>`.
- Pilots: the seed-42 NYTimes config of arms T and TT with `num_gen_steps` 3000.

- [ ] **Step 1: write the failing tests**

| test | asserts | mutation it catches |
|---|---|---|
| `test_committed_files_match_the_script` | every file equals the script's output, and no other file is in the directory | a hand edit |
| `test_families_differ_only_in_data_output_and_nonneg` (per arm) | differing flattened keys are within `data.*`, `output_dir`, `model.output_nonneg` | a per-family model or training value |
| `test_c_to_t_changes_the_generator_only`, `test_t_to_tt_changes_the_critic_only` (per family) | differing keys are within the generator key set, or the critic key set, plus `output_dir` | two parts changed between neighbouring arms |
| `test_training_block_is_the_specified_one` | every grid config's `training` block equals a dict written out in the test (the Global Constraints values), not one imported from the script | a drifted value; a regularizer |
| `test_model_blocks_are_the_specified_ones` | each arm's `model` block, less `output_nonneg`, equals a dict written out in the test (the Values below) | a wrong size in the script, which every file-against-file test would pass |
| `test_last_step_checkpoint_will_exist` | `num_gen_steps % save_every == 0` in every grid config | a measurement that fails after the run for want of its checkpoint |
| `test_data_blocks_are_the_admitted_ones` | equality with the three admitted configs, apart from SIFT's `real_path` | a changed corpus or preprocessing |
| `test_seed_1_differs_in_seed_and_output_only`, `test_pilot_differs_in_steps_and_output_only` | as named | a pilot that tests another model |
| `test_every_config_builds_and_runs_forward` | `build_generator` and `build_critic` at the family's D; a batch of 32 gives `(32, D)` and `(32,)` | a key the factory rejects |
| `test_output_nonneg_values` | `{sift: True, glove: False, nytimes: False}` for arms T and TT; absent in C | the flag set on the wrong family |

- [ ] **Step 2:** run; expect failures. **Step 3:** write the script, run it, commit its output.
- [ ] **Step 4:** run the file. **Step 5:** commit the script, the 20 configs and the test.

### Task 7: Job script and documentation

**Files:**
- Create: `scripts/generic_job.sh`
- Modify: `PROJECT_DOCUMENTATION.md` (`generator_type`, `critic_type`, the two new training keys)
- Test: `tests/test_generic_job.py`

**Behaviour of `bash scripts/generic_job.sh NAME`:**
The checks run in this order, so the first four can be tested without any data.

1. `NAME` must match `(pilot_)?(c|t|tt)_(sift|glove|nytimes)_s[0-9]+` and be a file in
   `${GENERIC_CONFIG_DIR:-configs/generic}`; exit 2 otherwise. Data directory
   `${GENERIC_DATA_DIR:-/workspace/data-cache}`, results root
   `${GENERIC_KEEP_ROOT:-/workspace/generic-generator}`, interpreter `${WGAN_PYTHON:-python}`.
2. Exit 5 if `<root>/NAME` exists.
3. A grid run of arm T or TT requires `<root>/pilot_<arm>_nytimes_s42/pilot.json` whose
   top-level `pass` is `true`, read with a JSON parser (a text match would also find a
   passing criterion inside a failed verdict); exit 4 otherwise. Arm C and the pilots have
   no such requirement.
4. Exit 6 unless `torch.cuda.is_available()`, or `GENERIC_ALLOW_CPU=1`: `device: auto` would
   otherwise train a 100,000-step run on the CPU until its timeout.
5. Check the sha256 of each file the family needs, then link it into `data/`:
   `sift_1m.npy` `4921953796bc066d3a4be1c6b26e32a27b8931080f21afe30824a63e65cb768d`;
   `glove_250k.npy` `98aa691a5b6df501ffa9e07b72ccc97e59db8cfe436c345347bb1604894c19d4`;
   `nytimes_250k.npy` `ba8e8d512cc465e983661cbbabba64ead8251c3f313de86c3b1c3abe56c03428`
   and `nytimes_250k_l2_clean.npy`
   `edcff7ab374bc345b2340ee5cd3f1186a3c48d6502b69dde59e336c34e354809`.
6. Link `runs/generic` to the root, so every file is written outside the job's checkout as
   it is produced.
7. Train. For a pilot: run `pilot_check` at step 3000 and exit with its code.
8. For a grid run: `generic_measure`; `eda_report` against the gate's real file
   (`data/sift_1m.npy`; `data/glove_250k.npy --metric angular`;
   `data/nytimes_250k_l2_clean.npy --metric angular`) with `--ann-max-rows 20000 --ann-k 100
   --ann-hub-k 10 --no-png --plotlyjs cdn`; `check_gate` for `real`, `best` and `last` into
   `gate/*.json`; a `verdicts.tsv`; `SHA256SUMS` over the files kept. Exit 3 if real fails
   its own gate, 0 otherwise: a failing run is a result.

- [ ] **Step 1: write the failing tests.** The tests run the script (with
  `WGAN_PYTHON=sys.executable`, an empty data directory and a temporary results root) and
  read its exit code:

| test | asserts | mutation it catches |
|---|---|---|
| `test_unknown_name_exits_2` (`x_sift_s42`, `t_mnist_s42`, a name with no config file) | exit 2 | a typo training the wrong thing |
| `test_existing_results_exit_5` | exit 5 when `<root>/c_sift_s42` exists | an overwrite of a finished run |
| `test_transformer_arms_need_a_passed_pilot` (`t_sift_s42`, `tt_glove_s1`) | exit 4 with no `pilot.json`; exit 4 with `{"pass": false, "criteria": [{"pass": true}]}`; not 4 with `{"pass": true}` | the requirement dropped; a text match on `"pass": true` |
| `test_control_arm_and_pilots_need_no_pilot` (`c_sift_s42`, `pilot_t_nytimes_s42`) | exit code is not 2, 4 or 5 (they reach the CUDA or hash check) | arm C blocked on a pilot it does not need |
| `test_cpu_is_refused_without_the_override` | exit 6 for `c_sift_s42` when CUDA is absent (skipped on a CUDA machine); with `GENERIC_ALLOW_CPU=1` the exit is not 6 and stderr names `sift_1m.npy` | a silent CPU run |
| `test_script_text` | `bash -n` passes; each hash stands beside its file name; `--vram-mb` appears only in the warning comment; `--stats-name` is used for `real`, `best` and `last` | a lost hash; a flag that breaks the card lock |
- [ ] **Step 2:** run; expect failure. **Step 3:** write the script and the documentation.
- [ ] **Step 4:** run the file, then `make check`.
- [ ] **Step 5: end-to-end on the laptop CPU.** With a 20-step copy of `t_glove_s42.yaml` in
  a temporary config directory, run the script against the real GloVe file. Expected:
  `verdicts.tsv` has three lines and `real` passes; `copy_share.json` exists.
- [ ] **Step 6:** commit `scripts/generic_job.sh PROJECT_DOCUMENTATION.md tests/test_generic_job.py`.

### Task 8: Pilot and grid

- [ ] **Step 0: smoke on the box, CPU lane.** Write a 20-step copy of `tt_glove_s42.yaml`
  with `device: cpu` to `/workspace/generic-smoke/cfg/` and submit
  `env CUDA_VISIBLE_DEVICES= GENERIC_ALLOW_CPU=1 GENERIC_CONFIG_DIR=... GENERIC_KEEP_ROOT=/workspace/generic-smoke/out bash scripts/generic_job.sh tt_glove_s42`
  with `--lane cpu`. It must finish with exit 0 and a three-line `verdicts.tsv` in which
  `real` passes. This is the script's first contact with the box's venv, paths and corpora,
  hours before the card is free.
- [ ] **Step 1:** mutation-check the new tests (one mutation per test file, restored with
  `git checkout -- <file>`), then `make check`.
- [ ] **Step 2:** CPU sanity run of both pilots' models for 300 steps on the laptop, to read
  the losses and the relative step time of the three arms. This is not the pilot.
- [ ] **Step 3:** push the branch to `origin/generic-generator`. Confirm the three corpus
  files on the box match their hashes.
- [ ] **Step 4:** submit, in this order, each pinned to the pushed commit and with a
  `--dedupe-key`: the two pilots (`--timeout-s 7200`), the three arm-C runs
  (`--timeout-s 36000`), the three arm-T runs and the three arm-TT runs
  (`--timeout-s 43200`). The transformer runs start only if their pilot passed (script
  rule 4), so the queue needs nobody present.
- [ ] **Step 5:** when the pilots finish, read `pilot.json`. Replace the spec's time estimate
  with the measured steps per second, and resubmit any pending run whose timeout is too
  short. Fresh review of the branch before the first transformer grid run starts.
- [ ] **Step 6:** as each run finishes, stream its small results off the box with their
  hashes. Seed 1 is submitted only for cells whose seed-42 run passes.
- [ ] **Step 7:** the report and `docs/results/generic-generator/README.md` with the claim
  table, once the seed-42 runs are in.
