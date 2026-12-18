# scout_kv distillation Implementation Plan

> **For agentic workers:** executed inline in one session (superpowers:executing-plans), because the
> box that runs it goes away on 2026-12-18 at about 21:20 UTC and the tasks share interfaces.

**Goal:** Train a two-layer student that reads Scout's tokens and predicts `h` at the 12 global
layers, online against Scout on one card, and measure its `h` on books 12-19 with the scout_kv gate.

**Architecture:** One process holds Scout (teacher, bf16, `no_grad`) and the student. The teacher
reads fresh PG-19 train books; their `h` goes into a ring buffer in pinned RAM; the student takes
4 steps per teacher book on a loss whitened in real `h`'s principal basis. Evaluation writes student
`h` in the capture format, so `kv_gate` reads it unchanged.

**Tech stack:** torch (SDPA, bf16 autocast), transformers (Scout, box only), pyarrow, the existing
`src.kv`, `src.eval.kv_gate` and `src.data.kv_capture` modules.

**Spec:** `docs/ai/specs/2026-12-18-scout-distill-design.md`

## Global Constraints

- Training text is the PG-19 train split only (`train-*.parquet`); books 0-19 are test rows.
- Selection uses books 0-11 only. The trainer refuses a config whose `val_books` meet `test_books`.
- Position 0 (`n_sink = 1`) is left out of the loss and of every evaluation.
- Every process on the box sets `OMP_NUM_THREADS=16`; runs are launched with `nohup`, PID recorded.
- The trainer claims the card with `src.train.gpu_lock.claim_gpu`.
- No torch or transformers import at module level in `scripts/kv/capture_scout.py` or
  `src/kv/scout_teacher.py` (pinned by `tests/test_kv_capture_script.py`).
- `make check` (ruff lint, ruff format check, pytest) is green before every push.

## Changes from the spec, found while reading the box

| Spec | Found | Plan |
|---|---|---|
| 2.5 TB RAM, 256-book buffer (about 1 TB) | `cat /sys/fs/cgroup/memory.max` = 921548357632 (858 GiB); `free` shows the host | buffer default 128 books (516 GB) |
| lock free about 13:10 UTC | v1 L11 took 34 min (`logs/train_v1.log`), L15 started 11:38 | lock free about 12:46 UTC (ESTIMATE) |
| all 12 readouts in one graph | another session's v1 evaluation shares the card | backward one layer at a time from a detached trunk output, so the student holds one layer's 5,120-wide tensors at once |
| embedding table, then linear | table scale unknown | divide by the table's RMS (a fixed scalar saved in the checkpoint) before the linear map |
| student starts at the first book | 4 steps on a 1-book buffer | no student step until 16 books are buffered (`warm_books`) |

## Files

- `src/kv/scout_teacher.py` (new): hook code moved out of the capture script, plus `load_teacher`, `teacher_h`.
- `scripts/kv/capture_scout.py` (modify): import the moved names; writes the same files.
- `src/distill/student.py` (new): `Student`, `rope_rotate`, `load_student`.
- `src/distill/loss.py` (new): `Whitening`, `fit_whitening`, `whitened_loss`, `r2_sums`.
- `src/distill/buffer.py` (new): `RingBuffer`.
- `src/distill/books.py` (new): `BookStream`, `pg19_texts`, `capture_book_ids`.
- `src/distill/hubness.py` (new): `body_sample_positions`, `hubness_skew_rows`.
- `src/distill/teacher.py` (new): `ScoutTeacher` (the protocol the trainer uses; tests pass a fake).
- `src/distill/train_distill.py` (new): `validate_config`, `lr_at`, `student_step`, `evaluate_books`, `train`, CLI.
- `src/distill/write_h.py` (new): student `h` for books 0-19 in the capture format.
- `src/distill/evaluate.py` (new): R2 per layer and body intrinsic statistics, books 12-19.
- `configs/scout_kv/distill/{pilot,main}.yaml` (new).
- `tests/test_distill_*.py` (new), `tests/test_kv_capture_script.py` (extend).

## Review Focus

1. A buffer larger than the container allows is OOM-killed with no message: the trainer logs the
   planned buffer bytes against `memory.max` at start and refuses above 70% of it.
2. A wrong tokenisation or hook gives targets that silently differ from the capture: at start the
   trainer runs the teacher on validation book 0 and requires relative error under 2e-2 per layer
   against the capture.
3. `n_sink = 0` and `floor_index = 0` are legitimate values: no truthiness tests on them.
4. A book stream that ends (too few qualifying rows) must raise, not train on a short buffer forever.
5. SDPA falling back to a materialised 32,768 x 32,768 attention matrix: the student-only smoke on
   the box measures peak memory before the pilot.

## Tasks

Each task: failing test, implementation, passing test, `ruff`, commit.

### Task 1: teacher module
- Move `TOKEN_CHUNK`, `GLOBAL_LAYERS`, `CAP`, `install_patches`, `h_hook`, `read_tensor` to
  `src/kv/scout_teacher.py`. `CAP["qk"]` (default True) lets the trainer skip storing q and k.
- Add `load_teacher(model_dir: Path, gpu_weights: str) -> tuple[model, text_cfg]` and
  `teacher_h(model, ids) -> list[Tensor]` (one `(T, D)` bf16 tensor per global layer, `no_grad`).
- Test: the script module's `install_patches`, `CAP`, `GLOBAL_LAYERS` are the teacher module's
  objects; importing either pulls in no torch. Catches: a copy left behind in the script.

### Task 2: student
- `Student(d_in, d_model, n_heads, n_blocks, mlp_hidden, n_out, d_out, rope_theta, norm_eps, embed_scale, norm_weight)`;
  `trunk(emb (T, d_in)) -> (T, d_model)`; `readout(z, i) -> (T, d_out)` float32;
  `forward(emb) -> (n_out, T, d_out)`. `Student.config()` returns the scalar kwargs.
- Tests: causal (changing token t leaves rows < t unchanged; catches `is_causal=False`); readout
  divided by `norm_weight` has mean square 1 (catches a missing RMSNorm); `rope_rotate` dot products
  depend only on the position difference (catches a wrong rotation); parameter count at the spec's
  sizes is 270.6M; `load_student` round-trips a saved checkpoint to identical outputs.

### Task 3: loss
- `Whitening(layers, mean (n, D), basis (n, D, D), var (n, D) descending, floor_index)`;
  `.matrix(i) = basis[i] * rsqrt(max(var[i], var[i][floor_index]))`; `save` / `load`.
- `whitened_loss(h_hat, h, wmat) = ((h_hat - h) @ wmat).pow(2).mean()`.
- `r2_sums(h_hat, h, mean) -> (sse, sst)`.
- `fit_whitening(capture_dir, layers, books, n_sink, floor_index, device)` through `surgery.fit_pca`.
- Tests: loss equals the explicit sum over components on a small case; a component below the floor
  is weighted by the floor (catches a dropped `max`); the mean predictor scores
  `mean(min(1, var / var[floor]))` on the fitted rows; `fit_whitening` on a capture written with
  `write_bf16_safetensor` drops the sink row (catches `n_sink` ignored).

### Task 4: buffer and book stream
- `RingBuffer(capacity, n_layers, T, D, pin)`: `add(ids, h_list) -> slot`, `len`, `sample(rng) -> (ids, h)`.
- `BookStream(texts, order, tokenize, ctx, max_queue=8)`: iterates `(row, ids[:ctx])` for rows with
  at least `ctx` tokens, tokenising in a daemon thread; a tokeniser error re-raises in the consumer.
- `pg19_texts(parquet_dir) -> pyarrow column` from `train-*.parquet` only;
  `capture_book_ids(capture_dir, parquet, tokenize, books, ctx)` checks `n_tokens_full` against `book.json`.
- Tests: wrap overwrites the oldest slot; `sample` never returns an unfilled slot; short rows are
  skipped and the order follows the permutation; the error propagates; a directory with only a
  `test-*.parquet` is refused.

### Task 5: hubness probe
- `body_sample_positions(n_books, T, n_sink, n_tail, max_rows, seed) -> list[Tensor]` picks the rows
  `ann_difficulty._subsample` picks from the flat body rows; `hubness_skew_rows(x, k=10) -> float`.
- Tests: equal to `_subsample` on an index array; equal to
  `hubness_skew(k_occurrence(knn(x, 10)[1], n, 10))` on random rows.

### Task 6: trainer and configs
- `lr_at(step, base, warmup, total)`; `student_step(...) -> Tensor (n_layers,)`;
  `evaluate_books(...) -> dict` (loss and R2 per layer, hubness at `hub_layers`);
  `train(config, teacher=None) -> Path` writes `run_config.yaml`, `train_log.jsonl`, `last_student.pt`,
  `best_student.pt` (lowest validation loss), `run_metadata.json`.
- Tests: `student_step` gradients equal a single-graph backward (catches the per-layer backward
  dropping a term); `lr_at` at 0, warmup and total; a CPU run with a fake teacher lowers the
  validation loss and writes every file; overlapping `val_books` / `test_books` is refused; the
  shipped configs pass `validate_config` and differ only in the keys the pilot shortens.

### Task 7: box runs
- Student-only smoke (random targets, T = 32,768): peak memory and seconds per step.
- Pilot (100 books), then the main run sized from it.

### Task 8: evaluation (written while the main run trains)
- `write_h`, `evaluate`, the covariance comparison, the gate, the report, the checkpoint transfer.

## State on 2026-12-18, 13:50 UTC

Tasks 1-6 and the code of Task 8 are written, tested and pushed (`make check` at `6fb6514`:
1449 passed, 1 skipped, MEASURED). The box refused SSH from 12:12 to 12:31 UTC (stopped and
started: the filesystem survived, every process died, including the v1 retrain during L15).
Three pilots of 100 books ran; the main run started at 13:48 UTC (PID 3191, commit `6fb6514`,
log `/workspace/logs/distill_main.log`, run dir `/workspace/wgan-distill/runs/scout_kv/distill/main`).

### Measured on the box

| what | value | how |
|---|---|---|
| student step, 32,768 tokens | 0.22 s, peak 23.1 GiB | third pilot's log; `scripts/kv/smoke_distill_student.py` |
| student step with TF32 on / switched per step / off | 0.230 / 0.231 / 1.145 s | timing script, 13:22 UTC |
| pinned slot: allocate / write / copy to the card | 1.4 s / 0.07 s / 0.07 s | same |
| teacher forward, TF32 off and on | 5.97 s both; h bit-identical to the capture on books 0 and 5 | timing script, 13:47 UTC |
| seconds per teacher book (4 student steps) | 7.26 s: teacher 6.0, copies 0.35, student 0.88 | third pilot, `cum_seconds` |
| GPU peak with teacher and student | 225.7 GiB of 268.6 | pilots, `train_log.jsonl` |
| container memory with 128 pinned slots | 584 to 639 GiB of 858 | `memory.current` during pilots 2 and 3 |
| real body hubness, books 0-11 | L11 31.8, L15 45.3, L43 55.5 | pilots' start-up |
| mean predictor's whitened loss | 0.25 (L3) to 0.52, 0.476 averaged | `Whitening.mean_predictor_loss` |

The capture's `forward_seconds` of 5.0 was taken without waiting for the card, so it is not the
teacher's cost; 6.0 s is. The spec's 3.5 h for 2,000 books therefore becomes about 4.3 h.

### The three pilots (100 books, 340 steps each)

| pilot | readout start | loss | validation loss at 0 / 25 / 50 / 75 / 100 books | R2 over the 12 layers at 100 books |
|---|---|---|---|---|
| 1 `pilot-zero-init` | zero bias, random weights | whitened | 2.61 / 0.685 / 0.500 / 0.491 / 0.486 | -2.53 to -0.01 |
| 2 `pilot-mean-init` | at the mean | whitened | 0.545 / 0.490 / 0.454 / 0.437 / 0.431 | -1.45 to 0.54 |
| 3 `pilot-plain-term` | at the mean | whitened + 0.5 plain | 1.325 / 1.070 / 0.817 / 0.757 / 0.741 | 0.25 to 0.78 |

The mean predictor scores 0.476 on the whitened loss and 0.976 on pilot 3's. All values MEASURED
from the pilots' `train_log.jsonl`.

Correction: earlier versions of this plan, and the commit messages of `7ba13b9` and `ef35658`,
give the mean predictor's whitened loss as 0.468 (or 0.47). That was an arithmetic slip in
averaging the 12 layers; the value is 0.476. No decision depended on the difference: pilot 1
ended at 0.486, above either figure.

### Changes made after the pilots and the branch review

| found | change |
|---|---|
| Pilot 1 was still above the mean predictor after 340 steps. Real h has a mean with entries above 100. | The readouts start at the mean: zero weights, bias along mean / norm weight (`Student.init_readout_at_mean`). |
| Pilot 2 beat the mean predictor on the whitened loss while plain R2 stayed negative at the late layers and fell. The whitened error gives the top 8 components 8 of 5,120 terms, and they carry 48-90% of each head's key variance (key-projection result). | The loss is the whitened error plus 0.5 times the plain error over the total variance (`loss.plain_weight`). |
| Review: TF32 was on process-wide and Scout computes RoPE angles with a float32 matmul. Measured: the teacher's h is bit-identical to the capture with the flag on and off, and its speed is the same. | Kept as a precaution: TF32 is on only around the student's step and evaluation (`tf32`). |
| Review: slots were allocated on first use, so a host that cannot hold or pin the buffer would fail after an hour. | All slots are allocated before the first teacher book; the memory check counts a pinned slot at the next power of two. |
| Review: `readout_bias` has two dimensions, so the by-dimension init drew it at random. | It starts at zero (or at the mean, above). |
| The log could not say where a slow interval's time went. | `cum_seconds` records the teacher forward, both copies and the student step. |

Not changed: 4 student steps per teacher book, as the spec has it. A student step costs 0.29 s with
its copy against 6.0 s for the teacher, so more steps per book is the cheapest way to more training.

### Open at 13:50 UTC (superseded by the next section)

- The main run (expected to end about 18:05 UTC, ESTIMATE), then `write_h`, the gate, `evaluate`,
  the covariance comparison, the report and the checkpoint transfer.
- The v1 retrain is not restarted: L11 finished, L15 stopped after its 20,000-step checkpoint,
  L43 never started (`/workspace/wgan-synthetic/runs/scout_kv/v1/`). It needs the card lock, so
  it has to run after the main run, not beside it.
- Student body hubness was near 0 at the end of pilot 3 (real 31.8 to 55.5). The main run logs it
  every 250 books.

## State on 2026-12-18, 17:10 UTC

The main run was at 1,415 of 2,000 books at 17:07 UTC. All values below are MEASURED on tig-gpu-vast today
unless marked.

Correction to the section above: the main run will end about 18:26 UTC (ESTIMATE), not 18:05.
The student step takes 0.30 to 0.51 s in the main run against 0.22 s in the third pilot (from
`cum_seconds` over 500-step windows), and each validation takes time, so a teacher book costs
about 8.2 s of wall time and not 7.26 s. We did not find the cause of the slower step. The
teacher's forward is unchanged at 6.01 s.

### The main run so far (validation on books 0-11)

| books | validation loss | R2 over the 12 layers | body hubness L11 / L15 / L43 |
|---|---|---|---|
| 250 | 0.577 | 0.49 to 0.86 | 2.0 / 3.2 / 4.2 |
| 500 | 0.537 | 0.54 to 0.90 | 2.8 / 4.2 / 3.8 |
| 750 | 0.510 | 0.57 to 0.91 | 2.1 / 3.7 / 2.8 |
| 1,000 | 0.498 | 0.59 to 0.91 | 3.1 / 4.0 / 2.8 |
| 1,250 | 0.489 | 0.60 to 0.92 | 2.2 / 3.8 / 2.6 |

Real body hubness on these books is 31.8 / 45.3 / 55.5, so the student's body rows have no hubs,
as the GAN rungs' do not.

### The 1,000-book checkpoint, evaluated while the run continued

We copied `best_student.pt` at 1,000 books (sha256 `fca16e8a...`, also on the laptop at
`~/TIG/wgan-synthetic/runs/scout_kv/distill/main-snap1000/`) and ran the evaluation on it beside
the main run, each process capped at 5% of the card (`/workspace/capped.py`), and the covariance
comparison on the CPU. This was the first run of `write_h`, `evaluate`, `cov_compare.py` and the
gate on student `h`; none of them needed a change. Results are in
`docs/results/scout-kv/distill/snap1000/`.

| statistic | band | real, this capture | student at 1,000 books |
|---|---|---|---|
| HNSW reach, k=10 | 0.52 to 0.69 | 0.594 | 0.698 fail |
| HNSW recall@10, ef 176 | 0.78 to 0.88 | 0.831 | 0.928 fail |
| IVF scan ratio, k=128 | 0.90 to 1.15 | 1.051 | 0.747 fail |
| IVF recall@128, nprobe 24 | 0.80 to 0.865 | 0.821 | 0.897 fail |
| HNSW recall@10, key-side | at least 0.99 | 1.000 | 1.000 pass |

- By the rule fixed before the run the student at 1,000 books is not a better data source than
  v2 (1 band against 3).
- On books 12-19, R2 is 0.59 (L27) to 0.91 (L3), and body hubness is 2.2 / 4.4 / 3.3 against
  30.1 / 37.4 / 44.6 for real.
- Per layer, HNSW recall@10 at L11 / L15 / L43 is 0.676 / 0.790 / 0.740. v2 scores 0.86 to 0.95
  there and real's five draws span 0.52-0.72 / 0.46-0.72 / 0.57-0.64, so at L11 the student is
  inside real's range. HNSW reach is inside real's range at L3 to L23 and above it at L35 to L47.
- The student carries 96-97% of real's variance along real's top 8 components at L11, L15 and
  L43, and 10-24% beyond component 1,024. Its own spectrum falls by more than 600 times at
  component 2,048: each readout is a linear map from the 2,048-wide trunk, so its `h` cannot
  have more directions than that.
- Timing of the evaluation: `write_h` 26 s per book, `evaluate` 5.5 min, the gate 30 min,
  `cov_compare.py` on the CPU 3.5 min.

### Queued on the box

- `/workspace/eval_after_main.sh` (PID 11883, log `/workspace/logs/distill_eval.log`) waits for
  the main run and then runs `docs/results/scout-kv/distill/run_eval.sh` from the second checkout
  `/workspace/wgan-distill-eval`.
- `/workspace/train_v1_rest.sh` (PID 3554, log `/workspace/logs/train_v1_rest.log`) waits for the
  main run and then retrains v1 at L15 and L43 (approved by the owner at 14:08 UTC). It moves the
  interrupted `L15` to `L15.interrupted`. This retracts "the v1 retrain is not restarted" above.

### Open

- Fetch the final results and `best_student.pt`, build `report.html`, update
  `docs/datasets/scout_kv.md`.
- The laptop's disk has 3.8 GB free, so the 1,000-book checkpoint is deleted once the final one
  is verified, to leave room for the v1 generators (0.66 GB per layer).

## Residual diagnostic (added 2026-12-18; the owner approved each part before it ran)

Not in the spec. Real `h` is the student's prediction plus a residual, and the student's `h`
alone fails the gate, so we give the residual back in reduced forms and measure each through
the gate (`src/distill/residual.py`, on the 1,000-book copy's `h`, books 12-19, seed 0).
`shuffled` and `gaussian` ran 17:48-18:40 UTC; results are in
`docs/results/scout-kv/distill/residual/`.

### Rule for the third set, `neighbour`, fixed at 18:48 UTC before its run

`neighbour` gives each token the real residual of one of the 10 nearest other tokens of its book
and segment, by distance between student rows.

- Pooled: the gate's five bands.
- Layer by layer: for each of the four real-style statistics, the mean over the 12 layers of
  |value - mean of real's five draws| (`kv_gate.compare_layers`). The yardstick is the largest
  value that one of real's five draws scores against the mean of the other four (MEASURED
  18:46 UTC from `docs/results/scout-kv/reference/`).

| | HNSW reach | HNSW recall@10 | IVF scan ratio | IVF recall@128 |
|---|---|---|---|---|
| real, largest of five leave-one-out values | 0.112 | 0.053 | 0.144 | 0.021 |
| student alone (1,000 books) | 0.181 | 0.098 | 0.469 | 0.051 |
| student + shuffled residual | 0.312 | 0.136 | 0.465 | 0.049 |
| student + Gaussian residual | 0.396 | 0.118 | 0.382 | 0.044 |
| v2 seed 42 / seed 1 | 0.265 / 0.254 | 0.119 / 0.112 | 0.430 / 0.438 | 0.042 / 0.040 |

- Reading: a residual generator conditioned on the student's output is enough if the set passes
  all five bands and is within real's yardstick on all four statistics. If only one of the two
  holds we report it as partial and say which. Otherwise conditioning on the student's output is
  not enough.

Correction to what was reported to the owner after the first two sets: "the shuffled set is inside real's range at 1 of
12 layers, the student alone at 4" is true but was given without a yardstick. One of real's own
draws is inside the range of the other four at 3 to 11 layers for HNSW recall, so the count is a
weak measure. The table above replaces it: layer by layer the shuffled set is further from real
than the student alone on both HNSW statistics, and the student alone is about twice real's
draw-to-draw spread.

## State on 2026-12-18, 19:26 UTC: the result

All values MEASURED on tig-gpu-vast today; the claim table with files and times is in
`docs/results/scout-kv/distill/README.md`.

- The main run ended at 18:32 UTC: 2,000 books, 7,940 steps, 4.71 h, best validation loss 0.478
  at 2,000 books. It ended 18 minutes inside the spec's limit of 18:50. A teacher book cost
  8.06 s in the loop (teacher forward 6.09 s, four student steps 1.60 s).
- The selected checkpoint fails the gate on four of five bands (HNSW reach 0.698, HNSW recall
  0.919, IVF scan ratio 0.784, IVF recall 0.901; key-side 1.000 passes). v2 passes three at its
  better seed, so by the spec's rule the student is not a better data source than the GAN ladder.
  The 1,000-book copy gave the same verdict.
- R2 on books 12-19 is 0.612 to 0.922, at least 0.9 only at L3, so by the spec's rule two layers
  do not reproduce `h` at the other 11 layers.
- The checkpoint is on the laptop with a matching sha256
  (`~/TIG/wgan-synthetic/runs/scout_kv/distill/main/best_student.pt`, `7ac605b7...`), beside
  its run config and metadata. The student's `h` for books 0-19 stayed on the box.
- `report.html` is built and all six figures were opened and checked.

### Residual diagnostic

`shuffled` passes 4 of 5 bands and fails HNSW reach (0.917); layer by layer it is further from
real than the student alone on both HNSW statistics. `gaussian` passes 2 of 5 and leaves HNSW
recall at 0.923. `neighbour` started at 19:20 UTC, after the final gate (PID 24687, log
`/workspace/logs/residual_neighbour.log`); its rule is in the section above.

### v1 retrain (todo 74e880)

L15 retrained 18:32-19:09 UTC and L43 started at 19:09. `/workspace/v1_cov_after_train.sh`
(PID 24812, log `/workspace/logs/v1_cov.log`) runs the earlier session's
`/workspace/cov_compare.py` on L11, L15 and L43 when the retrain ends, and writes
`/workspace/kv/cov/cov.{npz,json}`. The three `best_generator.pt` files (0.66 GB each) and the
covariance output still have to come off the box, which closes by 21:20 UTC.

### Rule for the control `neighbour_other`, fixed at 20:24 UTC before its first output

The third set passed all five bands (partial by its rule: outside real's draw-to-draw spread
layer by layer). Its residuals come from the book they are added to, which a generator cannot
do. `neighbour_other` borrows from near student rows of the other seven books instead. The
owner was told and not asked first, because the box closes by 21:20 UTC and the capture goes
with it.

It runs the layers in the order 11, 15, 43, 27, 35, 47, 19, 31, 39, 7, 23, 3 and may not
finish. Reading:

- At each finished layer, HNSW recall@10 (median over the 8 heads) against the range of real's
  five draws and against the within-book `neighbour` set. The conditioning transfers across
  books at a layer if the value is inside real's range, or no further from the mean of real's
  draws than the within-book set is.
- If all 12 layers finish: the gate's five bands and the per-layer distance, as for the third
  set.

## State on 2026-12-18, 21:03 UTC: closed out

Everything below is MEASURED today; files and times are in the claim table of
`docs/results/scout-kv/distill/README.md`.

### Residual diagnostic, final

| set (on the 1,000-book student's `h`) | bands passed | HNSW reach | HNSW recall@10 | IVF scan ratio | IVF recall@128 |
|---|---|---|---|---|---|
| real, this capture | 5 | 0.594 | 0.831 | 1.051 | 0.821 |
| student alone | 1 | 0.698 | 0.928 | 0.747 | 0.897 |
| + shuffled residual | 4 | 0.917 | 0.837 | 0.900 | 0.846 |
| + Gaussian residual | 2 | 1.000 | 0.923 | 0.905 | 0.877 |
| + residual of a near prediction, same book (`neighbour`) | 5 | 0.573 | 0.780 | 1.138 | 0.802 |
| + residual of a near prediction, other books (`neighbour_other`) | 4 | 0.615 | 0.825 | 1.161 | 0.819 |

- `neighbour` by its rule: partial. It passes all five bands and is outside real's draw-to-draw
  spread layer by layer on all four statistics (0.148 / 0.056 / 0.208 / 0.031 against 0.112 /
  0.053 / 0.144 / 0.021). The residual it borrows explains 16-25% of the token's own
  (`neighbour_stats.py`, L11, L15, L27, L43), so it is not real `h` handed back.
- `neighbour_other` finished all 12 layers at 20:57 UTC. By its rule the conditioning transfers
  across books at 9 of 12 layers for HNSW recall (not at L31, L39, L47). Pooled, it misses the
  IVF scan ratio by 0.011 and passes the other four; layer by layer it is within real's spread on
  HNSW reach only (0.106 / 0.059 / 0.201 / 0.027). By the third set's rule that is "not enough".
- What we take from it: an unconditional residual does not work, a Gaussian one does not either,
  and a real residual chosen by the student's output nearly does, also across books. A generator
  of the residual conditioned on the student's output is the candidate for a next rung. Whether a
  model can learn that residual is untested: every set here is made of real residuals.

### Off the box

- Distillation: the selected checkpoint (`~/TIG/wgan-synthetic/runs/scout_kv/distill/main/`,
  sha256 `7ac605b7...`), both full `cov.npz` files and the logs. The 1,000-book checkpoint was
  deleted from the laptop at 19:33 UTC to make room and fetched again at 21:18 UTC, once there
  was room (`main-snap1000/best_student.pt`, sha256 `fca16e8a...`). This retracts "went with
  the box" in an earlier version of this section.
- v1 (todo 74e880): `best_generator.pt` for L11, L15 and L43 with their configs and metadata,
  the body covariance output of the earlier session's script and a tail variant we added
  (`~/TIG/wgan-synthetic/runs/scout_kv/v1/`). All hashes matched.
- The whitening file (`whitening.pt`, 1.26 GB, sha256 `f26a0748...`) came off at 21:12 UTC; it
  holds real `h`'s mean, principal axes and variances at the 12 layers and cannot be rebuilt
  without the capture.
- The laptop's disk had 1.9 GB free at 20:24 UTC, 5.1 GB at 21:03 (other use of the laptop
  moved it), 3.8 GB after the whitening file and 2.8 GB after the 1,000-book checkpoint.

### Corrections made on the way

- The run's end estimate moved from 18:05 to 18:26 and it ended at 18:32 UTC.
- The mean predictor's whitened loss is 0.476, not 0.468.
- "Inside real's range at n of 12 layers" was reported without a yardstick; a real draw scores 3
  to 11 against the other four. The per-layer distance replaces it.
- "The first set other than real `h` to pass the gate" was said of `neighbour` without checking
  earlier transforms of real `h`; we checked only that no GAN rung passes.
- The commit message of `79e961e` gives the time of `make check` as 19:33 UTC; it finished about
  19:30.

### Open, for the owner

- No pull request is open for `scout-kv-distill`.
- A second training seed, and the residual sets on a second checkpoint, need a recapture.
- The v1 covariance outputs are collected and not yet read (todo 74e880).
