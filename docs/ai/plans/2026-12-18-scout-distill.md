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

## State on 2026-12-18, 13:00 UTC

Tasks 1-6 and the code of Task 8 are written, tested and pushed. The box refused SSH from
12:12 to 12:31 UTC (stopped and started: the filesystem survived, every process died, including
the v1 retrain during L15).

### Measured on the box

| what | value | how |
|---|---|---|
| student step, 32,768 tokens | 0.30 s, peak 23.1 GiB | `scripts/kv/smoke_distill_student.py`, 12:33 UTC |
| pinned slot: allocate + fill / fill only | 1.4 s / 0.07 s | same |
| book to the card from pinned RAM (4 GB) | 0.07 s | same |
| teacher h on book 0 against the capture | relative error 0.0 at all 12 layers | first pilot's start-up check |
| GPU peak with teacher and student | 225.7 GiB of 268.6 | first pilot, `train_log.jsonl` |
| seconds per teacher book (4 student steps) | 7.5 s, 6.3 s of it teacher and slot allocation | first pilot |
| real body hubness, books 0-11 | L11 31.8, L15 45.3, L43 55.5 | first pilot |
| mean predictor's whitened loss | 0.25 (L3) to 0.52, 0.468 averaged | `Whitening.mean_predictor_loss` on the saved statistics |
| first pilot, validation loss at 0 / 25 / 50 / 75 books | 2.61 / 0.685 / 0.500 / 0.491 | first pilot (zero bias, random readout weights) |

### Changes made after the first pilot and the branch review

| found | change |
|---|---|
| After 240 steps the student was still above the mean predictor (0.491 against 0.468), and plain R2 was negative at every layer. Real h has a mean with entries above 100. | The readouts start at the mean: zero weights, bias along mean / norm weight (`Student.init_readout_at_mean`). |
| Review: TF32 was on process-wide and Scout computes RoPE angles with a float32 matmul. Measured: the teacher's h was bit-identical to the capture with the flag on, so it does not bite on this box. | Kept as a precaution: TF32 is on only around the student's step and evaluation (`tf32`). |
| Review: slots were allocated on first use, so a host that cannot hold or pin the buffer would fail after an hour. Process RSS in the first pilot is consistent with about 4 GiB per pinned 3.75 GiB slot. | All slots are allocated before the first teacher book; the memory check counts a pinned slot at the next power of two. |
| Review: `readout_bias` has two dimensions, so the by-dimension init drew it at random. | It starts at zero (or at the mean, above). |

### Open

- The second pilot (mean start, review fixes) and the main run.
- The v1 retrain is not restarted: L11 finished, L15 stopped after its 20,000-step checkpoint,
  L43 never started (`/workspace/wgan-synthetic/runs/scout_kv/v1/`). It needs the card lock, so
  it has to run before or after the main run, not beside it.
