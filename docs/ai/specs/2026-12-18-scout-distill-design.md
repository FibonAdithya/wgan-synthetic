# scout_kv distillation: a two-layer student that predicts h

Status: draft for approval, 2026-12-18. Approach A (online) and a single main run (box time under 10 h) chosen by the owner on 2026-12-18.

## Intent

The GAN ladder (v0, v1, v2) learns the per-token distribution of `h` but fails the
search gate: its samples are too easy to search, and real body hubness (30-43 at L11,
L15 and L43) is far above what v1 and v2 reach (2.4-6.2). The surgery result (PR #71)
showed that the hardness lives in the joint structure within each token, and the
key-projection check (2026-12-18, reading (b)) showed that it depends on low-variance
directions of `h`, which a Euclidean critic weights least.

Scout itself produces `h` from text, so the structure we fail to generate comes from
text passed through attention. We therefore train a small transformer, two layers deep,
to read the same tokens Scout reads and predict `h` at the 12 global layers. If two layers
are enough to reproduce the search hardness, the student is a cheap source of realistic
`h` for new text, and its size tells us how much computation the structure needs.

Assumption (not stated by the owner): the student is judged as a data source, on the same
search gate as the GANs, on books it never trained on.

## Goals

- A student that maps a 32,768-token PG-19 context to `h` at layers 3, 7, ..., 47.
- Its `h` on held-out books 12-19 measured with the scout_kv gate (`kv_gate measure-real`
  and `check`), so the result is directly comparable with v0, v1 and v2.
- Per-layer explained variance of `h` on books 12-19, and body hubness at L11, L15 and
  L43, reported beside the gate.

## Non-goals

- Sampling `h` from noise. The student is deterministic given text; variety comes from
  the text it reads.
- The local (RoPE, chunked) layers, values, or anything Scout computes after layer 47.
- A fast or small inference artifact. Speed matters only for training cost.

## Anti-goals

- Any evaluation on text the student trained on. Training text comes from the PG-19 train
  split only; books 0-19 are all PG-19 test rows.
- Choosing a checkpoint by its score on books 12-19. Selection uses books 0-11 only.
- A loss dominated by the top principal components, which would repeat the GAN critic's
  blind spot.

## Constraints

- One B300 SXM6 (275 GB), 2.5 TB RAM, a CPU quota of about 27 cores although the
  container reports 230 CPUs. Every process sets `OMP_NUM_THREADS=16`: without it, torch
  starts 230 threads and stalls (MEASURED 2026-12-18, the v1 trainer ran under 4% GPU).
- Scout in bf16 needs 203 GB on the card. A 32,768-token teacher forward peaks at
  224.6 GiB and takes about 5 s (MEASURED 2026-12-18, capture of books 0-19). The teacher
  runs under `no_grad` and its activations are freed before the student step, so the
  student has about 70 GB while only the teacher weights are resident (ESTIMATE).
- The box has no persistent volume. The capture, the student checkpoints and outputs are
  lost when it is destroyed; anything we keep must be small enough to commit or must be
  reproducible from a pinned commit.
- The trainer claims the card with `src.train.gpu_lock.claim_gpu`, as the other trainers do.
  There is no gpuq on this box, so runs are launched with `nohup` and their PIDs recorded.

## Approaches

- **A. Online distillation (chosen).** Scout and the student share the card. Scout reads
  fresh PG-19 train books and the student regresses on that `h` straight away, through a
  replay buffer in RAM. Unlimited data; every run costs B300 time and cannot be redone
  without the box.
- **B. Offline.** Capture more books to disk and train from disk. Reproducible and cheap to
  repeat, but the 500 GB disk holds about 100 more books (3.8 GB each), about 3M tokens,
  which is probably too little.
- **C. The 12 captured training books only.** 393k tokens per layer; the student would
  memorise them and held-out results would not mean much. Dropped.

## Design

### Data

- Training text: `emozilla/pg19` at revision `d2f3c93e25bc848bd62bec2aa27a6bec14f4faf4`,
  train split (23 parquet shards, about 7 GB). Rows with at least 32,768 Scout tokens, in
  an order shuffled with the run seed, first 32,768 tokens of each, as in
  `scripts/kv/capture_scout.py`. Tokenisation runs in a background thread so the card does
  not wait on it.
- Validation: books 0-11 of the existing capture (`/workspace/kv/capture`, PG-19 test).
- Test: books 12-19 of the same capture.

### Teacher

Scout bf16, fully on the card, with the capture hooks from `scripts/kv/capture_scout.py`
(`install_patches`, `h_hook`). The teacher runs the text model only (`model.model`), not
the LM head, so the 32,768 x 202,048 logits are never built. My call: move the hook code
into an importable module (for example `src/kv/scout_teacher.py`) and have the capture
script import it, with no change in what the script writes.

### Student (my call, open to correction)

- Input: Scout's token embedding table (202,048 x 5,120), frozen, then a linear map
  5,120 -> d.
- Two pre-norm transformer blocks, d = 2,048, 16 heads of 128, causal attention over the
  full 32,768 tokens (SDPA), RoPE with Scout's theta, SwiGLU MLP with hidden size 8,192.
- One readout per global layer L: a linear map d -> 5,120, then RMSNorm with Scout's
  frozen `input_layernorm` weight for layer L. Real `h` is exactly an RMSNorm output, so
  the prediction has the same form.
- About 270M trainable parameters (ESTIMATE).
- Position 0, the attention sink, is left out of the loss and of every evaluation, as in
  the gate (`n_sink = 1`).

### Loss

Per layer L, with the mean `mu_L`, eigenvectors `V_L` and eigenvalues `lam_L` of real `h`
on books 0-11:

    loss_L = mean over tokens of || diag(1 / sqrt(max(lam_L, lam_L[1024]))) V_L^T (h_hat - h) ||^2 / 5120

and the total loss is the mean over the 12 layers. The floor at the 1,024th eigenvalue
(my call) keeps the low-variance directions the key-projection check points at, without
letting the smallest directions, which are mostly bf16 rounding, dominate. The statistics
are computed once from the capture and saved beside the run (12 x 5,120 x 5,120 float32,
about 1.2 GB).

Logged beside it, not optimised: plain explained variance per layer,
`R2_L = 1 - ||h_hat - h||^2 / ||h - mu_L||^2`.

### Training loop

One process. Repeat:

1. The teacher reads one new 32,768-token book and its 12 `h` tensors (about 4 GB in bf16)
   go into a ring buffer in pinned CPU memory, 256 books by default (about 1 TB).
2. The student takes K = 4 steps, each on one book drawn uniformly from the buffer.
   AdamW, lr 3e-4 with 500 warmup steps and cosine decay, weight decay 0.1, bf16 autocast,
   gradient clip 1.0, batch of one book.

Every 250 teacher books: validation loss and R2 per layer on books 0-11, body hubness skew
(k = 10) at L11, L15 and L43 on books 0-11 next to the real values, and a checkpoint. The
selected checkpoint is the one with the lowest validation loss. The hubness numbers are
logged, not used for selection, so that we can see whether a lower loss moves search
structure toward real; that is the measure the owner's goal depends on (assumption: the
gate is the main success measure, R2 the secondary one). The run config, seed,
commit and dataset revision go into `run_config.yaml` and `run_metadata.json`, as in the
other trainers.

### Runs

- Pilot: 100 teacher books (about 10 min of teacher time, ESTIMATE). Checks peak memory,
  steps per second and that validation loss falls.
- Main: one run at seed 0, sized from the pilot to end at least 2.5 h before the box goes
  away (the owner has the box for under 10 h from 2026-12-18 11:20 UTC). Planning figure:
  2,000 teacher books, about 8,000 student steps, about 3.5 h (ESTIMATE). Checkpoints every
  250 teacher books mean that stopping early still leaves a usable student.
- One run only, so the reading is reported as a single training seed. The GAN results
  showed per-layer search difficulty moving with retraining noise, so a band within 0.02 of
  its edge is reported as "at the edge", not as a pass or a fail.
- The v1 retrain (L11, L15, L43) holds the card's training lock until about 13:10 UTC
  (ESTIMATE). The distillation trainer claims the same lock, so it starts after that.

Time left after the main run goes to: writing student `h` for books 0-19 (about 20 books x
5 s plus disk writes), the gate measurement (about 30 min, MEASURED for real `h` today),
the covariance comparison, and copying the checkpoint off the box.

### Keeping the result (my call)

An online run cannot be repeated exactly: the teacher, the buffer draws and CUDA all add
nondeterminism. We therefore copy the selected checkpoint off the box: the trainable
weights (without the frozen embedding table, about 0.5 GB in bf16, ESTIMATE), the run
config and the whitening statistics' sha256. It is hashed on the box, streamed with
`tar`, checked with `sha256sum` locally, and kept on local disk, not published. The box is
not torn down before that check passes. The student's `h` for books 0-19 (about 80 GB) is
not copied: it is regenerated from the checkpoint and a recapture.

### Evaluation

1. The selected student writes `h` for books 0-19 in the capture format
   (`doc{b}/h_L{LL}.safetensors` and `book.json`) into its own directory, with `weights/`
   linked to the capture's, so `kv_gate` reads it unchanged.
2. `python -m src.eval.kv_gate measure-real --capture-dir <student dir> --books 12-19
   --seed 0 --source distill --out distill.jsonl`, then `kv_gate check`.
3. R2 per layer on books 12-19; body hubness skew and LID at L11, L15 and L43 against real.
4. Real and student covariance of body `h` per layer, books 12-19, with the same
   script and summaries as the v1 comparison (eigenvalue spectra, generated variance along
   real's principal axes, block-averaged matrices). This is extra: todo 74e880 closes on
   the v1 comparison, which is retrained and measured separately on 2026-12-18.

### Reading, fixed before the run

- The gate verdict per band, pooled over the 96 corpora as in `gates/scout_kv.yaml`.
- The student is a better data source than the GAN ladder if it passes more of the five
  bands than v2 does at its better training seed (3 of 5, seed 1). Otherwise we report
  which bands it moves toward real compared with v2 at both seeds.
- Separately, whether two layers suffice: R2 at least 0.9 at every layer on books 12-19 is
  reported as "two layers reproduce h"; below that, we report the layers where it falls
  short.

## Left to the builder

- Module and config layout (suggested: `src/distill/` and `configs/scout_kv/distill/`).
- How tokenisation is overlapped with the teacher, and how the buffer is pinned.
- Tests on CPU with tiny shapes for the loss, the readout and the buffer.
- Gradient checkpointing, if the pilot shows the student step does not fit.
