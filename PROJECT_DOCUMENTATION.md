# WGAN ANN-difficulty Synthetic Data Project Documentation

## Goal

Train Wasserstein GANs with gradient penalty (WGAN-GP) to produce synthetic
corpora that reproduce the *nearest-neighbour search difficulty* of six
benchmark families, plus the `scout_kv` attention-input family, so ANN
algorithms can be developed and stressed without the real corpora. A synthetic set succeeds when an index finds it as hard,
and hard in the same way, as the real set. It does not succeed by having
matching marginals.

The gate is ANN-difficulty parity on four statistics, measured per dataset at
that dataset's canonical N and k (the exception is `scout_kv`, gated on IVF and
HNSW search difficulty instead; see "ANN difficulty — the gate" below): LID (local intrinsic dimensionality),
relative contrast, hubness skew (k-occurrence), and IVF cell-balance Gini.
The distributional metrics below — `mmd_rbf`, `cov_fro`, `pairwise_hist_l1`
and the per-dimension marginals — are diagnostics. They explain why a gate
failed; they do not decide whether it passed.

They cannot decide it because they measure the wrong part of the distance
distribution. MMD, covariance error and the pairwise-distance histogram are
dominated by the bulk of that distribution, around the median, while ANN
difficulty is set by its far-left tail: the gap between a query's 1st and
k-th neighbour relative to the typical distance. An RBF kernel at median
bandwidth is nearly flat across that tail, so a large relative error there
barely moves the metric. Hubness is worse still — k-occurrence is a property
of the *directed* k-NN graph, and no symmetric two-sample statistic over
unordered distances constrains it at all. A generator is a smooth pushforward
of a Gaussian and tends to add a full-rank noise floor: globally invisible in
the covariance, locally it inflates LID toward the ambient dimension and
collapses relative contrast toward 1.

The full argument, including the failure modes that pass a marginals check in
both directions, is in
`docs/ai/specs/2026-08-04-multi-dataset-ann-emulation-design.md`.

Primary deliverable:

- Per dataset family, a trained generator checkpoint (`best_generator.pt`)
  and associated run metadata/config to reproducibly synthesize vectors at
  scale, together with the ANN-difficulty report that shows the synthetic set
  clears that family's gate.

---

## Datasets

Six benchmark families, plus `scout_kv` below. Each has its own page under `docs/datasets/`,
carrying its structure, canonical N and k, measured profile, ladder and gate
bands; the pages are the source of truth for anything family-specific.

| Family | Dim | Metric | Structure | Model family | Page |
|---|---|---|---|---|---|
| `sift` | 128 | `l2` | non-negative uint8, heavy exact-zero mass, ties common | `gated` | `docs/datasets/sift.md` |
| `gist` | 960 | `l2` | non-negative dense float, little zero mass, high ambient dim | `mlp` | `docs/datasets/gist.md` |
| `deep` | 96 | `angular` | dense signed unit-norm image embeddings | `mlp` today, `spherical` not yet adopted | `docs/datasets/deep.md` |
| `glove` | 100 | `angular` | dense signed word vectors, strong density gradient | `mlp` today, `spherical` not yet adopted | `docs/datasets/glove.md` |
| `nytimes` | 256 | `angular` | dense signed document embeddings, strong topic clusters | `mlp` at v0, `linear_skip` from v1 (v1, v2, v2b and v2c trained, none meeting the bar), `spherical` from v3 (trained; meets the bar since the 2026-09-17 gate bands, set as a tolerance around real to admit it; continued to 100k without a better selection) | `docs/datasets/nytimes.md` |
| `openai` | 1536 | `angular` | unit-norm text embeddings, very high ambient dim, low intrinsic dim | `mlp` today, `spherical` not yet adopted | `docs/datasets/openai.md` |
| `scout_kv` | 5120 | `l2` (in-training selector on h); inner product (gate) | Llama-4-Scout attention inputs, one generator per global layer; gated on IVF/HNSW search difficulty | `mlp` at v0 (trained for all 12 layers; fails the gate on four of five statistics); `mlp` with a body/tail flag (`model.n_flags`) at v1 (trained for all 12 layers; also fails four of five, a different four); `book_latent` with a window critic at v2 (trained for all 12 layers at two seeds; meets its book-clustering and LID aim, still fails the search gate) | `docs/datasets/scout_kv.md` |

### Fetching

`src/data/fetch.py` holds a single source registry with one entry per family,
naming where the corpus comes from, the dimension and the search metric.
Running

```bash
python -m src.data.fetch <dataset>
```

downloads that family's corpus into a shared cache once and cuts reproducible
random subsets out of it, writing `data/<dataset>_<rows>.npy`. The download is
atomic — the body goes to a sibling `.part` file and is `os.replace`d into
position, so a concurrent reader sees either nothing or a complete file — and
single-flight, since the `.part` file doubles as an exclusive lock and a
second caller waits rather than starting its own multi-gigabyte fetch. An
existing destination is left alone; these files are large and immutable.
Subsets are drawn with a seeded RNG, so the same seed gives the same rows.

Five families are `Source` entries naming an ann-benchmarks HDF5 mirror, and
default to two subsets each: `data/<dataset>_250k.npy` and
`data/<dataset>_1m.npy`.

`openai` is a `ParquetSource` and the one exception on both counts.
ann-benchmarks publishes no HDF5 for it — upstream generates
`dbpedia-openai-*-angular` on demand from the HuggingFace dataset
`KShivendu/dbpedia-entities-openai-1M` — so the registry names that dataset
and the fetcher reads its parquet shards, listed from the HuggingFace API and
downloaded through the same atomic single-flight helper. It writes only
`data/openai_250k.npy`, the corpus `configs/openai/v0.yaml` names. Rows are
sampled across every shard rather than read as a prefix: the shards are in
dataset order and DBpedia entities are not shuffled, so a prefix would be a
topically skewed corpus rather than a smaller one. Both kinds end in the same
seeded draw, so a subset means the same thing whichever container it came
from.

Descriptor sets obtained another way — corpus-texmex `.fvecs`, say — are read
directly by the loader and do not come through here.

---

## Technical choices

## Why WGAN-GP

- Wasserstein objective stabilizes adversarial training better than vanilla GAN losses on continuous vector spaces.
- Gradient penalty avoids brittle weight clipping and enforces approximate 1-Lipschitz critic behavior.

Critic objective:

- Maximize `E[D(real)] - E[D(fake)] - lambda_gp * GP`

Generator objective:

- Minimize `-E[D(fake)]`

Optional generator regularizers (implemented). Both default to `0.0`, i.e.
off, and each adds its term to `adv_loss` independently — a config may enable
either, neither, or both:

- Pairwise-distance mean matching on minibatches:
  - `L_G += alpha * |mean_pairdist(real) - mean_pairdist(fake)|`
  - Controlled by `training.distance_reg_alpha` and `training.distance_reg_max_points`.
- Covariance-spectrum matching on minibatches (`src/train/spectrum.py`):
  - `L_G += alpha * mean|spectrum(real) - spectrum(fake)|`, where `spectrum`
    is the sorted eigenvalues of the batch covariance divided by their own
    trace — so it matches how variance is *distributed* across directions,
    not how much of it there is. Overall scale is already pinned by the
    unit-norm constraint.
  - Controlled by `training.spectrum_reg_alpha`. Logged per step as
    `spectrum_reg`.
  - Motivated by DEEP, whose descriptors are PCA-compressed CNN embeddings
    with a sharp, uneven variance decay the critic does not reliably enforce.
    Nothing about the term itself is family-specific. Enabled by
    `configs/deep/v1.yaml` and `v2.yaml`; no SIFT config uses it.

---

## Data contract and preprocessing

Accepted input formats:

- `.fvecs` (Faiss style vectors)
- `.npy` with shape `[N, D]`, where `D` is the family's dimension
- `data.format: kv_capture` (`scout_kv` only): a capture directory of per-book
  safetensors files rather than one file; see `data/README.md`

Implemented in:

- `src/data/dataset.py`

Preprocessing options:

- `center` (train-split mean subtraction)
- `whiten` (train-split covariance whitening)
- `l2_normalize` (per-vector normalization)

`center` and `whiten` change the space the generator learns, so its samples
have to be mapped back before anything compares them against the real corpus.
`invert_preprocess` (same module) undoes those two in reverse order, driven
from the transform `train` records in each run's `run_metadata.json`;
`src/eval/compare_variants.py` calls it on every sample it draws, which is a
no-op for runs that only normalize. `l2_normalize` is deliberately *not*
inverted — it discards each vector's norm, so the information needed to undo
it is gone, and the families this matters to are compared angularly anyway.

One combination is refused rather than supported: `center` together with
`l2_normalize`. Sampling L2-normalizes before inversion (unless
`model.output_normalize: false`, which `scout_kv` sets, and which goes with
`l2_normalize: false`), and the subtracted
mean's relative contribution then differs per row, so re-normalizing
downstream yields systematically wrong directions with nothing to flag them.
`compare_variants.invert_samples` raises on that state.

Training/eval split:

- Configurable holdout (`data.holdout_fraction`, default `0.05`)

### `data.metric`

A field in the `data` block, not under `data.preprocess`, taking `l2` or
`angular` and defaulting to `l2`. It records the distance the real corpus is
searched under — a property of the family, which is why it sits beside
`real_path` and `descriptor_dim` rather than among the transforms.

It is not a preprocessing instruction. `l2_normalize` is set independently,
and an `angular` corpus is not thereby normalized nor an `l2` one left alone;
the two settings answer different questions. The value is validated at load
time against the two accepted strings.
`src/eval/compare_variants.py` reads it from a family's variant configs and
threads it into `src/eval/ann_difficulty.py`, so difficulty is measured under
the metric the corpus is actually searched with. `angular` is measured as L2
between unit-norm rows, which orders neighbours exactly as cosine does;
`compute` refuses rows that are neither unit-norm nor exactly zero rather
than normalizing them, so a report's `preprocess` setting cannot disagree
with the geometry it measured under. Exact zeros are accepted because
`eda.series.maybe_l2_normalize` clamps its divisor rather than dividing by
~0, so a zero row is an output of our own preprocessing rather than a caller
mistake.

---

## Model architecture

Implemented in:

- Generator: `src/models/generator.py`
- Critic: `src/models/critic.py`

Both are MLPs with Linear + LeakyReLU blocks.

The models are dimension-agnostic. `data.descriptor_dim`, `model.latent_dim`
and both hidden-dim lists come from the config, so a 960d GIST config and a
1536d OpenAI config build the same architecture at a different width with no
code change.

The numbers below are what SIFT's configs use (`configs/sift/v0.yaml`), not a
repo-wide constant:

- `latent_dim: 128`
- Generator hidden dims: `[512, 1024, 1024]`
- Critic hidden dims: `[1024, 512, 256]`
- Output descriptor dimension: `128`

No sigmoid on critic output.

`model.output_normalize` (default `true`): generator output is L2-normalised before the critic, in in-training samples and in every sampler. `scout_kv` sets it `false`, because inner-product search reads norms. Samplers read it from the run's `run_config.yaml`, not from the checkpoint, so a `scout_kv` checkpoint sampled without its config would be normalised and lose the norms the gate measures.

---

## Model variants: the per-dataset ladder

Every family has its own ladder, numbered independently from `v0`. Each rung
is exactly one config change from the one above it, so a difference visible
in an EDA overlay attributes to a single cause. Because the ladders are
independent, a variant number means nothing across families: SIFT's `v2` and
a future GIST `v2` are unrelated, and only ever compare within one dataset.
Each family's ladder and its status live in its page under `docs/datasets/`.
SIFT and DEEP have trained rungs above `v0`; GloVe has a trained `v1` above
`v0`, close to the corpus on hubness and IVF Gini but not yet on LID or
relative contrast; NYTimes has trained rungs at `v1`, `v2`, `v2b`, `v2c` and
`v3` above `v0`, none of which yet reproduces the corpus's search difficulty;
the other two have a `v0` baseline config only.

The SIFT ladder:

| Variant | Delta from previous | Config | Runs |
|---|---|---|---|
| `v0` | plain WGAN-GP | `configs/sift/v0.yaml` | `long_baseline`, `bench_baseline` |
| `v1` | + generator EMA (`ema_decay: 0.999`) | `configs/sift/v1.yaml` | `long_ema_only`, `x100k_ema_only` |
| `v1_5` | + distance reg (`distance_reg_alpha: 0.1`, 256 points) | `configs/sift/v1_5.yaml` | `long_improved`, `x100k_improved`, `bench_improved` |
| `v2` | + gated generator (`generator_type: gated`) | `configs/sift/v2.yaml` | `x100k_sparse_clamp4` |
| `v3` | + structured gate (`generator_type: structured_gated`) | `configs/sift/v3.yaml` | `sift_gan_v3`, `x100k_structured` |
| `v4` | + log-ratio regularizer (`lid_reg_alpha > 0`) | `configs/sift/v4.yaml` | see `docs/results/v4-logratio/` |

Run length is an independent axis and is not a variant: `bench_*` are 3k
generator steps, `long_*` are 30k, `x100k_*` are 100k. The run directory
names predate this scheme and are kept as-is because the artifacts under
them are already named that way.

The six `configs/sift/v*.yaml` configs above are the variant definitions, all at
30k steps. Further configs are run-length or ablation arms of them, not
variants of their own:

| Config | What it is |
|---|---|
| `configs/x100k_gated.yaml` | v2 at 100k steps with `logit_clamp: 10.0`, the value the design called for. Untrained — the v2 run that exists (`x100k_sparse_clamp4`) used 4.0, which is what `configs/sift/v2.yaml` reproduces. Kept so the clamp comparison can be run. |
| `configs/x100k_structured.yaml` | v3 at 100k steps — the arm the experiment plan calls for. Sole delta from `configs/sift/v3.yaml` is run length and logging cadence. |
| `configs/sift/v3_sift1m.yaml`, `configs/sift/v4_sift1m.yaml` | The paired v3/v4 arms measured in `docs/results/v4-logratio/`. Each differs from its rung by `real_path` and `output_dir` only. Instruments, not rungs: they carry a box-specific absolute corpus path, which a rung must not. |
| `configs/sift/v4_sift1m_x100k.yaml` | v4 at 100k steps — the length-matched arm against `v2`, whose run is also 100k. Five keys from `configs/sift/v4_sift1m.yaml`, all run length and logging cadence, at the same cadence as `configs/x100k_structured.yaml`. Exists because the ladder's gate regression starts at `v2` and `v3`/`v4` are 30k runs, so their comparison against `v2` confounds the model change with training length. |
| `configs/wgan_gp_sift1m_smoke_improved.yaml` | 200-step smoke test on synthetic data (`synthetic_if_missing: true`), with EMA, the distance regularizer, `num_workers` and the collapse monitor all switched on, so the new training-loop paths get exercised without the dataset. Small model, unrelated hyperparameters to the variants above — not a variant and not for evaluation. Output lands in `runs/wgan_sift1m_smoke_improved`. |

### Why v2 exists

Raw SIFT descriptors carry heavy mass at exactly zero. A dense MLP generator
cannot reproduce that support — it emits smooth values everywhere — and the
critic does not reliably penalize it, so Wasserstein estimates look
flattering while the marginals are plainly wrong. v2's generator multiplies a
softplus magnitude by a sampled binary gate, producing exact zeros. See
`src/models/generator.py` (`GatedGenerator`).

### Why v3 exists

v2 produces exact zeros but gets their *distribution* wrong. Its gates are
sampled independently per coordinate, so the non-zero count per vector is
Binomial(128, p) with standard deviation about 4.76. Real SIFT measures
14.45 -- three times as variable -- and its zero pattern is locally
correlated: +0.32 between adjacent orientation bins and +0.27 between the
same bin in neighbouring spatial cells. Neither is reachable by tuning v2.

v3 adds a per-vector sparsity level (over-dispersion), a 3x3x3 convolution
over the (4,4,8) descriptor grid with circular orientation padding (local
correlation), and fixed smoothing of the gate noise so sampling is
correlated too. Measurements are in `tools/probes/`; the design is in
`docs/ai/specs/2026-08-03-structured-gate-generator-design.md`.

`noise_kernel_sigma` is calibrated, not tuned during training: the noise
kernel is deliberately fixed (a learnable one could be driven to zero,
killing gate stochasticity), so the value has to be right up front. Sweeping
sigma against the measured correlation profile puts it at `0.65`, which
reproduces +0.329 at separation 1 and +0.271 at offset 8 against the real
+0.317 and +0.275.

### Why v4 exists

v3 bets that the right architecture reaches SIFT's local geometry without
being driven there. Nothing in the objective sees local structure: the critic
is pointwise (`128 -> 1`) and judges each vector alone, and v1_5's distance
regularizer matches one global scalar. A generator can satisfy both while
getting neighbourhood geometry wrong.

v4 hedges that bet. Within each minibatch it computes every point's `k`
nearest neighbours *among the other points in that batch* and matches the
mean log-ratio profile `p_i = mean[log(r_i / r_k)]`, penalising
`alpha * ||p_fake - p_real||_1` on the generator loss. `p` is exactly the
sufficient statistic the Hill estimator collapses to a scalar
(`LID = -1 / mean_i(p_i)`), so matching it moves LID — but it is bounded and
smooth where LID's `-1/x` blows up, and being a `(k-1)`-vector it constrains
the neighbourhood's *shape*, not just its scale. The real-side target is an
EMA (decay 0.99) rather than a fresh per-batch estimate, which is the same
cost at lower gradient variance. See `src/train/log_ratio.py`.

**v3 and v4 are not judged the same way.** v3 trains on none of the
read-out metrics, so if it hits the LID gate that is genuine independent
evidence. v4 trains on LID's sufficient statistic, so its `lid_median` is a
*fitted* number and hitting the gate is close to tautological. The real
question for v4 is what comes with it: `hubness_skew`, `ivf_gini` and
`relative_contrast` are untouched by the penalty and stay independent under
both arms. Any write-up of a v4 result must lead with those.

### `generator_type`

The architecture axis in the `model` config block. Six values are built by
`build_generator`: `mlp` (default), `gated`, `structured_gated`, `linear_skip`,
`spherical` and `transformer`. A seventh, `book_latent`, belongs to `scout_kv` v2 (trained for all 12
layers at two seeds): it is built by `build_book_latent` in `src/models/book_latent.py`, trained
by `src/train/train_book_latent.py`, `build_generator` refuses it with a message
naming `build_book_latent` and `src.sample.sample_books`, and `train_wgan_gp` refuses it
with a message naming `src.train.train_book_latent`. It generates tokens from a per-book drifting latent plus a
per-token noise vector and a body/tail flag, and is trained against a token critic
and a window critic on windows of one book. It sits underneath the variant numbering: on SIFT, v0, v1 and
v1_5 all use `mlp` and differ only in training settings.

`spherical` is phase (b) of the multi-dataset design: a generator whose
output is unit-norm by construction rather than by a normalization applied
afterwards. The trunk MLP emits a unit direction `u`; a tangent head reads
the skip block of the latent, is modulated per channel by the trunk's
hidden state, and its output is projected orthogonal to `u` and normalised
to `t`; the output is `cos(r) u + sin(r) t` with `r` one learned scalar
inside the band `[radius_min, radius_max]`, shared by every sample. Keys:
`skip_dim`, `tangent_hidden_dim`, `radius_init`, `radius_min`,
`radius_max`. It exists because on NYTimes the `linear_skip` generator's
hubs are the rows whose residual share is a few percent smaller than their
neighbours', and a fixed linear residual cannot reach the corpus's local
dimension at its global rank
(`docs/ai/specs/2026-09-15-spherical-generator-design.md`). The trainer
logs `radius` and `direction_effective_rank` per evaluation for it. Built
for NYTimes `v3`; `deep`, `glove` and `openai` still start their ladders on
`mlp`, and openai's narrow cone is not handled by it.

`transformer` (`TransformerGenerator` in `src/models/transformer.py`) is the
generator of the generic-generator test
(`docs/ai/specs/2026-12-20-generic-generator-design.md`), which asks whether
one generator and one critic are admitted by several families' gates
without a per-family architecture. A row's `latent_dim` noise values are
split into `transformer_tokens` tokens; each is mapped to `transformer_width`
and given a learned embedding of its index; `transformer_depth` pre-norm
blocks run self-attention among the tokens of the same row
(`transformer_heads` heads, MLP hidden `transformer_mlp_dim`); and one
linear layer maps all tokens to the row. Attention never crosses rows, so a
row depends on its own noise alone. `model.output_nonneg` switches a ReLU
after the readout, which gives exact zeros as SIFT has. The trainer checks
that key against the training rows in both directions
(`check_output_nonneg` in `src/train/train_wgan_gp.py`): true is refused
when a row has a negative entry, and false when none has, so the data fix
its value. All seven keys are required and have no default, and
`output_nonneg` is refused with any other `generator_type`. The instrument
configs are `configs/generic/`, generated by
`scripts/make_generic_configs.py`; they are not rungs of any ladder.

Checkpoints written by `train_wgan_gp` do not record `generator_type` — the
architecture is rebuilt from the run config at load time. A checkpoint is
therefore only loadable alongside the `run_config.yaml` written next to it.
`book_latent` checkpoints (written by `src.train.train_book_latent`) do record
`generator_type` and the `book_latent` settings. `src.sample.sample_books`
refuses a checkpoint whose record disagrees with the run directory's
`run_config.yaml`, and `--resume` refuses one whose record disagrees with the
`--config` it is given. The sampler still builds the architecture from
`run_config.yaml`, so the pairing rule holds for them too. Checkpoints do record
`generator_weights` (`"live"` or `"ema"`), which says which weights the file
holds, not which architecture produced them. The same holds for `model.n_flags`:
it is recorded in the checkpoint so a resume that changes it is refused, but the
flag-conditioned architecture is rebuilt from `run_config.yaml`, so a flagged
checkpoint is no more portable without its config than any other.

`gated` was called `sparse` until `b29e317`, and `sparse` is still accepted as
a deprecated alias for it. Because the architecture is rebuilt from the run
config, dropping the old name would have made every checkpoint written before
that rename unloadable — including v2's, whose `run_config.yaml` still says
`sparse`. Write `gated` in new configs; the alias exists for the ones already
on disk.

`linear_skip` is an `mlp` trunk plus a bias-free linear map on a separate
block of the latent: `x = trunk(z[:, :t]) + W z[:, t:]` with
`t = latent_dim - skip_dim`. The output Jacobian is full rank by
construction, which is the property `mlp` lacks on every family measured
(its local dimension sits at about 15 regardless of the corpus). Keys:
`skip_dim` (default `descriptor_dim`), `skip_init` (`orthogonal` or
`identity`), `skip_init_gain`. Sampling and checkpoints are unchanged: the
split happens inside the generator. First used by `configs/nytimes/v1.yaml`.

---

### `critic_type`

The critic axis in the `model` config block, built by `build_critic` in
`src/models/critic.py`. Five values: `per_vector` (default; the `Critic` MLP
scoring one row at a time, every config before NYTimes v2), `neighbourhood`
(`NeighbourhoodCritic`: the same MLP on each row concatenated with its
within-batch neighbourhood profile, `critic_k` entries of sorted, floored
k-NN distances expressed as `log(r_i / r_k)` plus `log r_k`) and
`neighbourhood_bank` (`BankNeighbourhoodCritic`: the same features, but a
real row's neighbours come from a fixed `critic_bank_size`-row bank of the
training split and a fake row's from a ring of the last
`critic_bank_size / batch_size` generator batches; interpolated rows, which
is what `gradient_penalty` scores, query the union. A real row that is
itself in the bank is excluded by index, so genuine duplicates stay
visible. Checkpoints store the bank's row indices, not its rows, and the
fake ring refills after a resume), and `neighbourhood_set`
(`SetNeighbourhoodCritic`: one EdgeConv layer over each row's k
within-batch neighbour differences, pooled, then the MLP head; it learns
its own neighbourhood features and reads no distances, so
`critic_distance_floor` is unused), and `set_transformer`
(`SetTransformerCritic`: each row is mapped to `critic_width`,
`critic_depth` pre-norm blocks run self-attention across the rows of the
batch with no positional information, and the MLP head scores each row
from the row and its output token. It is handed no neighbours and has to
learn which rows to read; the trainer can log the entropy of its first
block's attention, see `training.critic_gap_batches`. Its four size keys
and `critic_gp_alpha` are required and have no default).

Why: a per-vector critic cannot see local dimension, so a low-rank sheet
with the right covariance envelope is, to it, the corpus. NYTimes v1
collapsed to LID 5 with the Wasserstein estimate under 0.06 throughout.
The neighbourhood critic makes the k-NN profile part of what is
discriminated. Under it, `gradient_penalty` bounds the gradient of the
batch's *summed* score per row, which is the intended constraint for a
batch-dependent critic (its docstring says so).

| Config key | Default | Meaning |
|---|---|---|
| `model.critic_type` | `per_vector` | Which critic class. `neighbourhood`, `neighbourhood_bank`, `neighbourhood_set` and `set_transformer` require `training.amp: false` (real and fake rows would otherwise reach the critic at different precisions). |
| `model.critic_k` | `20` | Neighbour depth; the profile has `critic_k` entries. Must be below `training.batch_size`. |
| `model.critic_distance_floor` | `0.01` | Every neighbour distance the critic reads is clamped from below here, so an exact copy reads as a bounded "tight pair" rather than `-inf`. The gate's `near_duplicate_fraction` uses the same constant. |
| `model.critic_bank_size` | `16384` | `neighbourhood_bank` only: rows in each of the real bank and the fake ring. Must exceed `critic_k` and not exceed the training split. `run_metadata.json` records it as `critic_bank_size` and the first step the ring was full as `fake_bank_filled_step`. |
| `model.critic_edge_dim` | `128` | Width of the edge MLP. |
| `model.critic_edge_pool` | `max` | max or mean over the k edges. |
| `model.critic_width`, `model.critic_depth`, `model.critic_heads`, `model.critic_mlp_dim` | required with `critic_type: set_transformer` | Token width, number of blocks, attention heads (must divide the width) and MLP hidden size of the set transformer. |
| `model.critic_gp_alpha` | required with `critic_type: set_transformer`, refused otherwise | `row` or `batch`: whether `gradient_penalty` mixes real and generated rows with one random weight per row, as it does for every other critic, or with one weight for the whole batch. With `row` every mixed batch has about the same batch-level statistics, so a critic that pools over the batch is not penalised between an all-generated and an all-real batch, and its scores ran away within 300 steps on NYTimes; `configs/generic/` uses `batch`. |
| `model.transformer_tokens`, `model.transformer_width`, `model.transformer_depth`, `model.transformer_heads`, `model.transformer_mlp_dim` | required with `generator_type: transformer` | Number of noise tokens per row (must divide `latent_dim`), token width, number of blocks, attention heads (must divide the width) and MLP hidden size. |
| `model.output_nonneg` | required with `generator_type: transformer`, refused otherwise | Whether a ReLU follows the generator's readout. Checked against the training rows: it must be true exactly when no training entry is negative. |
| `training.lr_g_warmup_steps` | `0` | The generator's learning rate rises linearly from `lr_g / lr_g_warmup_steps` at step 1 to `lr_g` at this step, then stays there unless `lr_g_decay` is set. The critic's rate is not ramped. Computed from the step, so a resumed run continues the ramp. |
| `training.lr_g_decay` | absent | `cosine`: after the warmup the generator's learning rate falls from `lr_g` to zero at `num_gen_steps`, along half a cosine. The critic's rate is not changed. Computed from the step and `num_gen_steps`, so resume with the same `num_gen_steps`: a larger one raises the rate again. |
| `training.lr_d_decay` | absent | `cosine`: the critic's learning rate is `lr_d` until `lr_g_warmup_steps` and then falls to zero at `num_gen_steps` on the same curve as `lr_g_decay`, so with both set the ratio of the two rates is constant after the warmup. |
| `training.critic_gap_batches` | unset | When set, each evaluation also logs the critic's mean score on that many fixed batches of training rows, holdout rows and generated rows (`critic_score_train`, `critic_score_holdout`, `critic_score_fake`), and `critic_gap`, the train-minus-holdout difference as a share of the train-minus-generated difference; a gap that grows says the critic recognises its training rows. For `set_transformer` it also logs `critic_attn_entropy_real`, `critic_attn_entropy_fake` and their maximum `critic_attn_entropy_max` (`log(batch_size)`). The rows and latents are drawn with generators of their own, so the key does not change training. Not supported with `model.n_flags` or `neighbourhood_bank`. |
| `data.preprocess.drop_zero_rows` | `false` | Drop exact-zero rows at load, before the train/holdout split; count in `run_metadata.json` under `data.dropped_zero_rows`. Duplicates are never dropped. |
| `data.kv_layer` | required with `data.format: kv_capture` | The Llama 4 Scout global layer whose `h` is read (3, 7, ..., 47). See `data/README.md`. |
| `data.kv_books` | required with `data.format: kv_capture` | Book indices to read, concatenated in the order given. `scout_kv` trains on books 0-11. |
| `data.kv_n_sink` | `1` | Leading positions dropped from each book (the attention sink). The default of `1` applies to `train_wgan_gp` (v0/v1). With `generator_type: book_latent` the key is required (`REQUIRED` in `src/train/train_book_latent.py`) and `validate_config` takes an int of at least 1. |
| `data.kv_n_tail` | unset | `kv_capture` only. The last `kv_n_tail` positions of every book are flagged TAIL and the rest BODY (`src/data/kv_capture.py::kv_flags`); all books must then have the same length. With `train_wgan_gp`, set together with `model.n_flags`: one without the other is refused. With `generator_type: book_latent`, `validate_config` in `src/train/train_book_latent.py` requires `kv_n_tail` and `kv_n_sink` to be ints of at least 1. |
| `data.kv_tail_holdout` | unset | Number of tail rows held out exactly, with `round(holdout_fraction * n_body)` body rows held out as before (`src/data/dataset.py::build_training_data`). Must satisfy `1 <= value < number of tail rows`. `train_wgan_gp` (v0/v1) only: required with `data.kv_n_tail`, refused without `model.n_flags` (`flag_settings`). `generator_type: book_latent` neither reads nor validates it, since the book_latent trainer does not hold rows out. |
| `model.book_latent` | required with `generator_type: book_latent` | `channels`, `n_features`, `min_length`, `max_length`: the number of latent channels, random Fourier features per channel, and the range of length scales (log-spaced across channels). |
| `model.window_critic` | required with `generator_type: book_latent` | `window` (tokens per window), `strides` (token spacings a window may use), `token_hidden_dims`, `window_hidden_dims`. |
| `training.n_windows` | required with `generator_type: book_latent` | Windows per batch; each has `window` tokens. |
| `training.tail_window_share` | required with `generator_type: book_latent` | Fraction of the windows lying wholly in the tail; the count is `round(share * n_windows)` and must lie in `[1, n_windows - 1]`. |
| `training.window_weight` | required with `generator_type: book_latent` | Weight of the window critic's score in the generator loss. |
| `model.n_flags` | unset | Makes the generator and critic position-conditioned: a one-hot of the flag is appended to the latent (generator) and to the input (critic). Only `2` (body, tail) is accepted. For `train_wgan_gp` (v0/v1): only with `generator_type: mlp` and `critic_type: per_vector`, and it requires `data.kv_n_tail`, `training.tail_batch_share` and `training.select_on: gate`. With `generator_type: book_latent`, `validate_config` requires `n_flags` to be `2` and takes the tail share from `training.tail_window_share`. |
| `training.tail_batch_share` | unset | Fraction of each batch drawn from tail rows; the tail count is `round(share * batch_size)` and must lie in `[1, batch_size - 1]`. `train_wgan_gp` (v0/v1) only: required with `model.n_flags`, refused without it (`flag_settings`). `generator_type: book_latent` neither reads nor validates it; the tail share comes from `training.tail_window_share`. |

Checkpoints do not record `critic_type` either; like the generator, the
critic is rebuilt from `run_config.yaml`, and the per-vector, neighbourhood
and set state dicts do not cross-load. The bank critic's state dict is the
neighbourhood critic's plus `real_bank_indices`.

## Optimizer and training setup

Default (current promoted config):

- `n_critic: 3`
- `lr_g: 1e-4`
- `lr_d: 1e-4`
- `betas: (0.0, 0.9)`
- `lambda_gp: 5.0`
- `num_gen_steps: 3000`
- `batch_size: 512`
- `distance_reg_alpha: 0.0` (disabled by default)

### Generator regularizers

Both are off by default, so v0–v3 behaviour is unchanged when they are absent.

| Config key | Default | Meaning |
|---|---|---|
| `training.distance_reg_alpha` | `0.0` | Weight on `\|mean pairwise distance real − fake\|`, a single global scalar. |
| `training.distance_reg_max_points` | `128` | Batch subsample the distance matrix is computed on. |
| `training.lid_reg_alpha` | `0.0` | Weight on the local log-ratio penalty (v4). Off means the term is never computed and the real batch is never even transferred. |
| `training.lid_reg_k` | `20` | Neighbour depth; the profile has `k − 1` entries. |
| `training.lid_reg_max_points` | `256` | Batch subsample the within-batch neighbour search runs on. |

Both terms are logged per step alongside `wasserstein` and `adv_loss`, as
`distance_reg` and `lid_reg`. `linear_skip` runs also log `trunk_energy`,
`skip_energy`, `skip_share` and `trunk_skip_abs_cos` on every evaluation
entry (`LinearSkipGenerator.component_energies`), and every
`select_on: gate` run logs `gate_real_near_duplicate_fraction` /
`gate_fake_near_duplicate_fraction`.

`lid_reg_alpha` **cannot be set by analogy to `distance_reg_alpha`.**
`distance_reg` is one scalar; `log_ratio_penalty` is an L1 *sum* over `k − 1`
components — 19 of them at the default `k` — so it sits on a different scale
and grows with `k`. Pick it from a measured `lid_reg` value on real batches at
the config's actual `lid_reg_k`, using `tools/probes/lid_reg_scale_probe.py`.
The measurement that sized the shipped `0.015`, and the arithmetic against
`|adv_loss|` behind it, is in the header of `configs/sift/v4.yaml`.

Degenerate batches are dropped rather than clamped, matching
`src.eval.ann_difficulty.survivor_mask`: a query whose nearest neighbour sits
at distance zero (duplicates, entirely plausible under mode collapse) or whose
neighbours all tie contributes nothing, and the penalty is exactly zero when no
query survives on either side.

### Checkpoint selection

| Config key | Default | Meaning |
|---|---|---|
| `training.select_on` | `cov_fro` | Which statistic chooses `best_generator.pt`. `cov_fro` is the covariance Frobenius gap on the holdout, as always. `gate` scores each evaluation by the holdout's normalised LID-median and relative-contrast gaps (`src/train/selection.py`), logs all four ANN-difficulty statistics for fake and real as `gate_fake_*` / `gate_real_*`, and records `selection_score`. |
| `training.gate_reference_path` | unset | Only with `select_on: gate`. The family's gate file. The selector then aims at the statistics a gate measurement reports for real: the rows `eda_report` reads from that file (50,000 drawn with seed 42, L2-normalised, cut to 20,000 with seed 42), measured once, against 20,000 generated rows at each evaluation, both with seed 42 (`gate_reference_statistics` in `src/train/selection.py`). Without it the target is the run's holdout, which on NYTimes reads LID 59.4 where the gate's real reads 56.0. Refused with `model.n_flags`, with `data.preprocess.l2_normalize` false, `center` or `whiten` true, with an un-normalised generator output, for a file of another dimension, and for a file with exact-zero rows. `run_metadata.json` records the file and the real statistics under `gate_reference`. |

The holdout is smaller than a family's canonical N, so `gate_*` values rank
checkpoints within one run and are not the family's profile. Checkpoints
record `select_on` and `best_score`; a resume under a different selector is
refused. They also record `model.output_normalize`, and a resume that flips it
is refused too. Checkpoints written before that record existed are not checked.

With `model.n_flags` set, the selector must be `gate`; `select_on: cov_fro` is
refused, since it would select on the body covariance alone. Each evaluation
samples the generator once per flag, to the size of that flag's holdout, and
scores body against the body holdout and tail against the tail holdout
(`flagged_eval_stats`). `selection_score` is `selection_score_body +
selection_score_tail`, and is infinite if either is. Tail statistics are logged
under the same names with a `tail_` prefix. Checkpoints record `n_flags`
(`null` for an unconditioned run), and a resume whose config changes it is
refused; like `output_normalize`, checkpoints written before the record existed
are read as unconditioned. The flagged evaluation does not run the
`energy_probe` diagnostics (`component_energies`, the spherical readouts): those
exist only for `linear_skip` and `spherical`, and a flagged `train_wgan_gp` run
is `mlp` only (`book_latent` runs are also flagged but are trained and sampled
separately; see the `generator_type` section).

Three samplers take a flag: `sample_generator(..., flag=)` in the trainer,
`kv_gate.synthetic_h`, which draws keys under the body flag and queries under
the tail flag, and, for `scout_kv` v2 (`book_latent`) runs only,
`src.sample.sample_books`, which flags the last `n_tail` positions of each book
as tail (`src.train.book_windows.tail_flags`). The other sampling entry points (`src/sample/generate.py`,
`src/eval/evaluate_distribution.py`, `src/eval/compare_variants.py`,
`src/eval/plot_descriptor_grid.py`) call the generator without one; pointed at a
flagged run they stop with a `TypeError` (missing `flags`) or a `ValueError`
from `sample_generator`, rather than emit unconditioned samples. The v1 judge,
`python -m src.kv.judge pilot|full`, is described in `docs/datasets/scout_kv.md`.

Both sides are measured with exact-zero rows dropped (`zero_rows` in the
logged statistics is the count) -- a zero row sits at the origin rather than
on the sphere, and on NYTimes it roughly halves the reference LID. On the
shipped 12,500-row holdout the reference reads about 5.6% above the
canonical 20,000-row LID for NYTimes, which is acceptable for a selector
that only ranks checkpoints of one run against each other and is not the
family's profile.

A fake-side `gate_statistics` failure is caught and logged as `gate_error`
on that eval, with `selection_score: inf`; it does not stop the run.
`selection_score` is also `inf` when more than half the fake side's queries
were discarded from the LID/contrast estimators. A `select_on: gate` run in
which every evaluation scores `inf` -- so no checkpoint was ever written --
raises after `run_metadata.json` and `run_config.yaml` are written.

`run_metadata.json` can therefore contain `Infinity` for `selection_score`
and `best_score`. Python's `json` module reads that back fine; it is not
strict JSON, so a consumer that insists on the spec will choke on it.

Training entrypoints:

- `src/train/train_wgan_gp.py`
- `src/train/train_book_latent.py`, for scout_kv v2 (`generator_type: book_latent`) only

---

## Device behavior

Resolved by `src/device.py` (`resolve_device`), shared by training, sampling
and eval.

Order for `device: auto`:

1. CUDA (if available)
2. MPS (Apple Metal, if available)
3. CPU fallback

Training passes `strict=True`, which **rejects `auto` when CUDA is present
and `CUDA_VISIBLE_DEVICES` is unset**. Plain `auto` resolves to a bare
`cuda`, i.e. `cuda:0`, so on a shared box two runs silently land on the same
card. Name the device in the config (`device: cuda:0`) or pin the process.
Sampling and eval stay permissive -- they are short and read-only.

### GPU claiming

`src/train/gpu_lock.py` takes an exclusive `flock` for the duration of a run,
keyed on the card's **UUID** rather than its index, since two processes with
different `CUDA_VISIBLE_DEVICES` mappings both see their card as index 0. The
lock is acquired in `main()`, so it covers every CLI launch but not direct
`train()` calls from tests.

| Config key | Default | Meaning |
|---|---|---|
| `training.gpu_lock_timeout_s` | `1800` | Seconds to queue for a busy card before giving up. |
| `training.gpu_memory_fraction` | `0.9` | Per-process cap, so a bypassed lock degrades a run rather than taking the card down. |

`flock` is advisory and host-local: it coordinates cooperating processes on
one machine, and does nothing across hosts or against a process that does not
take the lock.

`run_metadata.json` records a `gpu` block with the card's name, UUID and free
and total memory at launch.

### Resume

`--resume <checkpoint>` continues a run. `num_gen_steps` is the target
**total**, not an additional budget. Checkpoints carry both optimiser states,
the EMA shadow, `ema_step` and `best_cov`. Resuming an EMA-enabled run from a
checkpoint without a shadow is refused rather than silently restarting the
average.

---

## Evaluation stack

## ANN difficulty — the gate

Implemented in `src/eval/ann_difficulty.py` and surfaced as panels in the EDA
report. This is the decision procedure: whether a synthetic set would
*behave* like the real one under nearest-neighbour search. Everything under
"Metrics" below is diagnostic and explains a failure here.

Four statistics, compared real against synthetic:

- LID median (local intrinsic dimensionality)
- relative contrast
- hubness skew (k-occurrence)
- IVF cell-balance Gini

Pass is a documented relative band per statistic, recorded in that family's
page under `docs/datasets/`, not a single combined score. The four fail in
different directions — a smoothed generator inflates LID and collapses
contrast, a collapsed one does the reverse — and one number would hide which
broke. Bands start wide and tighten as a family's ladder shows what is
achievable; a family with no trained ladder records its bands as unset.

Canonical N and k are locked per dataset and written into its page. These are
self-queried subsample statistics with no absolute meaning: they are
comparable only within one report at one N and k, and are not comparable with
published figures, which are measured on the full corpus against the real
query set. Without a locked pair, a gate result from last month cannot be
read against today's.

`src/eval/ann_difficulty.py` measures each family under its `data.metric`. The four
`angular` families are measured as L2 between unit-norm rows, which is the
distance their corpora are searched under; `l2` families are measured as
given. Reports must therefore run angular families at `--preprocess l2`,
which `compare_variants` does for every family.

The knobs (`--ann-k`, `--ann-hub-k`, `--ann-max-rows`, `--ivf-nlist`,
`--metric`) are documented under "Visualization tools" with the EDA report
that exposes them.

The `scout_kv` family is the exception. It gates on IVF and HNSW search
difficulty, pooled over 96 (layer, KV head) corpora, measured by
`src/eval/kv_gate.py`; for it the four statistics above are diagnostics
measured on the generator's `h` output. Its bands were set on 2026-10-19 as a
tolerance around the real reference, and no generator meets them yet. See
`docs/datasets/scout_kv.md`.

## Checkpoint-based eval

- Script: `src/eval/evaluate_distribution.py`
- Inputs: real dataset + checkpoint + run config
- Samples fake vectors directly from generator.

## File-to-file eval

- Script: `src/eval/evaluate_file_to_file.py`
- Inputs: real file + synthetic file
- Compares dataset artifacts directly (no model required).

## Metrics

Diagnostics, not the gate. A synthetic set can score well on all of these and
still be far easier or harder to search than the real one; their use is to
localize a difficulty mismatch once the gate above has flagged it.

- `mean_l2`, `var_l2`
- `cov_fro`
- `mmd_rbf`
- `pairwise_hist_l1`
- `knn_recall`
- `ann_proxy_recall`

### Metric definitions

Let `X = {x_i}` be real samples and `Y = {y_j}` be synthetic samples, with vectors in `R^D` for the dataset's dimension `D`.

- `mean_l2` (lower is better)
  - Per-dimension mean mismatch:
  - `||mu_X - mu_Y||_2`, where `mu_X = (1/|X|) sum_i x_i`.

- `var_l2` (lower is better)
  - Per-dimension variance mismatch:
  - `||var_X - var_Y||_2`.

- `cov_fro` (lower is better)
  - Full covariance mismatch:
  - `||Sigma_X - Sigma_Y||_F`, where `Sigma` is sample covariance.

- `mmd_rbf` (lower is better)
  - Maximum Mean Discrepancy with RBF kernel:
  - `MMD^2 = E[k(x,x')] + E[k(y,y')] - 2E[k(x,y)]`
  - `k(a,b) = exp(-gamma * ||a-b||^2)`.
  - Captures global distribution mismatch beyond first/second moments.

- `pairwise_hist_l1` (lower is better)
  - Compare histograms of pairwise distances:
    - real-real distances (`RR`)
    - real-fake distances (`RF`)
  - Metric is L1 gap between density histograms over shared bins:
  - `sum_b |hist_RR[b] - hist_RF[b]|`.
  - This is the most directly aligned metric with the distance-CDF objective.

- `knn_recall` (higher is better)
  - For each real query `q`, compute:
    - `r_k(q)`: distance to k-th nearest neighbor in real train set
    - `d_fake(q)`: distance to nearest synthetic point
  - Count hit if `d_fake(q) <= r_k(q)`.
  - Report mean hit rate over queries.

- `ann_proxy_recall` (higher is better)
  - Compares average top-k neighborhood distances for queries in real vs synthetic indices.
  - Uses a normalized ratio mapped to `(0,1]` via `exp(-|ratio-1|)`.
  - Closer to `1` indicates synthetic neighborhoods have similar scale to real.

Practical interpretation:

- Use `pairwise_hist_l1` + CDF plots for distance-structure matching.
- Use `mmd_rbf` and `cov_fro` for global distributional similarity.
- Use `knn_recall` / `ann_proxy_recall` for neighborhood utility.

Memory-safe note:

- Pairwise histogram computation is chunked to avoid allocating large `[n, n, d]` tensors.
- MMD computation is internally capped by sample count for safety.

---

## Visualization tools

- Distance CDF envelope plot:
  - `src/eval/plot_distance_cdf_pillow.py`
  - Plots q10/q50/q90 CDF curves for real vs synthetic
  - Supports config label and caption in the plot.

- Embedding/clustering visualization:
  - `src/eval/plot_embedding_clusters.py`
  - t-SNE (or UMAP if installed) for real and synthetic subsets.

- Structural EDA for one family:
  - `src/eval/openai_structure.py`
  - Answers what the gate statistics cannot: not how hard a corpus is to
    search, but what a generator for it should look like. Writes one
    self-contained HTML file plus a `structure.json`.
  - Measures the eigenvalue spectrum about the origin *and* about the mean
    — the two are different questions, and the gap between them is how much
    of a corpus's apparent spread is one shared direction, which is the
    evidence for or against a `preprocess.center` rung. It does not use
    scikit-learn's `PCA` for this, because `PCA` always centers and would
    return the same numbers twice.
  - Also reports intrinsic dimension (two-NN and LID), anisotropy (the mean
    vector's norm and the cosine distribution around it), and the noise
    floor: the spread of each gate statistic across disjoint draws of the
    same real corpus. A band narrower than that spread would reject real
    data, so it bounds how tight any band can be. It sets no bands.
  - Named for openai because its questions are that family's — very high
    ambient dimension, low intrinsic dimension, unit-norm rows — and it
    deliberately lives outside `src/eval/eda/` rather than growing the
    shared report to answer them.

- Distributional EDA report:
  - `src/eval/eda_report.py`
  - One self-contained interactive HTML file (plotly bundled inline, opens
    offline) plus a `summary.json` and best-effort PNGs.
  - Panels: descriptor glyphs, local intrinsic dimensionality and relative
    contrast (ANN difficulty), hubness (k-occurrence), IVF cell balance,
    pooled value distribution, per-dimension marginals with a dropdown over
    every dimension, per-dim mean/std/zero-rate profiles, pairwise distances,
    within-set kNN distances, PCA spectrum, correlation heatmaps, and a
    Wasserstein-1 ranking of the worst-matching dimensions.
  - The descriptor glyph panel comes first because it frames the rest: every
    other panel is an aggregate over tens of thousands of vectors, and all of
    them can look healthy while the generator emits descriptors that are
    structurally wrong. It draws a handful of individual descriptors instead
    -- two real rows and one per synthetic set -- using the geometry in
    `src/eval/descriptor_glyph.py`. `--glyph-samples` (default 8) sets
    descriptors per row, and `0` turns the panel off. It is skipped
    automatically unless every series is 128-dimensional and large enough for
    its rows, since the (cell, orientation bin) mapping exists only for SIFT
    descriptors while the rest of the report is dimension-agnostic.
  - Caveat the glyph panel cannot check: it assumes the arrays it is handed
    are raw descriptors. `eda_report` sees materialised `.npy` files, not run
    configs, so a set that was centered or whitened before being written out
    no longer maps dimension to (cell, orientation bin) and would be drawn as
    a plausible-looking lie. `plot_descriptor_grid` reads the run config and
    refuses such a run outright; prefer it when that risk is live.
  - The ANN-difficulty panels carry the gate described above; their knobs
    are set here. `--ann-k` (default 100) sets the neighbour depth
    for LID and relative contrast, `--ann-hub-k` (default 10) the depth for
    the hubness k-occurrence count, `--ann-max-rows` (default 20000) the
    equal-N truncation every set is cut to so the metrics stay comparable
    across series, `--ivf-nlist` (default 256) the cluster count for the
    IVF cell-balance panel, `--ivf-seeds` (default 1) how many k-means seeds
    `ivf_gini` is averaged over (above 1, the single clustering's value is
    kept as `ivf_gini_single`; `scripts/generic_job.sh` uses 20), and
    `--metric` (default `l2`) the distance the
    corpus is searched under -- `l2` or `angular`, where `angular` requires
    `--preprocess l2` since it is measured as L2 between unit-norm rows. The
    pre-existing within-set k-NN distance panel is not an ANN-difficulty
    panel and has its own `--knn-max-rows` (default 20000, the same
    number), so tuning ANN cost does not silently move it. These numbers
    are self-queried subsample statistics, not published benchmark figures,
    and are only comparable across the series in one report; each family's
    locked values are in its page under `docs/datasets/`.
  - `--max-panel-dim` (default 256) drops the per-dimension marginals and
    correlation panels above that width. Both are quadratic in the dimension
    -- the marginals dropdown carries one visibility flag per (button, trace)
    pair and the correlation heatmap is dim x dim -- so at openai's 1536 each
    costs tens of megabytes of report to say less than it does at 128. The
    default keeps both for sift (128), deep (96), glove (100) and nytimes
    (256) and drops them for gist (960) and openai (1536); raise it to force
    them back on. Omission is silent, the same way the glyph panel's is.
  - `--synthetic-path` is optional; without it the report is pure dataset EDA.
    With it, every panel overlays the two so mismatch is visible by eye.
  - `--preprocess l2` (default) matches the training contract, since generator
    output is unit-norm. Use `--preprocess none` to inspect raw integer SIFT.
  - Purpose: reject a generator by eye when the critic cannot separate the
    sets. A weak critic yields flattering Wasserstein estimates over samples
    whose marginals are plainly wrong -- most visibly SIFT's heavy exact-zero
    mass, which smooth generators do not reproduce.
  - `src/eval/compare_variants.py` drives this across all four SIFT variants
    at once, labelling the overlays `v0`/`v1`/`v1_5`/`v2` to match the SIFT
    ladder. It resolves each variant's `best_generator.pt` and
    `run_config.yaml`, samples the generator, and calls the report in
    process. The variant set is a manifest — `configs/eval/<dataset>.yaml`,
    selected by `--dataset` and defaulting to `sift`, or `--variants-manifest`
    for a path of your own — so a clone that holds different runs points the
    tool at them instead of editing source, and a new family is added by
    dropping in a manifest rather than editing this module.
    A variant whose checkpoint is not on the local machine aborts the run up
    front, naming the missing path and the training command behind it;
    `--allow-missing` restores the older behaviour of skipping it so a
    partial comparison still produces a report. Each variant's latents are seeded from `--seed` and its own name, so a
    variant's samples do not change depending on which other variants were
    present. `--num-samples` defaults to `--max-vectors`, since the report
    subsamples to that; raise it only to keep a larger `.npy` under
    `<output-dir>/samples`.

```bash
.venv/bin/python -m src.eval.eda_report \
  --real-path data/sift_base.npy \
  --synthetic-path runs/bench_improved/synthetic_1m.npy \
  --output-dir runs/bench_improved/eda
```

```bash
.venv/bin/python -m src.eval.compare_variants \
  --real-path data/sift_base.npy \
  --output-dir runs/eda_variants
```

PNG export uses kaleido, which drives a headless Chrome. Without a Chrome
install the HTML report is still written and the export is skipped with a
message; run `plotly_get_chrome` once if the static images are wanted, or pass
`--no-png` to skip it outright.

`--plotlyjs` controls how plotly.js ships, which matters when pulling reports
off a remote training box:

- `inline` (default) -- self-contained, opens offline, ~4.5MB overhead.
- `cdn` -- roughly 4x smaller, needs internet to view. Use over a slow link.
- `directory` -- writes `plotly.min.js` once beside the report; several
  reports in one output directory then share a single copy.

When running on a remote box, generating with `--plotlyjs cdn` and gzipping
before transfer took the three-report set from 5.7MB to 1.5MB.

- Descriptor glyph grid (standalone):
  - `src/eval/plot_descriptor_grid.py`
  - The same figure as the `eda_report` glyph panel -- `src.eval.eda.glyphs.
    fig_descriptor_glyphs` is the single implementation both use -- but
    sourced differently. This CLI loads generator checkpoints and samples
    them directly, so it works with no materialised `.npy` files and can read
    each run config. That is what lets it refuse a run trained with centering
    or whitening, a check `eda_report` structurally cannot make. Use the
    report panel in the normal `compare_variants` flow; use this when
    rendering straight from a checkpoint, or when the preprocessing of a set
    is in doubt.
  - Every aggregate panel is over tens of thousands of vectors. This
    one instead draws individual SIFT descriptors as glyphs: each 128-value
    descriptor becomes a 4x4 grid of spatial cells, and each cell an 8-ray
    star, one ray per orientation bin, using the index convention
    `index = (row * 4 + col) * 8 + orientation_bin`. Ray length is a shared
    99th-percentile scale computed across every descriptor in the figure
    (not per-glyph normalisation, which would make a flat generated
    descriptor look as structured as a real one), and is clipped so a ray
    never crosses into a neighbouring cell.
  - Writes `descriptor_grid.html` into `--output-dir`, plus a `png/`
    subdirectory unless `--no-png`. The figure has two rows of real
    descriptors (`real-a`, `real-b`) above one row per resolvable variant
    checkpoint.
  - How to read it: real SIFT is sparse and spiky, with most cells dominated
    by one or two directions. Even, bushy stars mean the generator matched
    the marginals without the structure. **Red rays are negative bins --
    impossible for a gradient histogram**, and expected from v0/v1/v1_5,
    which use the unactivated MLP generator. The real-a/real-b pair is the
    baseline for how much natural variation to expect before comparing it to
    a variant row.
  - Negative rays are drawn at a minimum length
    (`descriptor_glyph.NEGATIVE_RAY_FLOOR`, 35% of the half-cell) rather than
    their true one. Measured on the real checkpoints, v0/v1/v1_5 put around
    10% of their bins below zero but at a median magnitude of 0.003 against a
    scale reference of 0.26 -- roughly 0.4px in a 2400px export, which made
    the figure's headline defect invisible. Length therefore does **not**
    encode magnitude for negative rays; their presence and count are what to
    read. Positive rays keep the honest shared scale, since flooring those
    would give every near-zero bin a ray and erase the real-vs-generated
    sparsity difference.
  - It refuses to run against a variant trained with centering or
    whitening, or one that generates a width other than 128, because either
    breaks the dimension-to-(cell, bin) mapping the glyph depends on. It also
    refuses a real or generated array containing NaN or inf, since either
    would draw a spurious or blank glyph rather than a true picture of the
    descriptor. A variant whose checkpoint or run config is not on this
    machine is skipped with a printed message, like `compare_variants`.
  - Flags: `--num-samples` (default 8) sets descriptors per row; `--seed`
    (default 42); `--root` (default `.`), the repo root that variant config
    and run paths resolve against; `--real-format` (default `auto`, or `npy`
    / `fvecs`), same meaning as in `eda_report`; `--plotlyjs` (default
    `inline`), likewise. PNG export follows the same best-effort
    stance as `eda_report`: without a Chrome install the HTML report is still
    written and the export is skipped with a printed message.

```bash
.venv/bin/python -m src.eval.plot_descriptor_grid \
    --real-path data/sift_base.npy \
    --output-dir runs/descriptor_grid
```

---

## Run artifact structure

Typical run directory contents:

- `best_generator.pt`
- `checkpoint_step_*.pt` (periodic snapshots)
- `run_config.yaml`
- `run_metadata.json`
- `synthetic_1m.npy` (if generated)
- `eval/metrics.json`
- `eval/distance_cdf*.png`
- `eval_file_to_file/metrics.json`
- `eval_embeddings/*.png`

Current promoted default run:

- `runs/wgan_sift1m_real_default/`

---

## Workflow for a new user (historical SIFT walkthrough)

This walkthrough predates the multi-dataset reframe and only ever covered
SIFT. For any of the six families, including SIFT, `README.md`'s quick start
(fetch, then train `configs/<dataset>/v0.yaml`) is the current path; this
section is kept because steps 4-7 below (sampling, file-to-file eval, CDF
plot, t-SNE) are still accurate once you have a checkpoint, and are spelled
out here in more detail than the README.

## 1) Environment setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Fetch the dataset

```bash
python -m src.data.fetch sift
```

Writes `data/sift_250k.npy` and `data/sift_1m.npy`. See `data/README.md` for
what the fetcher does and `docs/datasets/sift.md` for the family's specifics.

## 3) Train with the SIFT `v0` config

```bash
.venv/bin/python -m src.train.train_wgan_gp --config configs/sift/v0.yaml
```

`configs/sift/v0.yaml` names `data/sift_base.npy` as `data.real_path` — the
corpus the trained checkpoints in this repo actually used, not the fetched
`data/sift_250k.npy` subset above. Point `real_path` at whichever file you
have, per issue #15 ("`data.real_path` names a file the fetcher does not
produce").

## 4) Generate synthetic dataset

```bash
.venv/bin/python -m src.sample.generate \
  --checkpoint runs/wgan_sift1m_real_default/best_generator.pt \
  --config runs/wgan_sift1m_real_default/run_config.yaml \
  --num-samples 1000000 \
  --output-path runs/wgan_sift1m_real_default/synthetic_1m.npy
```

## 5) Run file-to-file evaluation

```bash
.venv/bin/python -m src.eval.evaluate_file_to_file \
  --real-path data/sift_base.fvecs \
  --real-format fvecs \
  --synthetic-path runs/wgan_sift1m_real_default/synthetic_1m.npy \
  --synthetic-format npy \
  --output-dir runs/wgan_sift1m_real_default/eval_file_to_file \
  --num-samples 5000
```

## 6) Generate distance CDF visualization

```bash
.venv/bin/python -m src.eval.plot_distance_cdf_pillow \
  --real-path data/sift_base.fvecs \
  --real-format fvecs \
  --synthetic-path runs/wgan_sift1m_real_default/synthetic_1m.npy \
  --config-path runs/wgan_sift1m_real_default/run_config.yaml \
  --config-label wgan_gp_sift1m_real_default \
  --caption "default promoted configuration" \
  --num-queries 200 \
  --num-targets 5000 \
  --output-path runs/wgan_sift1m_real_default/eval/distance_cdf_labeled.png
```

## 7) Generate t-SNE visualizations

```bash
.venv/bin/python -m src.eval.plot_embedding_clusters \
  --real-path data/sift_base.fvecs \
  --real-format fvecs \
  --synthetic-path runs/wgan_sift1m_real_default/synthetic_1m.npy \
  --synthetic-format npy \
  --method tsne \
  --sample-size 3000 \
  --output-dir runs/wgan_sift1m_real_default/eval_embeddings
```

---

## Reproducibility notes

- Seed is configured in each YAML and saved in `run_metadata.json`.
- Always keep:
  - checkpoint
  - run config
  - run metadata
  together for reproducible sampling/evaluation.

### What is currently guaranteed

- `set_seed` seeds Python's `random`, numpy, and torch (CPU and all CUDA
  devices) at the top of `train()`.
- The training `DataLoader` is built by `build_dataloader`, which gives the
  shuffling sampler a `torch.Generator` seeded from the run seed, and seeds each
  worker process via `worker_init_fn` from `seed + worker_id`. Batch order is
  therefore a function of the seed alone: **the same config and seed sees the
  data in the same order regardless of `training.num_workers`**, so a machine
  configured with a different worker count is not a source of run-to-run drift.
  `tests/test_dataloader_reproducibility.py` pins this by comparing runs at
  `num_workers=0` and `num_workers=2`.

### What is *not* guaranteed

- CUDA kernel-level determinism. We deliberately do **not** set
  `torch.use_deterministic_algorithms(True)` or
  `torch.backends.cudnn.deterministic`: they cost throughput on the single
  shared GPU, and some kernels have no deterministic implementation and would
  hard-error rather than degrade. Two runs of the same config on GPU can
  therefore still differ slightly.
- Because of that, the seed-to-seed noise floor should be measured before any
  small overlay difference between two ladder rungs is read as caused by the
  config change between them.

---

## Tuning guidance (no model size increase)

Most impactful levers observed:

- `lambda_gp` (around 4-6 was useful in focused sweeps)
- `n_critic` and critic LR
- training length (`num_gen_steps`)
- optional distance regularizer (`distance_reg_alpha`)
- optional covariance-spectrum regularizer (`spectrum_reg_alpha`), for
  families whose variance decays unevenly across directions

Use separate output directories for every sweep run to avoid artifact overwrite.
