# Do the gate statistics rank corpora as index cost does?

Status: approved by the owner 2026-12-20 ("looks good"). Approach (faiss work counts on tig-adi) chosen by the
owner on 2026-12-20; the scope split below was also the owner's call.

## Question

The gates accept a synthetic corpus on four statistics computed from the
vectors alone (LID, relative contrast, hubness skew, IVF Gini). Nobody has yet
checked that those statistics predict what an index actually pays to search
the corpus. cuVS and HCBGen validate their generators on index behaviour, so a
reviewer will ask whether our gate and an index-level measure agree
(`docs/ai/research/2026-12-18-novelty-of-ann-benchmark-generators.md` on
`writeup-latex`). This is step 3 of the paper plan (todo 7dcb5a).

We build IVF and HNSW indexes on real and on every synthetic corpus we still
have, measure the work each needs to reach a target recall, and ask three
things per family:

1. Does each statistic move with index cost across corpora (mechanism)?
2. Does passing the gate mean the corpus costs what real costs, within real's
   redraw spread?
3. Do corpora rank the same way by distance from real on the statistics as on
   cost?

## Scope

The owner chose to split the work (2026-12-20):

- **Now (this design):** GloVe and NYTimes from the GAN samples that survive,
  plus the shallow baselines for all three families, on tig-adi.
- **Later, separate work:** retrain SIFT v0 and v4 at 2 seeds on a GPU box and
  run them through the same job. No SIFT GAN rung survives anywhere we looked
  (laptop, tig-adi; both GPU boxes were down on 2026-12-19).

Non-goals: QPS or wall-clock timing (tig-adi's cores are shared, so timings
measure contention); the `benchmark-algos` cuVS harness; the optional SIFT
C=4096 r=64 baseline cell; DEEP, GIST and openai; changing any gate band.

## Corpora

**Every corpus has 21,000 rows: 20,000 base rows and 1,000 queries** (owner's
choice, 2026-12-20). Ten disjoint real draws of 50,000 rows do not fit in
`glove_250k.npy` (250,000 rows) or `nytimes_250k_l2_clean.npy` (217,854), so
we shrink every corpus until ten disjoint draws fit in all three files. The
base size then equals the gate's N of 20,000, so the statistics and the costs
describe the same rows. The price is a smaller index: IVF's 256 lists hold
about 78 rows each.

Each corpus is drawn once, by a seeded permutation, and written as two files,
`<label>_base.npy` (20,000 rows) and `<label>_queries.npy` (1,000 rows). Both
the gate statistics and the index cost read these files, and queries are never
in the base. All rows are L2-normalised before anything is measured, as the
gates do. Seeds come from the label via sha256, never Python's `hash()`, so a
label gives the same rows on every run.

**Real draws, 10 per family.** Ten disjoint seeded draws of 21,000 rows from
the gate's real file (`sift_1m.npy`, `glove_250k.npy`,
`nytimes_250k_l2_clean.npy`, the staged copies on tig-adi). These give the
noise floor for both the statistics and the costs. Ten matches the number of
real draws the gate bands were set from, and those were also 20,000-row draws.

**GAN samples (saved files; sha256 recorded in the job's manifest):**

| family | label | file (laptop) |
|---|---|---|
| GloVe | `v0_s42`..`v0_s46` | `TIG/wgan-synthetic/data/cache/glove-samples/glove-v0/v0_seed{42..46}/samples.npy` |
| GloVe | `v1_s42`..`v1_s46` | `.../glove-probes/probe_spectrum_seed{42..46}/samples.npy` (v1 was trained under the probe name; `docs/datasets/glove.md`) |
| NYTimes | `v0_best`, `v0_step26k`, `v0_step30k`, `v0_step100k` | `TIG/wgan-archive/runs-wgan-nytimes-eda/nytimes/v0_seed42{,_100k}/synthetic_50k*.npy` |
| NYTimes | `v0r_step30k`, `v0r_step100k` | `TIG/wgan-synthetic/data/nytimes_v0r_step{30000,100000}_50k.npy` (same config and seed retrained; differs by CUDA nondeterminism) |
| NYTimes | `v1_best`, `v1_step30k`, `v1_step100k` | `TIG/wgan-archive/.../v1_seed42{,_100k}/synthetic_50k*.npy` |
| NYTimes | `v3_best`, `v3_step30k` | `TIG/wgan-synthetic/data/nytimes_v3_{best,step30000}_50k.npy` |

Several NYTimes files are byte-identical copies under two names
(`v0_seed42/synthetic_50k.npy` = `v0_seed42_100k/synthetic_50k_best.npy`;
the two `v1` `_best` files). Each distinct file appears once. `v3_best` is the
gated rung. GloVe has 5 seeds per rung. NYTimes has one seed per rung, plus
the `v0r` retrain of `v0`, which gives a seed-like spread for `v0` only.
Each saved file has 50,000 rows; we draw 21,000 of them.

**Shallow baselines.** The same grid as `docs/results/shallow-baselines/`: the
Gaussian plus MPPCA with C in {64, 256, 1024}, r in {8, 32}, k-means seed in
{0, 1, 2}, for SIFT, GloVe and NYTimes. The samples were not kept, so the job
refits them with `src.baselines.shallow` at the same settings, sampling
21,000 rows each (`--num-samples 21000`). This adds 19
corpora per family that span a range of gate statistics, and it is the only
SIFT synthetic data in this round.

## Measurement

### Gate statistics

One `eda_report` invocation per family over real and every corpus's
`_base.npy` file, at the gate's conditions (`--ann-max-rows 20000 --ann-k 100
--ann-hub-k 10`, the family's `--metric`), then `check_gate` per label. With
20,000-row inputs the subsample keeps every row, so the statistics are measured
on exactly the rows that are indexed. The canonical `real` column is
eda_report's usual draw from the real file. The ten real draws enter as extra
labelled sets (`real_d0`..`real_d9`), so their statistics come from the same
run. Only a failing canonical `real` stops the job (exit 3, as in
`scripts/shallow_baselines_job.sh`); a real draw that fails a band is
reported as a result. Everything is computed on tig-adi, because k-means, and with it IVF
Gini, differs between tig-adi and the laptop (`docs/results/shallow-baselines/`).

### Index cost (`src/eval/index_cost.py`, new)

Per corpus:

- Read the corpus's `_base.npy` (20,000 rows) and `_queries.npy` (1,000
  rows), so real and synthetic are queried the same way.
- Exact ground truth: top-10 by squared L2 over the base.
- **IVF-Flat**, L2, nlist 256 (the gate's IVF setting), k-means seed derived from
  the label by sha256 (my call: every corpus, real draws included, gets its own
  seed, so the real floor includes index-seed variation and every corpus is
  treated the same way). Sweep nprobe over `search_profile.NPROBES` and record the fraction
  of the base scanned (`indexIVF_stats.ndis / (queries x base)`) at each point.
- **HNSW-Flat**, L2, M 32, efConstruction 200. Sweep efSearch over
  `search_profile.EFS` (ef >= 10) and record distance computations per query
  (`hnsw_stats.ndis`).
- Cost = work at recall@10 of 0.90 and of 0.95, linearly interpolated with
  `search_profile.work_at_target`; record "not reached" when the sweep never
  gets there. Keep the full curves.
- Recall is pooled id-overlap, as in `search_profile.recall`. GAN and MPPCA
  samples are continuous, so exact ties are not a concern. Real GloVe and
  NYTimes may hold duplicate rows; NYTimes' cleaned file has its duplicates
  removed, GloVe's does not, and the effect is reported, not corrected.
- faiss runs single-threaded (`faiss.omp_set_num_threads(1)`), because the HNSW
  build is deterministic only then. The work counts then depend only on the
  data and seeds.

On unit vectors, L2 order equals cosine order, so one L2 path serves all three
families; `search_profile`'s inner-product and Xbox path is not used. We
reuse `recall`, `work_at_target`, `NPROBES` and `EFS` from it rather than
copying them.

Four cost numbers per corpus: `ivf_scan@0.90`, `ivf_scan@0.95`,
`hnsw_ndis@0.90`, `hnsw_ndis@0.95`.

## Analysis

Per family, over all corpora including the ten real draws:

- **Real floor.** For each cost and each statistic, the mean, minimum and
  maximum over the ten real draws.
- **Mechanism.** Spearman correlation between each of the 4 statistics and
  each of the 4 costs across all corpora (a 4 x 4 table). A corpus that never
  reaches a target ranks last on that cost (my call, the same rule as for tau
  below). Expected signs, from
  the hardness literature: LID up means cost up; contrast up means cost down.
  The table reports what we measure, whatever the sign.
- **Gate pass against cost floor.** A 2 x 2 count per cost metric: gate pass
  or fail, against cost inside or outside the real floor [min, max]. The cells
  we care about are "passes the gate, costs differently" (gate admits a corpus
  an index finds easier or harder) and "fails the gate, costs the same".
- **Ranking.** For each synthetic corpus,
  `D_gate = sum_j |s_j - mean_real_j| / (band_max_j - band_min_j)` over the
  four statistics, using the family's band widths from `gates/<family>.yaml`
  as the scale, and `D_cost = |log(c / mean_real_c)|` per cost metric. Report
  Kendall's tau-b between `D_gate` and each `D_cost`. A corpus that never
  reaches the recall target ranks last on that cost, and the number of such
  corpora is reported next to tau.
- **Rungs.** For GloVe, the per-seed values of v0 and v1, to show whether the
  rung order on cost matches the order on the statistics with the seed spread
  in view. For NYTimes, the same for v0, v1 and v3 checkpoints, noting that
  only v0 has a second run.

The analysis is descriptive. With 30 to 40 corpora per family, we report the
correlations with their n and do not run significance tests.

## Running it

- One gpuq CPU-lane job per family on tig-adi, pinned to a pushed commit,
  following `scripts/shallow_baselines_job.sh`: verify staged inputs by sha256,
  fit the baselines, draw the real sets, run `eda_report` and `check_gate`,
  then `index_cost` per corpus, then copy results to `KEEP_DIR` with
  `SHA256SUMS`. Submit families separately; no `--vram-mb`.
- **Staging the GAN samples.** 21 distinct files, about 760 MB (MEASURED on the
  laptop 2026-12-20: 10 GloVe files of 20 MB, 11 NYTimes files of 51 MB). We stream them laptop -> tig-adi with
  `tar` over ssh into `/home/adi/data/wgan-synthetic/samples/`, then check
  sha256 on both sides. The job checks them again against a committed
  manifest.
- **Smoke first.** One small cell per family (real draw, one GAN file, one
  MPPCA cell at C 64) to time the HNSW build and confirm the output. Runtime of
  the full job is ESTIMATE (unverified) 1 to 3 hours per family, dominated by
  the MPPCA fits, which took up to 1,240 s each when the three jobs shared the
  box.

## Outputs

`docs/results/ranking-transfer/`:

- `<family>/summary.json` (eda_report statistics), `<family>/gate/<label>.json`
  (verdicts), `<family>/costs.jsonl` (one record per corpus: label, conditions,
  the four costs, reached flags, full curves), `SHA256SUMS`.
- `analysis.json` and a self-contained `report.html` (figures base64-inlined;
  statistic-against-cost scatters per family with the real floor shaded, the
  Spearman tables, the 2 x 2 counts, the tau values), built by a
  `make_report.py` from the committed results only.
- `README.md` with the claim table (every value MEASURED, with job id, commit
  and time) and the reading.

## Tests (`tests/test_index_cost.py`, `tests/test_ranking_transfer.py`)

| Test | Mutation it catches |
|---|---|
| draw: base and queries are disjoint, sizes 20,000/1,000 from a 50k input, the same label gives the same rows, different labels give different rows | queries drawn from the base; unseeded draw; seed from Python `hash()` (varies per process) |
| real draws: ten draws of 21,000 from a 217,854-row array share no row, and asking for more than fit raises | overlapping draws; silent reuse of rows |
| ground truth equals a brute-force numpy top-10 on a small random set | ground truth computed by inner product on non-unit rows; off-by-one in k |
| IVF at nprobe = nlist reaches recall 1.0 and scans fraction 1.0 | scan fraction divided by the wrong count |
| HNSW distance computations are non-decreasing in efSearch, and recall at the largest ef is >= 0.99 on an easy set | ef not applied before search; stats not reset between points |
| two runs on the same input and seed give identical costs | threads not pinned; seed not passed to k-means |
| non-unit input gives the same costs as the same rows pre-normalised | normalisation skipped |
| an unreachable target is recorded as not reached, not as the last work value | reached flag ignored |
| `D_gate` on hand-computed values (two statistics off-centre by known band fractions) | wrong scale (band width vs half-width); missing absolute value |
| Kendall tau-b on a known order is 1.0, on the reversed order -1.0, and an unreached corpus is placed last | unreached corpora dropped; order reversed |
| the 2 x 2 counts on a hand-built set with one corpus in each cell | floor taken from all corpora instead of the real draws |

## Left to the builder

The module's internal layout, the job script's structure, figure styling, and
how `make_report.py` lays out the page.
