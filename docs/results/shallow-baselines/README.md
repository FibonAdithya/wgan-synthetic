# Shallow baselines through the SIFT, GloVe and NYTimes gates

We fitted two shallow density models to each corpus and put their samples through
the same gates that admit SIFT v4, GloVe v1 and NYTimes v3. The models were one
full-covariance Gaussian, and a mixture of probabilistic PCA (MPPCA) in the style
of NVIDIA cuVS's `synthesize_dataset`: k-means with C clusters and a rank-r
Gaussian plus isotropic noise per cluster. The question was whether a model this
simple already passes the bands, because a reviewer will ask for it as the
baseline. Design: `docs/ai/specs/2026-12-18-shallow-baselines-design.md`.

**On GloVe it does.** MPPCA passes all four bands at C = 1024 with r = 8 and
r = 32 at all three k-means seeds, and at C = 256, r = 32 at two of three seeds.
So the GloVe gate, as its bands are set, does not tell GloVe v1 apart from a
shallow model. **On SIFT and NYTimes no cell passes.** On both, every MPPCA cell
is easier to search than real on LID and relative contrast (higher LID, lower
contrast), and the cells move toward real as C and r grow. The grid does not
show whether a larger C or r would reach the bands.

Figures: `report.html`, built by
`PYTHONPATH=. python docs/results/shallow-baselines/make_report.py`.

## Claim table

Every value is MEASURED on tig-adi (aarch64, 8 cores, no GPU) on 2026-12-18 by
gpuq CPU-lane jobs pinned to commit `b800772`. The results were copied back by
tar stream and match the `SHA256SUMS` written on the box.

| claim | value | file | when (UTC) |
|---|---|---|---|
| SIFT job | `wgan-synthetic-20261218T212334Z-154040`, exit 0 | `sift/` | 21:23-23:09 |
| GloVe job | `wgan-synthetic-20261218T212334Z-1b8ed3`, exit 0 | `glove/` | 21:23-22:17 |
| NYTimes job | `wgan-synthetic-20261218T212334Z-599c57`, exit 0 | `nytimes/` | 21:23-23:21 |
| corpora fitted and measured | `sift_1m.npy` (1,000,000 rows), `glove_250k.npy` (250,000), `nytimes_250k_l2_clean.npy` (217,854); sha256 `4921953796bc...`, `98aa691a5b6d...`, `edcff7ab374b...`, checked inside each job | `*/samples/*.json` | 21:23 |
| real passes its own gate | pass on all three families | `*/gate/real.json` | 22:17-23:21 |
| GloVe: sets passing all four bands | C1024 r8 s0-s2, C1024 r32 s0-s2, C256 r32 s1-s2 (8 of 18 MPPCA cells); Gaussian fails | `glove/verdicts.tsv` | 22:17 |
| GloVe passing sets, LID and contrast | LID 37.38-38.42 against band max 38.64; contrast 1.3552-1.3638 against band min 1.3547 | `glove/verdicts.tsv` | 22:17 |
| SIFT: sets passing all four bands | none of 19 | `sift/verdicts.tsv` | 23:09 |
| SIFT MPPCA range | LID 19.95-25.75 (band 16.10-18.58), contrast 1.925-2.130 (band 2.147-2.373), hubness 2.67-3.62 (band 1.75-2.05); IVF Gini passes only at C1024 r32 | `sift/verdicts.tsv` | 23:09 |
| NYTimes: sets passing all four bands | none of 19 | `nytimes/verdicts.tsv` | 23:21 |
| NYTimes MPPCA range | LID 68.45-78.49 (band 53.21-58.81), contrast 1.164-1.189 (band 1.206-1.333); hubness passes at C64 and falls below the band at C256 and C1024 | `nytimes/verdicts.tsv` | 23:21 |
| slowest single fit | SIFT 753 s, GloVe 389 s, NYTimes 1,240 s, with the three jobs sharing 8 cores | `*/samples/*.json` | 21:23-23:17 |
| k-means differs between machines | GloVe real IVF Gini 0.6000 on tig-adi, 0.5807 on the laptop for the same data and seed; the Gaussian set, which uses no k-means, is identical on both | `glove/verdicts.tsv`; laptop smoke run, not committed | 21:11-21:23 |

## What the results say

- **GloVe.** The passing MPPCA sets sit just inside the band edges on LID (upper
  edge) and contrast (lower edge), which are the same edges GloVe v1 sits near.
  The GloVe bands were set wide on purpose (hubness skew is noise-dominated on
  GloVe, see `docs/datasets/glove.md`), and they were set after seeing v1. A
  shallow model passing them therefore says the bands are loose. It does not say
  that MPPCA reproduces GloVe's search difficulty in a way the four statistics
  cannot see, and it does not say that it fails to.
- **SIFT and NYTimes.** Each MPPCA set is easier to search than real: LID is
  too high and contrast too low, which means a query's nearest neighbours are
  barely closer than the typical point. Raising C and r moves both statistics
  toward real monotonically in C at fixed r, so the gap shrinks with model size,
  but at the largest cell it is still 1.4 LID above the SIFT band's upper edge and
  9.6 to 10.7 above the NYTimes band's. SIFT v4 and NYTimes v3 pass the same bands, so on these two
  families the GAN rungs do something this shallow family does not do at this
  size.
- **Hubness goes the other way on NYTimes.** Larger C reduces hubness below the
  band (1.79-1.98 at C1024 against a band from 2.01) while LID is still far too
  high. So no single cell in the grid approaches real on all four statistics at
  once; more clusters fix one and break the other.

## Notes on the runs

- **`fit_seconds` measures contention, not compute.** The three jobs ran at once
  on 8 cores. At C1024 r8 the NYTimes fits took 835-1,240 s each, while the last
  two C1024 r32 fits took 30 s each, after the SIFT and GloVe jobs had ended.
  Sharing the box three ways accounts for about 3x of that, not 27x. A likely
  cause is that each job's k-means and BLAS assumed all 8 cores (ESTIMATE,
  unverified). The statistics do not depend on this. A future sweep should cap
  each job's threads or run the families one after another.
- **Two GloVe fits had empty clusters.** At C1024, k-means seed 1 left 2 of the
  1,024 clusters empty at both ranks (the ranks share the clustering). We drop
  empty clusters, so these fits have 1,022 (`clusters_nonempty` in
  `glove/samples/`). Both sets pass the gate.

## Not measured

- Cells beyond C = 1024 or r = 32. The SIFT trend suggests checking C = 4096,
  r = 64 before saying a shallow model cannot pass SIFT.
- Other shallow families: a full-covariance GMM, and cuVS itself (it needs a GPU).
- More than one sampling seed per fit; every set was sampled at seed 42.
- The spread of the IVF Gini and of MPPCA fits across machines beyond the one
  GloVe comparison above.

## Files

- `<family>/summary.json`: `eda_report`'s statistics for real and every set.
- `<family>/gate/<label>.json`: `check_gate`'s verdict for each set and for real.
- `<family>/samples/<label>.json`: fit settings, input sha256 and timings.
- `<family>/verdicts.tsv`: one line per set. `<family>/SHA256SUMS`: hashes written on the box.
- `report.html`, `make_report.py`: the figure and tables.
- The samples themselves (50,000 rows per set) stayed on the box and are regenerated by
  `scripts/shallow_baselines_job.sh <family> <data-dir>` at commit `b800772`.
