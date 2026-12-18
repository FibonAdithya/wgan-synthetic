# Shallow baselines through the SIFT, GloVe and NYTimes gates

Status: approved by the owner 2026-12-18 ("queue it onto tig-adi").

## Question

The bands in `gates/{sift,glove,nytimes}.yaml` admit SIFT v4, GloVe v1 and
NYTimes v3. Does a shallow density model pass the same bands? NVIDIA cuVS's
`synthesize_dataset` fits one (k-means, a low-rank Gaussian per cluster, a
norm model per cluster), and a reviewer will ask for it as the baseline
(`docs/ai/research/2026-12-18-novelty-of-ann-benchmark-generators.md` on the
`writeup-latex` branch). If it passes a family's bands, our gate does not need
a GAN for that family, and the paper has to say so.

## Models (`src/baselines/shallow.py`)

- **G0, one full-covariance Gaussian.** The trivial reference.
- **G1, a mixture of probabilistic PCA in the style of cuVS.** We run
  MiniBatchKMeans with C clusters, then fit each cluster's residuals with
  probabilistic PCA of rank r: the top r eigenvectors, scaled by
  sqrt(eigenvalue - sigma^2), plus isotropic noise sigma^2 equal to the mean
  of the remaining eigenvalues (the PPCA maximum-likelihood estimate). Cluster
  weights are the clusters' row shares. This is our reimplementation in
  numpy/sklearn, because cuVS needs a GPU and tig-adi has none.
- We leave out cuVS's per-cluster norm model. All three gates L2-normalise
  every set before measuring (`eda_report --preprocess l2`), so a norm model
  cannot change any gate statistic.

We fit on the L2-normalised rows of the file the gate's real column is drawn
from: `sift_1m.npy`, `glove_250k.npy`, `nytimes_250k_l2_clean.npy`. SIFT v4
and GloVe v1 trained on the same files. NYTimes v3 trained on
`nytimes_250k.npy` with zero rows dropped but duplicates kept; we fit on the
cleaned file because it is the gate's reference.

## Grid

- G0: one fit per family (the fit is deterministic), sampled at seed 42.
- G1: C in {64, 256, 1024} x r in {8, 32} x k-means seed in {0, 1, 2}, each
  sampled at seed 42. This is 18 cells per family. The approved design had one
  seed per cell and three for the best; running all three seeds everywhere
  costs little on CPU and removes the selection step.
- 50,000 samples per set, as the GAN rungs were sampled.

Every cell is reported. We tuned the GANs, so tuning the baseline is fair, and
reporting the whole grid shows how much tuning the result needed.

## Measurement

Unchanged gate path, one `eda_report` per family with every set:

    python -m src.eval.eda_report --real-path <file> \
        --synthetic-path <label>=<samples.npy> ... \
        --output-dir <dir> --ann-max-rows 20000 --ann-k 100 --ann-hub-k 10 \
        --metric <l2|angular>

then `python -m src.eval.check_gate --dataset <family> --run-dir <dir>
--stats-name <label>` for each label and for `real`. `real` must pass; if it
does not, the run's conditions differ from the gate's and nothing else is read.

## Reading the result

- G1 passes a family's four bands at some cell, at all three seeds: for that
  family the gate statistics do not need a deep model. We report it as a
  finding.
- It passes at some seeds only: we report the seed spread against the band.
- It fails everywhere: the README says which statistics it misses and in which
  direction.

## Running it

CPU lane on tig-adi (aarch64, 8 cores, 15 GiB), through gpuq. The three
corpora are staged once on the box and checked against the sha256 values above
inside the job. Results go to `docs/results/shallow-baselines/<family>/`
(`summary.json`, one gate verdict per set, one JSON of fit metadata per set).

## Tests (`tests/test_shallow_baselines.py`)

| Test | Mutation it catches |
|---|---|
| sampling is reproducible for a seed and differs across seeds | sampler ignores its seed |
| on a known 2-cluster rank-1 model, the fit recovers weights, means, direction, scale and noise | uniform weights; unscaled components; noise taken from the top eigenvalue |
| rank r leaves at most r directions above the noise in a cluster's samples | rank ignored |
| G0's samples reproduce a correlated covariance | Cholesky factor applied transposed |
| a one-row cluster gets non-zero noise | zero noise for degenerate clusters (duplicate rows would distort LID) |
| the CLI writes the samples and a metadata JSON with the input's sha256 | metadata hashing the wrong file |
