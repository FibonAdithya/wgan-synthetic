# Evaluation workshop paper Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Produce the measurements and the 4–8 page workshop draft that answer the three validation questions (floors, ranking transfer, gate vs cost) on SIFT, GloVe and NYTimes.

**Architecture:** Tasks 1–4 run on branch `ranking-transfer` (worktree `/home/fibonadithya/.herdr/worktrees/wgan-synthetic/ranking-transfer`). They add a tier-2 twin baseline to `src/baselines/shallow.py` and to the job script, add the generic arm C samples to the sample manifest, and run one final pinned measurement on tig-adi. Tasks 5–7 run on branch `writeup-latex` (worktree `/home/fibonadithya/.herdr/worktrees/wgan-synthetic/writeup-latex`). They pin the final `analysis.json` files into `paper/sources/`, build every table and number from them with one script, and write the draft in `paper/workshop/`.

**Tech Stack:** Python 3 (numpy, scikit-learn, scipy, pytest), bash, gpuq on tig-adi (CPU lane), LaTeX built with `~/.local/bin/tectonic`.

**Spec:** `docs/ai/specs/2026-12-24-evaluation-workshop-paper-design.md` on `writeup-latex`. Read it before any task.

## Global Constraints

- Python and pytest: `/home/fibonadithya/TIG/wgan-synthetic/.venv/bin/python` (worktrees have no venv). Run pytest as `<that python> -m pytest`.
- The shell is zsh: write test paths out, never `pytest $T`.
- Stage explicit paths only; never `git add -A`, `git add .` or `git commit -a`. Run `git status --short` before each commit and commit nothing over 1 MB or any `*.npy`.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- "All corpora, old and new, are measured again in one final run: one `ranking_transfer_job.sh` job per family on tig-adi, at one pinned commit." The paper quotes no other cost or gate number.
- "Every number, table and figure is built from committed JSON by a script." Each number in `claims.tsv` is MEASURED with its source file.
- "IVF Gini differs between tig-adi and the laptop (GloVe real 0.6000 against 0.5807), so we compare IVF Gini only within one machine."
- Transfers to and from a box: list sizes and sha256 on the source side, stream with `tar czf - ... | tar xzf -`, and verify sha256 on arrival. Plain `scp`/`rsync` are not used.
- Never kill by name pattern; capture PIDs.
- Prose follows "Writing style" and "Explaining technical work" in `/home/fibonadithya/.claude/CLAUDE.md`.
- scout_kv is out of scope.

## Review Focus

1. A twin cluster with one row or with all-identical rows: its covariance is zero, so the 5% mean-eigenvalue ridge is zero and the Cholesky factorisation fails. Expected: the cluster gets the median ridge of the other clusters, as MPPCA does for noise. Test in Task 1.
2. A retrain group naming a label the final run does not contain (for example arm C seed 1 never finished): the build must stop and name the missing label, not report a floor from one run. Test in Task 5.
3. An arm C sample with fewer than 21,000 rows: `index_cost prepare` already refuses it (`need N rows`), so Task 3 checks the row count before adding the file to the manifest rather than finding out an hour into the job.
4. Stale results: the paper must never quote a 2026-12-20 number. The build reads only `paper/sources/ranking-transfer/`, refuses a family whose `PROVENANCE.txt` SHA differs from the other families', and refuses a family whose `COMMIT` (written by the job, Task 2) differs or whose corpora lack the twin (and, on SIFT, v4), which the 2026-12-20 results cannot contain. Test in Task 5.
5. A band whose `min` or `max` is null (one-sided band): band width is then undefined. Expected: the floors table prints "one-sided" for that cell, and the build does not crash. Test in Task 5.

---

### Task 1: Tier-2 twin baseline in `src/baselines/shallow.py` (branch `ranking-transfer`)

**Files:**
- Modify: `src/baselines/shallow.py`
- Test: `tests/test_shallow_baselines.py`

**Interfaces:**
- Produces: `TwinModel` (frozen dataclass: `weights (C,)`, `means (C, d)`, `chols (C, d, d)` lower-triangular), `fit_twin(x: np.ndarray, n_clusters: int, seed: int, ridge_frac: float = 0.05) -> TwinModel`. `sample(model, n, seed)` accepts `TwinModel`. CLI `--model twin` uses `--clusters` (default for twin: pass 64 explicitly) and `--fit-seed`, and adds `--ridge-frac` (default 0.05). The metadata JSON records `"model": "twin"`, `clusters`, `clusters_nonempty`, `fit_seed`, `ridge_frac`, and `rank: null`.

The recipe follows Herman (arXiv 2609.00364, appendix, "Tier 2"): k-means with k = 64, empirical cluster weights and centroids, and each cluster's full covariance plus a ridge of 5% of that cluster's mean eigenvalue (`0.05 * trace(cov) / d`). Use the same `MiniBatchKMeans` settings as `fit_mppca`, so the two baselines differ only in the per-cluster model.

- [ ] **Step 1: Write the failing tests**

```python
def test_twin_recovers_two_full_covariance_clusters():
    # rng = np.random.default_rng(0); 3000 and 7000 rows, d = 4, means 20 apart,
    # two different non-diagonal true covariances
    # fit_twin(x, n_clusters=2, seed=0, ridge_frac=0.0)
    # assert sorted weights == (0.3, 0.7) within 0.02
    # assert each fitted cov (chol @ chol.T) matches its true cov within 10% (Frobenius, relative)
    # Catches: diagonal-only covariance; weights not from row shares.

def test_twin_ridge_is_five_percent_of_the_cluster_mean_eigenvalue():
    # one cluster (n_clusters=1), ridge_frac=0.05, seeded correlated data, d = 4
    # cov_fit = chols[0] @ chols[0].T ; cov_emp = np.cov(x, rowvar=False, bias=True)
    # assert np.allclose(cov_fit - cov_emp, 0.05 * np.trace(cov_emp) / d * np.eye(d), rtol=1e-6, atol=1e-12)
    # The whole matrix, not its diagonal: catches a ridge added to every entry,
    # dropping the / d, and bias=False.

def test_twin_one_row_cluster_gets_the_median_ridge():
    # 2000 rows near the origin plus one far outlier, n_clusters=2 (as test_a_one_row_cluster_gets_nonzero_noise)
    # other = the non-lone cluster; r_other = 0.05 * trace(cov_other_emp) / d
    # assert np.allclose(chols[lone] @ chols[lone].T, r_other * np.eye(d), rtol=1e-6)
    # Catches: the 1e-12 floor used as the fallback (samples would still differ at
    # 1e-6, so "samples not identical" and "chol diagonal > 0" catch nothing:
    # a Cholesky factor that exists always has a positive diagonal).

def test_twin_samples_have_the_fitted_covariance():
    # model from the first test; s = sample(model, 200_000, seed=0)
    # assign each sample to the nearer fitted mean; per cluster, np.cov(s_c) within 5%
    # (Frobenius, relative) of chols[c] @ chols[c].T, and the share within 0.01 of weights[c]
    # Catches: z @ chol instead of z @ chol.T, a sample branch that ignores chols,
    # and clusters drawn with the wrong weights.

def test_twin_sampling_is_reproducible_for_a_seed():
    # sample(model, 500, seed=1) twice -> array_equal; seed=2 -> not equal; dtype float32, shape (500, d)
```

Extend `test_cli_writes_samples_and_metadata_with_the_input_hash` with a `--model twin --clusters 2 --fit-seed 3` case: `meta["model"] == "twin"`, `meta["ridge_frac"] == 0.05`, `meta["rank"] is None`, `meta["fit_seed"] == 3`.

- [ ] **Step 2: Run them and confirm they fail**

Run: `/home/fibonadithya/TIG/wgan-synthetic/.venv/bin/python -m pytest tests/test_shallow_baselines.py -v`
Expected: the five new tests and the extended CLI test FAIL (`AttributeError: module 'src.baselines.shallow' has no attribute 'fit_twin'`, and argparse rejecting `--model twin`); the other existing tests pass.

- [ ] **Step 3: Implement `TwinModel`, `fit_twin`, the `sample` branch and the CLI option**

Ridge per cluster = `ridge_frac * trace(cov_c) / d`; for a cluster where that is 0 or not finite, use the median of the other clusters' ridges (floor `1e-12`). Covariance with `bias=True` (divide by n), as `_ppca` does. Move the `MiniBatchKMeans(...)` construction and the empty-cluster filter into one helper that `fit_mppca` and `fit_twin` both call, so the two baselines cannot drift apart in their clustering. The metadata's `clusters`, `clusters_nonempty` and `fit_seed` are currently written only `if args.model == "mppca"`; write them for `twin` too, and `ridge_frac` only for `twin` (`None` otherwise). Update the module docstring's model list.

- [ ] **Step 4: Run the tests and confirm they pass**

Same command. Expected: all tests in the file PASS.

- [ ] **Step 5: Commit**

```bash
git add src/baselines/shallow.py tests/test_shallow_baselines.py
git commit -m "feat(baselines): tier-2 twin following Herman (k-means + full covariance + 5% ridge)"
```

- [ ] **Step 6: Mutation check**

Change the ridge to `ridge_frac * trace(cov)` (drop the `/ d`), confirm with `git diff --stat` that the file changed, run the ridge test and confirm it FAILS, then restore with `git checkout -- src/baselines/shallow.py`.

### Task 2: Twin fits in the ranking-transfer job (branch `ranking-transfer`)

**Files:**
- Modify: `scripts/ranking_transfer_job.sh` (section "2. Shallow baselines", and the `mkdir` of `$OUT`)
- Modify: `src/eval/ranking_transfer.py` (`main`)
- Modify: `docs/results/ranking-transfer/make_report.py` (`GROUP_STYLE`, `style`)
- Test: `tests/test_ranking_transfer_job.py`, `tests/test_ranking_transfer.py`

**Interfaces:**
- Consumes: Task 1's CLI `--model twin --clusters 64 --fit-seed S`.
- Produces: corpus labels `twin_k64_s0`, `twin_k64_s1`, `twin_k64_s2` in every family's results (`group_of` already maps them to group `twin`, because it takes the label up to the first `_`). New env override `TWIN_SEEDS` (default `"0 1 2"`), documented with the other smoke overrides.
- Produces: `$OUT/COMMIT`, the output of `git rev-parse HEAD` in the job's checkout (or `unknown` outside git), written right after `$OUT` is created. It travels with the results into `KEEP_DIR` and `SHA256SUMS`, so Task 5 can check that all three families ran at one code commit.
- Produces: an `analysis.json` key `tau_ablation`, the list `tau_ablation(result)` returns. Today the ablation exists only inside `make_report.py`, and the writeup-latex branch has no `src/eval/ranking_transfer.py` to import it from, so Task 5 could not build the tau table without it.
- Produces: `GROUP_STYLE` entries for `v4`, `twin` and `c`. `make_report.py` plots only the groups listed in `GROUP_STYLE` (`for group in GROUP_STYLE`), so without them the SIFT v4, twin and arm C points would be missing from every panel, silently. `style()` raises `KeyError` naming the group for a group with no entry, instead of falling back to grey.

- [ ] **Step 1: Write the failing tests**

`test_job_fits_the_twin_at_three_seeds` in `tests/test_ranking_transfer_job.py`: use `job_copy`/`run_copy` (family sift, sift lines stripped from the manifest), with a stub `PY` that appends its argv to a log file, and for `-m src.baselines.shallow` calls writes the `.npy` and `.json` that `--out` names and exits 0; for any other module it exits 5. Assert the job exits 5 and that the log holds exactly three shallow calls containing `--model twin --clusters 64`, with `--fit-seed 0`, `1` and `2` and outputs `twin_k64_s{0,1,2}.npy`. Run with `CLUSTERS=64 RANKS=8 SEEDS=0` so the test stays small. Catches: the loop missing, a wrong cluster count, `TWIN_SEEDS` ignored.

`test_job_records_its_commit` in the same file: `git init` the temp `root`, commit the copied script with `git -c user.name=t -c user.email=t@t commit`, run with the exit-5 stub, assert `root/out/sift/COMMIT` holds `git -C root rev-parse HEAD`. Catches: the line missing, or written before `rm -rf "$OUT"`.

`test_cli_writes_the_tau_ablation` in `tests/test_ranking_transfer.py`: build the toy family dir the existing `test_cli_writes_json` uses, run `main`, assert `json["tau_ablation"] == tau_ablation(json_without_the_key)` and that it has `len(ABLATION_SUBSETS)` entries. Catches: the key missing, or computed before `corpora` is filled.

- [ ] **Step 2: Run them and confirm they fail**

Run: `/home/fibonadithya/TIG/wgan-synthetic/.venv/bin/python -m pytest tests/test_ranking_transfer_job.py tests/test_ranking_transfer.py -v`
Expected: the three new tests FAIL; the others pass.

- [ ] **Step 3: Implement**

After the MPPCA loop: `for S in $TWIN_SEEDS; do fit "twin_k64_s${S}" --model twin --clusters 64 --fit-seed "$S"; done`. After the `mkdir -p ... "$OUT/fits"` line: `git rev-parse HEAD > "$OUT/COMMIT" 2>/dev/null || echo unknown > "$OUT/COMMIT"`. In `ranking_transfer.main`: `result["tau_ablation"] = tau_ablation(result)` before writing. In `make_report.py`: add the three styles (v4 a GAN-rung hue; twin and c distinct from mppca and gaussian), make `style()` raise on an unknown group, and read `a["tau_ablation"]` when present instead of recomputing.

- [ ] **Step 4: Run the job tests and the analysis tests**

Run: `/home/fibonadithya/TIG/wgan-synthetic/.venv/bin/python -m pytest tests/test_ranking_transfer_job.py tests/test_ranking_transfer.py tests/test_shallow_baselines.py -v`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/ranking_transfer_job.sh src/eval/ranking_transfer.py docs/results/ranking-transfer/make_report.py tests/test_ranking_transfer_job.py tests/test_ranking_transfer.py
git commit -m "feat(ranking-transfer): twin fits, run commit and tau ablation in each family job"
```

- [ ] **Step 6: Mutation check**

Change `TWIN_SEEDS` default to `"0 1"`, confirm with `git diff --stat`, run `test_job_fits_the_twin_at_three_seeds` and confirm it FAILS, restore with `git checkout -- scripts/ranking_transfer_job.sh`.

### Task 3: Arm C samples into the manifest (branch `ranking-transfer`)

**Files:**
- Modify: `scripts/ranking_transfer_samples.sha256`
- Modify: `tests/test_ranking_transfer_job.py::test_manifest_has_the_spec_labels`

**Interfaces:**
- Produces: labels `c_s<seed>_best` and `c_s<seed>_last` per family, for every seed of arm C whose run has finished (seed 42 at least; seed 1 if done). Files staged on tig-adi at `/home/adi/data/wgan-synthetic/samples/<family>/c_s<seed>_{best,last}.npy`.

This task is operational. If tig-gpu-vast cannot be reached with the owner's own `ssh tig-gpu-vast` (agent keys) after three attempts, stop the task, record that arm C is left out of the cost check (spec, E3), and go on to Task 4 without it.

- [ ] **Step 1: List the candidates on the box**

Run: `ssh tig-gpu-vast 'for f in /workspace/generic-generator/c_{sift,glove,nytimes}_s{42,1}/synthetic_{best,last}.npy; do [ -f "$f" ] && ls -l "$f" && sha256sum "$f"; done'`
Expected: sizes and hashes for each existing file. Record them in the task notes.

- [ ] **Step 2: Check the row count of each file is at least 21,000**

Run on the box with its venv: `python -c "import numpy as np,sys; [print(p, np.load(p, mmap_mode='r').shape) for p in sys.argv[1:]]" <files>`
Expected: every first dimension ≥ 21000. A file below that is not added.

- [ ] **Step 3: Stream the files to the laptop, then to tig-adi, renaming to the labels above**

`ssh tig-gpu-vast 'tar czf - -C /workspace/generic-generator <relative paths>' | tar xzf - -C <scratch dir>`, rename, then `tar czf - ... | ssh tig-adi 'tar xzf - -C /home/adi/data/wgan-synthetic/samples'`. Verify `sha256sum` on tig-adi equals Step 1's hashes for every file.

- [ ] **Step 4: Add the manifest lines and update the label test**

Append `<sha256>  <family>/c_s<seed>_<best|last>.npy` lines. Extend the expected set in `test_manifest_has_the_spec_labels` with exactly these labels and update `len(lines)`.

- [ ] **Step 5: Run the manifest test**

Run: `/home/fibonadithya/TIG/wgan-synthetic/.venv/bin/python -m pytest tests/test_ranking_transfer_job.py::test_manifest_has_the_spec_labels -v`
Expected: PASS.

- [ ] **Step 6: Commit**

```bash
git add scripts/ranking_transfer_samples.sha256 tests/test_ranking_transfer_job.py
git commit -m "data(ranking-transfer): generic arm C samples for the cost check"
```

### Task 4: The final pinned run on tig-adi (branch `ranking-transfer`)

**Files:**
- Replace: `docs/results/ranking-transfer/{sift,glove,nytimes}/` (all job outputs)
- Modify: `docs/results/ranking-transfer/README.md`, `docs/results/ranking-transfer/report.html` (rebuilt by `make_report.py`)

**Interfaces:**
- Consumes: Tasks 1–3 at one pushed commit; the SIFT v4 samples already in the manifest (`sift/v4_s{42,43}_{best,step100k}.npy`).
- Produces: `docs/results/ranking-transfer/<family>/analysis.json` for all three families from one commit, each with corpora groups `real`, `gaussian`, `mppca`, `twin`, the GAN rungs, and `c` if Task 3 succeeded. The commit SHA is written in the README claim table.

Use the gpu-jobs skill for the submit and poll commands.

- [ ] **Step 1: Push the branch and record the full commit SHA**

Run: `git push origin ranking-transfer` then `git rev-parse HEAD`.

- [ ] **Step 2: Check every staged sample on tig-adi against the manifest**

Run: `ssh tig-adi 'cd /home/adi/data/wgan-synthetic/samples && sha256sum -c -' < scripts/ranking_transfer_samples.sha256`
Expected: every line `OK`, including the four SIFT v4 files. Stage any missing SIFT v4 file first, by the transfer rule in Global Constraints.

- [ ] **Step 3: Submit one CPU-lane job per family at the pinned SHA, with `KEEP_DIR=/home/adi/results/wgan-synthetic/ranking-transfer-final`**

Command per family: `bash scripts/ranking_transfer_job.sh <family> /home/adi/data/wgan-synthetic /home/adi/data/wgan-synthetic/samples`. Copy the submit line (how `KEEP_DIR` and `PY` reach the job, timeout, lane) from the 2026-12-20 job `wgan-synthetic-20261220T113327Z-566e3f` (`gpuq show` on tig-adi) rather than writing it fresh; change only the commit and `KEEP_DIR`. The new `KEEP_DIR` keeps the 2026-12-24 SIFT job 42c982's results (in the old `KEEP_DIR`) from being overwritten. Run the families one after another or two at a time, never three at once, because the box is shared. The 2026-12-20 jobs took 65-79 min each with 29-40 corpora (MEASURED, README claim table); this run adds 3 twin fits per family and up to 4 arm C corpora, at about 30-60 s of index cost each, so about 1 h 15 min per family: ESTIMATE (unverified). Record each job id.

- [ ] **Step 4: Poll until each job ends; read its exit code**

Expected: exit 0 for each family. Exit 3 means real fails its own gate: stop and report. Exit 4 means the analysis failed: copy the inputs back and rerun `python -m src.eval.ranking_transfer` locally.

- [ ] **Step 5: Copy the results back and verify**

On tig-adi, `SHA256SUMS` is written in each kept family directory; print `wc -l SHA256SUMS` and `cat COMMIT` for each. Check that the three `COMMIT` files hold the same SHA, the one from Step 1. Delete the old `docs/results/ranking-transfer/<family>/` directories first (`rm -rf docs/results/ranking-transfer/{sift,glove,nytimes}`): `sha256sum -c` checks only the files it lists, so a 2026-12-20 file left beside the new ones would pass unnoticed. Then stream the three directories by `tar czf - | tar xzf -` into `docs/results/ranking-transfer/` and run `sha256sum -c SHA256SUMS` in each. Expected: all `OK`, and `find <family> -type f | wc -l` equals the `SHA256SUMS` line count plus one.

- [ ] **Step 6: Rebuild the report and rewrite the README**

Run: `PYTHONPATH=. /home/fibonadithya/TIG/wgan-synthetic/.venv/bin/python docs/results/ranking-transfer/make_report.py`. Rewrite the README claim table for the new run, with the job ids, SHA and times. For every headline number that changed against 2026-12-20, write the old and new values side by side under a "Changed since 2026-12-20" heading.

- [ ] **Step 7: Open `report.html` and check every figure renders with sensible axes**

Check in particular that the SIFT panels show the v4 points, and every panel the twin and (if Task 3 ran) arm C points, in the legend and on the axes.

- [ ] **Step 8: Commit and push**

```bash
git add docs/results/ranking-transfer/README.md docs/results/ranking-transfer/report.html docs/results/ranking-transfer/sift docs/results/ranking-transfer/glove docs/results/ranking-transfer/nytimes
git status --short   # confirm no .npy and nothing over 1 MB
git commit -m "results(ranking-transfer): final pinned run with the twin, SIFT v4 and arm C"
git push origin ranking-transfer
```

### Task 5: Pinned sources and the workshop build script (branch `writeup-latex`)

**Files:**
- Create: `paper/sources/ranking-transfer/<family>/{analysis.json,summary.json,COMMIT}` for the three families (copied from Task 4's commit)
- Modify: `paper/sources/PROVENANCE.txt` (one line per copied file: `ranking-transfer@<12-char sha> <path> sha256:<16 hex>`)
- Create: `paper/workshop/build.py`
- Create: `tests/test_workshop_build.py`

**Interfaces:**
- Consumes: Task 4's `analysis.json` keys: `bands` (`{stat: [min, max]}`), `real_floor`, `spearman`, `pass_vs_floor`, `tau`, `tau_ablation` (added in Task 2; required, the build stops without it), `corpora[].{label,group,stats,verdict,costs,d_gate,d_cost}`; statistic keys are `lid_median`, `relative_contrast_median`, `hubness_skew`, `ivf_gini`. Unreached costs are `null`.
- Produces, all under `paper/workshop/generated/`: `numbers.tex` (one `\newcommand` per number), `claims.tsv` (`macro`, `value`, `MEASURED`, source file and key), and `tables/{floors,spearman,tau,gate_cost,generators}.tex`. Functions in `build.py`:
  - `RETRAIN_GROUPS: dict[str, dict[str, list[str]]]`, exactly: `glove: {v0: [v0_s42..v0_s46], v1: [v1_s42..v1_s46]}`, `sift: {v4_best: [v4_s42_best, v4_s43_best], v4_step100k: [v4_s42_step100k, v4_s43_step100k]}`, `nytimes: {v0_step30k: [v0_step30k, v0r_step30k], v0_step100k: [v0_step100k, v0r_step100k]}`.
  - `floor_rows(analysis: dict, groups: dict[str, list[str]]) -> list[dict]`: one row per statistic with `band_width` (or `None` for a one-sided band), `redraw_range` (max − min over the `real_d*` draws) and `retrain_range` per group in `groups`. The caller passes `RETRAIN_GROUPS[family]`; taking the groups as an argument lets a test build a toy with one group, instead of having to supply all ten GloVe labels.
  - `check_provenance(lines: list[str]) -> str`: returns the one SHA all ranking-transfer lines share; raises `ValueError` naming the files when they differ.
  - `check_final_run(analyses: dict[str, dict], commits: dict[str, str]) -> str`: raises `ValueError` naming the family when its `COMMIT` differs from the others' or is `unknown`, or when its corpora lack group `twin` (or, for SIFT, group `v4`). The 2026-12-20 results have neither group, so this refuses them even when all three were copied from one commit, which `check_provenance` alone cannot do. Returns the run commit, which `numbers.tex` records.

- [ ] **Step 1: Copy the files and write PROVENANCE lines**

Run from the writeup-latex worktree: `mkdir -p paper/sources/ranking-transfer/<family>` and `git -C /home/fibonadithya/.herdr/worktrees/wgan-synthetic/ranking-transfer show <sha>:docs/results/ranking-transfer/<family>/analysis.json > paper/sources/ranking-transfer/<family>/analysis.json` (same for `summary.json` and `COMMIT`), where `<sha>` is Task 4's results commit. Then append the PROVENANCE lines with `sha256sum` of each copy.

- [ ] **Step 2: Write the failing tests**

```python
def test_floor_rows_reports_band_redraw_and_retrain_widths():
    # toy analysis: 3 real draws (real_d0..2) with lid 10, 11, 12; one non-draw corpus
    # (gaussian, lid 50) that must not enter the redraw range; bands lid (9, 13);
    # corpora v1_s42..46 lid 20, 21, 22, 23, 25
    # floor_rows(toy, {"v1": [v1_s42..v1_s46]}) row for lid_median:
    #   band_width == 4, redraw_range == 2, retrain_range["v1"] == 5
    # Three different values, so swapping any two fields fails. Catches: max instead
    # of max - min, a redraw range over every corpus, and fields swapped.

def test_floor_rows_names_a_missing_retrain_label():
    # toy analysis lacking v1_s46 -> pytest.raises(ValueError, match="v1_s46")
    # Catches: a floor silently computed from the labels that are present.

def test_one_sided_band_has_no_width():
    # bands lid (None, 13) -> row["band_width"] is None, no exception; and the
    # floors table renderer prints "one-sided" in that cell

def test_check_provenance_refuses_mixed_commits():
    # two lines ranking-transfer@aaa..., one ranking-transfer@bbb... -> ValueError naming the bbb file
    # and three lines with one SHA -> returns that SHA (catches a function that always raises)

def test_check_final_run_refuses_stale_or_mixed_results():
    # three toy analyses with group twin (and v4 on sift), commits all "c0ffee" -> returns "c0ffee"
    # glove's commits entry "beef" -> ValueError matching "glove"
    # nytimes without any twin corpus -> ValueError matching "nytimes"
    # sift without v4 -> ValueError matching "sift"
```

- [ ] **Step 3: Run them and confirm they fail**

Run: `/home/fibonadithya/TIG/wgan-synthetic/.venv/bin/python -m pytest tests/test_workshop_build.py -v`
Expected: FAIL with `ModuleNotFoundError` for `paper.workshop.build` (add `paper/workshop/__init__.py` if the import path needs it).

- [ ] **Step 4: Implement `build.py`**

Follow `paper/build_figures.py` for `num()`, `write_table()` and the claims file. `main` first calls `check_provenance` on `PROVENANCE.txt` and `check_final_run` on the three analyses and `COMMIT` files, and writes the run commit as a macro. The tables: floors (per family × statistic: band width, redraw range, retrain ranges); spearman (statistic × cost, per family); tau (full set and each leave-one-out, per cost, per family); gate_cost (per family: pass_in, pass_out, fail_in, fail_out counts for `hnsw_ndis@0.90` and `ivf_scan@0.90` side by side; a second table for @0.95 for the appendix); generators (group, number of corpora, gate pass count per family). Numbers quoted in prose get macros: each GloVe pass's HNSW work as percent above the real mean (min and max), NYTimes v3_best's HNSW percent against real, and the Spearman values the text cites.

- [ ] **Step 5: Run the tests, then the build**

Run the test command from Step 3 (expected PASS), then `/home/fibonadithya/TIG/wgan-synthetic/.venv/bin/python paper/workshop/build.py`. Expected: the files listed under Produces exist, and `claims.tsv` has no row whose source is not under `paper/sources/`.

- [ ] **Step 6: Commit**

`paper/.gitignore` does not exclude generated files, and `paper/generated/` is tracked the same way, so stage `paper/workshop/generated/` too.

```bash
git add paper/sources/ranking-transfer paper/sources/PROVENANCE.txt paper/workshop/build.py paper/workshop/__init__.py paper/workshop/generated tests/test_workshop_build.py
git status --short
git commit -m "paper(workshop): pinned ranking-transfer sources and the table/number build"
```

- [ ] **Step 7: Mutation check**

Swap `max - min` for `max` in the redraw range, confirm with `git diff --stat`, run the tests, confirm `test_floor_rows_reports_band_redraw_and_retrain_widths` FAILS, restore with `git checkout -- paper/workshop/build.py`. Then delete the `twin` check from `check_final_run`, confirm `test_check_final_run_refuses_stale_or_mixed_results` FAILS, restore the same way.

### Task 6: One figure for the ranking question (branch `writeup-latex`)

**Files:**
- Modify: `paper/workshop/build.py` (add `fig_rank_transfer()`)
- Create (generated): `paper/workshop/figures/fig_rank_transfer.pdf`

**Interfaces:**
- Consumes: Task 5's loaded analyses.
- Produces: one figure with three panels (SIFT, GloVe, NYTimes). The x axis is median LID and the y axis is HNSW distance computations to recall 0.90 (log scale). Points are coloured by group (real, gaussian, mppca, twin, GAN rungs, c), and the real cost floor is a shaded horizontal band. Unreached corpora are drawn at the top edge with an open marker.

- [ ] **Step 1: Implement `fig_rank_transfer()` and call it from `main`**

- [ ] **Step 2: Run the build and open the PDF**

Run: `/home/fibonadithya/TIG/wgan-synthetic/.venv/bin/python paper/workshop/build.py`, then view `paper/workshop/figures/fig_rank_transfer.pdf` with the Read tool. Expected: three panels, every group visible, the floor band inside the axis range, no clipped labels.

- [ ] **Step 3: Commit**

```bash
git add paper/workshop/build.py paper/workshop/figures/fig_rank_transfer.pdf
git commit -m "paper(workshop): LID against HNSW work figure"
```

### Task 7: The workshop draft (branch `writeup-latex`)

**Files:**
- Create: `paper/workshop/main.tex`, `paper/workshop/sections/{intro,setup,floors,ranking,gate_cost,related,recommendations}.tex`
- Modify: `paper/.gitignore` (add `workshop/main.pdf`)
- Uses: `paper/refs.bib` (add the entries below)

**Interfaces:**
- Consumes: `paper/workshop/generated/numbers.tex` and `tables/*.tex` (Task 5), `fig_rank_transfer.pdf` (Task 6), the spec's section plan and page budget, and the corrected citations in `docs/ai/research/2026-12-21-citation-crawl.md`.

Neutral article class, two columns, 10 pt, so the six-page body can be measured. Every number in the prose is a macro from `numbers.tex`; no digit that reports a result is typed by hand.

- [ ] **Step 1: Add the bibliography entries**

HCBGen (PVLDB 19(10):2763–2776, DOI 10.14778/3828612.3828630); Hephaestus (KDD '25, DOI 10.1145/3711896.3737383); Steiner-hardness (PVLDB 17(13):4668–4682, DOI 10.14778/3704965.3704974); Park, Mijar, Nolet (VecDB @ VLDB 2026); Herman (arXiv 2609.00364); The FID Lottery (arXiv 2606.20536); Lucic et al. (NeurIPS 2018); SHEAF (arXiv 2607.12229); Through the Lens of Hubness (PACMMOD 4(3), DOI 10.1145/3802120); VecBench (PACMMOD 4(3), DOI 10.1145/3802125); Faghfoor Maghrebi et al. (arXiv 2609.02143); Vecchiato and Bruch (arXiv 2602.16673). Skip any entry already in `refs.bib`.

- [ ] **Step 2: Write the sections in the spec's order and page budget**

Introduction, Setup, Q1 floors, Q2 ranking transfer, Q3 gate vs cost, Related work, Recommendations and limits. The Q1–Q3 finding sentences are written from the generated tables, not from the spec's 2026-12-20 values. The WGAN-GP material is one paragraph in Setup. Q2 answers cuVS issue #2225 in a paragraph of its own. Same-seed CUDA divergence gets one sentence in Q1 as a loss-level observation with no number, because no committed file measures it on the gate statistics.

- [ ] **Step 3: Build the PDF**

Run from `paper/workshop/`: `~/.local/bin/tectonic main.tex`
Expected: `main.pdf` written, with no undefined-reference or undefined-control-sequence warnings in the output.

- [ ] **Step 4: Check for hand-typed results**

Run: `grep -n -E '[0-9]' paper/workshop/sections/*.tex`
Every digit, not only decimals and percentages: a hand-typed count ("0 of 9", "3 of 9", "five seeds") is a result too, and the narrower pattern misses it. Expected: each match is a citation key, a label or reference, or a fixed setup value (20,000 rows, 1,000 queries, k = 64, recall 0.90/0.95, the 5% ridge). Replace any other match with a macro.

- [ ] **Step 5: Read the PDF**

Open `paper/workshop/main.pdf` with the Read tool. Check that the body is 6 pages ± 1, every table and the figure render, and the anti-goals in the spec do not occur (no "first", no claim that a gate pass certifies cost, the bands described as hand-set tolerances).

- [ ] **Step 6: Commit and push**

```bash
git add paper/workshop/main.tex paper/workshop/sections paper/refs.bib paper/.gitignore
git commit -m "paper(workshop): first full draft of the evaluation paper"
git push origin writeup-latex
```
