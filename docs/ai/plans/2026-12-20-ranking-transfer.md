# Ranking-transfer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Measure IVF and HNSW search cost on real and synthetic corpora for SIFT, GloVe and NYTimes, and check whether the four gate statistics rank the corpora as index cost does.

**Architecture:** A new module `src/eval/index_cost.py` draws each corpus into a 20,000-row base and 1,000 queries and measures faiss work counts to reach a target recall. A second module, `src/eval/ranking_transfer.py`, joins those costs with the eda_report statistics and check_gate verdicts and writes the analysis. One gpuq CPU job per family on tig-adi runs both, and `make_report.py` builds the HTML report from the committed results.

**Tech Stack:** Python 3.12, numpy, faiss-cpu 1.15.1 (pinned), scipy 1.18.0 (`spearmanr`, `kendalltau`), matplotlib for the report only (as `docs/results/shallow-baselines/make_report.py` does), bash job script, gpuq.

**Spec:** `docs/ai/specs/2026-12-20-ranking-transfer-design.md`

## Global Constraints

- Every corpus has 21,000 rows: 20,000 base rows and 1,000 queries. Queries are never in the base.
- Ten disjoint real draws per family, labelled `real_d0`..`real_d9`.
- Every row is L2-normalised before it is measured. Distances are squared L2.
- IVF-Flat: L2, nlist 256, nprobe over `src.kv.search_profile.NPROBES`.
- HNSW-Flat: L2, M 32, efConstruction 200, efSearch over `src.kv.search_profile.EFS` with ef >= k.
- k = 10. Targets are recall 0.90 and 0.95. Cost names are exactly `ivf_scan@0.90`, `ivf_scan@0.95`, `hnsw_ndis@0.90` and `hnsw_ndis@0.95`.
- faiss runs single-threaded while it measures (`faiss.omp_set_num_threads(1)`), and the previous setting is restored afterwards.
- Every seed comes from a label through sha256 (`label_seed`), never from Python's `hash()`.
- Gate statistics use the gate's conditions: `--ann-max-rows 20000 --ann-k 100 --ann-hub-k 10 --metric <family metric>`, run on tig-adi.
- A corpus that never reaches a target ranks last on that cost, in every ranking and correlation.
- Only a failing canonical `real` stops the job (exit 3). A real draw that fails a band is a result.
- Run tests with `/home/fibonadithya/TIG/wgan-synthetic/.venv/bin/python -m pytest`, because the worktree has no venv. `make check PYTHON=/home/fibonadithya/TIG/wgan-synthetic/.venv/bin/python RUFF=/home/fibonadithya/TIG/wgan-synthetic/.venv/bin/ruff` must pass before every push.
- Every number in the README is MEASURED, with its job id, commit and time.

## Plan audit (2026-12-20)

Audited before implementation. Fixes applied in this file:

- Task 1: the determinism test could not catch a dropped k-means seed, because faiss's default seed is also deterministic. Added `test_measure_passes_the_seed_to_kmeans` (seeds 3 and 4 give different IVF curves, checked) and a spy test that faiss is set to one thread, not only restored. The normalisation test scales by powers of two, so the two inputs normalise to the same bits. Ground truth is computed in float64.
- Task 2: `prepare` rejects the label `real`, which eda_report reserves. The measure test needs a base of at least 3,000 rows for nlist 256.
- Task 3: the real floor is defined when a real draw does not reach a target. The mismatched-label test matched `"x"`, which nearly any message contains; it now uses a distinctive label and checks both directions.
- Task 4: `grep` with no match exits 1 and, under `pipefail`, kills the SIFT job (checked); the manifest lines are selected with `|| true` and checked in a subshell. The hash-failure test asserted bare `FAILED`, which the missing real corpus also prints, so it passed with the sample check deleted; it now asserts the sample's own line. Added a SIFT test for the skip. GAN labels come from the manifest, not a directory listing. The job copies its measurements to `KEEP_DIR` before the analysis runs and tolerates an analysis crash, which would otherwise lose every measurement with the gpuq worktree. The manifest test refuses a duplicated hash.
- Tasks 4 and 5: the staging directory was a previous session's scratchpad. It is now `~/.cache/wgan-synthetic/rt-samples`, built from symlinks and streamed with `tar -h`, and every source path is written out (the spec's elided GloVe v1 path was ambiguous).

Checked and left alone: every gate statistic is banded for SIFT, GloVe and NYTimes, so `d_gate` has four widths; eda_report defaults to `--preprocess l2`, so SIFT is normalised for the gate as for the index cost; `--no-png`, `--plotlyjs`, `--num-samples` and `--stats-name` exist; one 20,000 x 100 corpus measures in about 30 s single-threaded on the laptop (MEASURED 2026-12-20, IVF 1.6 s, HNSW build 10 s, sweeps 17 s).

## Review Focus

1. **A synthetic set with a zero-norm or non-finite row.** A GAN or MPPCA sample could contain one. A user expects a clear error that names the label, not NaN costs. Pinned by `test_normalise_rows_rejects_zero_and_nonfinite` (Task 1).
2. **A corpus that never reaches 0.95.** This is likely for some MPPCA cells. The record must carry `reached=False` and `None` cost, and the analysis must place it last, not drop it. Pinned by `test_measure_records_unreached_target` (Task 1) and `test_unreached_ranks_last_in_spearman_and_tau` (Task 3).
3. **A staged sample that was truncated in transfer.** The proxy to the boxes has truncated files before with exit 0. The job must stop before any fit when a sha256 does not match. Pinned by `test_job_refuses_a_sample_with_a_wrong_hash` (Task 4).
4. **A label containing `=`, `/` or whitespace.** That would break eda_report's `label=path` parsing or the file layout. `prepare` must reject it. Pinned by `test_prepare_rejects_bad_labels` (Task 2).
5. **A results directory where summary.json, the gate verdicts and costs.jsonl disagree on labels.** For example, a measure step died halfway. The analysis must raise and name the missing labels, not analyse a subset. Pinned by `test_analyse_refuses_mismatched_labels` (Task 3).

---

### Task 1: Index-cost core

**Files:**
- Create: `src/eval/index_cost.py`
- Test: `tests/test_index_cost.py`

**Interfaces:**
- Consumes: `recall`, `work_at_target`, `NPROBES`, `EFS` from `src.kv.search_profile`.
- Produces:
  - `N_BASE = 20000`, `N_QUERIES = 1000`, `K = 10`, `TARGETS = (0.90, 0.95)`, `NLIST = 256`, `HNSW_M = 32`, `EF_CONSTRUCTION = 200`
  - `COST_NAMES = ("ivf_scan@0.90", "ivf_scan@0.95", "hnsw_ndis@0.90", "hnsw_ndis@0.95")`
  - `label_seed(label: str, purpose: str) -> int`: the first 8 bytes of `sha256(f"{purpose}:{label}")`, big-endian, mod 2**31.
  - `normalise_rows(x: np.ndarray) -> np.ndarray`: float32, C-contiguous, unit rows. Raises `ValueError` on a non-finite value or a row with norm below 1e-12.
  - `draw_corpus(x: np.ndarray, label: str, n_base: int = N_BASE, n_queries: int = N_QUERIES) -> tuple[np.ndarray, np.ndarray]`: a permutation seeded by `label_seed(label, "draw")`; the first `n_base` rows become the base and the next `n_queries` the queries; both are normalised. Raises `ValueError` if `len(x) < n_base + n_queries`.
  - `disjoint_draws(n_rows: int, count: int, size: int, seed: int) -> list[np.ndarray]`: `count` index arrays of length `size`, taken as consecutive chunks of one seeded permutation of `range(n_rows)`. Raises `ValueError` naming `count*size` and `n_rows` when they do not fit.
  - `exact_topk(base: np.ndarray, queries: np.ndarray, k: int = K) -> np.ndarray`: `(len(queries), k)` int64 ids by squared L2, sorted nearest first. Distances are computed in float64, so the expansion `|q|^2 - 2 q.b + |b|^2` does not reorder near neighbours by float32 cancellation.
  - `measure(base: np.ndarray, queries: np.ndarray, *, seed: int) -> dict`: returns `{"conditions": {...}, "costs": {name: float | None}, "reached": {name: bool}, "ivf_curve": [[nprobe, recall, scan_frac], ...], "hnsw_curve": [[ef, recall, ndis_per_query], ...]}`. It normalises both inputs. `seed` goes to `ivf.cp.seed`. The function sets faiss to one thread and restores the old count in a `finally`.

- [ ] **Step 1: Write the failing tests**

```python
def test_label_seed_is_stable_and_purpose_dependent():
    assert label_seed("v1_s42", "draw") == label_seed("v1_s42", "draw")
    assert label_seed("v1_s42", "draw") != label_seed("v1_s42", "ivf")
    assert label_seed("v1_s42", "draw") != label_seed("v1_s43", "draw")
    # pinned value: catches a switch to Python hash() or another digest
    assert label_seed("real_d0", "draw") == <value computed once by the implementer and pasted here>

def test_normalise_rows_rejects_zero_and_nonfinite():
    with pytest.raises(ValueError): normalise_rows(np.array([[1.0, 0.0], [0.0, 0.0]]))
    with pytest.raises(ValueError): normalise_rows(np.array([[np.nan, 1.0]]))

def test_draw_corpus_sizes_disjoint_and_reproducible():
    x = rng.standard_normal((50_000, 8)).astype(np.float32)   # rows are distinct, so equal bytes mean the same source row
    base, q = draw_corpus(x, "a")
    assert base.shape == (20_000, 8) and q.shape == (1_000, 8)
    # disjoint: no query row equals a base row
    assert not set(map(bytes, q)) & set(map(bytes, base))
    b2, q2 = draw_corpus(x, "a"); assert np.array_equal(base, b2) and np.array_equal(q, q2)
    b3, _ = draw_corpus(x, "b"); assert not np.array_equal(base, b3)
    assert np.allclose(np.linalg.norm(base, axis=1), 1.0, atol=1e-5)

def test_draw_corpus_refuses_short_input():
    with pytest.raises(ValueError): draw_corpus(np.ones((20_999, 4), np.float32), "a")

def test_disjoint_draws_share_no_row_and_refuse_overflow():
    idx = disjoint_draws(217_854, 10, 21_000, seed=0)
    assert len(idx) == 10 and all(len(i) == 21_000 for i in idx)
    assert len(np.unique(np.concatenate(idx))) == 210_000
    with pytest.raises(ValueError, match="231000"): disjoint_draws(217_854, 11, 21_000, seed=0)

def test_exact_topk_matches_brute_force():
    # 500 x 16 base, 20 queries, non-unit rows: catches inner product used instead of L2, and k off by one
    ids = exact_topk(base, queries, k=10)
    d = ((queries[:, None, :] - base[None, :, :]) ** 2).sum(-1)
    assert ids.shape == (20, 10)
    assert np.array_equal(ids, np.argsort(d, axis=1)[:, :10])

def test_ivf_at_full_probe_is_exact_and_scans_everything():
    r = measure(base, queries, seed=0)   # 3,000-row base, 100 queries, 16 dims
    last = r["ivf_curve"][-1]
    assert last[0] == 256 and last[1] == 1.0 and last[2] == pytest.approx(1.0)

def test_hnsw_work_grows_with_ef_and_reaches_high_recall():
    r = measure(base, queries, seed=0)
    nd = [p[2] for p in r["hnsw_curve"]]
    assert nd == sorted(nd) and r["hnsw_curve"][-1][1] >= 0.99
    assert r["hnsw_curve"][0][0] == 10   # ef < k skipped

def test_measure_is_deterministic():
    assert measure(base, queries, seed=3) == measure(base, queries, seed=3)

def test_measure_passes_the_seed_to_kmeans():
    # faiss's default cp.seed (1234) is also deterministic, so the test above cannot see a
    # dropped seed. Seeds 3 and 4 give different IVF scan fractions on this set
    # (checked during the plan audit, 2026-12-20).
    assert measure(base, queries, seed=3)["ivf_curve"] != measure(base, queries, seed=4)["ivf_curve"]

def test_measure_normalises_its_input():
    # powers of two, so the scaled rows normalise to bit-identical values
    assert measure(base * 8.0, queries * 0.5, seed=3)["costs"] == measure(normalise_rows(base), normalise_rows(queries), seed=3)["costs"]

def test_measure_restores_the_thread_count():
    faiss.omp_set_num_threads(2); measure(base, queries, seed=0)
    assert faiss.omp_get_max_threads() == 2

def test_measure_runs_single_threaded(monkeypatch):
    # spy on src.eval.index_cost.faiss.omp_set_num_threads: catches a measure that only restores
    calls = []; real = faiss.omp_set_num_threads
    monkeypatch.setattr(faiss, "omp_set_num_threads", lambda n: (calls.append(n), real(n)))
    faiss.omp_set_num_threads(2); calls.clear()
    measure(base, queries, seed=0)
    assert calls[0] == 1 and calls[-1] == 2

def test_measure_records_unreached_target(monkeypatch):
    # patch src.eval.index_cost.TARGETS to (0.90, 1.01): recall can never exceed 1.0
    r = measure(base, queries, seed=0)
    assert r["costs"]["ivf_scan@1.01"] is None and r["reached"]["ivf_scan@1.01"] is False
```

Cost names come from `TARGETS`, formatted as `f"ivf_scan@{t:.2f}"`, so the patched target yields `ivf_scan@1.01`.

- [ ] **Step 2: Run the tests to check that they fail**

Run: `/home/fibonadithya/TIG/wgan-synthetic/.venv/bin/python -m pytest tests/test_index_cost.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.eval.index_cost'`

- [ ] **Step 3: Implement the interfaces above in `src/eval/index_cost.py`**

Build IVF with `faiss.IndexIVFFlat(faiss.IndexFlatL2(d), d, NLIST)` and HNSW with `faiss.IndexHNSWFlat(d, HNSW_M)`, setting `hnsw.efConstruction = EF_CONSTRUCTION` before `add`. Write a sweep for each index that mirrors `search_profile.sweep_ivf` and `sweep_hnsw` (the existing ones are tied to inner product and Xbox). Reset `faiss.cvar.indexIVF_stats` and `faiss.cvar.hnsw_stats` before every point. Reuse `search_profile.recall` and `search_profile.work_at_target`. Curves are lists of lists of plain floats and ints, so the record is JSON-serialisable and compares equal across runs.

- [ ] **Step 4: Run the tests to check that they pass**

Run: `/home/fibonadithya/TIG/wgan-synthetic/.venv/bin/python -m pytest tests/test_index_cost.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/eval/index_cost.py tests/test_index_cost.py
git commit -m "feat(eval): faiss work counts to reach a target recall, on a seeded base/query draw"
```

### Task 2: Index-cost CLI

**Files:**
- Modify: `src/eval/index_cost.py` (add `main`)
- Test: `tests/test_index_cost.py`

**Interfaces:**
- Consumes: Task 1.
- Produces three subcommands, `python -m src.eval.index_cost <cmd>`:
  - `prepare --input F --label L --out-dir D`. Loads F (np.load; `--rows N` optional cap, not used by the job), calls `draw_corpus`, and writes `D/L_base.npy`, `D/L_queries.npy` and `D/L.json` = `{"label", "input", "input_sha256", "input_rows", "draw_seed"}`. The label must match `^[a-z0-9][a-z0-9_]*$` and must not be `real` (eda_report reserves it for the canonical set and would refuse a duplicate), or the command exits 2.
  - `prepare-real --input F --count 10 --prefix real_d --out-dir D`. Calls `disjoint_draws(len(x), count, N_BASE + N_QUERIES, label_seed(prefix, "real-draws"))`, then for each chunk i splits its rows, first `N_BASE` as base and the rest as queries, normalises them, and writes `D/{prefix}{i}_base.npy`, `_queries.npy` and `.json` (same fields, plus `"draw_index": i`).
  - `measure --corpus-dir D --label L [--label L ...] --out costs.jsonl`. For each label it calls `measure(base, queries, seed=label_seed(L, "ivf"))` and appends one JSON line: `{"label": L, "base_sha256": ..., **measure_result, "seconds": ...}`. The output is flushed after each line.

- [ ] **Step 1: Write the failing tests**

```python
def test_prepare_writes_base_queries_and_metadata(tmp_path):
    np.save(tmp_path / "in.npy", rng.standard_normal((21_500, 8)).astype(np.float32))
    main(["prepare", "--input", str(tmp_path / "in.npy"), "--label", "v1_s42", "--out-dir", str(tmp_path / "c")])
    assert np.load(tmp_path / "c/v1_s42_base.npy").shape == (20_000, 8)
    meta = json.loads((tmp_path / "c/v1_s42.json").read_text())
    assert meta["input_sha256"] == hashlib.sha256((tmp_path / "in.npy").read_bytes()).hexdigest()

@pytest.mark.parametrize("bad", ["a=b", "a/b", "a b", "A1", "", "real"])
def test_prepare_rejects_bad_labels(tmp_path, bad):
    with pytest.raises(SystemExit) as e: main(["prepare", "--input", ..., "--label", bad, "--out-dir", ...])
    assert e.value.code == 2

def test_prepare_real_draws_are_disjoint_across_labels(tmp_path):
    # input: 63,000 distinct standard-normal rows
    main(["prepare-real", "--input", ..., "--count", "3", "--prefix", "real_d", "--out-dir", ...])
    rows = np.concatenate([np.load(d / f"real_d{i}_{part}.npy") for i in range(3) for part in ("base", "queries")])
    assert len(rows) == 63_000 and len({r.tobytes() for r in rows}) == 63_000   # catches overlapping draws

def test_measure_appends_one_record_per_label(tmp_path):
    # two prepared labels from a small (--rows) input, measure both
    lines = (tmp_path / "costs.jsonl").read_text().splitlines()
    assert [json.loads(l)["label"] for l in lines] == ["a", "b"]
    assert set(json.loads(lines[0])["costs"]) == set(COST_NAMES)
```

`prepare` and `measure` must also work on a small input for tests. So `prepare` takes optional `--n-base` and `--n-queries` (defaults `N_BASE`, `N_QUERIES`), and the measure test uses a small base. The job never passes them. The measure test's base must have at least 3,000 rows, because IVF trains 256 lists on it (faiss warns below 9,984 rows but still trains; below 256 rows it fails).

- [ ] **Step 2: Run the tests to check that they fail**

Run: `/home/fibonadithya/TIG/wgan-synthetic/.venv/bin/python -m pytest tests/test_index_cost.py -v -k "prepare or appends"`
Expected: FAIL (no `main`)

- [ ] **Step 3: Implement `main(argv: list[str] | None = None) -> None` with argparse subparsers**

- [ ] **Step 4: Run the whole test file to check that it passes**

Run: `/home/fibonadithya/TIG/wgan-synthetic/.venv/bin/python -m pytest tests/test_index_cost.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/eval/index_cost.py tests/test_index_cost.py
git commit -m "feat(eval): index_cost prepare, prepare-real and measure subcommands"
```

### Task 3: Ranking-transfer analysis

**Files:**
- Create: `src/eval/ranking_transfer.py`
- Test: `tests/test_ranking_transfer.py`

**Interfaces:**
- Consumes: `COST_NAMES` from Task 1. The family results directory holds `summary.json` (eda_report: `stats` is a list of dicts with `name` and the four statistic keys), `gate/<label>.json` (check_gate: `verdict` and `statistics[].band.{min,max}`), and `costs.jsonl` (Task 2).
- Produces:
  - `STATS = ("lid_median", "relative_contrast_median", "hubness_skew", "ivf_gini")`
  - `is_real_draw(label: str) -> bool` (prefix `real_d`), `group_of(label: str) -> str` (`"real"` for real draws, else the text before the first `_`, e.g. `v0r`, `mppca`, `gaussian`)
  - `rank_key(value: float | None) -> float`: `None` becomes `math.inf`.
  - `d_gate(stats: dict[str, float], real_mean: dict[str, float], bands: dict[str, tuple[float, float]]) -> float` = `sum |s - mean| / (max - min)` over `STATS`.
  - `d_cost(value: float | None, real_mean: float) -> float` = `abs(log(value / real_mean))`, or `inf` when `value` is `None`.
  - `analyse(family_dir: Path) -> dict` with keys:
    - `real_floor`: `{name: {"mean", "min", "max", "n", "unreached"}}` for the 4 statistics and the 4 costs, over real draws. A real draw that never reaches a cost's target is left out of that cost's mean, min and max and counted in `unreached` (always 0 for statistics). If no real draw reaches it, `mean`, `min` and `max` are `None`, every `d_cost` for that cost is `None`, and that cost's `pass_vs_floor` and `tau` entries are `None`. This should not happen (IVF at nprobe = nlist is an exact scan), but a crash here would lose the analysis, so it is defined.
    - `spearman`: `{stat: {cost: rho}}` over all real draws and synthetic corpora, with costs passed through `rank_key`.
    - `pass_vs_floor`: `{cost: {"pass_in": [labels], "pass_out": [...], "fail_in": [...], "fail_out": [...]}}` over synthetic corpora. "In" means `min <= value <= max` of the real draws, and `None` counts as out.
    - `tau`: `{cost: {"tau": float, "n": int, "unreached": int}}`: Kendall tau-b (`scipy.stats.kendalltau`, its default variant) between `d_gate` and `d_cost` over synthetic corpora.
    - `corpora`: one dict per non-canonical label: `label`, `group`, `stats`, `verdict`, `costs`, `d_gate`, `d_cost`.
    The canonical `real` set is excluded everywhere: it has no cost record. Its verdict is copied to the top-level key `real_verdict`.
  - CLI: `python -m src.eval.ranking_transfer --family-dir D --out D/analysis.json`.

- [ ] **Step 1: Write the failing tests** (build a fake family dir in `tmp_path` with a helper `write_family(tmp_path, rows)` that writes all three inputs)

```python
def test_d_gate_hand_computed():
    bands = {s: (0.0, 2.0) for s in STATS}
    mean = {s: 1.0 for s in STATS}
    st = {"lid_median": 2.0, "relative_contrast_median": 0.5, "hubness_skew": 1.0, "ivf_gini": 1.0}
    assert d_gate(st, mean, bands) == pytest.approx(0.5 + 0.25)   # catches half-width scaling and a missing abs

def test_d_cost_symmetric_in_log_and_inf_when_unreached():
    assert d_cost(2.0, 1.0) == pytest.approx(d_cost(0.5, 1.0)) == pytest.approx(math.log(2))
    assert d_cost(None, 1.0) == math.inf

def test_tau_is_one_on_matching_order_and_minus_one_reversed(tmp_path):
    # 4 synthetic corpora whose d_gate order equals their d_cost order on every cost -> tau == 1.0; reverse the costs -> -1.0
    # Put every synthetic cost above the real mean, so |log(c / mean)| keeps the order of c.

def test_unreached_ranks_last_in_spearman_and_tau(tmp_path):
    # the corpus with the largest LID has cost None on hnsw_ndis@0.95; others rise with LID
    # Spearman runs over real draws too, so the helper gives the real draws LIDs and costs that
    # rise together as well, all below the synthetic ones.
    a = analyse(d)
    assert a["spearman"]["lid_median"]["hnsw_ndis@0.95"] == pytest.approx(1.0)
    assert a["tau"]["hnsw_ndis@0.95"]["unreached"] == 1 and a["tau"]["hnsw_ndis@0.95"]["n"] == <number of synthetic corpora>

def test_pass_vs_floor_one_corpus_per_cell(tmp_path):
    # real draws costs 1.0, 1.2; synthetic: pass+1.1, pass+5.0, fail+1.1, fail+None
    t = analyse(d)["pass_vs_floor"]["ivf_scan@0.90"]
    assert (t["pass_in"], t["pass_out"], t["fail_in"], t["fail_out"]) == (["p_in"], ["p_out"], ["f_in"], ["f_none"])
    # catches a floor computed from all corpora instead of the real draws (5.0 would fall inside)

def test_real_floor_uses_only_real_draws(tmp_path):
    f = analyse(d)["real_floor"]["ivf_scan@0.90"]
    assert f == {"mean": pytest.approx(1.1), "min": 1.0, "max": 1.2, "n": 2, "unreached": 0}

def test_real_floor_skips_an_unreached_real_draw(tmp_path):
    # real draws 1.0, 1.2, None on hnsw_ndis@0.95: catches None crashing the mean or being read as 0
    f = analyse(d)["real_floor"]["hnsw_ndis@0.95"]
    assert (f["min"], f["max"], f["n"], f["unreached"]) == (1.0, 1.2, 2, 1)

def test_analyse_refuses_mismatched_labels(tmp_path):
    # summary lists "mppca_c9_r9_s9" but costs.jsonl lacks it. A distinctive label, because
    # match="x" would match almost any error message.
    with pytest.raises(ValueError, match="mppca_c9_r9_s9"): analyse(d)
    # and the reverse: a cost record with no summary entry
    with pytest.raises(ValueError, match="v9_s99"): analyse(d2)
```

- [ ] **Step 2: Run the tests to check that they fail**

Run: `/home/fibonadithya/TIG/wgan-synthetic/.venv/bin/python -m pytest tests/test_ranking_transfer.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `src/eval/ranking_transfer.py` per the interfaces**

Take the bands from the canonical `real` verdict's `statistics[].band`, which is how `docs/results/shallow-baselines/make_report.py` reads them, so the analysis uses the bands check_gate applied. Use `scipy.stats.spearmanr` and `scipy.stats.kendalltau` on the `rank_key` values. Both rank `inf` above every finite value.

- [ ] **Step 4: Run the tests to check that they pass**

Run: `/home/fibonadithya/TIG/wgan-synthetic/.venv/bin/python -m pytest tests/test_ranking_transfer.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/eval/ranking_transfer.py tests/test_ranking_transfer.py
git commit -m "feat(eval): ranking-transfer analysis of gate statistics against index cost"
```

### Task 4: Job script and sample manifest

**Files:**
- Create: `scripts/ranking_transfer_job.sh`
- Create: `scripts/ranking_transfer_samples.sha256`
- Test: `tests/test_ranking_transfer_job.py`

**Interfaces:**
- Consumes: Tasks 2 and 3, `src.baselines.shallow`, `src.eval.eda_report`, `src.eval.check_gate`.
- Produces: `scripts/ranking_transfer_job.sh <sift|glove|nytimes> <data-dir> <samples-dir>`, writing `$OUT_ROOT/<family>/` (default `docs/results/ranking-transfer`) with `summary.json`, `gate/<label>.json`, `costs.jsonl`, `analysis.json`, `corpora/<label>.json` (the prepare metadata, without the arrays) and `fits/<label>.json` (the shallow fit metadata). Results are copied to `KEEP_DIR/<family>` with a `SHA256SUMS`, as `scripts/shallow_baselines_job.sh` does.
- Manifest format: `<sha256>  <family>/<label>.npy`, one line per GAN sample, 21 lines (10 GloVe, 11 NYTimes), with labels exactly as in the spec's table. Generate it on the laptop with `sha256sum` over a staging directory laid out as `<family>/<label>.npy`.

The script's steps, in order:
1. `set -euo pipefail`. First select the family's manifest lines into a variable, `LINES=$(grep " $FAMILY/" scripts/ranking_transfer_samples.sha256 || true)`. The `|| true` is required: under `pipefail` a grep that matches nothing (SIFT) exits 1 and kills the script (checked in the plan audit). When `LINES` is non-empty, run `(cd "$SAMPLES_DIR" && printf '%s\n' "$LINES" | sha256sum -c -)` in a subshell, so the rest of the script keeps the repo root as its working directory. Then check the real file's sha256, with the same `FILE`, `METRIC` and `SHA` table as `scripts/shallow_baselines_job.sh`. Either check failing exits non-zero before any work. The sample check comes first so that the unit test can exercise it without a real corpus. The GAN labels are taken from `LINES` (the text between `$FAMILY/` and `.npy`), never from a directory listing, so a stray file in the samples dir is not measured.
2. Fit the baselines into `$WORK/fits/` with `--num-samples 21000`, over the grid `CLUSTERS`, `RANKS` and `SEEDS` (env overrides for the smoke run, with defaults `"64 256 1024"`, `"8 32"` and `"0 1 2"`), plus the Gaussian.
3. `prepare` every GAN sample and every fit, then `prepare-real --count ${REAL_DRAWS:-10}`.
4. Run `eda_report --real-path data/$FILE`, with `--synthetic-path L=$WORK/corpora/L_base.npy` for every label and `--output-dir $WORK/eda --ann-max-rows 20000 --ann-k 100 --ann-hub-k 10 --metric $METRIC --plotlyjs cdn --no-png`. Then run `check_gate` per label and for `real`, with `|| true` on each, as in the shallow job.
5. `index_cost measure` over all labels except `real`. Then copy everything measured so far to `OUT` and `KEEP_DIR`, with `SHA256SUMS`, before the analysis runs.
6. Run `ranking_transfer` with its failure tolerated (`if ! "$PY" -m src.eval.ranking_transfer ...; then echo "analysis failed" >&2; ANALYSIS_FAILED=1; fi`). The analysis can be rerun locally from the copied inputs, whereas under `set -e` a crash here would end the job before the copy and the gpuq worktree, with every measurement in it, would be removed. Copy `analysis.json` (when written) to `OUT` and `KEEP_DIR`, and regenerate `SHA256SUMS`.
7. Exit 3 if the canonical `real` verdict is not `pass`, else exit 4 if the analysis failed, else 0.

- [ ] **Step 1: Write the failing tests** (each test runs the script with `subprocess` in a temp copy of the needed layout, with `PY` set to the venv interpreter)

```python
def test_job_refuses_a_sample_with_a_wrong_hash(tmp_path):
    # samples dir with glove/v0_s42.npy whose bytes differ from the manifest
    r = run_job("glove", data_dir, samples_dir, env={...})
    # The sample's own name, not bare "FAILED": the missing real corpus also prints
    # "<path>: FAILED open or read", so bare "FAILED" passes with the sample check deleted.
    assert r.returncode != 0 and "glove/v0_s42.npy: FAILED\n" in r.stdout
    assert "glove_250k.npy" not in r.stdout + r.stderr   # stopped before the real-file check
    assert not (out_root / "glove").exists()             # stopped before any work

def test_job_skips_the_sample_check_for_a_family_without_samples(tmp_path):
    # sift has no manifest lines; the job must get past the sample check and fail on the
    # missing real corpus instead. Catches grep killing the script under pipefail.
    r = run_job("sift", data_dir, samples_dir, env={...})
    assert r.returncode != 0 and "sift_1m.npy: FAILED open or read" in r.stdout

def test_manifest_has_the_spec_labels():
    lines = Path("scripts/ranking_transfer_samples.sha256").read_text().split("\n")
    labels = {l.split("  ")[1] for l in lines if l}
    assert labels == {f"glove/v0_s{s}.npy" for s in range(42, 47)} | {f"glove/v1_s{s}.npy" for s in range(42, 47)} | {
        "nytimes/" + l + ".npy" for l in ["v0_best", "v0_step26k", "v0_step30k", "v0_step100k", "v0r_step30k",
        "v0r_step100k", "v1_best", "v1_step30k", "v1_step100k", "v3_best", "v3_step30k"]}
    assert all(re.fullmatch(r"[0-9a-f]{64}", l.split("  ")[0]) for l in lines if l)
    hashes = [l.split("  ")[0] for l in lines if l]
    assert len(set(hashes)) == len(hashes)   # no corpus counted twice under two names
```

The test runs the script from the repo root with the committed manifest, and a samples dir holding `glove/v0_s42.npy` with the wrong bytes. The sample check runs before the real-file check, so the test needs no real corpus and the script needs no bypass variable. The end-to-end path is proven by the smoke run in Task 5, not by a unit test.

- [ ] **Step 2: Run the tests to check that they fail**

Run: `/home/fibonadithya/TIG/wgan-synthetic/.venv/bin/python -m pytest tests/test_ranking_transfer_job.py -v`
Expected: FAIL (script and manifest missing)

- [ ] **Step 3: Write the script and generate the manifest**

Build the staging directory `~/.cache/wgan-synthetic/rt-samples/<family>/<label>.npy` from symlinks to the source files below. It sits outside every repo, so nothing in it can be staged by accident, and outside the session scratchpad, which a later session cannot see. Then run `(cd ~/.cache/wgan-synthetic/rt-samples && sha256sum glove/*.npy nytimes/*.npy) > scripts/ranking_transfer_samples.sha256` (sha256sum follows the links). Task 5 streams the same directory with `tar -h`, which stores the files, not the links. Sources, relative to `/home/fibonadithya/TIG/` (every path checked with `ls` in the plan audit, 2026-12-20):

| label | source |
|---|---|
| `glove/v0_s{42..46}` | `wgan-synthetic/data/cache/glove-samples/glove-v0/v0_seed{42..46}/samples.npy` |
| `glove/v1_s{42..46}` | `wgan-synthetic/data/cache/glove-samples/glove-probes/probe_spectrum_seed{42..46}/samples.npy` |
| `nytimes/v0_best` | `wgan-archive/runs-wgan-nytimes-eda/nytimes/v0_seed42/synthetic_50k.npy` |
| `nytimes/v0_step26k` | `wgan-archive/runs-wgan-nytimes-eda/nytimes/v0_seed42/synthetic_50k_step26000.npy` |
| `nytimes/v0_step30k` | `wgan-archive/runs-wgan-nytimes-eda/nytimes/v0_seed42/synthetic_50k_step30000.npy` |
| `nytimes/v0_step100k` | `wgan-archive/runs-wgan-nytimes-eda/nytimes/v0_seed42_100k/synthetic_50k_step100000.npy` |
| `nytimes/v0r_step30k` | `wgan-synthetic/data/nytimes_v0r_step30000_50k.npy` |
| `nytimes/v0r_step100k` | `wgan-synthetic/data/nytimes_v0r_step100000_50k.npy` |
| `nytimes/v1_best` | `wgan-archive/runs-wgan-nytimes-eda/nytimes/v1_seed42/synthetic_50k_best.npy` |
| `nytimes/v1_step30k` | `wgan-archive/runs-wgan-nytimes-eda/nytimes/v1_seed42/synthetic_50k_step30000.npy` |
| `nytimes/v1_step100k` | `wgan-archive/runs-wgan-nytimes-eda/nytimes/v1_seed42_100k/synthetic_50k_step100000.npy` |
| `nytimes/v3_best` | `wgan-synthetic/data/nytimes_v3_best_50k.npy` |
| `nytimes/v3_step30k` | `wgan-synthetic/data/nytimes_v3_step30000_50k.npy` |

Before writing the manifest, confirm the spec's byte-identity claims with `sha256sum` (`v0_seed42/synthetic_50k.npy` against `v0_seed42_100k/synthetic_50k_best.npy`, and the two `v1` `_best` files), and confirm that no two manifest lines share a hash. A shared hash would mean one corpus is counted twice.

- [ ] **Step 4: Run the tests, then `make check`**

Run: `/home/fibonadithya/TIG/wgan-synthetic/.venv/bin/python -m pytest tests/test_ranking_transfer_job.py -v` and then `make check PYTHON=... RUFF=...`
Expected: all PASS, and `make check` exits 0

- [ ] **Step 5: Commit**

```bash
git add scripts/ranking_transfer_job.sh scripts/ranking_transfer_samples.sha256 tests/test_ranking_transfer_job.py
git commit -m "scripts(ranking-transfer): one family's corpora through the gate and the index-cost sweep, as a gpuq job"
```

### Task 5: Stage, smoke and run on tig-adi (orchestrator, not a subagent)

This task is operational: it pushes code, moves data and submits jobs. The top-level session runs it, following the gpu-jobs skill and the transfer rules in CLAUDE.md.

- [ ] **Step 1:** Push `shallow-baselines` (already on origin at 845544d) and `ranking-transfer` over HTTPS (`git push https-origin ranking-transfer`). Record the full SHA.
- [ ] **Step 2:** Stream the 21 samples: `tar chf - -C ~/.cache/wgan-synthetic/rt-samples glove nytimes | ssh tig-adi 'mkdir -p /home/adi/data/wgan-synthetic/samples && tar xf - -C /home/adi/data/wgan-synthetic/samples'`. Then run `sha256sum -c` against the committed manifest on tig-adi. Every line must say OK.
- [ ] **Step 3: Smoke run** as one gpuq CPU job per family, with `CLUSTERS=64 RANKS=8 SEEDS=0 REAL_DRAWS=2 OUT_ROOT=/home/adi/results/wgan-synthetic/rt-smoke`. Expected: exit 0, `costs.jsonl` with one line per label, `analysis.json` present. Record the wall time per HNSW measure from `seconds`, so the full run's duration can be estimated from a measurement.
- [ ] **Step 4: Full runs.** Submit the three families separately, with `KEEP_DIR=/home/adi/results/wgan-synthetic/ranking-transfer` and a timeout of 3x the smoke-based estimate. Do not wait in a subagent. Set a `remind-owner` ping for the estimated finish.
- [ ] **Step 5: Retrieve.** On tig-adi, run `sha256sum -c SHA256SUMS` in each family dir. Then `ssh tig-adi 'tar czf - -C /home/adi/results/wgan-synthetic/ranking-transfer sift glove nytimes' | tar xzf - -C docs/results/ranking-transfer`, then `sha256sum -c` locally in each family dir. Commit only after every hash matches.

```bash
git add docs/results/ranking-transfer/{sift,glove,nytimes}
git commit -m "results(ranking-transfer): gate statistics and index cost for SIFT, GloVe and NYTimes corpora"
```

### Task 6: Report and README

**Files:**
- Create: `docs/results/ranking-transfer/make_report.py`
- Create: `docs/results/ranking-transfer/report.html` (generated)
- Create: `docs/results/ranking-transfer/README.md`

**Interfaces:**
- Consumes: `docs/results/ranking-transfer/<family>/analysis.json` only (Task 3's schema).
- Produces: a self-contained `report.html` with base64 PNG figures. It holds, per family:
  - a 4 x 4 grid of statistic-against-cost scatters, coloured by `group`, with the real floor drawn as a shaded band on both axes and unreached corpora drawn at the top edge with a distinct marker;
  - the Spearman table, the pass-against-floor counts with labels, and the tau values with `n` and `unreached`.

  `make_report.py` also prints the markdown tables the README quotes.

- [ ] **Step 1:** Write `make_report.py`, following the style and palette of `docs/results/shallow-baselines/make_report.py`. Run `PYTHONPATH=. /home/fibonadithya/TIG/wgan-synthetic/.venv/bin/python docs/results/ranking-transfer/make_report.py`.
- [ ] **Step 2:** Open `report.html` in a browser. Check that every figure renders, the axes are scaled so that the real floor and the corpora are both visible (log scale on cost axes if they span over 10x), and unreached corpora are visible.
- [ ] **Step 3:** Write the README in the style of `docs/results/shallow-baselines/README.md`: the question, a claim table (every value MEASURED, with job id, commit and UTC time), and the reading. The reading covers the mechanism signs, the pass-against-floor cells that matter, tau per cost, the GloVe and NYTimes rung order with the seed spread, and what SIFT can and cannot say without GAN rungs.
- [ ] **Step 4:** Run `make check` with the venv paths. Expected: exit 0.
- [ ] **Step 5: Commit**

```bash
git add docs/results/ranking-transfer/make_report.py docs/results/ranking-transfer/report.html docs/results/ranking-transfer/README.md
git commit -m "report(ranking-transfer): figures, tables and reading"
```

## Done when

- `docs/results/ranking-transfer/` holds hash-verified results for all three families, `analysis.json` per family, `report.html` (checked by eye) and the README with its claim table.
- `make check` passes.
- The branch is pushed. Whether to open a PR, and onto which base (`shallow-baselines` has no PR yet, todo 1581e7), is the owner's call.
- Todo 7dcb5a is updated: step 3 is done for GloVe, NYTimes and the shallow baselines, and the SIFT GAN-rung retrain is still open.
