# Workshop paper: how to validate a synthetic ANN corpus

Status: draft for owner approval, 2026-12-24.

## Intent

We are rewriting the wgan-synthetic paper as an evaluation paper for a vector-search workshop (VecDB or SISAP class, 4 to 8 pages), with the option to expand it later for the VLDB/SIGMOD Experiments & Analysis track. The 2026-12-21 citation crawl (`docs/ai/research/2026-12-21-citation-crawl.md`) showed that every component of our generators has precedent, and that our generator results are mixed. A methods paper is therefore weak. However, nobody has measured how well the statistics used to accept a synthetic corpus can be trusted, and we have those measurements for three families. Synthetic stand-ins are now validated by matching one recall–QPS curve (cuVS) or by a fixed tolerance on cluster statistics (Herman's synthetic twins), so the question of how to validate them is open and the paper answers it.

The thesis, as one sentence for the abstract and the introduction: **hardness statistics can rank synthetic corpora by index cost, but a band on them cannot certify that one corpus costs what the real one does.**

## The three questions

The paper is organised around three questions. Each section answers one of them on all three families, and the generators are the test subjects, not the contribution.

1. **Can the gate statistics be measured precisely enough?** We report the redraw floor (spread across draws of the real rows) and the retrain floor (spread across generator training seeds). The section's core is one table per family and statistic: band width, redraw-floor width and retrain-floor width. The finding sentence is read off that table after the final run. As of 2026-12-20 it shows two failure modes of hand-set bands. On GloVe the real-side floor is far narrower than the spread between trained generators (LID and contrast ranges of 0.5% and 0.3% of the mean), so a band built from it admits no trained generator, and the bands are therefore tolerances chosen by hand (header of `gates/glove.yaml`). On SIFT the IVF Gini band is narrower than real's own spread, so 2 of 10 real draws fail it. Some statistics are noise-dominated on some families (GloVe hubness skew; SIFT contrast and IVF Gini), so they cannot carry a tight band there.
   - Retrain floors come only from families with two or more training seeds of one rung, measured in the final run (see Run provenance): GloVe v0 and v1 (five seeds each), SIFT v4 (seeds 42 and 43), NYTimes v0 (two runs). (My call.)
   - Same-seed CUDA divergence is measured only on loss columns, not on the gate statistics, so the paper mentions it in one sentence as a loss-level observation and makes no gate-level claim. (My call.)
2. **Do the statistics measure what matters?** We report the ranking-transfer results. On GloVe and NYTimes, LID and contrast rank corpora as HNSW and IVF work does, and hubness skew does not. On SIFT the statistics do not predict cost. Kendall's tau between distance-from-real on the gate and distance-from-real on cost, with each statistic left out, shows which statistics carry the ranking. This section answers cuVS issue #2225 ("Not LID", "Not the hub"): a per-pair match on one index and a ranking across many corpora are different tests, and our SIFT result partly agrees with theirs.
3. **Does passing the gate mean matching real cost?** No. All nine GloVe gate passes need 8% to 29% more HNSW work than real at recall 0.90, a shallow MPPCA passes the GloVe gate, and NYTimes v3_best is 33% easier than real. We give the 2 x 2 count of gate pass or fail against cost inside or outside the real cost floor. The headline table shows HNSW and IVF side by side at recall 0.90, one row per family, because the answer differs by index (GloVe passes inside the floor: 0 of 9 on HNSW, 3 of 9 on IVF, as of 2026-12-20). Recall 0.95 goes in an appendix table. (My call.)

The four statements above are the results of the 2026-12-20 run, quoted to show the shape of each section. The paper states whatever the final run measures, including a change of sign. If E2 shows that the statistics do rank SIFT corpora by cost, the SIFT sentence changes and the thesis stays, because the thesis is about certification, not about ranking on every family.

The paper ends with recommendations: report both floors, compare corpora only at the same size, use statistics to rank candidates, and accept a stand-in on measured index cost rather than on statistic bands alone. The same-size recommendation rests on the literature, not on a new result: dataset LID grows with log N over random subsets (Faghfoor Maghrebi et al., arXiv 2609.02143), and our gates lock sample count and k for the same reason (`gates/glove.yaml`). The paper cites it as such. (My call.)

## Goals, non-goals and anti-goals

Goals:
- A 4 to 8 page paper with all three questions answered on SIFT, GloVe and NYTimes, every number built from committed result files.
- A structure that the E&A version extends by adding families, indexes and baselines, without reorganising.

Non-goals:
- scout_kv and attention keys. The owner decided on 2026-12-24 to leave them out; they get one sentence of future work.
- A new generator, or any generator improvement.
- Privacy claims.

Anti-goals (the paper fails if it does any of these, even if it is accepted):
- Claiming "first learned corpus generator" or a novel noise-floor protocol. The crawl retracted both.
- Presenting the hand-set bands as derived from the noise floor.
- Claiming that a gate pass certifies cost.
- Quoting a number that no committed file produces.

## Generators under test

One table lists every corpus that enters the three questions. Rows marked new need a run.

| Generator | Families | Source | Status |
|---|---|---|---|
| Real draws (10 per family, 20k rows) | all | `origin/ranking-transfer` | done |
| Full-covariance Gaussian (= Herman's tier-1 twin) | all | `origin/shallow-baselines`, ranking-transfer | done |
| MPPCA, cuVS-style (k-means + rank-r Gaussian per cluster) | all | same | done |
| Tier-2 twin following Herman: k = 64 mixture, empirical weights and centroids, full within-cluster covariance, 5% mean-eigenvalue ridge (the ridge is Herman's: arXiv 2609.00364, appendix, "Tier 2") | all | new | **E1** |
| Per-family GAN rungs (SIFT v4 only, GloVe v0/v1, NYTimes v0–v3) | all | ranking-transfer; SIFT v4 100k samples at seeds 42 and 43 recorded in the manifest at `d98fe0d` | SIFT cost check **E2** |
| Generic control arm C (plain MLP + set critic, same architecture for every family) | all | `origin/generic-generator` | samples on tig-gpu-vast, **E3** |

## New experiments

- **E1, the tier-2 twin.** Fit and sample on tig-adi's CPU lane at three fit seeds, on the same training rows and sample count as MPPCA, then gate it and run the ranking-transfer cost check on all three families. This is the closest published competitor, so it is required. We do not apply Herman's 2% check, because it is on his own cluster panel, which we do not compute. The paper therefore calls it "a tier-2 twin following Herman's recipe" and says the check is omitted, as it says "cuVS-style" for MPPCA. (My call.)
- **E2, SIFT GAN rung in the cost check.** SIFT gets one rung, v4, as four corpora: seeds 42 and 43, each at its gate-selected and its last checkpoint. SIFT v0 is not retrained. Q2's ranking runs across every SIFT corpus (real draws, Gaussian, 19 MPPCA cells, the twin, v4), so it does not need several GAN rungs to test whether the statistics order corpora by cost. (My call.) The samples are not in git: they are staged on tig-adi with their hashes checked against `scripts/ranking_transfer_samples.sha256` before the job runs.
- **E3, generic arm C in the cost check.** Copy arm C's best and last samples off tig-gpu-vast for every seed that has finished, add them to the manifest, and include them in the final run. The paper reports the number of seeds. If no samples can be copied, arm C is left out of the cost check and appears only as a sentence on its gate verdicts, with the box named, because IVF Gini cannot be compared across machines. (My call.)

### Run provenance

All corpora, old and new, are measured again in one final run: one `ranking_transfer_job.sh` job per family on tig-adi, at one pinned commit. Its `analysis.json` files replace the 2026-12-20 numbers, and they are the only cost and gate numbers the paper quotes. They are copied into `paper/sources/ranking-transfer/` with the commit SHA. The redraw floors for Q1 come from the same run's ten real draws, so every IVF Gini number in the paper comes from tig-adi. The prose of Q1–Q3 is written after this run. (My call.)

Deferred to the E&A version (my call: neither changes a workshop conclusion, and both cost more than E1–E3): VB-MFA with per-component rank, real cuVS `synthesize_dataset` (needs the GPU box), a second index type, a fourth family, and the retrain floor on cost for every rung.

## Paper structure and page budget

Six pages of body is the planning target, so a 4-page or 8-page call is a cut or an extension of the same plan.

| Section | Pages | Content |
|---|---|---|
| 1 Introduction | 0.75 | How stand-ins are validated today (cuVS curve match, Herman's 2% tolerance, VecBench); the thesis; three contributions (floors, ranking transfer, gate vs cost), each measured on shallow and GAN generators. The baselines are test subjects in Q2 and Q3, not a separate contribution (my call) |
| 2 Setup | 1.0 | Corpora and sizes; the four statistics under locked conditions; HNSW and IVF cost as work to recall 0.90 and 0.95 on 1,000 held-out queries; the generator table |
| 3 Q1 floors | 1.0 | Redraw and retrain floors per family; same-seed divergence; why the bands are tolerances |
| 4 Q2 ranking transfer | 1.25 | Spearman per statistic, family and index; tau with statistics left out; the cuVS #2225 answer |
| 5 Q3 gate vs cost | 1.0 | 2 x 2 counts; the GloVe, MPPCA and NYTimes cases; where E1 and E3 land |
| 6 Related work | 0.5 | Query-side hardness (Hephaestus, Steiner-hardness, HCBGen); stand-ins (cuVS, Herman, VecBench, the Steiner GMM); seed variance (FID Lottery, Lucic et al.); hubness and cost (SHEAF, Through the Lens of Hubness) |
| 7 Recommendations and limits | 0.5 | The four recommendations; three families, one index library, shallow and GAN generators only |

The WGAN-GP material in `paper/writeup.tex` shrinks to one paragraph in Setup, because the generators are test subjects.

## Constraints

- Every number, table and figure is built from committed JSON by a script, following `paper/build_figures.py`: results from branches not on main are copied into `paper/sources/<branch>/` with their commit SHA in `paper/sources/PROVENANCE.txt`. Each number is MEASURED with its source file, or labelled ESTIMATE.
- IVF Gini differs between tig-adi and the laptop (GloVe real 0.6000 against 0.5807), so we compare IVF Gini only within one machine and say so in Setup.
- Prose follows the "Writing style" and "Explaining technical work" sections of the owner's global instructions: "we" with active verbs, the reasoning written out step by step, no metaphors.
- Citations follow the corrected entries in the 2026-12-21 crawl: HCBGen as PVLDB 19(10), Hephaestus as KDD '25 with its DOI, cuVS as the VecDB @ VLDB 2026 paper.

## Approaches considered

- **A, organised around the three validation questions (picked by the owner on 2026-12-24).** The contribution is the protocol and its findings, which suits a workshop, and the E&A version extends it by adding rows and families.
- **B, organised around the generators**, as a leaderboard of gate and cost per family. It is easier to read, but it assumes the gate is valid, which is the thing under test, and it puts our mixed generator results at the centre.
- **C, a cautionary paper** headed "hardness statistics are not enough". It is sharper but narrower, it discards the positive ranking-transfer result, and without a tested alternative it reads as a critique. A borrows C's headline for the introduction.

## Decided, and left to the builder

Decided by the owner: the workshop first, expand later; approach A; scout_kv out.

My calls, open to correction: E1 is required and VB-MFA and real cuVS are deferred; the MPPCA baseline is described as cuVS-style and not as cuVS; six pages is the planning target.

Left to the builder: the venue template, which waits for the 2027 calls (draft in a neutral article class and port); figure design; where the new draft lives (my suggestion: `paper/workshop/` beside the long `writeup.tex`, sharing `refs.bib` and the build script); and the order of E1–E3, which can run in parallel.
