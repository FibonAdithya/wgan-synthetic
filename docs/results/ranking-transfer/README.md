# Do the gate statistics rank corpora as index cost does?

The gate admits a synthetic corpus when four statistics (LID median, relative
contrast median, hubness skew, IVF Gini) fall inside bands around real. The gate
is meant to stand in for search difficulty, so we measured search difficulty
directly and compared. For each corpus we built an IVF-Flat index (nlist 256)
and an HNSW-Flat index (M 32, efConstruction 200) on 20,000 base rows and counted
the work needed to reach recall@10 of 0.90 and 0.95 on 1,000 held-out queries:
the fraction of the base IVF scans, and the distance computations HNSW makes per
query. We did this for ten disjoint real draws, every saved GAN sample, and the
shallow baselines (one Gaussian, 18 MPPCA cells), on SIFT, GloVe and NYTimes.
Design: `docs/ai/specs/2026-12-20-ranking-transfer-design.md`.

**On GloVe and NYTimes, LID and contrast rank corpora as cost does, and the gate
is too loose on cost.** Spearman rho between LID and HNSW work is 0.96 on GloVe
and 0.97 on NYTimes, with the expected sign; contrast gives -0.95 on both.
However, every corpus that passes the GloVe gate (all five v1 seeds and four
MPPCA cells) needs more HNSW work than any real draw, 8% to 29% more than the
real mean at recall 0.90. On NYTimes no synthetic corpus passes, but v3_best
misses only the IVF Gini band, by 0.0016, and is 33% easier than real on HNSW.
**Hubness skew does not rise or fall with cost** on GloVe or NYTimes
(|rho| <= 0.10 against HNSW work). (Corrected 2026-12-20: the first version
said hubness skew "carries no information about cost". That was too strong.
Rho tests a monotone relation, while the gate uses distance from real in
either direction, and on NYTimes the corpora far from real hubness, above or
below, are also far from real cost.) **On SIFT the statistics do not predict IVF
cost among the baselines:** MPPCA has a higher LID than real, which predicts a
harder search, yet IVF needs 12% to 37% less work on it. **Two of the ten real
SIFT draws fail the SIFT gate**, on IVF Gini.

Figures and the full tables: `report.html`, built by
`PYTHONPATH=. python docs/results/ranking-transfer/make_report.py`, which reads
only `<family>/analysis.json`.

## Claim table

Every value is MEASURED on tig-adi (aarch64, 8 cores, no GPU) on 2026-12-20 by
gpuq CPU-lane jobs pinned to commit `b0bcb82`, with faiss 1.15.1 single-threaded.
The results were copied back by tar stream and match the `SHA256SUMS` written on
the box (81, 101 and 103 files; `sha256sum -c` reports no failure on either end).

| claim | value | file | when (UTC) |
|---|---|---|---|
| SIFT job | `wgan-synthetic-20261220T113327Z-566e3f`, exit 0, 29 corpora | `sift/` | 11:54-12:59 |
| GloVe job | `wgan-synthetic-20261220T113328Z-c07056`, exit 0, 39 corpora | `glove/` | 12:06-13:04 |
| NYTimes job | `wgan-synthetic-20261220T113329Z-17236d`, exit 0, 40 corpora | `nytimes/` | 12:28-13:47 |
| smoke jobs (2 real draws, Gaussian, MPPCA C64 r8 s0, all GAN samples) | `...113323Z-e03dda`, `...113324Z-7070d0`, `...113326Z-2c23e7`, all exit 0; not copied back | box only | 11:37-12:06 |
| index cost per corpus | 26.0-40.2 s (SIFT), 27.6-63.2 s (GloVe), 25.6-62.6 s (NYTimes) | `*/costs.jsonl` `seconds` | 11:54-13:47 |
| every corpus reaches both recall targets | yes, on both indexes, in all three families | `*/analysis.json` `tau[*].unreached` | 12:59-13:47 |
| canonical real passes its own gate | pass on all three families | `*/gate/real.json` | 12:59-13:47 |
| real draws failing their gate | SIFT `real_d0` (IVF Gini 0.2680) and `real_d3` (0.2756), band min 0.2796; none on GloVe or NYTimes | `sift/gate/real_d0.json`, `real_d3.json` | 12:59 |
| real cost floor, recall 0.90, min-max over 10 draws | SIFT IVF 0.0429-0.0460, HNSW 354-379; GloVe IVF 0.177-0.206, HNSW 1475-1647; NYTimes IVF 0.525-0.559, HNSW 3510-3940 | `*/analysis.json` `real_floor` | 12:59-13:47 |
| Spearman, LID against HNSW work at 0.90 | SIFT 0.30, GloVe 0.96, NYTimes 0.97 | `*/analysis.json` `spearman` | 12:59-13:47 |
| Spearman, contrast against HNSW work at 0.90 | SIFT -0.25, GloVe -0.95, NYTimes -0.95 | same | same |
| Spearman, hubness skew against HNSW work at 0.90 | SIFT -0.05, GloVe 0.10, NYTimes 0.01 | same | same |
| Spearman, IVF Gini against HNSW work at 0.90 | SIFT 0.34, GloVe 0.78, NYTimes 0.80 | same | same |
| Spearman, LID against IVF work at 0.90 | SIFT -0.72, GloVe 0.74, NYTimes 0.95 | same | same |
| Kendall tau-b, D_gate against D_cost (IVF 0.90 / 0.95 / HNSW 0.90 / 0.95) | SIFT 0.63 / 0.67 / 0.17 / 0.17 (n 19); GloVe 0.46 / 0.39 / 0.79 / 0.79 (n 29); NYTimes 0.76 / 0.72 / 0.87 / 0.83 (n 30) | `*/analysis.json` `tau` | 12:59-13:47 |
| synthetic corpora passing the gate | SIFT none of 19; GloVe v1 s42-s46 and MPPCA C1024 r32 s1-s2, C1024 r8 s0-s1 (9 of 29); NYTimes none of 30 | `*/analysis.json` `corpora[].verdict` | 12:59-13:47 |
| GloVe gate passes inside the HNSW 0.90 cost floor | 0 of 9 (all 9 harder than every real draw) | `glove/analysis.json` `pass_vs_floor` | 13:04 |
| GloVe gate passes inside the IVF 0.90 cost floor | 3 of 9 (MPPCA C1024 r32 s1, s2, C1024 r8 s1) | same | 13:04 |
| GloVe v0 across 5 seeds | LID 16.5-22.0, HNSW 0.90 382-546 (-76% to -65% from real mean) | `glove/analysis.json` | 13:04 |
| GloVe v1 across 5 seeds | LID 36.0-38.6 (real 35.0-35.5), HNSW 0.90 1687-2013 (+8% to +29%), IVF 0.90 0.237-0.307 (+22% to +58%) | same | 13:04 |
| NYTimes v3_best | fails IVF Gini only (0.7586, band min 0.7602); LID 55.34 (real 55.69-56.28); HNSW 0.90 2517 (-33%), IVF 0.90 0.424 (-22%) | `nytimes/analysis.json`, `nytimes/gate/v3_best.json` | 13:47 |
| NYTimes v0 (4 checkpoints) and v0r (2) | HNSW 0.90 284-779 and 313-321 (-92% to -79%) | `nytimes/analysis.json` | 13:47 |
| NYTimes MPPCA (18 cells) | LID 69.0-78.4, HNSW 0.90 4793-6135 (+27% to +62%) | same | 13:47 |
| SIFT MPPCA (18 cells) | LID 20.0-25.7 (real 17.6-17.8), IVF 0.90 0.028-0.039 (-37% to -12%), HNSW 0.90 321-423 (-12% to +17%) | `sift/analysis.json` | 12:59 |
| SIFT MPPCA inside the HNSW 0.90 cost floor | 4 of 18 (C1024 r32 s0-s1, C256 r8 s1-s2), all failing the gate | `sift/analysis.json` `pass_vs_floor` | 12:59 |
| tau against HNSW work at 0.90, all four statistics / without LID / without hubness / without Gini / LID + contrast only | SIFT 0.17 / 0.15 / 0.33 / 0.16 / 0.25; GloVe 0.79 / 0.76 / 0.82 / 0.75 / 0.80; NYTimes 0.87 / 0.50 / 0.76 / 0.86 / 0.72 | `report.html`, subset table, from `tau_ablation` over `*/analysis.json` | 12:59-13:47 |
| tau against IVF work at 0.90, same subsets | SIFT 0.63 / 0.60 / 0.60 / 0.61 / 0.68; GloVe 0.46 / 0.44 / 0.49 / 0.39 / 0.44; NYTimes 0.76 / 0.50 / 0.60 / 0.72 / 0.58 | same | same |
| corpora failing one band only | hubness skew: GloVe MPPCA C1024 r32 s0, C1024 r8 s2, C256 r32 s1; IVF Gini: SIFT real_d0, real_d3, NYTimes v3_best | `*/gate/*.json` | 12:59-13:47 |

## What the results say

- **Mechanism, GloVe and NYTimes.** Corpora with a higher LID and a lower
  contrast need more work, on both indexes, with the sign the hardness
  literature predicts. On these two families the corpora span a wide range,
  from GAN v0 (far easier than real) to MPPCA and the Gaussian (harder), so the
  rank correlation is mostly set by that spread. Within the real draws alone the
  statistics move too little to say anything. IVF Gini also tracks cost
  (rho 0.62 to 0.81). Hubness skew does not: on GloVe the real draws alone span
  3.77 to 5.09, and on NYTimes the most hubby corpus (v1_best, 8.89) is 38%
  easier than real on HNSW. This agrees with the earlier finding that GloVe
  hubness skew is noise-dominated.
- **Passing the gate does not mean costing what real costs.** On GloVe, all nine
  passing corpora sit at or above the top of the real HNSW floor. Their LID is
  0.8 to 3.4 above the real mean and their contrast 0.014 to 0.034 below it, both inside the band, and
  the HNSW cost follows those small offsets. The bands are wide (LID 31.6 to
  38.6) compared with real's own spread (35.0 to 35.5), so a corpus can pass
  while its cost sits well outside real's redraw spread. On NYTimes the same
  happens from below: v3_best is the rung closest to real on the statistics
  (D_gate 1.56; next is v1_best at 5.84), and it is 22% to 35% easier than real
  on every cost. v3_best fails here only because this 20,000-row draw of its
  samples gives IVF Gini 0.7586, under the band; the gate notes record 0.7704
  for the draw the band was set against. So with a different draw v3_best would
  pass while being a third easier than real on HNSW.
- **Failing the gate while costing the same** happens only for MPPCA: six GloVe
  cells on IVF at 0.90, nine NYTimes cells on IVF at 0.95, and four SIFT cells
  on HNSW at 0.90. IVF work saturates as it approaches a full scan (NYTimes real
  already scans 53% at 0.90), so on NYTimes IVF separates corpora less than HNSW
  does.
- **Ranking (tau).** On GloVe and NYTimes, distance from real on the statistics
  orders the synthetic corpora much as distance from real on HNSW work does
  (tau 0.79 to 0.87). The agreement with IVF work is weaker on GloVe (0.39 to
  0.46), because three of the four passing MPPCA cells sit inside the IVF floor
  while v1, closer on the statistics, does not.
- **Which statistics the ranking needs.** We rebuilt D_gate with each statistic
  left out in turn and recomputed tau (`tau_ablation`). LID matters most on
  NYTimes: without it, tau against HNSW work at 0.90 falls from 0.87 to 0.50.
  Hubness skew does not rise or fall with cost, but leaving it out lowers that
  tau on NYTimes from 0.87 to 0.76, because the corpora far from real hubness
  in either direction are far from real cost. On GloVe it does the opposite:
  without it tau rises from 0.79 to 0.82, and it is the only failing band for
  three MPPCA cells (hubness 3.10 to 3.41, under the band's 3.46) that are 11%
  to 21% harder than real on HNSW, inside the 8% to 29% of the corpora that
  pass. IVF Gini helps on GloVe (0.75 without it, and 0.39 against
  0.46 on IVF work) and changes tau by at most 0.02 on SIFT and NYTimes. It is
  the only failing band for the two rejected real SIFT draws and for NYTimes
  v3_best. So all four statistics carry some of the ranking. The verdicts that
  disagree with cost have three sources: a band narrower than real's own
  spread (SIFT IVF Gini), bands much wider than it (GloVe LID and contrast),
  and a statistic whose distance from real does not track cost on that family
  (GloVe hubness skew, whose band is wider than real's spread).
- **Rung order.** On GloVe the order is the same on the statistics and on cost
  at every seed: all five v0 seeds are far easier than real, and all five v1
  seeds are slightly harder; the seed spreads do not overlap. On NYTimes the
  two orders agree at the ends and swap neighbours in the middle. By D_gate,
  closest first: v3_best (1.56), v1_step30k (5.82), v1_best (5.84), v3_step30k
  (11.24), v0_best (15.39), the other v0 and v0r checkpoints (19.0 to 24.2), and
  v1_step100k (127), the collapsed endpoint with contrast 15.4. By HNSW work at
  0.90: v3_best (-33%), v1_best (-38%), v1_step30k (-72%), v0_best (-79%),
  v3_step30k (-82%), the other v0 and v0r checkpoints (-89% to -92%), and
  v1_step100k (-96%). So the statistics tie v1_step30k with v1_best while cost
  puts v1_best much closer, and they put v3_step30k ahead of v0_best while cost
  does the reverse. Only v0 has a second run on NYTimes, and its retrain (v0r)
  lands among the v0 checkpoints on both orders.
- **SIFT.** We have no SIFT GAN samples, so only the baselines are compared, and
  every one of them fails the gate. Among them, LID and IVF work move in
  opposite directions (rho -0.72): MPPCA has a higher LID than real but IVF needs
  less work. The MPPCA cells also have a higher IVF Gini (0.30 to 0.47 against
  0.27 to 0.32), so k-means finds more lopsided cells on them. A likely reading
  is that MPPCA's per-cluster generation produces cells that IVF can separate
  with few probes even though each neighbourhood looks higher-dimensional
  (ESTIMATE, unverified: we did not measure probe counts per cell). HNSW work on
  MPPCA spans real's floor (-12% to +17%) and hardly follows the statistics
  (tau 0.17). The Gaussian is twice as hard as real on both indexes and is far
  out on every statistic, which is what puts the SIFT tau for IVF at 0.63 to
  0.67. Whether the statistics rank SIFT GAN rungs by cost cannot be read from
  this run.
- **The SIFT IVF Gini band rejects real.** Real IVF Gini over these ten draws is
  0.268 to 0.317, and the band starts at 0.2796, so two real draws fail. The band
  was set as real mean +/- 8% from a different set of ten draws (0.2866 to
  0.3180, `gates/sift.yaml`). The two failing draws are within 3.1% of the real
  mean on every cost, so the failure says nothing about search difficulty.

## Notes on the runs

- The four c3-autoresearch jobs that held every CPU slot when we submitted
  finished earlier than their timeouts allowed, so our jobs started from 11:37.
  The three full jobs overlapped with one another and with the smoke jobs, so
  the per-corpus `seconds` include contention. The costs themselves are work
  counts and do not depend on timing.
- Every row is L2-normalised before both the statistics and the indexes,
  including SIFT, because `eda_report` defaults to `--preprocess l2`.
- k-means differs between tig-adi and the laptop, so IVF Gini and IVF work
  measured on the laptop are not comparable with these numbers
  (`docs/results/shallow-baselines/`). A laptop smoke at a reduced grid was used
  only to check the pipeline and is not reported.

## Not measured

- SIFT GAN rungs: no SIFT GAN samples survive, so SIFT gets the baselines only
  (todo 7dcb5a tracks the retrain).
- Any significance test. With 29 to 40 corpora per family the correlations are
  descriptive, as the design says.
- Index types other than IVF-Flat and HNSW-Flat, other nlist or M values, or
  recall targets other than 0.90 and 0.95.
