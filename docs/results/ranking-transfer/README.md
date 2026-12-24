# Do the gate statistics rank corpora as index cost does?

The gate admits a synthetic corpus when four statistics (LID median, relative
contrast median, hubness skew, IVF Gini) fall inside bands around real. The gate
is meant to stand in for search difficulty, so we measured search difficulty
directly and compared. For each corpus we built an IVF-Flat index (nlist 256)
and an HNSW-Flat index (M 32, efConstruction 200) on 20,000 base rows and counted
the work needed to reach recall@10 of 0.90 and 0.95 on 1,000 held-out queries:
the fraction of the base IVF scans, and the distance computations HNSW makes per
query. We did this for ten disjoint real draws, every saved GAN sample, the
generic generator's arm C at two training seeds, and the shallow baselines (one Gaussian, 18 MPPCA
cells, three fits of a tier-2 twin following Herman), on SIFT, GloVe and
NYTimes. Design: `docs/ai/specs/2026-12-20-ranking-transfer-design.md`. This is
the final run for the workshop paper (spec
`docs/ai/specs/2026-12-24-evaluation-workshop-paper-design.md` on
`writeup-latex`): every corpus was measured again in one job per family at one
commit, and the paper quotes no other cost or gate number.

**On GloVe and NYTimes, LID and contrast rank corpora as cost does, and the gate
is too loose on cost.** Spearman rho between LID and HNSW work is 0.97 on GloVe
and 0.98 on NYTimes, with the expected sign; contrast gives -0.96 on both.
However, every corpus that passes the GloVe gate (all five v1 seeds, four MPPCA
cells and arm C's selected checkpoint at both seeds) needs more HNSW work than
any real draw, 6% to 29% more than the real mean at recall 0.90. On NYTimes no synthetic corpus
passes, but v3_best misses only the IVF Gini band, by 0.0016, and is 33% easier
than real on HNSW. **Hubness skew does not rise or fall with cost** on GloVe or
NYTimes (|rho| <= 0.07 against HNSW work). Rho tests a monotone relation, while
the gate uses distance from real in either direction, and on NYTimes the
corpora far from real hubness, above or below, are also far from real cost.
**On SIFT the gate passes match real cost on IVF but not on HNSW.** Four SIFT
corpora pass (arm C seed 42 at both checkpoints, v4 seed 42 best, v4 seed 43 at
step 100k). All four are inside the real IVF floor at recall 0.90, but the two
v4 corpora are 5% and 8% easier than real on HNSW, below every real draw.
**Arm C at seed 1 costs what seed 42 costs and fails the gate.** Both its
checkpoints are within 4.7% of the real mean on every cost, but their hubness
skew (2.30 and 2.35) is above the band (max 2.055), so the verdict on the one
generator whose passes match SIFT cost depends on its training seed. Across all
SIFT corpora LID ranks HNSW work only moderately (rho 0.48) and IVF work in the
opposite direction (rho -0.67). **Two of the ten real SIFT draws fail the
SIFT gate**, on IVF Gini. **The tier-2 twin fails every gate**, and it is 23% to
54% harder than real on HNSW in every family.

## Claim table

Every value is MEASURED on tig-adi (aarch64, 8 cores, no GPU) on 2026-12-24 by
gpuq CPU-lane jobs pinned to commit `0197485` (full SHA in each family's
`COMMIT`), with faiss single-threaded. The results were copied back by tar
stream into emptied family directories, and `sha256sum -c SHA256SUMS` reports
every file OK (107, 119 and 115 sums; each directory holds one more file, the
`SHA256SUMS` itself).

| claim | value | file | when (UTC) |
|---|---|---|---|
| SIFT job | `wgan-synthetic-20261224T091206Z-395b8a`, exit 0, 40 corpora (10 real draws, 30 synthetic) | `sift/` | 09:12-10:15 |
| GloVe job | `wgan-synthetic-20261224T101541Z-c02387`, exit 0, 46 corpora (10 + 36) | `glove/` | 10:15-10:52 |
| NYTimes job | `wgan-synthetic-20261224T091203Z-f4b071`, exit 0, 44 corpora (10 + 34) | `nytimes/` | 09:12-10:45 |
| run commit | `0197485ea7a4ef06eaaf9fc082114c1e2da1a178` in all three | `*/COMMIT` | 09:12-10:15 |
| corpora shared with the run at `21da654` | 38 (SIFT), 44 (GloVe), 44 (NYTimes), i.e. all of that run; every cost, gate statistic and verdict identical, with only `seconds`, `sample_seconds` and the job's worktree path in `gate_file` differing; NYTimes `analysis.json` is byte-identical | `*/costs.jsonl`, `*/corpora/`, `*/gate/`, `*/fits/` against git `aa388ac` | 10:58 |
| corpora shared with the 2026-12-20 run | 29 (SIFT), 39 (GloVe), 40 (NYTimes); every cost and every gate statistic bit-identical (checked against the `21da654` run, which is identical to this one) | `*/costs.jsonl`, `*/summary.json` against git `d98fe0d` | 05:30 |
| index cost per corpus | 23.6-28.4 s (SIFT), 27.1-35.9 s (GloVe), 25.9-70.3 s (NYTimes) | `*/costs.jsonl` `seconds` | 09:12-10:52 |
| every corpus reaches both recall targets | yes, on both indexes, in all three families | `*/analysis.json` `tau[*].unreached` | 10:15-10:52 |
| canonical real passes its own gate | pass on all three families | `*/gate/real.json` | 10:15-10:52 |
| real draws failing their gate | SIFT `real_d0` (IVF Gini 0.2680) and `real_d3` (0.2756), band min 0.2796; none on GloVe or NYTimes | `sift/gate/real_d0.json`, `real_d3.json` | 10:15 |
| real cost floor, recall 0.90, min-max over 10 draws | SIFT IVF 0.0429-0.0460, HNSW 354-379; GloVe IVF 0.177-0.206, HNSW 1475-1647; NYTimes IVF 0.525-0.559, HNSW 3510-3940 | `*/analysis.json` `real_floor` | 10:15-10:52 |
| Spearman, LID against HNSW work at 0.90 | SIFT 0.48, GloVe 0.97, NYTimes 0.98 | `*/analysis.json` `spearman` | 10:15-10:52 |
| Spearman, contrast against HNSW work at 0.90 | SIFT -0.48, GloVe -0.96, NYTimes -0.96 | same | same |
| Spearman, hubness skew against HNSW work at 0.90 | SIFT 0.26, GloVe 0.07, NYTimes 0.06 | same | same |
| Spearman, IVF Gini against HNSW work at 0.90 | SIFT 0.49, GloVe 0.80, NYTimes 0.80 | same | same |
| Spearman, LID against IVF work at 0.90 | SIFT -0.67, GloVe 0.74, NYTimes 0.95 | same | same |
| Kendall tau-b, D_gate against D_cost (IVF 0.90 / 0.95 / HNSW 0.90 / 0.95) | SIFT 0.70 / 0.69 / 0.26 / 0.25 (n 30); GloVe 0.37 / 0.33 / 0.76 / 0.77 (n 36); NYTimes 0.74 / 0.70 / 0.85 / 0.83 (n 34) | `*/analysis.json` `tau` | 10:15-10:52 |
| synthetic corpora passing the gate | SIFT 4 of 30 (arm C s42 best and last, v4 s42 best, v4 s43 step 100k); GloVe 11 of 36 (v1 s42-s46, MPPCA C1024 r32 s1-s2, C1024 r8 s0-s1, arm C s42 best and s1 best); NYTimes none of 34 | `*/analysis.json` `corpora[].verdict` | 10:15-10:52 |
| GloVe gate passes inside the HNSW 0.90 cost floor | 0 of 11 (all 11 harder than every real draw; +6% to +29% from the real mean; arm C s1 best is the closest, 1652 against a floor max of 1647) | `glove/analysis.json` `pass_vs_floor` | 10:52 |
| GloVe gate passes inside the IVF 0.90 cost floor | 3 of 11 (MPPCA C1024 r32 s1, s2, C1024 r8 s1) | same | 10:52 |
| SIFT gate passes inside the cost floor at 0.90 | IVF 4 of 4; HNSW 2 of 4 (arm C s42 best and last, +1% and +2%); v4 s42 best -5%, v4 s43 step 100k -8% | `sift/analysis.json` `pass_vs_floor`, `corpora` | 10:15 |
| SIFT v4 (4 corpora) | LID 16.21-16.41 (real 17.58-17.79), IVF 0.90 -4% to +1%, HNSW 0.90 -9% to -5%; s42 step 100k fails IVF Gini (0.2776) and hubness skew (1.736), s43 best fails IVF Gini (0.2694) and hubness skew (1.666) | `sift/analysis.json`, `sift/gate/v4_*.json` | 10:15 |
| arm C, seed 42 | SIFT best and last pass, within 2.3% of the real mean on both costs at both targets; GloVe best passes (HNSW +10%, IVF +15%), last fails hubness skew only (3.26, band min 3.463; HNSW -17%, IVF -9%); NYTimes best fails (LID 39.58, HNSW -36%, IVF -38%) | `*/analysis.json` `corpora` | 10:15-10:52 |
| arm C, seed 1 (SIFT and GloVe only) | SIFT best and last fail hubness skew only (2.349 and 2.301, band max 2.0549; seed 42 gives 1.995 and 1.987), and are within 0.3% to 4.7% of the real mean on both costs at both targets, inside the IVF floor at both targets and the HNSW floor at 0.90; GloVe best passes (HNSW +6%, IVF +14%), last fails hubness skew only (3.16; HNSW -25%, IVF -20%) | `sift/analysis.json`, `glove/analysis.json`, `*/gate/c_s1_*.json` | 10:15-10:52 |
| arm C, range over the two seeds | SIFT LID 17.36-17.41 and hubness skew 1.99-2.35 (real draws 1.854-2.011, band width 0.305); GloVe LID 35.78-35.98 (best) and 32.02-32.74 (last) | `*/analysis.json` `corpora` | 10:15-10:52 |
| tier-2 twin (3 fit seeds) | fails every gate. SIFT LID 22.93-23.00, HNSW +23% to +28%, IVF -9% to -3%; GloVe LID 40.52-40.60, HNSW +30% to +40%, IVF +16% to +21%; NYTimes LID 76.41-76.83, HNSW +52% to +54%, IVF +6% to +10% | same | same |
| GloVe v0 across 5 seeds | LID 16.5-22.0, HNSW 0.90 382-546 (-76% to -65% from real mean) | `glove/analysis.json` | 10:52 |
| GloVe v1 across 5 seeds | LID 36.0-38.6 (real 35.0-35.5), HNSW 0.90 1687-2013 (+8% to +29%), IVF 0.90 0.237-0.307 (+22% to +58%) | same | 10:52 |
| NYTimes v3_best | fails IVF Gini only (0.7586, band min 0.7602); LID 55.34 (real 55.69-56.28); HNSW 0.90 2517 (-33%), IVF 0.90 0.424 (-22%) | `nytimes/analysis.json`, `nytimes/gate/v3_best.json` | 10:45 |
| NYTimes v0 (4 checkpoints) and v0r (2) | HNSW 0.90 284-779 and 313-321 (-92% to -79%) | `nytimes/analysis.json` | 10:45 |
| NYTimes MPPCA (18 cells) | LID 69.0-78.4, HNSW 0.90 4793-6135 (+27% to +62%) | same | 10:45 |
| SIFT MPPCA (18 cells) | LID 20.0-25.7 (real 17.6-17.8), IVF 0.90 0.028-0.039 (-37% to -12%), HNSW 0.90 321-423 (-12% to +17%) | `sift/analysis.json` | 10:15 |
| SIFT MPPCA inside the HNSW 0.90 cost floor | 4 of 18 (C1024 r32 s0-s1, C256 r8 s1-s2), all failing the gate | `sift/analysis.json` `pass_vs_floor` | 10:15 |
| tau against HNSW work at 0.90, all four / without LID / without contrast / without hubness / without Gini / LID + contrast only | SIFT 0.26 / 0.24 / 0.24 / 0.38 / 0.26 / 0.37; GloVe 0.76 / 0.72 / 0.77 / 0.78 / 0.73 / 0.76; NYTimes 0.85 / 0.43 / 0.82 / 0.75 / 0.86 / 0.70 | `*/analysis.json` `tau_ablation` | 10:15-10:52 |
| tau against IVF work at 0.90, same subsets | SIFT 0.70 / 0.68 / 0.68 / 0.64 / 0.69 / 0.64; GloVe 0.37 / 0.35 / 0.37 / 0.39 / 0.34 / 0.36; NYTimes 0.74 / 0.48 / 0.72 / 0.60 / 0.69 / 0.52 | same | same |
| corpora failing one band only | hubness skew: SIFT arm C s1 best and last, GloVe MPPCA C1024 r32 s0, C1024 r8 s2, C256 r32 s1 and arm C s42 last and s1 last; IVF Gini: SIFT real_d0, real_d3, NYTimes v3_best | `*/gate/*.json` | 10:15-10:52 |

## Changed since 2026-12-20

Every corpus measured on both dates gives bit-identical statistics and costs
(see the claim table), so each change below comes from the corpora this run
adds: SIFT v4, arm C and the twin. We retract the 2026-12-20 values in this
table; the old values stay in git at `d98fe0d`.

| claim | 2026-12-20 | 2026-12-24, `0197485` |
|---|---|---|
| SIFT corpora | 19 synthetic, baselines only | 30 synthetic, with v4, arm C at two seeds and the twin |
| SIFT gate passes | none of 19 | 4 of 30 |
| "On SIFT the statistics do not predict IVF cost among the baselines" | the SIFT headline | superseded: the SIFT passes are inside the IVF floor; LID still ranks IVF work in the opposite direction across all SIFT corpora (rho -0.67, was -0.72) |
| Spearman, LID / contrast / hubness / IVF Gini against HNSW 0.90, SIFT | 0.30 / -0.25 / -0.05 / 0.34 | 0.48 / -0.48 / 0.26 / 0.49 |
| Spearman, LID / contrast / hubness against HNSW 0.90, GloVe | 0.96 / -0.95 / 0.10 | 0.97 / -0.96 / 0.07 |
| Spearman, LID / contrast / hubness against HNSW 0.90, NYTimes | 0.97 / -0.95 / 0.01 | 0.98 / -0.96 / 0.06 |
| tau, HNSW 0.90 (SIFT / GloVe / NYTimes) | 0.17 / 0.79 / 0.87 | 0.26 / 0.76 / 0.85 |
| tau, IVF 0.90 (SIFT / GloVe / NYTimes) | 0.63 / 0.46 / 0.76 | 0.70 / 0.37 / 0.74 |
| NYTimes tau against HNSW 0.90 without LID | 0.50 | 0.43 |
| NYTimes tau against HNSW 0.90 without hubness skew | 0.76 | 0.75 |
| GloVe gate passes | 9 of 29 | 11 of 36 (adds arm C s42 best and s1 best) |
| GloVe passes inside the HNSW / IVF 0.90 floor | 0 of 9 / 3 of 9 | 0 of 11 / 3 of 11 |

## Changed since the run at `21da654` (2026-12-24, 03:39-05:22 UTC)

That run had arm C at seed 42 only. This run adds arm C seed 1 on SIFT and
GloVe (four corpora) and changes nothing else: every corpus of that run gives
the same costs, statistics and verdicts here (see the claim table). Every
change below therefore comes from the four new corpora. We retract the
`21da654` values, which this README quoted at `aa388ac`.

| claim | at `21da654` | at `0197485` |
|---|---|---|
| synthetic corpora, SIFT / GloVe | 28 / 34 | 30 / 36 |
| GloVe gate passes | 10 of 34 | 11 of 36 |
| GloVe passes, HNSW 0.90 cost from the real mean | +8% to +29% | +6% to +29% |
| Spearman, LID / contrast / hubness / IVF Gini against HNSW 0.90, SIFT | 0.51 / -0.49 / 0.25 / 0.51 | 0.48 / -0.48 / 0.26 / 0.49 |
| Spearman, LID against IVF 0.90, SIFT | -0.66 | -0.67 |
| Spearman, hubness / IVF Gini against HNSW 0.90, GloVe | 0.05 / 0.79 | 0.07 / 0.80 |
| tau, IVF 0.90 / 0.95 / HNSW 0.90 / 0.95, SIFT | 0.66 / 0.67 / 0.23 / 0.20 | 0.70 / 0.69 / 0.26 / 0.25 |
| tau, IVF 0.90 / 0.95 / HNSW 0.90 / 0.95, GloVe | 0.42 / 0.38 / 0.78 / 0.79 | 0.37 / 0.33 / 0.76 / 0.77 |
| tau against HNSW 0.90 without hubness skew, SIFT / GloVe | 0.34 / 0.80 | 0.38 / 0.78 |
| tau against HNSW 0.90 without IVF Gini, GloVe | 0.75 | 0.73 |
| tau against IVF 0.90 without IVF Gini, GloVe | 0.39 | 0.34 |
| "the only corpora that pass a gate and sit inside every real cost floor" (arm C on SIFT) | arm C | arm C seed 42 only; seed 1 sits inside the IVF floor and the HNSW 0.90 floor but fails the gate |
| IVF Gini against cost, rho range on GloVe and NYTimes | 0.63 to 0.81 | 0.64 to 0.81 |

## What the results say

- **Mechanism, GloVe and NYTimes.** Corpora with a higher LID and a lower
  contrast need more work, on both indexes, with the sign the hardness
  literature predicts. On these two families the corpora span a wide range,
  from GAN v0 (far easier than real) to MPPCA, the twin and the Gaussian
  (harder), so the rank correlation is mostly set by that spread. Within the
  real draws alone the statistics move too little to say anything. IVF Gini
  also tracks cost (rho 0.64 to 0.81). Hubness skew does not: on GloVe the real
  draws alone span 3.77 to 5.09, and on NYTimes the most hubby corpus (v1_best,
  8.89) is 38% easier than real on HNSW. This agrees with the earlier finding
  that GloVe hubness skew is noise-dominated.
- **Passing the gate does not mean costing what real costs.** On GloVe, all
  eleven passing corpora sit above the top of the real HNSW floor. Their LID is
  0.6 to 3.4 above the real mean and their contrast 0.013 to 0.034 below it,
  both inside the band, and the HNSW cost follows those small offsets. The bands
  are wide (LID 31.6 to 38.6) compared with real's own spread (35.0 to 35.5), so
  a corpus can pass while its cost sits well outside real's redraw spread. On
  SIFT the same happens from below on HNSW: the two passing v4 corpora have LID
  16.36 to 16.41 against real 17.58 to 17.79, inside the band (from 16.10), and
  need 5% to 8% less HNSW work than the real mean, below the real floor. On
  NYTimes v3_best is the rung closest to real on the statistics (D_gate 1.56;
  next is MPPCA C1024 r32 s1 at 3.54), and it is 13% to 35% easier than real on every
  cost (IVF 0.95 -13%, IVF 0.90 -22%, HNSW 0.90 -33%, HNSW 0.95 -35%; corrected
  2026-12-24 from "22% to 35%", which the 2026-12-20 README also said). v3_best fails here only because this 20,000-row draw of its samples
  gives IVF Gini 0.7586, under the band; the gate notes record 0.7704 for the
  draw the band was set against. So with a different draw v3_best would pass
  while being a third easier than real on HNSW.
- **Where a pass does match cost.** Arm C's two SIFT corpora at seed 42 pass
  and are within 2.3% of the real mean on both indexes at both targets, inside
  both floors. They are the only corpora in this run that pass a gate and sit
  inside every real cost floor at recall 0.90. SIFT v4 passes and matches IVF
  but not HNSW. So a pass and a cost match can coincide, but the gate does not
  separate the corpora that match from the ones that do not.
- **The same generator at another seed fails.** Arm C at seed 1 on SIFT has
  the LID (17.36 against 17.41) and contrast of seed 42 and costs about the same
  (0.3% to 4.7% from the real mean, inside the IVF floor at both targets and the
  HNSW floor at 0.90). However, its hubness skew is 2.30 to 2.35 against 1.99
  at seed 42, above the band's 2.055, so both its checkpoints fail. The two
  seeds differ in hubness skew by more than the band is wide (0.305) and by about
  twice the spread of the ten real draws (1.854 to 2.011). So on SIFT the
  training seed alone decides whether arm C passes, through hubness skew, while
  the two seeds' costs differ by at most 5 percentage points. On GloVe both seeds behave alike:
  the selected checkpoint passes and the last one fails hubness skew only.
- **Failing the gate while costing the same** happens for MPPCA, for arm C on
  GloVe and on SIFT at seed 1, for two SIFT v4 corpora and for one twin cell.
  At 0.90: six GloVe MPPCA cells and arm C s42 last on IVF, SIFT arm C s1 best
  and last on both indexes, and four SIFT MPPCA cells on HNSW. At 0.95: four
  GloVe MPPCA cells on IVF, nine NYTimes MPPCA cells and twin s2 on IVF, two
  SIFT MPPCA cells and arm C s1 last on HNSW, and SIFT arm C s1 best and last,
  v4 s42 step 100k and s43 best on IVF. IVF work saturates as it approaches a full scan (NYTimes
  real already scans 54% of the base on average at 0.90), so on NYTimes IVF separates corpora less than
  HNSW does.
- **The twin.** Herman's tier-2 recipe (k = 64, full covariance per cluster, 5%
  ridge) fails every gate, with LID above the band on all three families, and
  it is harder than real on HNSW everywhere (+23% to +54%). Its three fit seeds
  agree closely (LID within 0.5, HNSW within 10 percentage points), so the fit
  seed is not what moves it. On SIFT and NYTimes it is inside or near the IVF
  floor (SIFT -9% to -3%, NYTimes +6% to +10%) while far out on HNSW, the same
  split between the two indexes that SIFT MPPCA shows.
- **Ranking (tau).** On GloVe and NYTimes, distance from real on the statistics
  orders the synthetic corpora much as distance from real on HNSW work does
  (tau 0.76 to 0.85). The agreement with IVF work is weaker on GloVe (0.33 to
  0.37), because three of the four passing MPPCA cells sit inside the IVF floor
  while v1, closer on the statistics, does not. On SIFT the order holds for IVF
  work (0.70) and hardly for HNSW work (0.26).
- **Which statistics the ranking needs.** We rebuilt D_gate with each statistic
  left out in turn and recomputed tau (`tau_ablation`). LID matters most on
  NYTimes: without it, tau against HNSW work at 0.90 falls from 0.85 to 0.43.
  Hubness skew does not rise or fall with cost, but leaving it out lowers that
  tau on NYTimes from 0.85 to 0.75, because the corpora far from real hubness
  in either direction are far from real cost. On GloVe and SIFT it does the
  opposite: without it tau against HNSW work rises from 0.76 to 0.78 on GloVe
  and from 0.26 to 0.38 on SIFT. On GloVe it is the only failing band for three
  MPPCA cells (hubness 3.10 to 3.41, under the band's 3.46) that are 11% to 21%
  harder than real on HNSW, inside the 6% to 29% of the corpora that pass, and
  for arm C's last checkpoint at both seeds, which is 17% and 25% easier. On
  SIFT it is the only failing band for arm C at seed 1, which is within 4.7% of
  real on every cost. IVF Gini helps on GloVe (0.73 without it, and 0.34
  against 0.37 on IVF work) and changes tau against HNSW work by at most 0.01 on
  SIFT and NYTimes. It is the only failing band
  for the two rejected real SIFT draws and for NYTimes v3_best.
  So all four statistics carry some of the ranking. The verdicts that disagree
  with cost have three sources: a band about as wide as real's own spread and
  centred off this run's real mean (SIFT IVF Gini), bands much wider than it (GloVe LID and contrast, SIFT LID), and a
  statistic whose distance from real does not track cost on that family (GloVe
  and SIFT hubness skew).
- **Rung order.** On GloVe the order is the same on the statistics and on cost
  at every seed: all five v0 seeds are far easier than real, and all five v1
  seeds are slightly harder; the seed spreads do not overlap. On NYTimes the
  two orders agree at the ends and swap neighbours in the middle. By D_gate
  among the GAN rungs, closest first: v3_best (1.56), v1_step30k (5.82),
  v1_best (5.84), v3_step30k (11.24), v0_best (15.39), the other v0 and v0r
  checkpoints (19.0 to 24.2), and v1_step100k (127), the collapsed endpoint with
  contrast 15.4. By HNSW work at 0.90: v3_best (-33%), v1_best (-38%),
  v1_step30k (-72%), v0_best (-79%), v3_step30k (-82%), the other v0 and v0r
  checkpoints (-89% to -92%), and v1_step100k (-96%). So the statistics tie
  v1_step30k with v1_best while cost puts v1_best much closer, and they put
  v3_step30k ahead of v0_best while cost does the reverse. On SIFT the four v4
  corpora sit within 0.2 of each other on LID and within 4 percentage points on
  HNSW work, so the two seeds give the same answer. Arm C's two SIFT seeds also
  agree on LID (within 0.05) and on cost (within 5 percentage points), but not on
  hubness skew, as above.
- **SIFT baselines.** Among the shallow baselines, LID and IVF work move in
  opposite directions: MPPCA has a higher LID than real but IVF needs less work.
  The MPPCA cells also have a higher IVF Gini (0.30 to 0.47 against 0.27 to
  0.32), so k-means finds more lopsided cells on them. A likely reading is that
  MPPCA's per-cluster generation produces cells that IVF can separate with few
  probes even though each neighbourhood looks higher-dimensional (ESTIMATE,
  unverified: we did not measure probe counts per cell). HNSW work on MPPCA
  spans real's floor (-12% to +17%). The Gaussian is twice as hard as real on
  both indexes and is far out on every statistic.
- **The SIFT IVF Gini band rejects real.** Real IVF Gini over these ten draws is
  0.268 to 0.317 (mean 0.2952), and the band is 0.2796 to 0.3283, so two real
  draws fail. The band is slightly wider than this spread (0.0487 against
  0.0485); the draws fail because the band is centred on 0.3039, the mean of a
  different set of ten draws (0.2866 to 0.3180, `gates/sift.yaml`) measured in
  August 2026 on another machine. We have not separated the draw from the
  machine. (Corrected 2026-12-24: an earlier version of this README, and the
  workshop spec, called the band "narrower than real's own spread".) The two failing draws are
  within 3.1% of the real mean on every cost, so the failure says nothing about
  search difficulty. SIFT v4 s42 step 100k passed all four bands when measured
  on tig-gpu-vast on 2026-12-21 and fails IVF Gini (0.2776) and hubness skew
  (1.736) here. That measurement used another machine and another 20,000-row
  draw of the samples, and we have not separated the two causes.

## Notes on the runs

- The NYTimes and SIFT jobs ran together; GloVe was submitted when SIFT ended,
  so no more than two of our jobs shared the box. The per-corpus `seconds`
  include that contention. The costs themselves are work counts and do not
  depend on timing.
- Every row is L2-normalised before both the statistics and the indexes,
  including SIFT, because `eda_report` defaults to `--preprocess l2`.
- k-means differs between machines, so IVF Gini and IVF work measured on the
  laptop or a GPU box are not comparable with these numbers
  (`docs/results/shallow-baselines/`).
- Arm C enters at seeds 42 and 1 on SIFT and GloVe, and at seed 42 only on
  NYTimes, where seed 1 was not trained. Its NYTimes best and last samples at
  seed 42 are byte-identical (the selected checkpoint is the last), so NYTimes
  has one arm C corpus. The seed-1 samples come from tig-gpu-vast jobs
  `wgan-synthetic-20261224T022512Z-523d92` (SIFT) and `wgan-synthetic-20261224T022514Z-e48415`
  (GloVe). Every arm C sample was copied off the GPU box through the laptop and
  checked against `scripts/ranking_transfer_samples.sha256` on tig-adi.

## Not measured

- Arm C on NYTimes at a second seed, arm C at more than two seeds, and SIFT
  GAN rungs other than v4.
- Herman's 2% check of the twin against his cluster panel, which we do not
  compute.
- Any significance test. With 30 to 36 synthetic corpora per family the
  correlations are descriptive, as the design says.
- Index types other than IVF-Flat and HNSW-Flat, other nlist or M values, or
  recall targets other than 0.90 and 0.95.
