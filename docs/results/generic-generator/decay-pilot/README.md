# Decay pilot: arm T on SIFT, seeds 42 and 1, cosine decay of the generator's learning rate

Job `wgan-synthetic-20261228T093813Z-ed87f2` on tig-gpu-vast at commit `8fb3d3d`. The question, the
rule fixed before the run and the result are in the spec's section "Pilot: decaying the generator's
learning rate" (`docs/ai/specs/2026-12-20-generic-generator-design.md`).

- `t_sift_s42/`: the run's record. `SHA256SUMS` also lists the checkpoints and samples, which are not
  committed.
- `t_sift_s42/gate-averaged/`: the last step and real SIFT measured again on the laptop with
  `eda_report --ivf-seeds 20`. The run's verdict is the one in `gate/`.
- `ivf_gini_clustering_seeds.json`: IVF Gini of four fixed sets of 20,000 rows, clustered with
  k-means seeds 0 to 19, and with seed 42, the one the gate uses.
- `t_sift_s1/`: the same for seed 1, job `wgan-synthetic-20261228T155300Z-e7c215` at commit `87f3755`.
  Its verdict is the one in `gate-averaged/`, by the rule fixed before the run; `gate/` holds the
  single clustering.
