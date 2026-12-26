"""Does the output ReLU explain why the transformer arms fail the SIFT gate?

The transformer arms (T, TT) end in a ReLU on SIFT and arm C does not, so on SIFT the
step from C to T changes the generator and the output map together. We separate the two
by sampling each arm's selected checkpoint (round 2, seed 42) and building samples that
change only the zeros:

- `<arm>_post`: the arm as the job samples it (ReLU, then unit norm).
- `<arm>_pre`: the same latents with the ReLU removed.
- `<arm>_shift`: the readout shifted so that the zero share equals real's, then ReLU.
- `c_best`, `c_relu`: arm C as sampled, and with a ReLU added.
- `real_draw`, `real_sparse`: 50,000 real rows, and the same rows with their smallest
  entries zeroed until the zero share equals arm TT's.

Then `src.eval.eda_report` measures all of them at the gate's locked conditions
(see run.sh). Samples are written to OUT and are not committed.

Usage (from the repo root, with the repo on PYTHONPATH):
    python docs/results/generic-generator/relu-probe/probe.py OUT RUNS REAL
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from src.eval.generic_measure import load_generator
from src.train.train_wgan_gp import sample_generator

OUT, RUNS, REAL = (Path(a) for a in sys.argv[1:4])
OUT.mkdir(parents=True, exist_ok=True)
N = 50000
DEVICE = torch.device("cpu")


def unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, 1e-12)).astype(np.float32)


def raw_sample(run: str) -> tuple[np.ndarray, int]:
    """The selected checkpoint's output before any ReLU and before unit norm."""
    cfg = yaml.safe_load((RUNS / run / "run_config.yaml").read_text())
    g, info = load_generator(cfg, RUNS / run / "best_generator.pt", "stored", DEVICE)
    if hasattr(g, "output_nonneg"):
        g.output_nonneg = False
    torch.manual_seed(42)
    x = sample_generator(g, N, int(cfg["model"]["latent_dim"]), 4096, DEVICE, normalize=False)
    return np.asarray(x, dtype=np.float32), int(info["step"])


def zero_profile(x: np.ndarray) -> dict:
    z = x == 0
    col = z.mean(0)
    return {
        "zero_fraction": float(z.mean()),
        "negative_fraction": float((x < 0).mean()),
        "coords_zero_gt_99pct": int((col > 0.99).sum()),
        "col_zero_frac_q10_q50_q90": [float(q) for q in np.quantile(col, [0.1, 0.5, 0.9])],
        "row_zero_count_q10_q50_q90": [float(q) for q in np.quantile(z.sum(1), [0.1, 0.5, 0.9])],
    }


real = np.load(REAL, mmap_mode="r")
rng = np.random.default_rng(7)
r = unit(np.asarray(real[np.sort(rng.choice(real.shape[0], N, replace=False))], dtype=np.float32))
real_zero = float((r == 0).mean())
np.save(OUT / "real_draw.npy", r)

report: dict = {"num_samples": N, "latent_seed": 42, "real_draw_seed": 7, "arms": {}}
samples = {"real_draw": r}
for arm in ("tt", "t"):
    pre, step = raw_sample(f"{arm}_sift_s42")
    shift = float(np.quantile(pre, real_zero))
    samples[f"{arm}_post"] = unit(np.maximum(pre, 0))
    samples[f"{arm}_pre"] = unit(pre)
    samples[f"{arm}_shift"] = unit(np.maximum(pre - shift, 0))
    report["arms"][arm] = {"step": step, "readout_shift": shift}

c_raw, c_step = raw_sample("c_sift_s42")
samples["c_best"] = unit(c_raw)
samples["c_relu"] = unit(np.maximum(c_raw, 0))
report["arms"]["c"] = {"step": c_step}

tt_zero = float((samples["tt_post"] == 0).mean())
samples["real_sparse"] = unit(np.where(r <= np.quantile(r, tt_zero), 0, r))

for name, x in samples.items():
    np.save(OUT / f"{name}.npy", x)
report["profiles"] = {name: zero_profile(x) for name, x in samples.items()}
report["corr_col_zero_real_vs"] = {
    arm: float(np.corrcoef((r == 0).mean(0), (samples[f"{arm}_post"] == 0).mean(0))[0, 1])
    for arm in ("tt", "t")
}
(OUT / "probe.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report, indent=2))
