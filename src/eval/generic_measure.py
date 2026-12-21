"""Sample a finished run with its EMA weights and measure how much of the
sample copies training rows.

Spec: docs/ai/specs/2026-12-20-generic-generator-design.md, "Measurement".

    python -m src.eval.generic_measure --run-dir runs/generic/tt_glove_s42

Two checkpoints are sampled, both with the generator's EMA weights:

- `best_generator.pt`, the one `select_on: gate` chose. With EMA enabled the
  trainer saves it from inside the EMA swap, so its stored weights are the
  EMA ones already.
- `checkpoint_step_<num_gen_steps>.pt`, the last step. It stores the live
  weights and the EMA shadow beside them, and `src.sample.generate` loads
  the live ones. Here the shadow is loaded instead, with the trainer's bias
  correction, so the two samples differ in the step and in nothing else.

The copy share is the share of sample rows that lie within
`DEFAULT_DISTANCE_FLOOR` of a training row, in L2 between unit-norm rows.
The gate compares statistics, and a generator that returned training rows
would pass it, so this is measured beside it. The same share is computed
for the holdout rows, because a corpus with exact duplicates (NYTimes)
puts real held-out rows on training rows too. A sample is flagged when its
share is above 1% and above twice the holdout's.

Writes `synthetic_best.npy`, `synthetic_last.npy` and `copy_share.json`
into the run directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import nn

from src.data.dataset import PreprocessConfig, build_training_data
from src.device import resolve_device
from src.models.critic import DEFAULT_DISTANCE_FLOOR
from src.models.generator import build_generator
from src.train.train_wgan_gp import (
    load_ema_into_model,
    output_normalize,
    sample_generator,
)

# A sample is flagged when its copy share is above both of these.
FLAG_MIN_SHARE = 0.01
FLAG_HOLDOUT_FACTOR = 2.0


def load_generator(
    config: dict[str, Any], checkpoint: Path, weights: str, device: torch.device
) -> tuple[nn.Module, dict[str, Any]]:
    """Build the run's generator and load one checkpoint into it.

    `weights="stored"` keeps `generator_state_dict` as saved. `weights="ema"`
    then overwrites it with the bias-corrected EMA shadow, and raises when
    the checkpoint has none, so live weights are never measured by mistake.
    Returns the generator in eval mode and what was loaded.
    """
    if weights not in ("stored", "ema"):
        raise ValueError(f"weights must be 'stored' or 'ema', got {weights!r}")
    generator = build_generator(
        config["model"], output_dim=int(config["data"]["descriptor_dim"])
    ).to(device)
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    generator.load_state_dict(ckpt["generator_state_dict"])
    stored = str(ckpt.get("generator_weights", "live"))
    if weights == "ema":
        shadow = ckpt.get("ema_params") or {}
        if not shadow:
            raise ValueError(
                f"{checkpoint} carries no EMA shadow; this measurement is defined "
                "on EMA weights and will not fall back to the live ones"
            )
        load_ema_into_model(
            {name: value.to(device) for name, value in shadow.items()},
            generator,
            decay=float(config["training"].get("ema_decay", 0.0)),
            ema_step=int(ckpt.get("ema_step", 0)),
        )
    generator.eval()
    info = {
        "step": int(ckpt["step"]),
        "stored_weights": stored,
        "weights": "ema" if weights == "ema" else stored,
    }
    return generator, info


def nearest_distance(
    queries: np.ndarray,
    base: np.ndarray,
    device: torch.device,
    query_chunk: int = 1024,
    base_chunk: int = 131072,
) -> np.ndarray:
    """L2 distance from each query row to its nearest row of `base`.

    Exact, by expanded squares over blocks of `query_chunk` x `base_chunk`
    rows, with a running minimum per query. The squared distance is clamped
    at zero before the root: for an exact copy the expansion returns a value
    within float32 rounding of zero, on either side.
    """
    if base.shape[0] == 0:
        raise ValueError("nearest_distance needs at least one base row")
    q_all = torch.from_numpy(np.ascontiguousarray(queries, dtype=np.float32))
    b_all = torch.from_numpy(np.ascontiguousarray(base, dtype=np.float32))
    best = torch.full((q_all.shape[0],), float("inf"))
    for b0 in range(0, b_all.shape[0], base_chunk):
        b = b_all[b0 : b0 + base_chunk].to(device)
        b_sq = (b * b).sum(dim=1)
        for q0 in range(0, q_all.shape[0], query_chunk):
            q = q_all[q0 : q0 + query_chunk].to(device)
            d2 = (q * q).sum(dim=1, keepdim=True) + b_sq[None, :] - 2.0 * (q @ b.T)
            block_min = d2.min(dim=1).values.cpu()
            best[q0 : q0 + query_chunk] = torch.minimum(
                best[q0 : q0 + query_chunk], block_min
            )
    return best.clamp_min(0.0).sqrt().numpy()


def copy_share(
    distances: np.ndarray, threshold: float = DEFAULT_DISTANCE_FLOOR
) -> float:
    """Share of rows whose nearest training row is within `threshold`."""
    return float(np.mean(distances <= threshold))


def copy_flag(sample_share: float, holdout_share: float) -> bool:
    """Whether a sample copies training rows more than real held-out rows do."""
    return (
        sample_share > FLAG_MIN_SHARE
        and sample_share > FLAG_HOLDOUT_FACTOR * holdout_share
    )


def load_split(config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """The run's training and holdout rows, as the trainer split them.

    The same call as in `train_wgan_gp.train` for an unflagged run; the
    split is a function of the config and its seed.
    """
    data_cfg = config["data"]
    preprocess_cfg = PreprocessConfig(
        **data_cfg["preprocess"], metric=data_cfg.get("metric", "l2")
    )
    x_train, x_holdout, _ = build_training_data(
        descriptor_path=data_cfg["real_path"],
        file_format=data_cfg["format"],
        descriptor_dim=int(data_cfg["descriptor_dim"]),
        holdout_fraction=float(data_cfg["holdout_fraction"]),
        preprocess_cfg=preprocess_cfg,
        seed=int(config["seed"]),
        synthetic_if_missing=bool(data_cfg["synthetic_if_missing"]),
        synthetic_num_vectors=int(data_cfg["synthetic_num_vectors"]),
    )
    return x_train, x_holdout


def measure(run_dir: Path, num_samples: int, seed: int) -> dict[str, Any]:
    """Sample both checkpoints, write the samples and the copy-share report."""
    with (run_dir / "run_config.yaml").open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    unit_rows = bool(config["data"]["preprocess"].get("l2_normalize"))
    if not unit_rows or not output_normalize(config["model"]):
        raise ValueError(
            "the copy share is defined between unit-norm rows: it needs "
            "data.preprocess.l2_normalize and model.output_normalize both true"
        )
    steps = int(config["training"]["num_gen_steps"])
    last_path = run_dir / f"checkpoint_step_{steps}.pt"
    if not last_path.exists():
        raise FileNotFoundError(
            f"{last_path} is missing; the last step is only saved when "
            "training.save_every divides training.num_gen_steps"
        )
    device = resolve_device(config["device"])
    best, best_info = load_generator(
        config, run_dir / "best_generator.pt", "stored", device
    )
    if best_info["stored_weights"] != "ema":
        raise ValueError(
            f"{run_dir / 'best_generator.pt'} holds "
            f"{best_info['stored_weights']!r} weights; this measurement is "
            "defined on EMA weights (training.ema_decay must be set)"
        )
    last, last_info = load_generator(config, last_path, "ema", device)

    x_train, x_holdout = load_split(config)
    holdout_share = copy_share(nearest_distance(x_holdout, x_train, device))
    report: dict[str, Any] = {
        "threshold": DEFAULT_DISTANCE_FLOOR,
        "train_rows": int(x_train.shape[0]),
        "holdout_rows": int(x_holdout.shape[0]),
        "holdout_share": holdout_share,
        "num_samples": int(num_samples),
        "seed": int(seed),
    }
    latent_dim = int(config["model"]["latent_dim"])
    for label, generator, info in (
        ("best", best, best_info),
        ("last", last, last_info),
    ):
        # The same seed for both, so the two samples come from the same latents.
        torch.manual_seed(seed)
        sample = sample_generator(
            generator=generator,
            num_samples=num_samples,
            latent_dim=latent_dim,
            batch_size=4096,
            device=device,
            normalize=True,
        ).astype(np.float32, copy=False)
        np.save(run_dir / f"synthetic_{label}.npy", sample)
        share = copy_share(nearest_distance(sample, x_train, device))
        report[label] = {
            "share": share,
            "flagged": copy_flag(share, holdout_share),
            "step": info["step"],
            "weights": info["weights"],
        }
    (run_dir / "copy_share.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--num-samples", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    report = measure(Path(args.run_dir), args.num_samples, args.seed)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
