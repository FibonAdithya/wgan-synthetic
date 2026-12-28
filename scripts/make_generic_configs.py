"""Generate the configs of the generic-generator test.

Spec: docs/ai/specs/2026-12-20-generic-generator-design.md. The test asks
whether one generator and one critic, with one training block, are admitted
by the gates of SIFT, GloVe and NYTimes. Three arms, each on the three
families:

    c    the existing MLP generator with the existing set critic (control)
    t    the transformer generator with the existing set critic
    tt   the transformer generator with the set-transformer critic

From c to t only the generator changes, and from t to tt only the critic, so
a difference between two arms has one cause. Between families an arm's
configs differ only in the `data` block, `output_dir` and
`model.output_nonneg`, which the trainer checks against the data.
`tests/test_generic_configs.py` machine-checks all of this, and that the
committed files are this script's output.

Each family's `data` block is read from its admitted rung's config, so the
corpus and its preprocessing are the ones the gate's bands were set on.

Each cell is its own file because `train_wgan_gp` takes only `--config`, and
because the queue checks out a pinned commit, so a cell that is not
committed cannot be run reproducibly.

Round 2 (`configs/generic-r2/`, approved 2026-12-24) is the same grid with one
more key, `training.gate_reference_path`: the trainer's `select_on: gate`
then aims at the statistics the family's gate reports for real, and not at
the holdout's, which on NYTimes lie above the gate's LID band. A round-2
config differs from its round-1 namesake in that key alone. The names are
the same, so the job script takes them with GENERIC_CONFIG_DIR and writes
them to their own GENERIC_KEEP_ROOT.

Round 3 (`configs/generic-r3/`, approved 2026-12-26) is round 2 for arms c and
t with a lower generator learning rate and a warmup, the recipe of the SIFT
pilot `configs/generic-pilots/t_sift_lr_s42.yaml`. A round-3 config differs
from its round-2 namesake in those two keys alone.

Round 4 (`configs/generic-r4/`, prepared 2026-12-28) is round 3 with the
generator's learning rate decayed to zero after the warmup, the change of the
SIFT pilot `configs/generic-decay-pilot/`. A round-4 config differs from its
round-3 namesake in that key alone.

    python scripts/make_generic_configs.py
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
OUT_DIR = CONFIG_DIR / "generic"
OUT_DIRS = {
    1: OUT_DIR,
    2: CONFIG_DIR / "generic-r2",
    3: CONFIG_DIR / "generic-r3",
    4: CONFIG_DIR / "generic-r4",
}
ROUNDS = (1, 2, 3, 4)

ARMS = ("c", "t", "tt")
FAMILIES = ("sift", "glove", "nytimes")
# Seed 42 runs for every cell; seed 1 only for a cell that passed at seed 42.
SEEDS = (42, 1)
PILOT_ARMS = ("t", "tt")
PILOT_FAMILY = "nytimes"
PILOT_SEED = 42
PILOT_STEPS = 3000
# Rounds 3 and 4 leave out arm tt: their pilots tested arm t only.
ROUND_ARMS = {1: ARMS, 2: ARMS, 3: ("c", "t"), 4: ("c", "t")}

# The admitted rung whose `data` block each family uses.
ADMITTED = {
    "sift": "sift/v4_sift1m.yaml",
    "glove": "glove/v1.yaml",
    "nytimes": "nytimes/v3.yaml",
}
# The admitted SIFT config names an absolute path on an earlier box; the job
# script links the hash-checked corpus to this one.
SIFT_REAL_PATH = "data/sift_1m.npy"

# Measured on the corpora on 2026-12-21: sift_1m.npy has no negative entry,
# glove_250k.npy and nytimes_250k.npy have them. The trainer refuses a value
# that contradicts the training rows, so these cannot drift from the data.
OUTPUT_NONNEG = {"sift": True, "glove": False, "nytimes": False}

MLP_GENERATOR = {
    "latent_dim": 128,
    "generator_hidden_dims": [512, 1024, 1024],
    "generator_type": "mlp",
}
TRANSFORMER_GENERATOR = {
    "latent_dim": 512,
    "generator_type": "transformer",
    "transformer_tokens": 16,
    "transformer_width": 256,
    "transformer_depth": 4,
    "transformer_heads": 4,
    "transformer_mlp_dim": 1024,
}
CRITIC_HEAD = {"critic_hidden_dims": [1024, 512, 256], "negative_slope": 0.2}
SET_CRITIC = {
    "critic_type": "neighbourhood_set",
    "critic_k": 20,
    "critic_edge_dim": 128,
    "critic_edge_pool": "max",
    "critic_distance_floor": 0.01,
}
SET_TRANSFORMER_CRITIC = {
    "critic_type": "set_transformer",
    "critic_width": 256,
    "critic_depth": 3,
    "critic_heads": 4,
    "critic_mlp_dim": 1024,
    # One mixing weight per batch in the gradient penalty. With one per row
    # this critic's scores ran away within 300 steps (see SetTransformerCritic);
    # the owner approved the change on 2026-12-21.
    "critic_gp_alpha": "batch",
}

# One block for every arm and family. No regularizer: the alphas are absent
# and default to zero.
TRAINING = {
    "batch_size": 512,
    "num_gen_steps": 100000,
    "n_critic": 3,
    "lr_g": 1.0e-4,
    "lr_d": 1.0e-4,
    "betas": [0.0, 0.9],
    "lambda_gp": 5.0,
    "ema_decay": 0.999,
    "num_workers": 0,
    "amp": False,
    "log_every": 250,
    "eval_every": 1000,
    "save_every": 5000,
    "select_on": "gate",
    "critic_gap_batches": 8,
}

# Round 3's change to the block above, for both of its arms.
ROUND_3_RECIPE = {"lr_g": 2.5e-5, "lr_g_warmup_steps": 2000}
# Round 4 keeps it and adds the decay.
ROUND_4_DECAY = {"lr_g_decay": "cosine"}

# The file each family's gate measures: REAL in scripts/generic_job.sh.
GATE_FILE = {
    "sift": "data/sift_1m.npy",
    "glove": "data/glove_250k.npy",
    "nytimes": "data/nytimes_250k_l2_clean.npy",
}

HEADER = (
    "# Generated by scripts/make_generic_configs.py; do not edit by hand.\n"
    "# Spec: docs/ai/specs/2026-12-20-generic-generator-design.md.\n"
)


def data_block(family: str) -> dict[str, Any]:
    path = CONFIG_DIR / ADMITTED[family]
    data = copy.deepcopy(yaml.safe_load(path.read_text(encoding="utf-8"))["data"])
    if family == "sift":
        data["real_path"] = SIFT_REAL_PATH
    return data


def model_block(arm: str, family: str) -> dict[str, Any]:
    if arm == "c":
        return {**MLP_GENERATOR, **CRITIC_HEAD, **SET_CRITIC}
    generator = {**TRANSFORMER_GENERATOR, "output_nonneg": OUTPUT_NONNEG[family]}
    critic = SET_CRITIC if arm == "t" else SET_TRANSFORMER_CRITIC
    return {**generator, **CRITIC_HEAD, **critic}


def cell(
    arm: str, family: str, seed: int, pilot: bool = False, round_no: int = 1
) -> tuple[str, dict]:
    name = f"{'pilot_' if pilot else ''}{arm}_{family}_s{seed}"
    training = copy.deepcopy(TRAINING)
    if pilot:
        training["num_gen_steps"] = PILOT_STEPS
    if round_no >= 2:
        training["gate_reference_path"] = GATE_FILE[family]
    if round_no >= 3:
        training.update(ROUND_3_RECIPE)
    if round_no >= 4:
        training.update(ROUND_4_DECAY)
    config = {
        "seed": seed,
        "device": "auto",
        "output_dir": f"runs/generic/{name}",
        "data": data_block(family),
        "model": copy.deepcopy(model_block(arm, family)),
        "training": training,
    }
    return name, config


def all_cells(round_no: int = 1) -> dict[str, dict]:
    cells = dict(
        cell(arm, family, seed, round_no=round_no)
        for seed in SEEDS
        for arm in ROUND_ARMS[round_no]
        for family in FAMILIES
    )
    cells.update(
        cell(arm, PILOT_FAMILY, PILOT_SEED, pilot=True, round_no=round_no)
        for arm in PILOT_ARMS
        if arm in ROUND_ARMS[round_no]
    )
    return cells


def render(config: dict[str, Any]) -> str:
    return HEADER + yaml.safe_dump(config, sort_keys=False)


def main() -> None:
    for round_no in ROUNDS:
        out_dir = OUT_DIRS[round_no]
        out_dir.mkdir(parents=True, exist_ok=True)
        for name, config in all_cells(round_no).items():
            (out_dir / f"{name}.yaml").write_text(render(config), encoding="utf-8")
            print(f"wrote configs/{out_dir.name}/{name}.yaml")


if __name__ == "__main__":
    main()
