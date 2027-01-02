"""The generic-generator test is only readable if its configs vary what they
claim to and nothing else.

Each run takes hours on one card. These checks are cheap and run before any
job is submitted. The expected sizes are written out here, from the spec
(docs/ai/specs/2026-12-20-generic-generator-design.md), and not imported
from the generating script: a wrong value in the script would otherwise
pass every comparison of one file against another.
"""

import importlib.util
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from src.models.critic import build_critic
from src.models.generator import build_generator

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
GENERIC_DIR = CONFIG_DIR / "generic"

ARMS = ("c", "t", "tt")
FAMILIES = ("sift", "glove", "nytimes")
SEEDS = (42, 1)
GRID = [
    f"{arm}_{family}_s{seed}" for seed in SEEDS for arm in ARMS for family in FAMILIES
]
PILOTS = ["pilot_t_nytimes_s42", "pilot_tt_nytimes_s42"]
ADMITTED = {
    "sift": "sift/v4_sift1m.yaml",
    "glove": "glove/v1.yaml",
    "nytimes": "nytimes/v3.yaml",
}
DIMS = {"sift": 128, "glove": 100, "nytimes": 256}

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
SET_CRITIC = {
    "critic_hidden_dims": [1024, 512, 256],
    "negative_slope": 0.2,
    "critic_type": "neighbourhood_set",
    "critic_k": 20,
    "critic_edge_dim": 128,
    "critic_edge_pool": "max",
    "critic_distance_floor": 0.01,
}
TRANSFORMER = {
    "latent_dim": 512,
    "generator_type": "transformer",
    "transformer_tokens": 16,
    "transformer_width": 256,
    "transformer_depth": 4,
    "transformer_heads": 4,
    "transformer_mlp_dim": 1024,
}
MODELS = {
    "c": {
        "latent_dim": 128,
        "generator_hidden_dims": [512, 1024, 1024],
        "generator_type": "mlp",
        **SET_CRITIC,
    },
    "t": {**TRANSFORMER, **SET_CRITIC},
    "tt": {
        **TRANSFORMER,
        "critic_hidden_dims": [1024, 512, 256],
        "negative_slope": 0.2,
        "critic_type": "set_transformer",
        "critic_width": 256,
        "critic_depth": 3,
        "critic_heads": 4,
        "critic_mlp_dim": 1024,
        "critic_gp_alpha": "batch",
    },
}
GENERATOR_KEYS = {
    "model.latent_dim",
    "model.generator_type",
    "model.generator_hidden_dims",
    "model.transformer_tokens",
    "model.transformer_width",
    "model.transformer_depth",
    "model.transformer_heads",
    "model.transformer_mlp_dim",
    "model.output_nonneg",
}
CRITIC_KEYS = {
    "model.critic_type",
    "model.critic_k",
    "model.critic_edge_dim",
    "model.critic_edge_pool",
    "model.critic_distance_floor",
    "model.critic_width",
    "model.critic_depth",
    "model.critic_heads",
    "model.critic_mlp_dim",
    "model.critic_gp_alpha",
}


def _script():
    spec = importlib.util.spec_from_file_location(
        "make_generic_configs", REPO_ROOT / "scripts" / "make_generic_configs.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load(name: str) -> dict[str, Any]:
    return yaml.safe_load((GENERIC_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in d.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flat.update(_flatten(value, path))
        else:
            flat[path] = value
    return flat


def _differing(a: dict[str, Any], b: dict[str, Any]) -> set[str]:
    fa, fb = _flatten(a), _flatten(b)
    return {
        k
        for k in fa.keys() | fb.keys()
        if fa.get(k, "<absent>") != fb.get(k, "<absent>")
    }


def _parts(name: str) -> tuple[str, str, int]:
    arm, family, seed = name.removeprefix("pilot_").split("_")
    return arm, family, int(seed.removeprefix("s"))


def test_committed_files_match_the_script():
    """Catches a hand edit, a missing cell and a stray file."""
    cells = _script().all_cells()
    assert sorted(cells) == sorted(GRID + PILOTS)
    on_disk = sorted(p.stem for p in GENERIC_DIR.iterdir())
    assert on_disk == sorted(cells)
    render = _script().render
    for name, config in cells.items():
        text = (GENERIC_DIR / f"{name}.yaml").read_text(encoding="utf-8")
        assert text == render(config), name


@pytest.mark.parametrize("name", GRID + PILOTS)
def test_name_seed_and_output_dir_agree(name):
    """Catches two cells writing to one directory, or a seed that is not the name's."""
    config = _load(name)
    assert config["seed"] == _parts(name)[2]
    assert config["output_dir"] == f"runs/generic/{name}"
    assert config["device"] == "auto"


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("seed", SEEDS)
def test_families_differ_only_in_data_output_and_nonneg(arm, seed):
    """Catches a model or training value chosen per family, which is what
    the design exists to remove."""
    base = _load(f"{arm}_sift_s{seed}")
    for family in ("glove", "nytimes"):
        diff = _differing(base, _load(f"{arm}_{family}_s{seed}"))
        outside = {
            k
            for k in diff
            if not k.startswith("data.")
            and k not in ("output_dir", "model.output_nonneg")
        }
        assert outside == set(), (arm, family, outside)
        assert "data.real_path" in diff


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("seed", SEEDS)
def test_c_to_t_changes_the_generator_only(family, seed):
    """Catches a critic or training change riding along with the generator."""
    diff = _differing(_load(f"c_{family}_s{seed}"), _load(f"t_{family}_s{seed}"))
    assert diff - GENERATOR_KEYS == {"output_dir"}
    assert "model.generator_type" in diff


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("seed", SEEDS)
def test_t_to_tt_changes_the_critic_only(family, seed):
    """Catches a generator or training change riding along with the critic."""
    diff = _differing(_load(f"t_{family}_s{seed}"), _load(f"tt_{family}_s{seed}"))
    assert diff - CRITIC_KEYS == {"output_dir"}
    assert "model.critic_type" in diff


@pytest.mark.parametrize("name", GRID)
def test_training_block_is_the_specified_one(name):
    """Catches a drifted value, and a regularizer: any alpha would be an
    extra key here."""
    assert _load(name)["training"] == TRAINING


@pytest.mark.parametrize("name", GRID + PILOTS)
def test_model_blocks_are_the_specified_ones(name):
    """Catches a wrong size in the script: 16 tokens, 4 generator blocks and
    3 critic blocks of width 256 are the spec's."""
    model = dict(_load(name)["model"])
    model.pop("output_nonneg", None)
    assert model == MODELS[_parts(name)[0]]


@pytest.mark.parametrize("name", GRID + PILOTS)
def test_output_nonneg_values(name):
    """Catches the ReLU switched on for a signed corpus, or left off SIFT.
    Measured on the corpora on 2026-12-21; the trainer checks it again."""
    arm, family, _ = _parts(name)
    model = _load(name)["model"]
    if arm == "c":
        assert "output_nonneg" not in model
    else:
        assert (
            model["output_nonneg"]
            is {"sift": True, "glove": False, "nytimes": False}[family]
        )


@pytest.mark.parametrize("name", GRID)
def test_last_step_checkpoint_will_exist(name):
    """Catches a measurement that fails after the run for want of its
    checkpoint: the last step is saved only when save_every divides the length."""
    training = _load(name)["training"]
    assert training["num_gen_steps"] % training["save_every"] == 0
    assert training["num_gen_steps"] % training["eval_every"] == 0


@pytest.mark.parametrize("family", FAMILIES)
def test_data_blocks_are_the_admitted_ones(family):
    """Catches a changed corpus or preprocessing: the bands were set on these."""
    admitted = yaml.safe_load((CONFIG_DIR / ADMITTED[family]).read_text())["data"]
    for arm in ARMS:
        for seed in SEEDS:
            data = _load(f"{arm}_{family}_s{seed}")["data"]
            if family == "sift":
                assert data["real_path"] == "data/sift_1m.npy"
                assert Path(admitted["real_path"]).name == "sift_1m.npy"
                data = dict(data, real_path=admitted["real_path"])
            assert data == admitted
            assert data["descriptor_dim"] == DIMS[family]
            assert data["preprocess"]["l2_normalize"] is True


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("family", FAMILIES)
def test_seed_1_differs_in_seed_and_output_only(arm, family):
    """Catches a second seed that is also a different model."""
    diff = _differing(_load(f"{arm}_{family}_s42"), _load(f"{arm}_{family}_s1"))
    assert diff == {"seed", "output_dir"}


@pytest.mark.parametrize("arm", ["t", "tt"])
def test_pilot_differs_in_steps_and_output_only(arm):
    """Catches a pilot that tests another model than the run it stands for."""
    pilot = _load(f"pilot_{arm}_nytimes_s42")
    diff = _differing(_load(f"{arm}_nytimes_s42"), pilot)
    assert diff == {"training.num_gen_steps", "output_dir"}
    assert pilot["training"]["num_gen_steps"] == 3000
    assert 3000 % pilot["training"]["eval_every"] == 0
    assert 3000 % pilot["training"]["log_every"] == 0


@pytest.mark.parametrize("name", [n for n in GRID if n.endswith("_s42")])
def test_every_config_builds_and_runs_forward(name):
    """Catches a key a factory rejects, hours before a job would find it."""
    config = _load(name)
    dim = int(config["data"]["descriptor_dim"])
    torch.manual_seed(0)
    generator = build_generator(config["model"], output_dim=dim)
    critic = build_critic(config["model"], input_dim=dim)
    rows = generator(torch.randn(32, int(config["model"]["latent_dim"])))
    assert rows.shape == (32, dim)
    assert critic(rows).shape == (32,)


# ------------------------------------------------------------------ round 2

R2_DIR = CONFIG_DIR / "generic-r2"
# The file each family's gate measures, written out from the spec.
GATE_FILE = {
    "sift": "data/sift_1m.npy",
    "glove": "data/glove_250k.npy",
    "nytimes": "data/nytimes_250k_l2_clean.npy",
}


def _load2(name: str) -> dict[str, Any]:
    return yaml.safe_load((R2_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


def test_round_2_files_match_the_script():
    """Catches a hand edit, a missing cell and a stray file in round 2."""
    cells = _script().all_cells(2)
    assert sorted(cells) == sorted(GRID + PILOTS)
    assert sorted(p.stem for p in R2_DIR.iterdir()) == sorted(cells)
    render = _script().render
    for name, config in cells.items():
        text = (R2_DIR / f"{name}.yaml").read_text(encoding="utf-8")
        assert text == render(config), name


@pytest.mark.parametrize("name", GRID + PILOTS)
def test_round_2_differs_from_round_1_in_the_gate_reference_alone(name):
    """Catches any other change riding along with the round: the two rounds
    are compared cell by cell, so they may differ in one thing."""
    _, family, _ = _parts(name)
    assert _differing(_load(name), _load2(name)) == {"training.gate_reference_path"}
    assert _load2(name)["training"]["gate_reference_path"] == GATE_FILE[family]
    assert "gate_reference_path" not in _load(name)["training"]


@pytest.mark.parametrize("family", FAMILIES)
def test_round_2_reference_is_the_file_the_job_script_measures(family):
    """Catches the trainer aiming at one file while the gate measures another."""
    script = (REPO_ROOT / "scripts" / "generic_job.sh").read_text(encoding="utf-8")
    line = next(ln for ln in script.splitlines() if ln.strip().startswith(f"{family})"))
    assert f"REAL={GATE_FILE[family]};" in line


@pytest.mark.parametrize("name", [n for n in GRID if n.endswith("_s42")])
def test_round_2_configs_pass_the_trainers_guard(name):
    """Catches a round-2 config the trainer would refuse at launch: the key
    needs select_on gate, normalised rows and no flags."""
    config = _load2(name)
    assert config["training"]["select_on"] == "gate"
    pre = config["data"]["preprocess"]
    assert pre["l2_normalize"] is True
    assert not pre.get("center") and not pre.get("whiten")
    assert config["model"].get("output_normalize", True) is True
    assert "n_flags" not in config["model"]


# ------------------------------------------------------------------ round 3

R3_DIR = CONFIG_DIR / "generic-r3"
# Arm TT is not part of round 3, so neither is its pilot.
R3_NAMES = [n for n in GRID if not n.startswith("tt_")] + ["pilot_t_nytimes_s42"]


def _load3(name: str) -> dict[str, Any]:
    return yaml.safe_load((R3_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


def test_round_3_files_match_the_script():
    """Catches a hand edit, a missing cell and a stray file in round 3."""
    cells = _script().all_cells(3)
    assert sorted(cells) == sorted(R3_NAMES)
    assert sorted(p.stem for p in R3_DIR.iterdir()) == sorted(cells)
    render = _script().render
    for name, config in cells.items():
        text = (R3_DIR / f"{name}.yaml").read_text(encoding="utf-8")
        assert text == render(config), name


@pytest.mark.parametrize("name", R3_NAMES)
def test_round_3_differs_from_round_2_in_the_generator_recipe_alone(name):
    """Catches any other change riding along, a recipe that is not the SIFT
    pilot's, and an arm left on the old recipe."""
    config = _load3(name)
    assert _differing(_load2(name), config) == {
        "training.lr_g",
        "training.lr_g_warmup_steps",
    }
    assert config["training"]["lr_g"] == 2.5e-5
    assert config["training"]["lr_g_warmup_steps"] == 2000


# ------------------------------------------------------------------ round 4

R4_DIR = CONFIG_DIR / "generic-r4"


def _load4(name: str) -> dict[str, Any]:
    return yaml.safe_load((R4_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


def test_round_4_files_match_the_script():
    """Catches a hand edit, a missing cell and a stray file in round 4."""
    cells = _script().all_cells(4)
    assert sorted(cells) == sorted(R3_NAMES)
    assert sorted(p.stem for p in R4_DIR.iterdir()) == sorted(cells)
    render = _script().render
    for name, config in cells.items():
        text = (R4_DIR / f"{name}.yaml").read_text(encoding="utf-8")
        assert text == render(config), name


@pytest.mark.parametrize("name", R3_NAMES)
def test_round_4_differs_from_round_3_in_the_decay_alone(name):
    """Catches any other change riding along, and a cell left undecayed."""
    config = _load4(name)
    assert _differing(_load3(name), config) == {"training.lr_g_decay"}
    assert config["training"]["lr_g_decay"] == "cosine"


@pytest.mark.parametrize("seed", [42, 1])
def test_the_decay_pilots_stand_for_round_4s_sift_cells(seed):
    """Round 4 reuses the two pilot runs, so their configs must be the same."""
    path = CONFIG_DIR / "generic-decay-pilot" / f"t_sift_s{seed}.yaml"
    assert yaml.safe_load(path.read_text(encoding="utf-8")) == _load4(f"t_sift_s{seed}")


@pytest.mark.parametrize(
    "name",
    ["pilot_t_nytimes_s42", "t_glove_s1", "t_glove_s42", "t_sift_s1", "t_sift_s42"],
)
def test_the_ema_probe_differs_from_round_3_in_the_weight_average_alone(name):
    with open(f"configs/generic-r3/{name}.yaml", encoding="utf-8") as f:
        expected = yaml.safe_load(f)
    with open(f"configs/generic-ema/{name}.yaml", encoding="utf-8") as f:
        probe = yaml.safe_load(f)
    assert expected["training"]["ema_decay"] == 0.999
    expected["training"]["ema_decay"] = 0.9999
    assert probe == expected


@pytest.mark.parametrize(
    "name",
    [
        "pilot_t_nytimes_s42",
        "t_nytimes_s42",
        "c_nytimes_s42",
        "t_nytimes_s1",
        "c_nytimes_s1",
    ],
)
def test_the_batch_probe_differs_from_round_3_in_the_batch_size_alone(name):
    with open(f"configs/generic-r3/{name}.yaml", encoding="utf-8") as f:
        expected = yaml.safe_load(f)
    with open(f"configs/generic-batch/{name}.yaml", encoding="utf-8") as f:
        probe = yaml.safe_load(f)
    assert expected["training"]["batch_size"] == 512
    expected["training"]["batch_size"] = 1024
    assert probe == expected


@pytest.mark.parametrize("k", [10, 40])
@pytest.mark.parametrize(
    "name", ["pilot_t_nytimes_s42", "t_nytimes_s42", "t_nytimes_s1"]
)
def test_the_neighbour_probe_differs_from_round_3_in_critic_k_alone(name, k):
    with open(f"configs/generic-r3/{name}.yaml", encoding="utf-8") as f:
        expected = yaml.safe_load(f)
    with open(f"configs/generic-k{k}/{name}.yaml", encoding="utf-8") as f:
        probe = yaml.safe_load(f)
    assert expected["model"]["critic_k"] == 20
    expected["model"]["critic_k"] = k
    assert probe == expected


@pytest.mark.parametrize(
    "name", ["pilot_t_nytimes_s42", "t_nytimes_s42", "t_nytimes_s1"]
)
def test_the_mean_pool_probe_differs_from_round_3_in_the_pooling_alone(name):
    with open(f"configs/generic-r3/{name}.yaml", encoding="utf-8") as f:
        expected = yaml.safe_load(f)
    with open(f"configs/generic-meanpool/{name}.yaml", encoding="utf-8") as f:
        probe = yaml.safe_load(f)
    assert expected["model"]["critic_edge_pool"] == "max"
    expected["model"]["critic_edge_pool"] = "mean"
    assert probe == expected


@pytest.mark.parametrize(
    "config_dir, components, name",
    [
        (config_dir, components, name)
        for config_dir, components in [
            ("generic-mixture", 64),
            ("generic-mixture16", 16),
            ("generic-mixture256", 256),
        ]
        for name in ["pilot_t_nytimes_s42", "t_nytimes_s42", "t_nytimes_s1"]
    ]
    + [
        ("generic-mixture", 64, "t_sift_s42"),
        ("generic-mixture", 64, "t_glove_s42"),
    ],
)
def test_the_mixture_probes_differ_from_round_3_in_the_components_alone(
    name, config_dir, components
):
    with open(f"configs/generic-r3/{name}.yaml", encoding="utf-8") as f:
        expected = yaml.safe_load(f)
    with open(f"configs/{config_dir}/{name}.yaml", encoding="utf-8") as f:
        probe = yaml.safe_load(f)
    assert "transformer_components" not in expected["model"]
    expected["model"]["transformer_components"] = components
    assert probe == expected
