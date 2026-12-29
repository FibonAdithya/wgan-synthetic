from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import time
from collections.abc import Iterator, Mapping
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import Tensor, nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, RandomSampler

from src.data.dataset import (
    IndexedTensorDataset,
    NumpyTensorDataset,
    PreprocessConfig,
    build_training_data,
    load_descriptors,
)
from src.device import cuda_device_index, resolve_device
from src.models.conditional import BODY, TAIL, FlagConditionedGenerator
from src.models.critic import (
    DEFAULT_DISTANCE_FLOOR,
    BankNeighbourhoodCritic,
    build_critic,
    draw_real_bank_indices,
    score_population,
)
from src.models.generator import (
    GENERATOR_TYPE_ALIASES,
    LinearSkipGenerator,
    SphericalGenerator,
    build_generator,
)
from src.train.flag_batches import FlagBatchStream
from src.train.gpu_lock import claim_gpu, gpu_lock_key
from src.train.log_ratio import LogRatioTarget, log_ratio_penalty
from src.train.selection import (
    GATE_MAX_VECTORS,
    GATE_ROWS,
    GATE_SEED,
    LOGGED,
    SELECTORS,
    gate_reference_statistics,
    gate_statistics,
    prefixed,
    selection_score,
)
from src.train.spectrum import spectrum_distance


def gpu_preflight(device: torch.device) -> dict[str, object]:
    """Snapshot of the card at launch, for `run_metadata.json`.

    Costs nothing and turns "the run died at step 60k" into an answerable
    question -- specifically, whether it was already sharing the card.

    The spec also asked for a list of other compute processes on the card.
    Torch exposes no such API (it needs NVML), and adding a dependency for
    forensics is not worth it: `memory_free_bytes` well below
    `memory_total_bytes` at launch already says someone else is resident,
    which is the only part that changes a decision.
    """
    meta: dict[str, object] = {"device": str(device)}
    if device.type != "cuda":
        return meta
    props = torch.cuda.get_device_properties(device)
    free, total = torch.cuda.mem_get_info(device)
    meta.update(
        {
            "name": props.name,
            "uuid": gpu_lock_key(device),
            "memory_free_bytes": int(free),
            "memory_total_bytes": int(total),
        }
    )
    return meta


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_dataloader_worker(worker_id: int, base_seed: int) -> None:
    """Reseed the RNGs inside a DataLoader worker process.

    Workers are forked *after* `set_seed` ran in the parent, so without this
    every worker starts from an identical `random`/numpy state -- any sampling
    done inside the dataset would be duplicated across them. Deriving the
    worker state from the run seed plus the worker id (rather than from process
    or wall-clock entropy) keeps it a pure function of the config.
    """
    worker_seed = (base_seed + worker_id) % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def build_dataloader(
    dataset: Dataset,
    *,
    batch_size: int,
    num_workers: int,
    seed: int,
    pin_memory: bool = False,
) -> DataLoader:
    """Build the shuffling training loader with a reproducible batch order.

    The sampler is constructed by hand, with a generator of its own, rather than
    passing `shuffle=True` plus `generator=`. Both give the permutation a seeded
    source, but DataLoader's own `generator` is *also* what the multiprocessing
    iterator draws its worker base seed from -- and with `persistent_workers` it
    draws that once, while the single-process iterator redraws it on every
    epoch. Sharing one generator therefore desynchronises the two after the
    first epoch. A generator dedicated to the sampler is consumed only by the
    per-epoch permutation, so the batch order depends on `seed` alone and not on
    how many workers the machine happens to be configured for.
    """
    sampler_generator = torch.Generator()
    sampler_generator.manual_seed(seed)
    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=RandomSampler(dataset, generator=sampler_generator),
        drop_last=True,
        num_workers=num_workers,
        # Keep workers alive across epochs: the loop re-creates the iterator on
        # StopIteration, which would otherwise respawn the pool every epoch.
        persistent_workers=num_workers > 0,
        pin_memory=pin_memory,
        generator=loader_generator,
        worker_init_fn=partial(seed_dataloader_worker, base_seed=seed),
    )


def split_batch(batch: Tensor | list | tuple) -> tuple[Tensor, Tensor | None]:
    """Rows and, from an `IndexedTensorDataset`, their training indices."""
    if isinstance(batch, (list, tuple)):
        rows, ids = batch
        return rows, ids
    return batch, None


def gradient_penalty(
    critic: nn.Module,
    real: Tensor,
    fake: Tensor,
    device: torch.device,
    flags: Tensor | None = None,
) -> Tensor:
    """WGAN-GP penalty on row-wise interpolates of `real` and `fake`.

    The gradient is of the *summed* critic output with respect to each
    interpolated row. For a per-vector critic that is each row's own score
    gradient. For a batch-dependent critic (`NeighbourhoodCritic` and its
    relatives) it also includes how row i moves every other row's
    neighbourhood features; the penalty then bounds the Lipschitz constant
    of the summed batch score, one row at a time. That is the intended
    formulation for a minibatch-dependent critic, and the interpolated batch
    mixing real and fake neighbourhoods is fine: the penalty is about the
    critic's smoothness, not the population the batch came from.

    With `flags`, the critic is called as `critic(interpolated, flags)`. The
    flags are discrete and are not differentiated; the gradient is taken with
    respect to `interpolated` only.

    Each row is mixed with its own random weight, unless the critic carries
    `gp_alpha == "batch"` (`SetTransformerCritic` with
    `model.critic_gp_alpha: batch`), in which case one weight is drawn for
    the whole batch; that class's docstring says why. Every other critic
    draws exactly what it always drew.
    """
    batch_size = real.shape[0]
    if getattr(critic, "gp_alpha", "row") == "batch":
        alpha = torch.rand(1, 1, device=device)
    else:
        alpha = torch.rand(batch_size, 1, device=device)
    alpha = alpha.expand_as(real)
    interpolated = alpha * real + (1.0 - alpha) * fake
    interpolated.requires_grad_(True)

    critic_interpolated = (
        critic(interpolated) if flags is None else critic(interpolated, flags)
    )
    grad_outputs = torch.ones_like(critic_interpolated, device=device)
    gradients = torch.autograd.grad(
        outputs=critic_interpolated,
        inputs=interpolated,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    gradients = gradients.view(batch_size, -1)
    norms = gradients.norm(2, dim=1)
    return ((norms - 1.0) ** 2).mean()


def tensor_stats(real: np.ndarray, fake: np.ndarray) -> dict[str, float]:
    # zero_fraction_gap, negative_fraction, per_dim_zero_rate_l1, and
    # nnz_std_gap exist because raw SIFT descriptors carry heavy mass at
    # exactly zero, which a dense MLP generator cannot reproduce and the
    # critic does not reliably penalize -- these measure that support gap.
    real_mean = real.mean(axis=0)
    fake_mean = fake.mean(axis=0)
    real_var = real.var(axis=0)
    fake_var = fake.var(axis=0)
    cov_real = np.cov(real, rowvar=False)
    cov_fake = np.cov(fake, rowvar=False)
    real_zero = real == 0.0
    fake_zero = fake == 0.0
    real_nnz = (~real_zero).sum(axis=1)
    fake_nnz = (~fake_zero).sum(axis=1)
    return {
        "mean_l2": float(np.linalg.norm(real_mean - fake_mean)),
        "var_l2": float(np.linalg.norm(real_var - fake_var)),
        "cov_fro": float(np.linalg.norm(cov_real - cov_fake, ord="fro")),
        "zero_fraction_gap": float(abs(fake_zero.mean() - real_zero.mean())),
        "negative_fraction": float((fake < 0).mean()),
        "per_dim_zero_rate_l1": float(
            np.abs(fake_zero.mean(axis=0) - real_zero.mean(axis=0)).mean()
        ),
        "nnz_std_gap": float(abs(fake_nnz.std() - real_nnz.std())),
    }


def normalize_l2(x: Tensor, eps: float = 1.0e-8) -> Tensor:
    norm = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    return x / torch.clamp(norm, min=eps)


def batch_pairwise_distance_mean(x: Tensor, max_points: int = 128) -> Tensor:
    n = x.shape[0]
    if n < 2:
        return torch.zeros((), device=x.device, dtype=x.dtype)
    if max_points > 1 and n > max_points:
        idx = torch.randperm(n, device=x.device)[:max_points]
        x = x[idx]
    pd = torch.pdist(x, p=2)
    return (
        pd.mean() if pd.numel() > 0 else torch.zeros((), device=x.device, dtype=x.dtype)
    )


def collapse_stats(fake: np.ndarray, max_points: int = 512) -> dict[str, float]:
    """Lightweight mode-collapse monitor.

    A healthy generator spreads samples across the descriptor space; a
    collapsed one packs them into a few points. We report:
      - fake_std: mean per-dimension std (collapse -> near-zero)
      - fake_min_pdist / fake_mean_pdist: min / mean pairwise L2 among a
        subsample of generated vectors (collapse -> both -> 0)

    Note: the ``np.random.default_rng(0)`` reseed is deliberate, not a bug.
    Re-seeding per call makes the subsample pick the *same* row indices at
    every eval, so the numbers are directly comparable across steps instead of
    also moving with the subsampling noise. All returned values are plain
    Python floats because they are JSON-serialised into run_metadata.json.
    """
    n = fake.shape[0]
    if n > max_points:
        idx = np.random.default_rng(0).choice(n, size=max_points, replace=False)
        fake = fake[idx]
    std = float(fake.std(axis=0).mean())
    if fake.shape[0] >= 2:
        d = torch.pdist(torch.from_numpy(np.ascontiguousarray(fake)), p=2)
        min_pd = float(d.min())
        mean_pd = float(d.mean())
    else:
        min_pd = mean_pd = 0.0
    return {
        "fake_std": std,
        "fake_min_pdist": min_pd,
        "fake_mean_pdist": mean_pd,
    }


EMA_BIAS_CORRECTION_EPS = 1.0e-8


def init_ema_params(model: torch.nn.Module) -> dict[str, Tensor]:
    """Zero-initialised EMA accumulator for the trainable params of `model`.

    Zero (rather than "a copy of the initial weights") is what makes the
    Adam-style bias correction in `load_ema_into_model` exact: the raw
    accumulator after t updates is (1 - decay**t) times a proper weighted
    average of the *observed* parameter values, with no contribution from the
    random initialisation.
    """
    return {
        name: torch.zeros_like(p.data)
        for name, p in model.named_parameters()
        if p.requires_grad
    }


def ema_update(
    ema_params: dict[str, Tensor], model: torch.nn.Module, decay: float
) -> None:
    """In-place exponential moving average of model parameters.

    The accumulator is left *uncorrected*; bias correction is applied only
    where the weights are read out (`load_ema_into_model`).
    """
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.requires_grad and name in ema_params:
                ema_params[name].mul_(decay).add_(p.data, alpha=1.0 - decay)


def ema_bias_correction(decay: float, ema_step: int) -> float:
    """Multiplier undoing the zero-init bias of an EMA after `ema_step` updates.

    Returns 1.0 (no correction) when there is nothing to correct or when the
    denominator (1 - decay**ema_step) is too close to zero to divide by safely.
    """
    if ema_step <= 0 or not 0.0 < decay < 1.0:
        return 1.0
    denom = 1.0 - decay**ema_step
    if denom < EMA_BIAS_CORRECTION_EPS:
        return 1.0
    return 1.0 / denom


def load_ema_into_model(
    ema_params: dict[str, Tensor],
    model: torch.nn.Module,
    decay: float = 0.0,
    ema_step: int = 0,
) -> None:
    """Copy bias-corrected EMA weights into the model (for saving / sampling).

    Without the correction a short run evaluates weights that are still mostly
    the zero-initialised accumulator (e.g. decay=0.999 after 200 steps only
    accumulates a factor 1 - 0.999**200 ~= 0.18).
    """
    correction = ema_bias_correction(decay, ema_step)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in ema_params:
                p.data.copy_(ema_params[name])
                if correction != 1.0:
                    p.data.mul_(correction)


@contextlib.contextmanager
def ema_weights(
    model: torch.nn.Module,
    ema_params: dict[str, Tensor],
    decay: float = 0.0,
    ema_step: int = 0,
) -> Iterator[None]:
    """Temporarily swap bias-corrected EMA weights into `model`.

    Live weights are snapshotted on entry and restored in a `finally`, so an
    exception raised inside the block can never strand the model on EMA
    weights. A no-op when `ema_params` is empty (EMA disabled).
    """
    live_backup = {
        name: p.data.clone()
        for name, p in model.named_parameters()
        if name in ema_params
    }
    try:
        load_ema_into_model(ema_params, model, decay=decay, ema_step=ema_step)
        yield
    finally:
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in live_backup:
                    p.data.copy_(live_backup[name])


def save_checkpoint(
    generator: nn.Module,
    critic: nn.Module,
    optim_g: torch.optim.Optimizer,
    optim_d: torch.optim.Optimizer,
    out_dir: Path,
    step: int,
    best: bool = False,
    generator_weights: str = "live",
    ema_params: dict[str, Tensor] | None = None,
    ema_step: int = 0,
    best_cov: float = float("inf"),
    select_on: str = "cov_fro",
    best_score: float = float("inf"),
    output_normalize: bool = True,
    n_flags: int | None = None,
) -> None:
    """Write a checkpoint.

    `generator_weights` records which parameters `generator_state_dict` holds:
    "live" (the currently optimised parameters) or "ema" (the bias-corrected
    EMA swapped in for evaluation). Everything else in the file -- critic and
    both optimiser states -- is always live.

    `ema_params`, `ema_step` and `best_cov` are the live training state a
    resume needs and the model files do not carry. The EMA shadow matters
    most: at decay 0.999 a resume that loses it silently restarts a
    thousand-step average, and since best_generator.pt is chosen from EMA
    weights the damage only shows up in the final artifact. `best_cov` is
    the running minimum of `cov_fro` over every evaluation so far, not the
    `cov_fro` of the checkpoint this call is saving -- it keeps tracking
    under `select_on: gate` too, so the two selectors can be compared after
    the fact (see `src/train/selection.py`). `select_on` and `best_score`
    record which selector chose `best_generator.pt` and its running best, so
    a resume under a different selector is refused rather than silently
    mixing two scores. `output_normalize` is recorded for the same reason:
    flipping it on resume would change what the critic sees mid-run.
    `n_flags` is the number of position flags the generator and critic are
    conditioned on, or None for an unconditioned model.
    """
    if generator_weights not in ("live", "ema"):
        raise ValueError(
            f"generator_weights must be 'live' or 'ema', got {generator_weights!r}"
        )
    ckpt = {
        "step": step,
        "generator_weights": generator_weights,
        "generator_state_dict": generator.state_dict(),
        "critic_state_dict": critic.state_dict(),
        "optim_g_state_dict": optim_g.state_dict(),
        "optim_d_state_dict": optim_d.state_dict(),
        "ema_params": {k: v.detach().cpu() for k, v in (ema_params or {}).items()},
        "ema_step": int(ema_step),
        "best_cov": float(best_cov),
        "select_on": select_on,
        "best_score": float(best_score),
        "output_normalize": bool(output_normalize),
        "n_flags": None if n_flags is None else int(n_flags),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out_dir / f"checkpoint_step_{step}.pt")
    if best:
        torch.save(ckpt, out_dir / "best_generator.pt")


def warmup_lr(lr: float, step: int, warmup_steps: int) -> float:
    """The learning rate at 1-indexed `step`: linear up to `lr`, then flat."""
    return lr if step >= warmup_steps else lr * step / warmup_steps


def generator_lr(
    lr: float, step: int, warmup_steps: int, total_steps: int, decay: str | None
) -> float:
    """The generator's learning rate at 1-indexed `step`: warmup, then decay.

    `cosine` falls from `lr` at the end of the warmup to zero at `total_steps`.
    """
    if decay is None or step <= warmup_steps:
        return warmup_lr(lr, step, warmup_steps)
    progress = min(1.0, (step - warmup_steps) / (total_steps - warmup_steps))
    return lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def critic_lr(
    lr: float, step: int, warmup_steps: int, total_steps: int, decay: str | None
) -> float:
    """The critic's learning rate at 1-indexed `step`.

    It is never ramped. With `cosine` it is `lr` until the generator's warmup
    ends and then follows the generator's curve, so when both decay the ratio
    of the two rates stays what the config sets.
    """
    if decay is None or step <= warmup_steps:
        return lr
    return generator_lr(lr, step, warmup_steps, total_steps, decay)


def output_normalize(model_cfg: Mapping[str, Any]) -> bool:
    """Whether generator output is L2-normalised before the critic and in samples.

    True for every family built so far, which all search on the unit sphere.
    scout_kv sets it False: inner-product search reads vector norms, so a
    unit-norm h would erase part of what the gate measures.
    """
    return bool(model_cfg.get("output_normalize", True))


def check_output_nonneg(model_cfg: Mapping[str, Any], x_train: np.ndarray) -> None:
    """Refuse a `model.output_nonneg` that contradicts the training rows.

    The key switches the ReLU of `generator_type: transformer`. It is checked
    in both directions so that the data fix its value and nobody chooses it:
    true is refused when a training row has a negative entry, because the
    ReLU could never produce it, and false is refused when no row has one,
    because the corpus then has a support the generator should share (SIFT's
    exact zeros). Other generator types do not take the key
    (`build_generator` refuses it), so there is nothing to check for them.

    `x_train` is the preprocessed training split, which is the space the
    generator writes in.
    """
    kind = model_cfg.get("generator_type", "mlp")
    if GENERATOR_TYPE_ALIASES.get(kind, kind) != "transformer":
        return
    has_negative = bool((x_train < 0).any())
    if model_cfg["output_nonneg"] and has_negative:
        raise ValueError(
            "model.output_nonneg is true, but the training rows have negative "
            "entries, which the generator's ReLU cannot produce; set it to false"
        )
    if not model_cfg["output_nonneg"] and not has_negative:
        raise ValueError(
            "model.output_nonneg is false, but no training row has a negative "
            "entry; set it to true so that the generator shares that support"
        )


def gate_reference(
    config: Mapping[str, Any], *, flagged: bool, distance_floor: float
) -> dict[str, float | int | None] | None:
    """The gate's own real statistics, when `training.gate_reference_path` is set.

    With the key, `select_on: gate` aims at the statistics a gate measurement
    reports for real, and the trainer measures GATE_ROWS generated rows against
    them, in place of the holdout (see `src/train/selection.py`). Returns None
    without the key.

    The key is refused wherever the generated rows and the gate's rows would
    not be in the same space or the same measurement: the gate reads
    L2-normalised rows of the file as it is.
    """
    train_cfg, data_cfg = config["training"], config["data"]
    path = train_cfg.get("gate_reference_path")
    if path is None:
        return None
    if str(train_cfg.get("select_on", "cov_fro")) != "gate":
        raise ValueError("training.gate_reference_path needs training.select_on 'gate'")
    if flagged:
        raise ValueError(
            "training.gate_reference_path is not defined with model.n_flags: a "
            "flagged run is scored per flag against its own holdout"
        )
    preprocess = data_cfg["preprocess"]
    if (
        not preprocess.get("l2_normalize")
        or preprocess.get("center")
        or preprocess.get("whiten")
        or not output_normalize(config["model"])
    ):
        raise ValueError(
            "training.gate_reference_path needs data.preprocess.l2_normalize true, "
            "center and whiten false, and a normalised generator output: a gate "
            "measurement reads L2-normalised rows of the file as it is"
        )
    x = load_descriptors(Path(path), file_format=data_cfg["format"])
    if x.ndim != 2 or x.shape[1] != int(data_cfg["descriptor_dim"]):
        raise ValueError(
            f"{path} has shape {x.shape}, but data.descriptor_dim is "
            f"{data_cfg['descriptor_dim']}"
        )
    return gate_reference_statistics(
        x, metric=data_cfg.get("metric", "l2"), distance_floor=distance_floor
    )


# Below this separation between the real and generated scores the ratio in
# `critic_gap` is noise divided by noise.
CRITIC_GAP_EPS = 1.0e-12


def critic_gap(train: float, holdout: float, fake: float) -> float | None:
    """How much of the critic's real-versus-generated separation is a
    preference for the training rows over unseen real rows.

    `(train - holdout) / (train - fake)` on mean critic scores. Near 0 the
    critic scores held-out real rows like training rows. A value that grows
    towards 1 says it recognises the rows it was trained on, which is how a
    critic memorises. None when the critic does not score real rows above
    generated ones (including a NaN score), where the ratio has no meaning.
    """
    separation = train - fake
    if not separation > CRITIC_GAP_EPS:
        return None
    return (train - holdout) / separation


def critic_readouts(
    critic: nn.Module,
    generator: nn.Module,
    rows_train: Tensor,
    rows_holdout: Tensor,
    latents: Tensor,
    batch_size: int,
    device: torch.device,
    normalize: bool,
) -> dict[str, float | None]:
    """Critic scores on fixed training, holdout and generated rows.

    The three inputs hold the same number of rows, a multiple of
    `batch_size`, and are scored one batch at a time, because a set critic's
    score depends on the batch and training shows it `batch_size` rows. The
    rows and the latents are fixed for the run (`training.critic_gap_batches`
    in `train`), so the readout at two steps differs only through the
    weights.

    For a critic with `attention_entropy` (the set transformer) the entropy
    of its first block's attention is read on the first batch of training
    rows and of generated rows, beside its maximum `log(batch_size)`.

    Reads the weights it is given and draws nothing, so calling it does not
    move the training stream, for a generator whose forward pass is
    deterministic.
    """
    n_batches = rows_train.shape[0] // batch_size
    sums = {"train": 0.0, "holdout": 0.0, "fake": 0.0}
    first: dict[str, Tensor] = {}
    was_training = generator.training
    generator.eval()
    with torch.no_grad():
        for b in range(n_batches):
            rows = slice(b * batch_size, (b + 1) * batch_size)
            fake = generator(latents[rows].to(device))
            batches = {
                "train": rows_train[rows].to(device),
                "holdout": rows_holdout[rows].to(device),
                "fake": normalize_l2(fake) if normalize else fake,
            }
            if b == 0:
                first = batches
            for name, x in batches.items():
                population = "fake" if name == "fake" else "real"
                scores = score_population(critic, x, population)
                sums[name] += float(scores.mean().item())
    generator.train(was_training)
    means = {name: total / n_batches for name, total in sums.items()}
    out: dict[str, float | None] = {
        "critic_score_train": means["train"],
        "critic_score_holdout": means["holdout"],
        "critic_score_fake": means["fake"],
        "critic_gap": critic_gap(means["train"], means["holdout"], means["fake"]),
    }
    if hasattr(critic, "attention_entropy"):
        out["critic_attn_entropy_real"] = critic.attention_entropy(first["train"])
        out["critic_attn_entropy_fake"] = critic.attention_entropy(first["fake"])
        out["critic_attn_entropy_max"] = math.log(batch_size)
    return out


def sample_generator(
    generator: nn.Module,
    num_samples: int,
    latent_dim: int,
    batch_size: int,
    device: torch.device,
    normalize: bool = True,
    flag: int | None = None,
) -> np.ndarray:
    """Draw `num_samples` rows from `generator`.

    A `FlagConditionedGenerator` requires `flag` and every row is generated
    under it. Any other generator must be called with `flag=None`.
    """
    flagged = isinstance(generator, FlagConditionedGenerator)
    if flagged and flag is None:
        raise ValueError("a flag-conditioned generator needs flag=")
    if not flagged and flag is not None:
        raise ValueError("flag= given for a generator that is not flag-conditioned")
    # Restore the mode we found rather than forcing train(): callers outside
    # the training loop (evaluate_distribution, compare_variants) hand us an
    # eval()-mode generator and would otherwise get it back in train mode.
    was_training = generator.training
    generator.eval()
    out = []
    generated = 0
    with torch.no_grad():
        n_batches = math.ceil(num_samples / batch_size)
        for _ in range(n_batches):
            cur = min(batch_size, num_samples - generated)
            if cur <= 0:
                break
            z = torch.randn(cur, latent_dim, device=device)
            if flagged:
                flags = torch.full((cur,), flag, dtype=torch.long, device=device)
                x = generator(z, flags)
            else:
                x = generator(z)
            x = normalize_l2(x) if normalize else x
            x = x.detach().cpu().numpy()
            out.append(x)
            generated += cur
    generator.train(was_training)
    return np.concatenate(out, axis=0)[:num_samples]


def flag_settings(
    config: Mapping[str, Any],
) -> tuple[int | None, int | None, int | None, float]:
    """Read and check the body/tail flag settings.

    Returns `(n_flags, kv_n_tail, kv_tail_holdout, tail_batch_share)`.
    `model.n_flags` and `data.kv_n_tail` must be set together or not at all.
    Without them the run is unconditioned: `data.kv_tail_holdout` and
    `training.tail_batch_share` must then be absent, since nothing would read
    them, and the share is returned as 0.0. With them,
    `training.tail_batch_share` is required.
    """
    n_flags = config["model"].get("n_flags")
    kv_n_tail = config["data"].get("kv_n_tail")
    kv_tail_holdout = config["data"].get("kv_tail_holdout")
    share = config["training"].get("tail_batch_share")
    if (n_flags is None) != (kv_n_tail is None):
        raise ValueError(
            "data.kv_n_tail and model.n_flags must be set together, got "
            f"kv_n_tail={kv_n_tail!r} and n_flags={n_flags!r}"
        )
    if n_flags is None:
        for name, value in (
            ("data.kv_tail_holdout", kv_tail_holdout),
            ("training.tail_batch_share", share),
        ):
            if value is not None:
                raise ValueError(f"{name} is set but model.n_flags is not")
        return None, None, None, 0.0
    if share is None:
        raise ValueError("model.n_flags needs training.tail_batch_share")
    # kv_tail_holdout is checked by build_training_data.
    return (
        int(n_flags),
        int(kv_n_tail),
        None if kv_tail_holdout is None else int(kv_tail_holdout),
        float(share),
    )


def half_gate_stats(
    fake: np.ndarray,
    real_gate: Mapping[str, float | int | None],
    *,
    prefix: str,
    metric: str,
    seed: int,
    distance_floor: float,
) -> tuple[dict[str, Any], float]:
    """Gate statistics and selection score for a fake sample: `(stats, score)`.

    `stats` keys are `prefix` + `gate_fake_*` and `gate_real_*`. The real
    side is passed in, computed once outside the training loop, and is not
    wrapped: a failure there means the holdout itself is broken, which should
    stop the run. A fake-side failure is a property of one checkpoint and must
    not take the whole run down with it, so it is recorded under
    `prefix + "gate_error"`, the `gate_fake_*` keys are set to None, and the
    score is inf. The unflagged eval calls this with `prefix=""`.
    """
    out: dict[str, Any] = {}
    try:
        fake_gate = gate_statistics(
            fake, metric=metric, seed=seed, distance_floor=distance_floor
        )
    except Exception as e:
        out[f"{prefix}gate_error"] = f"{type(e).__name__}: {e}"
        out.update({f"{prefix}gate_fake_{key}": None for key in LOGGED})
        return out, math.inf
    out.update(prefixed(fake_gate, f"{prefix}gate_fake_"))
    out.update(prefixed(real_gate, f"{prefix}gate_real_"))
    return out, selection_score(fake_gate, real_gate)


def flagged_eval_stats(
    generator: nn.Module,
    holdout_by_flag: Mapping[int, np.ndarray],
    real_gate_by_flag: Mapping[int, Mapping[str, float | int | None]],
    *,
    latent_dim: int,
    batch_size: int,
    device: torch.device,
    normalize: bool,
    metric: str,
    seed: int,
    distance_floor: float,
) -> dict[str, Any]:
    """Eval entry for a flag-conditioned generator.

    Each flag is sampled to the size of its holdout. Body keys use the
    unflagged eval's names; tail keys add a `tail_` prefix.
    `selection_score` is the sum of `selection_score_body` and
    `selection_score_tail`, and is inf if either is.
    """
    stats: dict[str, Any] = {}
    scores = {}
    for flag, prefix in ((BODY, ""), (TAIL, "tail_")):
        holdout = holdout_by_flag[flag]
        fake = sample_generator(
            generator=generator,
            num_samples=holdout.shape[0],
            latent_dim=latent_dim,
            batch_size=batch_size,
            device=device,
            normalize=normalize,
            flag=flag,
        )
        half = tensor_stats(holdout, fake)
        half.update(collapse_stats(fake))
        stats.update(prefixed(half, prefix))
        gate, scores[flag] = half_gate_stats(
            fake,
            real_gate_by_flag[flag],
            prefix=prefix,
            metric=metric,
            seed=seed,
            distance_floor=distance_floor,
        )
        stats.update(gate)
    stats["selection_score_body"] = scores[BODY]
    stats["selection_score_tail"] = scores[TAIL]
    stats["selection_score"] = (
        math.inf
        if math.isinf(scores[BODY]) or math.isinf(scores[TAIL])
        else scores[BODY] + scores[TAIL]
    )
    return stats


def train(config: dict, resume: str | None = None) -> tuple[Path, dict]:
    # Refused before any data is loaded: a v2 run would load every book first.
    if config["model"].get("generator_type") == "book_latent":
        raise ValueError(
            "model.generator_type 'book_latent' is trained by "
            "python -m src.train.train_book_latent, not train_wgan_gp"
        )
    seed = int(config["seed"])
    set_seed(seed)
    device = resolve_device(config["device"], strict=True)
    # Snapshot the card now, before training touches it: memory_free_bytes
    # after hours of training (with a populated caching allocator) cannot
    # answer whether anyone else was resident at launch, which is the one
    # thing this snapshot exists for. A run that dies mid-training must not
    # lose this snapshot either.
    gpu_meta = gpu_preflight(device)
    memory_fraction = float(config["training"].get("gpu_memory_fraction", 0.9))
    if device.type == "cuda" and 0.0 < memory_fraction < 1.0:
        # Belt and braces: if the lock is bypassed, a run degrades instead of
        # taking the whole card down with it.
        torch.cuda.set_per_process_memory_fraction(
            memory_fraction, cuda_device_index(device)
        )
    out_dir = Path(config["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    data_cfg = config["data"]
    n_flags, kv_n_tail, kv_tail_holdout, tail_batch_share = flag_settings(config)
    flagged = n_flags is not None
    preprocess_cfg = PreprocessConfig(
        **data_cfg["preprocess"], metric=data_cfg.get("metric", "l2")
    )
    loaded = build_training_data(
        descriptor_path=data_cfg["real_path"],
        file_format=data_cfg["format"],
        descriptor_dim=int(data_cfg["descriptor_dim"]),
        holdout_fraction=float(data_cfg["holdout_fraction"]),
        preprocess_cfg=preprocess_cfg,
        seed=seed,
        synthetic_if_missing=bool(data_cfg["synthetic_if_missing"]),
        synthetic_num_vectors=int(data_cfg["synthetic_num_vectors"]),
        kv_layer=data_cfg.get("kv_layer"),
        kv_books=data_cfg.get("kv_books"),
        kv_n_sink=int(data_cfg.get("kv_n_sink", 1)),
        kv_n_tail=kv_n_tail,
        kv_tail_holdout=kv_tail_holdout,
    )
    if flagged:
        x_train, x_holdout, preprocess_state, flags_train, flags_holdout = loaded
    else:
        x_train, x_holdout, preprocess_state = loaded

    model_cfg = config["model"]
    norm_out = output_normalize(model_cfg)
    train_cfg = config["training"]
    latent_dim = int(model_cfg["latent_dim"])
    descriptor_dim = int(data_cfg["descriptor_dim"])
    gate_distance_floor = float(
        model_cfg.get("critic_distance_floor", DEFAULT_DISTANCE_FLOOR)
    )

    generator = build_generator(model_cfg, output_dim=descriptor_dim).to(device)
    critic = build_critic(model_cfg, input_dim=descriptor_dim).to(device)
    check_output_nonneg(model_cfg, x_train)

    lr_g = float(train_cfg["lr_g"])
    lr_d = float(train_cfg["lr_d"])
    lr_g_warmup_steps = train_cfg.get("lr_g_warmup_steps", 0)
    if type(lr_g_warmup_steps) is not int or lr_g_warmup_steps < 0:
        raise ValueError(
            "training.lr_g_warmup_steps must be a non-negative integer, got "
            f"{lr_g_warmup_steps!r}"
        )
    lr_g_decay = train_cfg.get("lr_g_decay")
    lr_d_decay = train_cfg.get("lr_d_decay")
    for key, decay in (("lr_g_decay", lr_g_decay), ("lr_d_decay", lr_d_decay)):
        if decay is not None and decay != "cosine":
            raise ValueError(f"training.{key} must be cosine or absent, got {decay!r}")
        if decay and lr_g_warmup_steps >= int(train_cfg["num_gen_steps"]):
            raise ValueError(
                f"training.{key} needs steps after the warmup: lr_g_warmup_steps is "
                f"{lr_g_warmup_steps} and num_gen_steps is {train_cfg['num_gen_steps']}"
            )
    betas = tuple(float(x) for x in train_cfg["betas"])
    optim_g = torch.optim.Adam(generator.parameters(), lr=lr_g, betas=betas)
    optim_d = torch.optim.Adam(critic.parameters(), lr=lr_d, betas=betas)

    bank_critic = isinstance(critic, BankNeighbourhoodCritic)
    num_workers = int(train_cfg.get("num_workers", 0))
    if flagged:
        # A flagged run has a per-vector critic (build_critic refuses the
        # bank critic with flags), so no dataset or row ids are needed.
        stream = FlagBatchStream(
            x_train,
            flags_train,
            batch_size=int(train_cfg["batch_size"]),
            tail_share=tail_batch_share,
            seed=seed,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
        )
    else:
        dataset = (
            IndexedTensorDataset(x_train)
            if bank_critic
            else NumpyTensorDataset(x_train)
        )
        loader = build_dataloader(
            dataset,
            batch_size=int(train_cfg["batch_size"]),
            num_workers=num_workers,
            seed=seed,
            pin_memory=(device.type == "cuda"),
        )
        data_iter = iter(loader)

    # Fixed rows and latents for the critic readouts (critic_readouts), drawn
    # with generators of their own so that a run with the key trains exactly
    # as it would without it.
    gap_batches = train_cfg.get("critic_gap_batches")
    if gap_batches is not None:
        gap_batches = int(gap_batches)
        gap_rows = gap_batches * int(train_cfg["batch_size"])
        if gap_batches < 1:
            raise ValueError(
                f"training.critic_gap_batches must be at least 1, got {gap_batches}"
            )
        if flagged or bank_critic:
            raise ValueError(
                "training.critic_gap_batches is not supported with model.n_flags "
                "or critic_type 'neighbourhood_bank'"
            )
        if min(x_train.shape[0], x_holdout.shape[0]) < gap_rows:
            raise ValueError(
                f"training.critic_gap_batches={gap_batches} needs {gap_rows} rows "
                f"in each split; train has {x_train.shape[0]}, holdout has "
                f"{x_holdout.shape[0]}"
            )
        gap_rng = np.random.default_rng(seed)
        gap_train, gap_holdout = (
            torch.from_numpy(
                np.ascontiguousarray(
                    x[np.sort(gap_rng.choice(x.shape[0], gap_rows, replace=False))],
                    dtype=np.float32,
                )
            )
            for x in (x_train, x_holdout)
        )
        gap_latents = torch.randn(
            gap_rows, latent_dim, generator=torch.Generator().manual_seed(seed)
        )

    # Generator EMA (stabilises samples / checkpoint). Disabled when decay <= 0.
    ema_decay = float(train_cfg.get("ema_decay", 0.0))
    use_ema = ema_decay > 0.0
    # decay >= 1 never accumulates: the zero-initialised shadow would stay at
    # zero and bias correction cannot rescue it, so eval and best_generator.pt
    # would silently come from an all-zero generator. Reject it up front.
    if use_ema and ema_decay >= 1.0:
        raise ValueError(f"ema_decay must be < 1.0 to accumulate, got {ema_decay}")
    ema_params: dict[str, Tensor] = init_ema_params(generator) if use_ema else {}
    ema_step = 0

    amp = bool(train_cfg["amp"] and device.type == "cuda")
    scaler_d = GradScaler(device="cuda", enabled=amp)
    scaler_g = GradScaler(device="cuda", enabled=amp)

    lambda_gp = float(train_cfg["lambda_gp"])
    n_critic = int(train_cfg["n_critic"])
    num_gen_steps = int(train_cfg["num_gen_steps"])
    log_every = int(train_cfg["log_every"])
    eval_every = int(train_cfg["eval_every"])
    save_every = int(train_cfg["save_every"])
    distance_reg_alpha = float(train_cfg.get("distance_reg_alpha", 0.0))
    distance_reg_max_points = int(train_cfg.get("distance_reg_max_points", 128))
    lid_reg_alpha = float(train_cfg.get("lid_reg_alpha", 0.0))
    lid_reg_k = int(train_cfg.get("lid_reg_k", 20))
    lid_reg_max_points = int(train_cfg.get("lid_reg_max_points", 256))
    lid_reg_target = LogRatioTarget()
    spectrum_reg_alpha = float(train_cfg.get("spectrum_reg_alpha", 0.0))

    run_meta = {
        "seed": seed,
        "device": str(device),
        "data": {
            "num_train": int(x_train.shape[0]),
            "num_holdout": int(x_holdout.shape[0]),
            "descriptor_dim": descriptor_dim,
            "dropped_zero_rows": int(preprocess_state.dropped_zero_rows),
        },
        "preprocess_state": preprocess_state.to_serializable(),
        "gpu": gpu_meta,
        "metrics": [],
    }
    if flagged:
        # num_train / num_holdout above count both flags.
        run_meta["data"]["num_train_tail"] = int(np.sum(flags_train == TAIL))
        run_meta["data"]["num_holdout_tail"] = int(np.sum(flags_holdout == TAIL))

    best_cov = float("inf")
    select_on = str(train_cfg.get("select_on", "cov_fro"))
    if select_on not in SELECTORS:
        raise ValueError(
            f"training.select_on must be one of {SELECTORS}, got {select_on!r}"
        )
    if flagged and select_on != "gate":
        raise ValueError(
            f"model.n_flags needs training.select_on 'gate', got {select_on!r}; "
            "cov_fro would select on the body covariance alone"
        )
    best_score = float("inf")
    metric = data_cfg.get("metric", "l2")

    start_step = 0
    if resume is not None:
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        start_step = int(ckpt["step"])
        # Cheap refusals first, before any load_state_dict call does wasted
        # work on a resume we are about to reject anyway.
        if start_step >= num_gen_steps:
            raise ValueError(
                f"checkpoint is at step {start_step}, already at or past "
                f"num_gen_steps={num_gen_steps}; raise the budget to continue"
            )
        ckpt_select_on = str(ckpt.get("select_on", "cov_fro"))
        if ckpt_select_on != select_on:
            raise ValueError(
                f"{resume} was selected under select_on={ckpt_select_on!r} but the "
                f"config says {select_on!r}; a resume cannot mix two selection scores"
            )
        # Checkpoints written before the flag was recorded are not checked: the
        # scout_kv v0 runs trained with it off, so no default would be safe.
        ckpt_norm_out = ckpt.get("output_normalize")
        if ckpt_norm_out is not None and bool(ckpt_norm_out) != norm_out:
            raise ValueError(
                f"{resume} was trained with model.output_normalize={ckpt_norm_out} but "
                f"the config says {norm_out}; a resume cannot change what the critic sees"
            )
        # A checkpoint without the key predates conditioning, so it is
        # unconditioned.
        ckpt_n_flags = ckpt.get("n_flags")
        if ckpt_n_flags != n_flags:
            raise ValueError(
                f"{resume} was trained with model.n_flags={ckpt_n_flags} but the "
                f"config says {n_flags}; a resume cannot change the conditioning"
            )
        if use_ema:
            saved = ckpt.get("ema_params") or {}
            # An EMA-enabled resume from a checkpoint written without a shadow
            # would restart the average silently, which is the exact failure
            # persisting it was meant to prevent. Refuse instead.
            if not saved:
                raise ValueError(
                    f"{resume} carries no EMA shadow but ema_decay is "
                    f"{ema_decay}; resuming would silently restart the average"
                )
        # best_generator.pt is written with EMA weights whenever EMA is
        # enabled (see save_checkpoint's docstring). Installing those as the
        # live parameters here would pair EMA-derived weights with
        # optim_g_state_dict's Adam moments -- which belong to the discarded
        # live weights -- and the restored shadow would re-average toward the
        # wrong weights from then on. Only a live-weights checkpoint is safe
        # to resume from.
        generator_weights = ckpt.get("generator_weights", "live")
        if generator_weights != "live":
            raise ValueError(
                f"{resume} holds '{generator_weights}' generator weights, not "
                f"'live'; only a live-weights checkpoint can be resumed from "
                f"(a best_generator.pt written with EMA enabled cannot be)"
            )
        generator.load_state_dict(ckpt["generator_state_dict"])
        critic.load_state_dict(ckpt["critic_state_dict"])
        optim_g.load_state_dict(ckpt["optim_g_state_dict"])
        optim_d.load_state_dict(ckpt["optim_d_state_dict"])
        ema_step = int(ckpt.get("ema_step", 0))
        best_cov = float(ckpt.get("best_cov", float("inf")))
        best_score = float(ckpt.get("best_score", float("inf")))
        if use_ema:
            ema_params = {k: v.to(device) for k, v in ckpt["ema_params"].items()}

    run_meta["resumed_from_step"] = start_step

    if bank_critic:
        # The real bank is a fixed subset of the training split, drawn once
        # per run seed. A resume takes the indices load_state_dict restored
        # from the checkpoint rather than redrawing, so the bank the critic
        # was trained against is the bank it continues against. The fake
        # ring is not checkpointed; it refills within bank_size / batch_size
        # generator steps, during which fake rows fall back to within-batch
        # profiles, and `fake_bank_filled_step` records when that ended.
        indices = (
            critic.real_bank_indices.cpu()
            if resume is not None
            else draw_real_bank_indices(x_train.shape[0], critic.bank_size, seed)
        )
        critic.set_real_bank(dataset.x, indices)
        run_meta["critic_bank_size"] = critic.bank_size

    # Real-side gate statistics are a property of the holdout, not of the
    # step: computed once, repeated into every eval entry so each is
    # self-describing. Measured after the resume refusals above, so an
    # invalid --resume fails fast without paying for a ~2 s k-NN pass.
    if flagged:
        # One holdout and one real-side gate per flag.
        holdout_by_flag = {f: x_holdout[flags_holdout == f] for f in (BODY, TAIL)}
        real_gate_by_flag = {
            f: gate_statistics(
                holdout_by_flag[f],
                metric=metric,
                seed=seed,
                distance_floor=gate_distance_floor,
            )
            for f in (BODY, TAIL)
        }
    # With training.gate_reference_path the target is the gate's own real
    # statistics and the fake side is GATE_ROWS rows measured with GATE_SEED;
    # without it, the holdout and as many generated rows, with the run's seed.
    reference_gate = gate_reference(
        config, flagged=flagged, distance_floor=gate_distance_floor
    )
    if reference_gate is not None:
        real_gate = reference_gate
        gate_seed = GATE_SEED
        run_meta["gate_reference"] = {
            "path": str(train_cfg["gate_reference_path"]),
            "max_vectors": GATE_MAX_VECTORS,
            "rows": GATE_ROWS,
            "seed": GATE_SEED,
            "real": {key: reference_gate[key] for key in LOGGED},
        }
    else:
        gate_seed = seed
        real_gate = (
            gate_statistics(
                x_holdout, metric=metric, seed=seed, distance_floor=gate_distance_floor
            )
            if select_on == "gate" and not flagged
            else None
        )
    # Fixed latents for the linear-skip balance readout and the spherical
    # radius/direction-rank readout, drawn from a separate generator so the
    # training stream is exactly what it was.
    energy_probe = None
    if isinstance(generator, (LinearSkipGenerator, SphericalGenerator)):
        probe_rng = torch.Generator(device=device)
        probe_rng.manual_seed(seed)
        energy_probe = torch.randn(4096, latent_dim, generator=probe_rng, device=device)
    # Whether a best_generator.pt has been written this run (or was already
    # written before a resume). inf < inf is False, so under `gate` a run
    # where every evaluation scores inf never sets this -- checked below.
    best_checkpoint_written = best_score < float("inf")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    train_start = time.perf_counter()

    for step in range(start_step + 1, num_gen_steps + 1):
        d_loss_val = 0.0
        gp_val = 0.0
        wasserstein_val = 0.0
        wasserstein_flag_vals = {BODY: 0.0, TAIL: 0.0}

        if lr_d_decay:
            for group in optim_d.param_groups:
                group["lr"] = critic_lr(
                    lr_d, step, lr_g_warmup_steps, num_gen_steps, lr_d_decay
                )
        for _ in range(n_critic):
            flags = None
            if flagged:
                real_batch, flags = stream.next()
                real = real_batch.to(device)
                flags = flags.to(device)
                real_ids = None
            else:
                try:
                    real_batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(loader)
                    real_batch = next(data_iter)

                real_batch, real_ids = split_batch(real_batch)
                real = real_batch.to(device)
                real_ids = None if real_ids is None else real_ids.to(device)
            batch_size = real.shape[0]
            z = torch.randn(batch_size, latent_dim, device=device)

            optim_d.zero_grad(set_to_none=True)
            with autocast("cuda", enabled=amp):
                fake = (generator(z) if flags is None else generator(z, flags)).detach()
                if norm_out:
                    fake = normalize_l2(fake)
                d_real = score_population(
                    critic, real, "real", row_ids=real_ids, flags=flags
                )
                d_fake = score_population(critic, fake, "fake", flags=flags)
                gp = gradient_penalty(critic, real, fake, device=device, flags=flags)
                d_loss = -(d_real.mean() - d_fake.mean()) + lambda_gp * gp

            scaler_d.scale(d_loss).backward()
            scaler_d.step(optim_d)
            scaler_d.update()

            d_loss_val += float(d_loss.item())
            gp_val += float(gp.item())
            wasserstein_val += float((d_real.mean() - d_fake.mean()).item())
            if flagged:
                for f in (BODY, TAIL):
                    rows = flags == f
                    wasserstein_flag_vals[f] += float(
                        (d_real[rows].mean() - d_fake[rows].mean()).item()
                    )

        d_loss_val /= n_critic
        gp_val /= n_critic
        wasserstein_val /= n_critic

        gen_flags = None
        if flagged:
            real_batch, gen_flags = stream.next()
            gen_flags = gen_flags.to(device)
        else:
            try:
                real_batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                real_batch = next(data_iter)
            real_batch, _ = split_batch(real_batch)
        batch_size = real_batch.shape[0]

        if lr_g_warmup_steps or lr_g_decay:
            # From the step, not from a scheduler's state, so a resumed run
            # continues the schedule.
            for group in optim_g.param_groups:
                group["lr"] = generator_lr(
                    lr_g, step, lr_g_warmup_steps, num_gen_steps, lr_g_decay
                )
        optim_g.zero_grad(set_to_none=True)
        with autocast("cuda", enabled=amp):
            z = torch.randn(batch_size, latent_dim, device=device)
            fake = generator(z) if gen_flags is None else generator(z, gen_flags)
            if norm_out:
                fake = normalize_l2(fake)
            adv_loss = -score_population(critic, fake, "fake", flags=gen_flags).mean()
            g_loss = adv_loss
            # Transferred once and shared: the regularizers all want the same
            # batch, and doing it per-branch pays for a host-to-device copy per
            # enabled term on every generator step. Gated on all three, so the
            # all-alphas-zero path still does not touch real_batch at all.
            real_for_reg = (
                real_batch.to(device)
                if (
                    distance_reg_alpha > 0.0
                    or lid_reg_alpha > 0.0
                    or spectrum_reg_alpha > 0.0
                )
                else None
            )
            if distance_reg_alpha > 0.0:
                dist_real = batch_pairwise_distance_mean(
                    real_for_reg, max_points=distance_reg_max_points
                )
                dist_fake = batch_pairwise_distance_mean(
                    fake, max_points=distance_reg_max_points
                )
                distance_reg = torch.abs(dist_real - dist_fake)
                g_loss = g_loss + distance_reg_alpha * distance_reg
            else:
                distance_reg = torch.zeros((), device=device, dtype=fake.dtype)
            if lid_reg_alpha > 0.0:
                # Reduction-heavy pairwise-distance numerics: run this outside
                # autocast rather than inheriting the enclosing fp16 region.
                # x @ x.T is autocast-listed to fp16, and the expanded-square
                # form (sq + sq - 2*xx^T) is the classic catastrophic-
                # cancellation case; eps=1e-12 is below fp16's smallest
                # subnormal (~6e-8) so the clamp would silently no-op; and the
                # EMA would accumulate in fp16 where the ULP at profile
                # magnitudes ~0.07 is on the same order as the 0.01x update
                # step, risking quantisation stalls.
                with autocast("cuda", enabled=False):
                    lid_reg = log_ratio_penalty(
                        fake.float(),
                        real_for_reg,
                        k=lid_reg_k,
                        max_points=lid_reg_max_points,
                        target=lid_reg_target,
                    )
                g_loss = g_loss + lid_reg_alpha * lid_reg
            else:
                lid_reg = torch.zeros((), device=device, dtype=fake.dtype)
            if spectrum_reg_alpha > 0.0:
                spectrum_reg = spectrum_distance(real_for_reg, fake)
                g_loss = g_loss + spectrum_reg_alpha * spectrum_reg
            else:
                # float32, not fake.dtype: spectrum_distance returns float32
                # even under autocast, so the disabled placeholder should not
                # be the one value of this metric that is fp16.
                spectrum_reg = torch.zeros((), device=device, dtype=torch.float32)
        scaler_g.scale(g_loss).backward()
        scaler_g.step(optim_g)
        scaler_g.update()

        if bank_critic:
            # After the score, never before: the batch just scored must not
            # find itself in the ring at the floor.
            critic.write_fake(fake.detach())
            if critic.fake_bank_full and "fake_bank_filled_step" not in run_meta:
                run_meta["fake_bank_filled_step"] = step

        if use_ema:
            ema_update(ema_params, generator, ema_decay)
            ema_step += 1

        if step % log_every == 0 or step == 1:
            msg = {
                "step": step,
                "g_loss": float(g_loss.item()),
                "d_loss": d_loss_val,
                "gp": gp_val,
                "wasserstein": wasserstein_val,
                "adv_loss": float(adv_loss.item()),
                "distance_reg": float(distance_reg.item()),
                "lid_reg": float(lid_reg.item()),
                "spectrum_reg": float(spectrum_reg.item()),
            }
            if flagged:
                msg["wasserstein_body"] = wasserstein_flag_vals[BODY] / n_critic
                msg["wasserstein_tail"] = wasserstein_flag_vals[TAIL] / n_critic
            run_meta["metrics"].append(msg)
            print(json.dumps(msg))

        if step % eval_every == 0 or step == num_gen_steps:
            # Read from the live generator, which is the one the critic is
            # trained against, so before the EMA swap below.
            readouts = (
                critic_readouts(
                    critic,
                    generator,
                    gap_train,
                    gap_holdout,
                    gap_latents,
                    batch_size=int(train_cfg["batch_size"]),
                    device=device,
                    normalize=norm_out,
                )
                if gap_batches is not None
                else {}
            )
            # Evaluate / sample from the (bias-corrected) EMA weights for a
            # stabilised view; the context manager restores the live weights on
            # the way out, including if the eval body raises. No-op when EMA is
            # disabled.
            with ema_weights(generator, ema_params, decay=ema_decay, ema_step=ema_step):
                if flagged:
                    stats = flagged_eval_stats(
                        generator,
                        holdout_by_flag,
                        real_gate_by_flag,
                        latent_dim=latent_dim,
                        batch_size=int(train_cfg["batch_size"]),
                        device=device,
                        normalize=norm_out,
                        metric=metric,
                        seed=seed,
                        distance_floor=gate_distance_floor,
                    )
                else:
                    fake_holdout = sample_generator(
                        generator=generator,
                        num_samples=x_holdout.shape[0],
                        latent_dim=latent_dim,
                        batch_size=int(train_cfg["batch_size"]),
                        device=device,
                        normalize=norm_out,
                    )
                    stats = tensor_stats(x_holdout, fake_holdout)
                    stats.update(collapse_stats(fake_holdout))
                    if energy_probe is not None:
                        # As with the gate block below: a failure here is a
                        # property of this one checkpoint's diagnostics readout,
                        # not of the run, and must not take the whole run down
                        # with it -- run_metadata.json is only written after the
                        # loop, so an uncaught exception here would discard every
                        # eval entry collected so far.
                        try:
                            if isinstance(generator, SphericalGenerator):
                                stats.update(generator.diagnostics(energy_probe))
                            else:
                                stats.update(generator.component_energies(energy_probe))
                        except Exception as e:
                            stats["diagnostics_error"] = f"{type(e).__name__}: {e}"
                    if select_on == "gate":
                        # The holdout-sized sample above serves the moment
                        # statistics; a gate reference is measured against its
                        # own row count.
                        fake_gate = (
                            sample_generator(
                                generator=generator,
                                num_samples=GATE_ROWS,
                                latent_dim=latent_dim,
                                batch_size=int(train_cfg["batch_size"]),
                                device=device,
                                normalize=norm_out,
                            )
                            if reference_gate is not None
                            else fake_holdout
                        )
                        # A fake-side failure is contained; see half_gate_stats.
                        gate, score = half_gate_stats(
                            fake_gate,
                            real_gate,
                            prefix="",
                            metric=metric,
                            seed=gate_seed,
                            distance_floor=gate_distance_floor,
                        )
                        stats.update(gate)
                        stats["selection_score"] = score
                stats.update(readouts)
                stats["step"] = step
                run_meta.setdefault("eval", []).append(stats)
                print(json.dumps({"eval": stats}))
                # best_cov keeps tracking cov_fro under both selectors so the
                # two can be compared after the fact.
                improved_cov = stats["cov_fro"] < best_cov
                if improved_cov:
                    best_cov = stats["cov_fro"]
                if select_on == "gate":
                    improved = stats["selection_score"] < best_score
                    if improved:
                        best_score = stats["selection_score"]
                else:
                    improved = improved_cov
                if improved:
                    # Saved from inside the EMA swap: generator_state_dict holds
                    # EMA weights, but optim_g_state_dict (and the critic) are
                    # the LIVE training state -- the optimiser moments belong to
                    # the live parameters, not to the EMA shadow. Resuming from
                    # this file therefore mixes EMA weights with live moments;
                    # the "generator_weights" key records which is which.
                    save_checkpoint(
                        generator,
                        critic,
                        optim_g,
                        optim_d,
                        out_dir,
                        step,
                        best=True,
                        generator_weights="ema" if use_ema else "live",
                        ema_params=ema_params,
                        ema_step=ema_step,
                        best_cov=best_cov,
                        select_on=select_on,
                        best_score=best_score,
                        output_normalize=norm_out,
                        n_flags=n_flags,
                    )
                    best_checkpoint_written = True

        if step % save_every == 0:
            # Outside the EMA swap: this one holds live weights throughout.
            save_checkpoint(
                generator,
                critic,
                optim_g,
                optim_d,
                out_dir,
                step,
                best=False,
                generator_weights="live",
                ema_params=ema_params,
                ema_step=ema_step,
                best_cov=best_cov,
                select_on=select_on,
                best_score=best_score,
                output_normalize=norm_out,
                n_flags=n_flags,
            )

    # Steps run by this call, so a resumed run's rate is steps / train_seconds.
    # The seconds include the evaluations.
    run_meta["timing"] = {
        "train_seconds": time.perf_counter() - train_start,
        "steps": num_gen_steps - start_step,
    }
    run_meta["gpu_peak"] = (
        {
            "max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "max_memory_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        }
        if device.type == "cuda"
        else None
    )

    with (out_dir / "run_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(run_meta, f, indent=2)

    with (out_dir / "run_config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    if select_on == "gate" and not best_checkpoint_written:
        raise RuntimeError(
            f"{out_dir}: every evaluation scored inf under select_on='gate'; "
            "no checkpoint was selected as best_generator.pt"
        )

    return out_dir / "best_generator.pt", run_meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train WGAN-GP for SIFT1M-like descriptors."
    )
    parser.add_argument(
        "--config", type=str, required=True, help="Path to YAML config."
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Checkpoint to continue from. The config's num_gen_steps is the "
        "target total, not an additional budget.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with Path(args.config).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    device = resolve_device(config["device"], strict=True)
    train_cfg = config["training"]
    with claim_gpu(
        device,
        run_dir=Path(config["output_dir"]),
        timeout_s=float(train_cfg.get("gpu_lock_timeout_s", 1800.0)),
    ):
        best_ckpt, _ = train(config, resume=args.resume)
    print(f"Training complete. Best checkpoint: {best_ckpt}")


if __name__ == "__main__":
    main()
