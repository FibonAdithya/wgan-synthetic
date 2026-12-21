"""Verdict on a pilot run, read from its `run_metadata.json`.

Spec: docs/ai/specs/2026-12-20-generic-generator-design.md, "Pilot, before
the grid". A pilot is a short run that decides whether a long one is worth
its GPU time. The trainer logs collapse statistics but compares them with
nothing, so the pilot has a rule of its own, with four criteria:

1. `losses_finite`: every logged loss is finite up to the pilot step, and
   the log reaches that step.
2. `selection_finite`: the evaluation at the pilot step has a finite
   `selection_score`.
3. `lid_at_least_a_quarter`: at that evaluation the generated sample's LID
   median is at least a quarter of the real holdout's. An earlier NYTimes
   rung collapsed to LID 5 against 56.
4. `memory_below_limit`: the peak GPU memory, plus an allowance for the CUDA
   context that torch's own counter leaves out, is below the limit.

    python -m src.eval.pilot_check --run-dir RUN --step 3000 --output RUN/pilot.json

Exits 0 when all four hold and 1 otherwise. A value that is missing, None or
NaN fails its criterion: a pilot must never pass by default.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

MEMORY_LIMIT_BYTES = 8 * 1024**3
# torch.cuda.max_memory_reserved counts the allocator's pool, not the CUDA
# context nvidia-smi also charges to the process (about 250-300 MiB).
CONTEXT_BYTES = 512 * 1024**2
LID_SHARE = 0.25


def _finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _criterion(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "pass": bool(passed), "detail": detail}


def _losses_finite(run_meta: dict[str, Any], step: int) -> dict[str, Any]:
    name = "losses_finite"
    entries = [m for m in run_meta.get("metrics", []) if m.get("step", 0) <= step]
    if not any(m.get("step") == step for m in entries):
        return _criterion(name, False, f"the log has no entry at step {step}")
    for entry in entries:
        for key, value in entry.items():
            if not _finite(value):
                return _criterion(
                    name, False, f"{key} is {value!r} at step {entry.get('step')}"
                )
    return _criterion(
        name, True, f"{len(entries)} log entries up to step {step}, all finite"
    )


def _eval_at(run_meta: dict[str, Any], step: int) -> dict[str, Any] | None:
    for entry in run_meta.get("eval", []):
        if entry.get("step") == step:
            return entry
    return None


def _selection_finite(entry: dict[str, Any] | None, step: int) -> dict[str, Any]:
    name = "selection_finite"
    if entry is None:
        return _criterion(name, False, f"no evaluation at step {step}")
    score = entry.get("selection_score")
    return _criterion(name, _finite(score), f"selection_score is {score!r}")


def _lid_at_least_a_quarter(entry: dict[str, Any] | None, step: int) -> dict[str, Any]:
    name = "lid_at_least_a_quarter"
    if entry is None:
        return _criterion(name, False, f"no evaluation at step {step}")
    fake = entry.get("gate_fake_lid_median")
    real = entry.get("gate_real_lid_median")
    if not _finite(fake) or not _finite(real):
        return _criterion(name, False, f"LID median is {fake!r} against {real!r}")
    return _criterion(
        name,
        fake >= LID_SHARE * real,
        f"LID median {fake:.4g} against {real:.4g} for real "
        f"(needs {LID_SHARE * real:.4g})",
    )


def _memory_below_limit(
    run_meta: dict[str, Any], memory_limit_bytes: int, context_bytes: int
) -> dict[str, Any]:
    name = "memory_below_limit"
    peak = (run_meta.get("gpu_peak") or {}).get("max_memory_reserved_bytes")
    if not _finite(peak):
        return _criterion(name, False, "no GPU peak was recorded (a CPU run?)")
    total = peak + context_bytes
    return _criterion(
        name,
        total < memory_limit_bytes,
        f"peak reserved {peak / 1024**2:.0f} MiB + {context_bytes / 1024**2:.0f} "
        f"MiB context against {memory_limit_bytes / 1024**2:.0f} MiB",
    )


def pilot_verdict(
    run_meta: dict[str, Any],
    step: int,
    memory_limit_bytes: int = MEMORY_LIMIT_BYTES,
    context_bytes: int = CONTEXT_BYTES,
) -> dict[str, Any]:
    """The four criteria for one run, and whether all of them hold."""
    entry = _eval_at(run_meta, step)
    criteria = [
        _losses_finite(run_meta, step),
        _selection_finite(entry, step),
        _lid_at_least_a_quarter(entry, step),
        _memory_below_limit(run_meta, memory_limit_bytes, context_bytes),
    ]
    timing = run_meta.get("timing") or {}
    seconds, steps = timing.get("train_seconds"), timing.get("steps")
    rate = (
        steps / seconds if _finite(seconds) and _finite(steps) and seconds > 0 else None
    )
    return {
        "pass": all(c["pass"] for c in criteria),
        "step": step,
        "criteria": criteria,
        # Includes the evaluations, so a long run is a little faster than this.
        "steps_per_second": rate,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--output", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    meta_path = Path(args.run_dir) / "run_metadata.json"
    run_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    verdict = pilot_verdict(run_meta, args.step)
    text = json.dumps(verdict, indent=2)
    if args.output is not None:
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)
    raise SystemExit(0 if verdict["pass"] else 1)


if __name__ == "__main__":
    main()
