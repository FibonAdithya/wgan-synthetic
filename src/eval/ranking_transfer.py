"""Do the gate statistics rank corpora as index cost does?

Joins one family's eda_report statistics (`summary.json`), check_gate verdicts
(`gate/<label>.json`) and index costs (`costs.jsonl`, from
`src.eval.index_cost measure`) and writes the analysis in
docs/ai/specs/2026-12-20-ranking-transfer-design.md:

- real_floor: mean, min and max of each statistic and cost over the real draws
  (`real_d*`), which is the noise floor;
- spearman: each statistic against each cost, over the real draws and the
  synthetic corpora;
- pass_vs_floor: per cost, the synthetic corpora split by gate verdict and by
  whether the cost falls inside the real floor;
- tau: Kendall's tau-b between each synthetic corpus's distance from real on
  the statistics (D_gate, scaled by the band widths) and on each cost (D_cost,
  the absolute log ratio to the real mean);
- tau_ablation (written by the CLI): tau as above with D_gate built from
  subsets of the statistics, from `tau_ablation`.

A corpus that never reaches a cost's recall target ranks last on that cost,
everywhere. The canonical `real` set of eda_report has no cost record; it
supplies the bands and its verdict only.

    python -m src.eval.ranking_transfer --family-dir D --out D/analysis.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

from src.eval.index_cost import COST_NAMES, REAL_DRAW_PREFIX

STATS = ("lid_median", "relative_contrast_median", "hubness_skew", "ivf_gini")
REAL = "real"
REAL_DRAW_RE = re.compile(rf"^{REAL_DRAW_PREFIX}\d+$")


def is_real_draw(label: str) -> bool:
    return REAL_DRAW_RE.fullmatch(label) is not None


def group_of(label: str) -> str:
    return "real" if is_real_draw(label) else label.split("_", 1)[0]


def rank_key(value: float | None) -> float:
    """A cost for ranking: unreached (None) ranks after every finite cost."""
    return math.inf if value is None else float(value)


def d_gate(
    stats: dict[str, float],
    real_mean: dict[str, float],
    bands: dict[str, tuple[float, float]],
    use: tuple[str, ...] = STATS,
) -> float:
    """Sum over the statistics in `use` of |s - real mean| / band width."""
    return float(
        sum(abs(stats[s] - real_mean[s]) / (bands[s][1] - bands[s][0]) for s in use)
    )


def d_cost(value: float | None, real_mean: float) -> float:
    """|log(cost / real mean)|, or inf when the target was not reached."""
    return math.inf if value is None else abs(math.log(value / real_mean))


def _varies(xs: list[float], ys: list[float]) -> bool:
    """Both columns hold at least two distinct values, so a rank correlation is defined."""
    return len(set(xs)) > 1 and len(set(ys)) > 1


def _finite_or_none(x: float) -> float | None:
    return None if x is None or not math.isfinite(x) else float(x)


def _load(family_dir: Path):
    summary = json.loads((family_dir / "summary.json").read_text())
    stats = {}
    for row in summary["stats"]:
        nulls = [s for s in STATS if row.get(s) is None]
        if nulls:
            raise ValueError(
                f"{row['name']}: no value for {nulls} in summary.json (eda_report records "
                "null when every query was discarded)"
            )
        stats[row["name"]] = {s: float(row[s]) for s in STATS}
    costs = {}
    for line in (family_dir / "costs.jsonl").read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec["label"] in costs:
                raise ValueError(f"costs.jsonl holds two records for {rec['label']!r}")
            costs[rec["label"]] = rec["costs"]
    if REAL not in stats:
        raise ValueError(f"{family_dir}/summary.json has no canonical {REAL!r} set")
    labels = set(stats) - {REAL}
    gates = {}
    missing_gate = []
    for label in sorted(labels | {REAL}):
        path = family_dir / "gate" / f"{label}.json"
        if not path.exists():
            missing_gate.append(label)
            continue
        try:
            gates[label] = json.loads(path.read_text())
            gates[label]["verdict"]
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(
                f"{label}: gate/{label}.json holds no verdict (check_gate failed?)"
            ) from exc
    problems = []
    if missing_gate:
        problems.append(f"no gate verdict for {missing_gate}")
    if labels - set(costs):
        problems.append(f"no cost record for {sorted(labels - set(costs))}")
    if set(costs) - labels:
        problems.append(
            f"cost records with no statistics for {sorted(set(costs) - labels)}"
        )
    if problems:
        raise ValueError(f"{family_dir}: labels disagree: " + "; ".join(problems))
    return stats, gates, costs


def _floor(values: list[float | None]) -> dict:
    reached = [v for v in values if v is not None]
    if not reached:
        return {
            "mean": None,
            "min": None,
            "max": None,
            "n": 0,
            "unreached": len(values),
        }
    return {
        "mean": float(np.mean(reached)),
        "min": float(min(reached)),
        "max": float(max(reached)),
        "n": len(reached),
        "unreached": len(values) - len(reached),
    }


def analyse(family_dir: Path) -> dict:
    family_dir = Path(family_dir)
    stats, gates, costs = _load(family_dir)
    bands = {
        s["statistic"]: (float(s["band"]["min"]), float(s["band"]["max"]))
        for s in gates[REAL]["statistics"]
    }
    missing = [s for s in STATS if s not in bands]
    if missing:
        raise ValueError(f"the real verdict has no band for {missing}")

    labels = sorted(set(stats) - {REAL})
    real = [label for label in labels if is_real_draw(label)]
    synth = [label for label in labels if not is_real_draw(label)]
    if not real:
        raise ValueError(f"{family_dir}: no real draws ({REAL_DRAW_PREFIX}*)")

    real_floor = {s: _floor([stats[label][s] for label in real]) for s in STATS}
    real_floor.update(
        {c: _floor([costs[label][c] for label in real]) for c in COST_NAMES}
    )
    real_mean = {s: real_floor[s]["mean"] for s in STATS}

    spearman = {}
    for s in STATS:
        xs = [stats[label][s] for label in labels]
        spearman[s] = {}
        for c in COST_NAMES:
            ys = [rank_key(costs[label][c]) for label in labels]
            rho = spearmanr(xs, ys).statistic if _varies(xs, ys) else float("nan")
            spearman[s][c] = _finite_or_none(rho)

    corpora = []
    for label in labels:
        dc = {}
        for c in COST_NAMES:
            mean = real_floor[c]["mean"]
            dc[c] = None if mean is None else d_cost(costs[label][c], mean)
        corpora.append(
            {
                "label": label,
                "group": group_of(label),
                "stats": stats[label],
                "verdict": gates[label]["verdict"],
                "costs": costs[label],
                "d_gate": d_gate(stats[label], real_mean, bands),
                "d_cost": dc,
            }
        )
    by_label = {c["label"]: c for c in corpora}

    pass_vs_floor, tau = {}, {}
    for c in COST_NAMES:
        fl = real_floor[c]
        if fl["mean"] is None:
            pass_vs_floor[c] = None
            tau[c] = None
            continue
        cells = {"pass_in": [], "pass_out": [], "fail_in": [], "fail_out": []}
        for label in synth:
            v = costs[label][c]
            inside = v is not None and fl["min"] <= v <= fl["max"]
            side = "pass" if gates[label]["verdict"] == "pass" else "fail"
            cells[f"{side}_{'in' if inside else 'out'}"].append(label)
        pass_vs_floor[c] = cells
        xs = [by_label[label]["d_gate"] for label in synth]
        ys = [by_label[label]["d_cost"][c] for label in synth]
        t = kendalltau(xs, ys).statistic if _varies(xs, ys) else float("nan")
        tau[c] = {
            "tau": _finite_or_none(t),
            "n": len(synth),
            "unreached": sum(costs[label][c] is None for label in synth),
        }

    for corpus in corpora:
        corpus["d_cost"] = {c: _finite_or_none(v) for c, v in corpus["d_cost"].items()}

    return {
        "family_dir": str(family_dir),
        "real_verdict": gates[REAL]["verdict"],
        "bands": {s: list(bands[s]) for s in STATS},
        "n_real_draws": len(real),
        "n_synthetic": len(synth),
        "real_floor": real_floor,
        "spearman": spearman,
        "pass_vs_floor": pass_vs_floor,
        "tau": tau,
        "corpora": corpora,
    }


ABLATION_SUBSETS: tuple[tuple[str, ...], ...] = (
    STATS,
    *(tuple(s for s in STATS if s != drop) for drop in STATS),
    ("lid_median", "relative_contrast_median"),
)


def tau_ablation(analysis: dict) -> list[dict]:
    """Kendall tau-b of D_gate against D_cost, with D_gate built from subsets
    of the statistics: all four, each one left out, and LID with contrast only.

    Works from an `analyse` result, so it reruns on a committed analysis.json.
    A corpus that never reached a target ranks last, as in `analyse`.
    """
    floor = analysis["real_floor"]
    real_mean = {s: floor[s]["mean"] for s in STATS}
    bands = {s: tuple(analysis["bands"][s]) for s in STATS}
    synth = [c for c in analysis["corpora"] if not is_real_draw(c["label"])]
    out = []
    for use in ABLATION_SUBSETS:
        xs = [d_gate(c["stats"], real_mean, bands, use) for c in synth]
        taus = {}
        for cost in COST_NAMES:
            # With no reached real draw every d_cost is None, so ys is constant
            # and _varies gives None without a separate check.
            ys = [rank_key(c["d_cost"][cost]) for c in synth]
            t = kendalltau(xs, ys).statistic if _varies(xs, ys) else float("nan")
            taus[cost] = _finite_or_none(t)
        out.append({"stats": list(use), "tau": taus})
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m src.eval.ranking_transfer")
    p.add_argument("--family-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    result = analyse(args.family_dir)
    result["tau_ablation"] = tau_ablation(result)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
