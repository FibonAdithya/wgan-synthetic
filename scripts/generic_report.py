"""Render the generic-generator test's report as one self-contained HTML file.

Two steps, so the committed report regenerates without the boxes:

    # from a job's stdout log: a run that is still going, or one that stopped
    # before it wrote run_metadata.json
    python scripts/generic_report.py history --log job.out --name t_sift_s42 \
        --as-of 2026-12-23T18:00:00Z --note "CPU preview on tig-adi" \
        --out docs/results/generic-generator/cpu-preview/t_sift_s42/history.json

    # the variance spectrum of real and of each arm's sample (needs the .npy
    # files, which are not committed)
    python scripts/generic_report.py spectrum --family nytimes \
        --set real=data/nytimes_250k_l2_clean.npy --set c=synthetic_best.npy \
        --out docs/results/generic-generator/spectrum/nytimes.json

    # from the committed results
    python scripts/generic_report.py render \
        --results docs/results/generic-generator \
        --out docs/results/generic-generator/report.html

Layout of --results:

    finished/<name>/     a finished run, as scripts/generic_job.sh leaves it
                         (run_metadata.json, gate/*.json, copy_share.json)
    pilots/<name>/       pilot.json, and the run's metrics and eval entries in
                         run_metadata.json or run_metadata.recovered.json
    cpu-preview/<name>/  history.json, from the `history` step, and
                         gate_checks.json: the run's selected checkpoint,
                         measured at the gate's conditions at several steps
    spectrum/<family>.json  from the `spectrum` step
    text.json            the prose that depends on the day: as_of, summary,
                         cell_notes, missing, sources
    round2/              the same layout for round 2 (finished/, pilots/);
                         its prose is under "round2" in text.json
    round3/              the same for round 3
    reference_runs.json  per family, the evaluation history of an earlier
                         run, drawn in grey beside the arms
    references.json      per family and statistic, values quoted from other
                         work (the admitted rung, the shallow baselines)

<name> is <arm>_<family>_s<seed>, with pilot_ in front for a pilot. The gate
bands are read from each run's own gate/*.json, which check_gate wrote.

Figures are PNGs drawn with matplotlib and inlined as base64, so the file
opens standalone. Spec: docs/ai/specs/2026-12-20-generic-generator-design.md.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any

ARMS = ("c", "t", "tt")
FAMILIES = ("nytimes", "sift", "glove")
FAMILY_TITLE = {"nytimes": "NYTimes", "sift": "SIFT", "glove": "GloVe"}
ARM_TITLE = {
    "c": "C: MLP generator, existing set critic",
    "t": "T: transformer generator, existing set critic",
    "tt": "TT: transformer generator, set-transformer critic",
}
# Colour follows the arm in every figure. Slots 1 to 3 of the default palette.
ARM_COLOR = {"c": "#257de0", "t": "#f47230", "tt": "#00b894"}
STATS = (
    ("lid_median", "LID median", ".2f"),
    ("relative_contrast_median", "Relative contrast", ".4f"),
    ("hubness_skew", "Hubness skew", ".2f"),
    ("ivf_gini", "IVF Gini", ".4f"),
)
# Written by eda_report beside the four gate statistics; they have no band.
EXTRA_STATS = (
    ("effective_rank", "Effective rank", ".1f"),
    ("median_5nn_distance", "Median distance to the 5 nearest neighbours", ".4f"),
    ("median_pairwise_distance", "Median pairwise distance", ".4f"),
)
# A finished run is a solid line; the two partial kinds are told apart by dash.
# An earlier run drawn for reference is a thin grey line.
LINE_STYLE = {
    "run": "-",
    "preview": (0, (5, 2)),
    "pilot": (0, (1, 2)),
    "reference": "-",
}
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
# The rounds after the first, each a results folder inside --results.
LATER_ROUNDS = (2, 3)
NAME_RE = re.compile(r"^(pilot_)?(c|t|tt)_(sift|glove|nytimes)_s(\d+)$")


# ---------------------------------------------------------------- reading


def parse_log(text: str) -> dict[str, Any]:
    """The metrics and eval entries a training job printed, in order.

    The trainer prints one JSON object per logged step and {"eval": {...}} per
    evaluation. Other lines (hash checks, warnings) are skipped, and so is a
    last line that was cut off while the job was still writing it.
    """
    out: dict[str, Any] = {
        "train_start": None,
        "train_end": None,
        "metrics": [],
        "eval": [],
    }
    for line in text.splitlines():
        line = line.strip()
        for key in ("train_start", "train_end"):
            prefix = key.replace("_", " ") + " "
            if line.startswith(prefix):
                out[key] = line[len(prefix) :]
        if not line.startswith("{"):
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(entry.get("eval"), dict):
            out["eval"].append(entry["eval"])
        elif "step" in entry and "wasserstein" in entry:
            out["metrics"].append(entry)
    return out


def parse_name(name: str) -> dict[str, Any]:
    m = NAME_RE.match(name)
    if m is None:
        raise ValueError(f"{name!r} is not [pilot_]<arm>_<family>_s<seed>")
    return {
        "pilot": bool(m.group(1)),
        "arm": m.group(2),
        "family": m.group(3),
        "seed": int(m.group(4)),
    }


def miss_direction(value: float | None, lo: float | None, hi: float | None) -> str:
    """Where a value sits against a band whose bounds are inclusive."""
    if value is None:
        return "not measured"
    if lo is not None and value < lo:
        return "below"
    if hi is not None and value > hi:
        return "above"
    return "inside"


def gate_values(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """statistic -> value, band and where the value sits, from a check_gate report."""
    rows = {}
    for s in report["statistics"]:
        band = s.get("band") or {}
        lo, hi = band.get("min"), band.get("max")
        rows[s["statistic"]] = {
            "value": s["value"],
            "min": lo,
            "max": hi,
            "status": s["status"],
            "where": miss_direction(s["value"], lo, hi),
        }
    return rows


def variance_spectrum(x) -> tuple[list[float], float]:
    """Explained-variance ratios, largest first, and the effective rank.

    The effective rank is exp(Shannon entropy of the ratios), the definition
    of `src.eval.eda.metrics.effective_rank`, computed here from the singular
    values of the centred rows so that this script needs no project import.
    """
    import numpy as np

    x = np.asarray(x, dtype=np.float64)
    singular = np.linalg.svd(x - x.mean(axis=0), compute_uv=False)
    ratio = singular**2 / np.sum(singular**2)
    rank = float(np.exp(-np.sum(ratio * np.log(ratio + 1.0e-12))))
    return [float(v) for v in ratio], rank


def spectrum_of_files(
    family: str, sets: list[tuple[str, Path]], max_rows: int, seed: int
) -> dict[str, Any]:
    """The spectrum of each .npy file, on at most max_rows rows drawn with seed."""
    import numpy as np

    out: dict[str, Any] = {
        "family": family,
        "max_rows": max_rows,
        "seed": seed,
        "sets": [],
    }
    for key, path in sets:
        base, _, note = key.partition("@")
        if base != "real" and base not in ARMS:
            raise ValueError(
                f"{key!r}: a set is real or an arm (c, t, tt), with an optional @note"
            )
        x = np.load(path, mmap_mode="r")
        if x.shape[0] > max_rows:
            rows = np.sort(
                np.random.default_rng(seed).choice(x.shape[0], max_rows, replace=False)
            )
            x = x[rows]
        ratio, rank = variance_spectrum(x)
        out["sets"].append(
            {
                "key": base,
                "note": note,
                "file": path.name,
                "rows": int(x.shape[0]),
                "effective_rank": rank,
                "ratio": ratio,
            }
        )
    return out


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def load_results(root: Path) -> dict[str, Any]:
    """Everything under --results, keyed by kind and then by run name."""
    res: dict[str, Any] = {"runs": {}, "pilots": {}, "previews": {}}
    for d in (
        sorted((root / "finished").glob("*/")) if (root / "finished").is_dir() else []
    ):
        if not (d / "run_metadata.json").exists():
            continue
        run = {
            "meta": _load_json(d / "run_metadata.json"),
            "gate": {},
            "copy": None,
            "provenance": {},
            "eda": {},
        }
        for g in sorted((d / "gate").glob("*.json")):
            run["gate"][g.stem] = _load_json(g)
        if (d / "copy_share.json").exists():
            run["copy"] = _load_json(d / "copy_share.json")
        if (d / "provenance.json").exists():
            run["provenance"] = _load_json(d / "provenance.json")
        if (d / "eda" / "summary.json").exists():
            rows = _load_json(d / "eda" / "summary.json").get("stats", [])
            run["eda"] = {row["name"]: row for row in rows if "name" in row}
        res["runs"][d.name] = run
    for d in sorted((root / "pilots").glob("*/")) if (root / "pilots").is_dir() else []:
        meta = None
        for name in ("run_metadata.json", "run_metadata.recovered.json"):
            if (d / name).exists():
                meta = _load_json(d / name)
                break
        if meta is not None and (d / "pilot.json").exists():
            res["pilots"][d.name] = {
                "meta": meta,
                "pilot": _load_json(d / "pilot.json"),
            }
    for d in (
        sorted((root / "cpu-preview").glob("*/"))
        if (root / "cpu-preview").is_dir()
        else []
    ):
        if (d / "history.json").exists():
            res["previews"][d.name] = {
                "meta": _load_json(d / "history.json"),
                "checks": _load_json(d / "gate_checks.json")
                if (d / "gate_checks.json").exists()
                else [],
            }
    for number in LATER_ROUNDS:
        if (root / f"round{number}").is_dir():
            res[f"round{number}"] = load_results(root / f"round{number}")
    res["reference_runs"] = (
        _load_json(root / "reference_runs.json")
        if (root / "reference_runs.json").exists()
        else {}
    )
    res["spectrum"] = {
        f.stem: _load_json(f) for f in sorted((root / "spectrum").glob("*.json"))
    }
    res["text"] = (
        _load_json(root / "text.json") if (root / "text.json").exists() else {}
    )
    res["references"] = (
        _load_json(root / "references.json")
        if (root / "references.json").exists()
        else {}
    )
    for number, later in later_rounds(res):
        # A later round shares the quoted values and takes its prose from its key.
        later["references"] = res["references"]
        later["reference_runs"] = res["reference_runs"]
        later["text"] = res["text"].get(f"round{number}", {})
    return res


def later_rounds(res: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    """(number, results) of every round after the first that we hold."""
    return [(n, res[f"round{n}"]) for n in LATER_ROUNDS if f"round{n}" in res]


def gate_loss(run: dict[str, Any], label: str) -> float | None:
    """Mean over the four statistics of |ln(generated / real)|, times 100.

    Both sides are the gate's measurements in the run's own job. None when a
    value is missing or not positive, because the ratio has no logarithm.
    """
    if label not in run["gate"] or "real" not in run["gate"]:
        return None
    ours, real = gate_values(run["gate"][label]), gate_values(run["gate"]["real"])
    gaps = []
    for key, _title, _spec in STATS:
        a, b = ours.get(key, {}).get("value"), real.get(key, {}).get("value")
        if a is None or b is None or a <= 0 or b <= 0:
            return None
        gaps.append(abs(math.log(a / b)))
    return 100 * sum(gaps) / len(gaps)


def run_label(name: str) -> str:
    """'arm C' for the seed-42 run of a cell, 'arm C, seed 1' for another seed."""
    info = parse_name(name)
    label = f"arm {info['arm'].upper()}"
    return label if info["seed"] == 42 else f"{label}, seed {info['seed']}"


def run_order(name: str) -> tuple[int, int]:
    """Arms in the order C, T, TT; within an arm, seed 42 first."""
    info = parse_name(name)
    return ARMS.index(info["arm"]), 0 if info["seed"] == 42 else info["seed"]


def bands_passed(run: dict[str, Any], label: str = "best") -> tuple[int, int] | None:
    """(bands passed, bands) for one measured sample of a run, or None."""
    report = run["gate"].get(label)
    if report is None:
        return None
    rows = gate_values(report)
    return sum(1 for r in rows.values() if r["status"] == "pass"), len(rows)


def cell_status(res: dict[str, Any], arm: str, family: str, seed: int) -> str:
    """One line on what we hold for a cell of the grid."""
    name = f"{arm}_{family}_s{seed}"
    note = res["text"].get("cell_notes", {}).get(name)
    if name in res["runs"]:
        run = res["runs"][name]
        passed = bands_passed(run)
        real = bands_passed(run, "real")
        if passed is None:
            status = "trained, not measured"
        elif real is not None and real[0] != real[1]:
            status = "measured, but real fails its own gate there, so no verdict"
        elif passed[0] == passed[1]:
            status = f"passes all {passed[1]} bands"
        else:
            status = f"fails: {passed[0]} of {passed[1]} bands pass"
        flagged = run["copy"] and run["copy"].get("best", {}).get("flagged")
        return status + (", flagged for copying" if flagged else "")
    parts = []
    if name in res["previews"]:
        evals = res["previews"][name]["meta"]["eval"]
        last = evals[-1]["step"] if evals else 0
        parts.append(f"CPU preview, evaluated to step {last:,}")
    if f"pilot_{name}" in res["pilots"]:
        pilot = res["pilots"][f"pilot_{name}"]["pilot"]
        parts.append(
            f"pilot {'passed' if pilot['pass'] else 'failed'} at step {pilot['step']:,}"
        )
    parts.append(note or "not collected")
    return "; ".join(parts)


# ---------------------------------------------------------------- figures


def _png(fig) -> str:
    """The figure as a base64 PNG, reduced to a 128-colour palette.

    The charts are flat colours on white, so the palette costs nothing visible
    and roughly halves the bytes, which keeps the report under 1 MB.
    """
    import matplotlib.pyplot as plt
    from PIL import Image

    raw = io.BytesIO()
    fig.savefig(raw, format="png", dpi=100, facecolor="white")
    plt.close(fig)
    raw.seek(0)
    image = Image.open(raw).convert("RGB").quantize(colors=128)
    buf = io.BytesIO()
    image.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=8, length=3, color=AXIS)


def family_series(
    res: dict[str, Any], family: str, seed: int = 42
) -> list[dict[str, Any]]:
    """The evaluation histories we hold for one family, one entry per line drawn.

    A finished run stands for its arm alone. Without one we draw what we have:
    the CPU preview, the GPU pilot, or both, since they are separate trainings
    of the same config.
    """
    series = []
    for arm in ARMS:
        name = f"{arm}_{family}_s{seed}"
        if name in res["runs"]:
            series.append(
                {
                    "arm": arm,
                    "kind": "run",
                    "label": arm.upper(),
                    "eval": res["runs"][name]["meta"]["eval"],
                }
            )
            continue
        if name in res["previews"] and res["previews"][name]["meta"]["eval"]:
            series.append(
                {
                    "arm": arm,
                    "kind": "preview",
                    "label": f"{arm.upper()} (CPU preview)",
                    "eval": res["previews"][name]["meta"]["eval"],
                }
            )
        if f"pilot_{name}" in res["pilots"]:
            series.append(
                {
                    "arm": arm,
                    "kind": "pilot",
                    "label": f"{arm.upper()} (pilot)",
                    "eval": res["pilots"][f"pilot_{name}"]["meta"]["eval"],
                }
            )
    if series:
        for ref in res.get("reference_runs", {}).get(family, []):
            series.append(
                {
                    "arm": None,
                    "kind": "reference",
                    "label": ref["label"],
                    "eval": ref["eval"],
                }
            )
    return series


def trajectory_figure(family: str, series: list[dict[str, Any]]) -> str:
    """The four statistics at each of the trainer's evaluations, one panel each."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.2), sharex=True)
    longest = max(e["step"] for s in series for e in s["eval"])
    log_x = longest > 10000
    ends: dict[Any, list[tuple[float, float, str]]] = {}
    for ax, (key, title, _fmt) in zip(axes.flat, STATS):
        _style(ax)
        real = series[0]["eval"][-1].get(f"gate_real_{key}")
        if real is not None:
            ax.axhline(real, color=INK_2, linewidth=1.2, linestyle=(0, (4, 3)))
            ax.annotate(
                "real",
                xy=(1.0, real),
                xycoords=("axes fraction", "data"),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=INK_2,
            )
        for s in series:
            steps = [e["step"] for e in s["eval"]]
            values = [e[f"gate_fake_{key}"] for e in s["eval"]]
            ax.plot(
                steps,
                values,
                color=ARM_COLOR.get(s["arm"], INK_2),
                linewidth=2 if s["arm"] else 1.3,
                linestyle=LINE_STYLE[s["kind"]],
                marker="o" if len(steps) <= 12 else None,
                markersize=5,
                label=s["label"],
            )
            ends.setdefault(ax, []).append(
                (steps[-1], values[-1], s["label"].split(" ")[0])
            )
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        if log_x:
            ax.set_xscale("log")
        ax.margins(x=0.08)
    for ax in axes[1]:
        ax.set_xlabel(
            "generator step" + (" (log scale)" if log_x else ""),
            fontsize=9,
            color=INK_2,
        )
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9
    )
    fig.tight_layout(rect=(0, 0, 0.97, 0.94))
    fig.canvas.draw()
    for ax, labels in ends.items():
        for (x, y, label), dy in zip(labels, spread_labels(ax, labels)):
            ax.annotate(
                label,
                xy=(x, y),
                xytext=(6, dy),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=INK,
            )
    return _png(fig)


def spread_labels(
    ax, labels: list[tuple[float, float, str]], min_gap: float = 10.0
) -> list[float]:
    """Vertical offsets, in points, that keep line-end labels at one x from overlapping.

    Labels whose line ends lie within 40 points of each other horizontally are
    moved apart until neighbours are at least min_gap points apart; a label
    with no neighbour keeps offset 0.
    """
    to_points = 72.0 / ax.figure.dpi
    pos = [
        tuple(v * to_points for v in ax.transData.transform((x, y)))
        for x, y, _ in labels
    ]
    offsets = [0.0] * len(labels)
    order = sorted(range(len(labels)), key=lambda i: pos[i][1])
    for a, b in zip(order, order[1:]):
        if abs(pos[a][0] - pos[b][0]) > 40.0:
            continue
        gap = (pos[b][1] + offsets[b]) - (pos[a][1] + offsets[a])
        if gap < min_gap:
            offsets[b] += min_gap - gap
    return offsets


def band_figure(
    family: str, runs: dict[str, dict[str, Any]], refs: dict[str, Any]
) -> str:
    """Each statistic on its own scale: the band, real, quoted references, each arm."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(STATS), 1, figsize=(9.6, 1.25 * len(STATS) + 0.9))
    legend: dict[str, Any] = {}
    for ax, (key, title, _fmt) in zip(axes, STATS):
        _style(ax)
        ax.grid(False)
        ax.spines["left"].set_visible(False)
        ax.set_yticks([])
        ax.set_ylim(-1, 1)
        any_run = next(iter(runs.values()))
        band = gate_values(any_run["gate"]["best"])[key]
        if band["min"] is not None and band["max"] is not None:
            legend["band"] = ax.axvspan(
                band["min"], band["max"], color="#e3e3e3", zorder=0
            )
        real = gate_values(any_run["gate"]["real"])[key]["value"]
        legend["real"] = ax.plot(
            [real],
            [0],
            marker="|",
            markersize=22,
            markeredgewidth=2,
            color=INK,
            linestyle="none",
        )[0]
        for ref_name, ref in refs.items():
            value = ref.get("values", {}).get(key)
            if isinstance(value, (int, float)):
                legend[ref_name] = ax.plot(
                    [value],
                    [0],
                    marker=ref.get("marker", "D"),
                    markersize=8,
                    markerfacecolor="white",
                    markeredgecolor=INK_2,
                    markeredgewidth=1.6,
                    linestyle="none",
                )[0]
        for name, run in runs.items():
            arm = parse_name(name)["arm"]
            value = gate_values(run["gate"]["best"])[key]["value"]
            if value is not None:
                legend[run_label(name)] = ax.plot(
                    [value],
                    [0],
                    marker="o" if parse_name(name)["seed"] == 42 else "^",
                    markersize=9,
                    color=ARM_COLOR[arm],
                    markeredgecolor="white",
                    markeredgewidth=1.5,
                    linestyle="none",
                )[0]
        ax.set_title(title, fontsize=10, color=INK, loc="left", pad=3)
        ax.margins(x=0.08)
    fig.legend(
        legend.values(),
        legend.keys(),
        loc="upper center",
        ncol=len(legend),
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _png(fig)


def spectrum_label(entry: dict[str, Any]) -> str:
    name = "real" if entry["key"] == "real" else f"arm {entry['key'].upper()}"
    if entry.get("note"):
        name += f", {entry['note']}"
    return f"{name} (effective rank {entry['effective_rank']:.0f})"


def spectrum_figure(spectrum: dict[str, Any]) -> str:
    """Share of the variance held by the first k principal directions, per set."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    _style(ax)
    seen: dict[str, int] = {}
    for entry in spectrum["sets"]:
        total, cumulative = 0.0, []
        for r in entry["ratio"]:
            total += r
            cumulative.append(total)
        nth = seen.get(entry["key"], 0)
        seen[entry["key"]] = nth + 1
        ax.plot(
            range(1, len(cumulative) + 1),
            cumulative,
            color=INK if entry["key"] == "real" else ARM_COLOR[entry["key"]],
            linewidth=2,
            linestyle="-" if nth == 0 else (0, (5, 2)),
            label=spectrum_label(entry),
        )
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("number of principal directions", fontsize=9, color=INK_2)
    ax.set_ylabel("share of the variance they hold", fontsize=9, color=INK_2)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    return _png(fig)


def critic_figure(runs: dict[str, dict[str, Any]]) -> str:
    """The critic's Wasserstein estimate at every logged step, one panel per run."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(runs)
    cols = min(3, n)
    rows = -(-n // cols)
    fig, axes = plt.subplots(
        rows, cols, figsize=(9.6 if cols > 1 else 6.4, 2.6 * rows + 0.3), squeeze=False
    )
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax, (name, run) in zip(axes.flat, runs.items()):
        _style(ax)
        info = parse_name(name)
        steps = [m["step"] for m in run["meta"]["metrics"]]
        values = [m["wasserstein"] for m in run["meta"]["metrics"]]
        ax.axhline(0, color=AXIS, linewidth=1)
        ax.plot(steps, values, color=ARM_COLOR[info["arm"]], linewidth=1.2)
        ax.set_title(
            f"{FAMILY_TITLE[info['family']]}, {run_label(name)}",
            fontsize=10,
            color=INK,
            loc="left",
        )
        ax.set_xlabel("generator step", fontsize=9, color=INK_2)
        ax.set_ylabel("score(real) - score(generated)", fontsize=8, color=INK_2)
    fig.tight_layout()
    return _png(fig)


# ---------------------------------------------------------------- html


def _fmt(value: Any, spec: str) -> str:
    return "n/a" if value is None else format(value, spec)


def _table(header: list[str], rows: list[list[str]], cls: str = "") -> str:
    head = "".join(f"<th>{h}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _img(b64: str, alt: str) -> str:
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{b64}">'


def _verdict_word(where: str, status: str) -> str:
    if status == "pass":
        return '<span class="pass">&#10003; inside</span>'
    return f'<span class="fail">&#10007; {html.escape(where)} the band</span>'


def passes(res: dict[str, Any], arm: str, family: str, seed: int) -> bool | None:
    """Whether a cell's run passes its gate: all bands, real passing, not flagged.

    None when the run is not here or was not measured.
    """
    run = res["runs"].get(f"{arm}_{family}_s{seed}")
    if run is None or bands_passed(run) is None:
        return None
    best, real = bands_passed(run), bands_passed(run, "real")
    flagged = bool(run["copy"] and run["copy"].get("best", {}).get("flagged"))
    real_ok = real is not None and real[0] == real[1]
    return best[0] == best[1] and real_ok and not flagged


def admission(res: dict[str, Any], arm: str, family: str) -> str | None:
    """The reading fixed before the runs, once both seeds are measured.

    Admitted means the selected checkpoint passes at seeds 42 and 1. A pass at
    one seed is seed-dependent. None while either seed is unmeasured, unless
    seed 42 failed, which already settles it.
    """
    first, second = passes(res, arm, family, 42), passes(res, arm, family, 1)
    if first is False and second is None:
        return "not admitted"
    if first is None or second is None:
        return None
    if first and second:
        return "admitted"
    return "seed-dependent: passes at one seed" if first or second else "not admitted"


def cell_summary(res: dict[str, Any], arm: str, family: str) -> str:
    """A grid cell: seed 42, seed 1 where we hold or expect it, and the reading."""
    notes = res["text"].get("cell_notes", {})
    second = f"{arm}_{family}_s1"
    if second not in res["runs"] and second not in notes:
        return html.escape(cell_status(res, arm, family, 42))
    lines = [f"seed {seed}: {cell_status(res, arm, family, seed)}" for seed in (42, 1)]
    verdict = admission(res, arm, family)
    if verdict is not None and passes(res, arm, family, 1) is not None:
        lines.append(f"<b>{html.escape(verdict)}</b>")
        return "<br>".join([html.escape(x) for x in lines[:2]] + lines[2:])
    return "<br>".join(html.escape(x) for x in lines)


def grid_table(res: dict[str, Any]) -> str:
    rows = []
    for arm in ARMS:
        rows.append(
            [html.escape(ARM_TITLE[arm])]
            + [cell_summary(res, arm, fam) for fam in FAMILIES]
        )
    return _table(["arm"] + [FAMILY_TITLE[f] for f in FAMILIES], rows)


RANKING_HEADER = [
    "run",
    "round",
    "loss, selected",
    "loss, last step",
    "bands passed, selected",
    "bands passed, last step",
]


def ranking_rows(res: dict[str, Any], family: str) -> list[list[str]]:
    """Every run of a family in every round, lowest selected loss first."""
    found = []
    for number, which in [(1, res)] + later_rounds(res):
        for name, run in which["runs"].items():
            loss = gate_loss(run, "best")
            if parse_name(name)["family"] != family or loss is None:
                continue
            bands = [bands_passed(run, label) for label in ("best", "last")]
            found.append(
                (
                    loss,
                    [
                        html.escape(run_label(name)),
                        str(number),
                        _fmt(loss, ".1f"),
                        _fmt(gate_loss(run, "last"), ".1f"),
                    ]
                    + ["n/a" if b is None else f"{b[0]} of {b[1]}" for b in bands],
                )
            )
    return [row for _loss, row in sorted(found, key=lambda item: item[0])]


def verdict_table(
    family: str, runs: dict[str, dict[str, Any]], refs: dict[str, Any]
) -> str:
    """Statistic by statistic: band, real, each measured arm, the quoted references."""
    header = ["statistic", "band", "real"]
    for name, run in runs.items():
        step = (run["copy"] or {}).get("best", {}).get("step")
        header.append(
            f"{run_label(name)}, selected" + (f" (step {step:,})" if step else "")
        )
    header += [html.escape(k) for k in refs]
    rows = []
    any_run = next(iter(runs.values()))
    real = gate_values(any_run["gate"]["real"])
    for key, title, fmt in STATS:
        band = real[key]
        row = [
            title,
            f"{_fmt(band['min'], fmt)} to {_fmt(band['max'], fmt)}",
            _fmt(band["value"], fmt),
        ]
        for run in runs.values():
            best = gate_values(run["gate"]["best"])[key]
            row.append(
                f"{_fmt(best['value'], fmt)} {_verdict_word(best['where'], best['status'])}"
            )
        for ref in refs.values():
            value = ref.get("values", {}).get(key)
            row.append(
                html.escape(value if isinstance(value, str) else _fmt(value, fmt))
            )
        rows.append(row)
    return _table(header, rows)


def last_step_note(runs: dict[str, dict[str, Any]]) -> str:
    """How the last step's sample compares with the selected one, per run."""
    notes = []
    for name, run in runs.items():
        who = run_label(name).replace("arm", "Arm", 1)
        best, last = run["gate"].get("best"), run["gate"].get("last")
        if best is None or last is None:
            notes.append(f"{who}: the last step was not measured.")
            continue
        b, la = gate_values(best), gate_values(last)
        if all(b[k]["value"] == la[k]["value"] for k, _t, _f in STATS):
            notes.append(
                f"{who}: the selected checkpoint is the last step, so the two samples are the same."
            )
        else:
            passed = sum(1 for r in la.values() if r["status"] == "pass")
            values = ", ".join(f"{t} {_fmt(la[k]['value'], f)}" for k, t, f in STATS)
            notes.append(
                f"{who}, last step: {passed} of {len(la)} bands pass ({values})."
            )
    return "<p>" + " ".join(html.escape(n) for n in notes) + "</p>"


def extra_table(runs: dict[str, dict[str, Any]]) -> str:
    """Statistics of the same measurement that carry no band, real beside each arm."""
    with_eda = {
        n: r for n, r in runs.items() if "real" in r["eda"] and "best" in r["eda"]
    }
    if not with_eda:
        return ""
    real = next(iter(with_eda.values()))["eda"]["real"]
    header = ["statistic", "real"] + [f"{run_label(n)}, selected" for n in with_eda]
    rows = []
    for key, title, fmt in EXTRA_STATS:
        if key not in real:
            continue
        rows.append(
            [title, _fmt(real[key], fmt)]
            + [_fmt(r["eda"]["best"].get(key), fmt) for r in with_eda.values()]
        )
    return _table(header, rows) if rows else ""


def copy_cell(copy: dict[str, Any] | None) -> str:
    """The copy share of one measured sample, with the held-out share it is judged against."""
    if copy is None:
        return "not measured"
    text = (
        f"{100 * copy['share']:.2f}% (held-out real {100 * copy['holdout_share']:.2f}%)"
    )
    return text + (", flagged" if copy["flagged"] else "")


def preview_gate_table(res: dict[str, Any], family: str) -> str:
    """A CPU run's checkpoints at the gate's conditions, one row per step measured.

    Most rows are the checkpoint the trainer had selected at that step. A row
    marked "not selected" is a checkpoint saved on the fixed interval, measured
    with its EMA weights, at a step whose evaluation the trainer did not select.
    """
    blocks = []
    for name, item in res["previews"].items():
        info = parse_name(name)
        checks = item.get("checks") or []
        if info["family"] != family or not checks:
            continue
        real = {s["statistic"]: s for s in checks[-1]["real"]["statistics"]}
        header = ["arm " + info["arm"].upper() + ", step"] + [t for _k, t, _f in STATS]
        header += ["bands passed", "effective rank", "rows on a training row"]
        rows = [
            ["band"]
            + [
                f"{_fmt(real[k]['band'].get('min'), f)} to {_fmt(real[k]['band'].get('max'), f)}"
                for k, _t, f in STATS
            ]
            + ["", "", ""],
            ["real"]
            + [_fmt(real[k]["value"], f) for k, _t, f in STATS]
            + [
                "passes" if checks[-1]["real"]["verdict"] == "pass" else "fails",
                _fmt(checks[-1]["real"].get("effective_rank"), ".1f"),
                "",
            ],
        ]
        for check in checks:
            best = gate_values(check["best"])
            passed = sum(1 for r in best.values() if r["status"] == "pass")
            row = [
                f"{check['step']:,}"
                + ("" if check.get("selected", True) else " (not selected)")
            ]
            for k, _t, f in STATS:
                mark = "&#10003;" if best[k]["status"] == "pass" else "&#10007;"
                cls = "pass" if best[k]["status"] == "pass" else "fail"
                row.append(
                    f'{_fmt(best[k]["value"], f)} <span class="{cls}">{mark}</span>'
                )
            row += [
                f"{passed} of {len(best)}",
                _fmt(check["best"].get("effective_rank"), ".1f"),
                copy_cell(check.get("copy")),
            ]
            rows.append(row)
        blocks.append(_table(header, rows))
    return "".join(blocks)


def copy_table(runs: dict[str, dict[str, Any]]) -> str:
    rows = []
    for name, run in runs.items():
        c = run["copy"]
        if c is None:
            continue
        rows.append(
            [
                name,
                f"{100 * c['holdout_share']:.2f}%",
                f"{100 * c['best']['share']:.2f}%",
                f"{100 * c['last']['share']:.2f}%",
                "flagged"
                if c["best"]["flagged"] or c["last"]["flagged"]
                else "not flagged",
            ]
        )
    if not rows:
        return ""
    return _table(
        [
            "run",
            "held-out real rows on a training row",
            "selected sample",
            "last-step sample",
            "verdict",
        ],
        rows,
    )


def critic_rows(res: dict[str, Any]) -> list[list[str]]:
    rows = []
    for kind, label in (
        ("runs", "run"),
        ("pilots", "pilot"),
        ("previews", "CPU preview"),
    ):
        for name, item in res[kind].items():
            metrics = [m for m in item["meta"]["metrics"] if m["step"] > 1]
            evals = item["meta"]["eval"]
            if not metrics:
                continue
            negative = sum(1 for m in metrics if m["wasserstein"] < 0)
            largest = max(abs(m["wasserstein"]) for m in metrics)
            gaps = [e["critic_gap"] for e in evals if e.get("critic_gap") is not None]
            ent = [e for e in evals if "critic_attn_entropy_real" in e]
            entropy = (
                f"{ent[-1]['critic_attn_entropy_real']:.3f} of {ent[-1]['critic_attn_entropy_max']:.3f}"
                if ent
                else "no attention"
            )
            rows.append(
                [
                    name.removeprefix("pilot_"),
                    label,
                    f"{metrics[-1]['step']:,}",
                    f"{negative} of {len(metrics)}",
                    f"{largest:.3f}",
                    f"{len(gaps)} of {len(evals)}",
                    entropy,
                ]
            )
    return rows


def timing_rows(res: dict[str, Any]) -> list[list[str]]:
    rows = []
    for kind, label in (("runs", "GPU run"), ("pilots", "GPU pilot")):
        for name, item in res[kind].items():
            t = item["meta"].get("timing")
            if not t:
                continue
            rows.append(
                [
                    name,
                    label,
                    f"{t['steps']:,}",
                    f"{t['train_seconds'] / 3600:.2f} h",
                    f"{t['steps'] / t['train_seconds']:.2f}",
                ]
            )
    for name, item in res["previews"].items():
        meta = item["meta"]
        if not meta["metrics"] or not meta.get("train_start") or not meta.get("as_of"):
            continue
        t0 = datetime.fromisoformat(meta["train_start"].replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(meta["as_of"].replace("Z", "+00:00"))
        steps = meta["metrics"][-1]["step"]
        seconds = (t1 - t0).total_seconds()
        rows.append(
            [
                name,
                html.escape(meta.get("note") or "CPU preview"),
                f"{steps:,} at the last reading",
                f"{seconds / 3600:.2f} h to the last reading",
                f"at least {steps / seconds:.2f}",
            ]
        )
    return rows


CSS = """
:root { color-scheme: light; }
body { font: 16px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; color: #191919; background: #f9f9f9; margin: 0; }
main { max-width: 980px; margin: 0 auto; padding: 24px 16px 64px; }
h1 { font-size: 1.7rem; line-height: 1.25; margin: 0 0 4px; }
h2 { font-size: 1.25rem; margin: 40px 0 8px; padding-top: 12px; border-top: 1px solid #e7e7e7; }
h3 { font-size: 1.05rem; margin: 24px 0 6px; }
p, li { max-width: 78ch; }
.asof { color: #666; margin: 0 0 16px; }
.scroll { overflow-x: auto; margin: 12px 0; }
table { border-collapse: collapse; font-size: 0.9rem; background: #fff; }
th, td { border: 1px solid #e7e7e7; padding: 6px 10px; text-align: left; vertical-align: top; }
th { background: #f3f3f3; font-weight: 600; }
td { font-variant-numeric: tabular-nums; }
img { max-width: 100%; height: auto; background: #fff; border: 1px solid #e7e7e7; margin: 8px 0; }
.pass { color: #006c10; white-space: nowrap; }
.fail { color: #b02a2b; white-space: nowrap; }
.cap { color: #666; font-size: 0.9rem; margin-top: 0; }
code { background: #efefef; padding: 1px 4px; border-radius: 3px; font-size: 0.88em; }
"""


def family_parts(res: dict[str, Any], family: str, prefix: str = "") -> list[str]:
    """One round's sections for a family: verdicts, figures, copy share, training."""
    text = res["text"]
    runs = {
        n: res["runs"][n]
        for n in sorted(res["runs"], key=run_order)
        if parse_name(n)["family"] == family and res["runs"][n]["gate"].get("best")
    }
    series = family_series(res, family)
    parts = [f"<p>{p}</p>" for p in text.get("family_notes", {}).get(family, [])]
    refs = res["references"].get(family, {})
    title = FAMILY_TITLE[family]
    if runs:
        parts.append(f"<h3>{prefix}Gate verdicts</h3>")
        parts.append(verdict_table(family, runs, refs))
        parts.append(last_step_note(runs))
        notes_ref = [
            f"<li>{html.escape(k)}: {html.escape(v.get('source', ''))}</li>"
            for k, v in refs.items()
        ]
        if notes_ref:
            parts.append(
                '<p class="cap">Quoted, not measured here:</p><ul class="cap">'
                + "".join(notes_ref)
                + "</ul>"
            )
        parts.append(
            _img(
                band_figure(family, runs, refs),
                f"{title}: {prefix}each statistic against its band",
            )
        )
        parts.append(
            '<p class="cap">Each statistic on its own scale. The shaded span is the band.</p>'
        )
        extra = extra_table(runs)
        if extra:
            parts.append(f"<h3>{prefix}Other statistics of the same samples</h3>")
            parts += [
                f"<p>{p}</p>" for p in text.get("extra_notes", {}).get(family, [])
            ]
            parts.append(extra)
        if family in res["spectrum"]:
            parts.append(
                _img(
                    spectrum_figure(res["spectrum"][family]),
                    f"{title}: {prefix}variance held by the first principal directions",
                )
            )
            parts += [
                f'<p class="cap">{p}</p>'
                for p in text.get("spectrum_notes", {}).get(family, [])
            ]
        copy = copy_table(runs)
        if copy:
            parts.append(f"<h3>{prefix}Copy share</h3>")
            parts.append(copy)
    if series:
        parts.append(f"<h3>{prefix}During training</h3>")
        parts += [
            f"<p>{p}</p>" for p in text.get("trajectory_notes", {}).get(family, [])
        ]
        parts.append(
            _img(
                trajectory_figure(family, series),
                f"{title}: {prefix}the four statistics during training",
            )
        )
        parts.append(
            '<p class="cap">'
            + html.escape(
                text.get(
                    "trajectory_caption",
                    "The trainer's own evaluation every 1,000 steps, on EMA weights, against held-out real rows. "
                    "These are not the gate's conditions, so the bands do not apply to this figure.",
                )
            )
            + "</p>"
        )
    checks = preview_gate_table(res, family)
    if checks:
        parts.append(
            f"<h3>{prefix}The CPU run's selected checkpoint at the gate's conditions</h3>"
        )
        parts += [f"<p>{p}</p>" for p in text.get("check_notes", {}).get(family, [])]
        parts.append(checks)
    return parts


CRITIC_HEADER = [
    "run",
    "kind",
    "last logged step",
    "logged steps with a negative estimate",
    "largest |estimate|",
    "evaluations where the critic scores real above generated",
    "attention entropy at the last evaluation",
]


def render(res: dict[str, Any]) -> str:
    text = res["text"]
    later = later_rounds(res)
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>Generic generator test</title>",
        f"<style>{CSS}</style></head><body><main>",
        "<h1>One generator and critic for every corpus: results</h1>",
        f'<p class="asof">{html.escape(text.get("as_of", ""))}</p>',
    ]
    parts += [f"<p>{p}</p>" for p in text.get("summary", [])]

    parts.append("<h2>The nine cells</h2>")
    parts += [f"<p>{p}</p>" for p in text.get("grid_intro", [])]
    if later:
        parts.append("<h3>Round 1</h3>")
    parts.append(grid_table(res))
    for number, which in later:
        parts.append(f"<h3>Round {number}</h3>")
        parts += [f"<p>{p}</p>" for p in which["text"].get("grid_intro", [])]
        parts.append(grid_table(which))

    ranked = [(family, ranking_rows(res, family)) for family in FAMILIES]
    if any(rows for _family, rows in ranked):
        parts.append("<h2>Ranking by loss</h2>")
        parts += [f"<p>{p}</p>" for p in text.get("ranking_notes", [])]
        for family, rows in ranked:
            if rows:
                parts.append(f"<h3>{FAMILY_TITLE[family]}: runs by loss</h3>")
                parts.append(_table(RANKING_HEADER, rows))

    for family in FAMILIES:
        family_all = family_parts(res, family)
        for number, which in later:
            family_all += family_parts(which, family, f"Round {number}: ")
        if not family_all:
            continue
        parts.append(f"<h2>{FAMILY_TITLE[family]}</h2>")
        parts += family_all

    rows = critic_rows(res)
    for number, which in later:
        rows += [[f"round {number}: " + r[0]] + r[1:] for r in critic_rows(which)]
    if rows:
        parts.append("<h2>The critic</h2>")
        parts += [f"<p>{p}</p>" for p in text.get("critic_notes", [])]
        parts.append(_table(CRITIC_HEADER, rows))
        for label, which in [("", res)] + [(f"Round {n}: ", w) for n, w in later]:
            full = {
                n: which["runs"][n]
                for n in sorted(which["runs"], key=run_order)
                if which["runs"][n]["meta"]["metrics"]
            }
            if full:
                parts.append(
                    _img(
                        critic_figure(full),
                        f"{label}The critic's Wasserstein estimate during training",
                    )
                )
                parts.append(
                    f'<p class="cap">{label}The mean critic score on real rows minus that on generated rows, at every logged step.</p>'
                )

    rows = timing_rows(res)
    for number, which in later:
        rows += [[f"round {number}: " + r[0]] + r[1:] for r in timing_rows(which)]
    if rows:
        parts.append("<h2>Training rate</h2>")
        parts += [f"<p>{p}</p>" for p in text.get("timing_notes", [])]
        parts.append(
            _table(["run", "where", "steps", "training time", "steps per second"], rows)
        )

    if text.get("missing"):
        parts.append("<h2>What is not here</h2>")
        parts += [f"<p>{p}</p>" for p in text["missing"]]
    if text.get("sources"):
        parts.append("<h2>Where each number comes from</h2>")
        parts += [f"<p>{p}</p>" for p in text.get("sources_intro", [])]
        parts.append(
            _table(
                ["numbers", "measured or quoted", "source", "when"],
                [[c for c in row] for row in text["sources"]],
            )
        )
    parts.append("</main></body></html>")
    return "\n".join(parts)


# ---------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    h = sub.add_parser(
        "history", help="turn a training job's stdout log into history.json"
    )
    h.add_argument("--log", type=Path, required=True)
    h.add_argument("--name", required=True)
    h.add_argument(
        "--as-of", default=None, help="when the log was read, ISO 8601 in UTC"
    )
    h.add_argument("--note", default=None)
    h.add_argument("--out", type=Path, required=True)
    sp = sub.add_parser("spectrum", help="variance spectrum of real and of samples")
    sp.add_argument("--family", choices=FAMILIES, required=True)
    sp.add_argument(
        "--set",
        dest="sets",
        action="append",
        required=True,
        metavar="KEY=PATH",
        help="real, c, t or tt, with an optional @note, and a .npy file of rows",
    )
    sp.add_argument("--max-rows", type=int, default=50000)
    sp.add_argument("--seed", type=int, default=42)
    sp.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("render", help="write the report")
    r.add_argument("--results", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "spectrum":
        sets = []
        for item in args.sets:
            key, sep, path = item.partition("=")
            if not sep:
                raise ValueError(f"{item!r} is not KEY=PATH")
            sets.append((key, Path(path)))
        spectrum = spectrum_of_files(args.family, sets, args.max_rows, args.seed)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(spectrum) + "\n", encoding="utf-8")
        for entry in spectrum["sets"]:
            print(f"{spectrum_label(entry)}: {entry['rows']} rows of {entry['file']}")
        return
    if args.command == "history":
        parse_name(args.name)
        history = parse_log(args.log.read_text(encoding="utf-8", errors="replace"))
        history.update({"name": args.name, "as_of": args.as_of, "note": args.note})
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(history, indent=1) + "\n", encoding="utf-8")
        print(
            f"{args.name}: {len(history['metrics'])} logged steps, {len(history['eval'])} evaluations"
        )
    else:
        page = render(load_results(args.results))
        args.out.write_text(page, encoding="utf-8")
        print(
            f"wrote {args.out} ({len(page) / 1024:.0f} KiB, {page.count('<img ')} figures)"
        )


if __name__ == "__main__":
    main()
