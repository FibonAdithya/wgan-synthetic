"""Build report.html and the README tables for the shallow-baseline sweep.

Reads docs/results/shallow-baselines/<family>/{summary.json,gate/*.json} (the
bands are taken from check_gate's verdict for real, as it applied them) and
the admitted GAN rung's committed values, and writes a self-contained report.html (figures base64-inlined) beside this
file. Prints the markdown tables the README quotes.

    PYTHONPATH=. python docs/results/shallow-baselines/make_report.py [results_dir]
"""

from __future__ import annotations

import base64
import io
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
STATS = ["lid_median", "relative_contrast_median", "hubness_skew", "ivf_gini"]
STAT_TITLE = {
    "lid_median": "LID median",
    "relative_contrast_median": "Relative contrast median",
    "hubness_skew": "Hubness skew",
    "ivf_gini": "IVF cell-balance Gini",
}
FAMILIES = ["sift", "glove", "nytimes"]
# Validated default categorical slots 1-3 (dataviz references/palette.md).
MPPCA, RUNG, GAUSS = "#257de0", "#f47230", "#00b894"
INK, INK2, BAND = "#191919", "#666666", "#efefef"


def rung_values(family: str) -> tuple[str, list[dict]]:
    """The admitted GAN rung's committed gate statistics (one dict per seed)."""
    if family == "sift":
        d = json.loads(
            (ROOT / "docs/results/sift-v4-x100k-retrain/eda/summary.json").read_text()
        )
        return "SIFT v4", [s for s in d["stats"] if s["name"] == "v4_best"]
    if family == "nytimes":
        d = json.loads(
            (ROOT / "docs/results/nytimes-v3/eda_clean_summary.json").read_text()
        )
        return "NYTimes v3", [s for s in d["stats"] if s["name"] == "v3_best"]
    d = json.loads((ROOT / "docs/datasets/glove_v1_noise_floor.json").read_text())
    return "GloVe v1", d["per_seed"]


def cell_key(label: str) -> str:
    m = re.fullmatch(r"mppca_c(\d+)_r(\d+)_s\d+", label)
    return f"C{m.group(1)} r{m.group(2)}" if m else label


def load_family(results: Path, family: str) -> dict | None:
    fam = results / family
    if not (fam / "summary.json").exists():
        return None
    summary = json.loads((fam / "summary.json").read_text())
    entries = {s["name"]: s for s in summary["stats"]}
    verdicts = {
        p.stem: json.loads(p.read_text()) for p in sorted((fam / "gate").glob("*.json"))
    }
    # The bands as check_gate applied them, from the real set's verdict.
    bands = {s["statistic"]: s["band"] for s in verdicts["real"]["statistics"]}
    return dict(entries=entries, verdicts=verdicts, bands=bands)


def figure(family: str, data: dict) -> str:
    rung_name, rung = rung_values(family)
    labels = [n for n in data["entries"] if n != "real"]
    cells = ["Gaussian"] + sorted(
        {cell_key(n) for n in labels if n.startswith("mppca")},
        key=lambda k: tuple(int(x) for x in re.findall(r"\d+", k)),
    )
    xs = [rung_name] + cells
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), constrained_layout=True)
    for ax, stat in zip(axes, STATS):
        band = data["bands"][stat]
        ax.axhspan(band["min"], band["max"], color=BAND, zorder=0, label="gate band")
        real = data["entries"]["real"][stat]
        ax.axhline(real, color=INK, lw=1.5, zorder=1, label="real")
        ax.scatter(
            [0] * len(rung),
            [r[stat] for r in rung],
            s=40,
            color=RUNG,
            edgecolor="white",
            linewidth=1.5,
            zorder=3,
            label=f"{rung_name} (admitted)",
        )
        for n in labels:
            x = 1 if n == "gaussian" else xs.index(cell_key(n))
            color = GAUSS if n == "gaussian" else MPPCA
            ax.scatter(
                [x],
                [data["entries"][n][stat]],
                s=40,
                color=color,
                edgecolor="white",
                linewidth=1.5,
                zorder=3,
                label="Gaussian" if n == "gaussian" else "MPPCA (3 k-means seeds)",
            )
        ax.set_xticks(
            range(len(xs)), xs, rotation=45, ha="right", fontsize=8, color=INK2
        )
        ax.set_title(STAT_TITLE[stat], fontsize=10, color=INK, loc="left")
        ax.tick_params(axis="y", labelsize=8, colors=INK2)
        ax.grid(axis="y", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#cccccc")
    handles, names = axes[0].get_legend_handles_labels()
    uniq = dict(zip(names, handles))
    fig.legend(
        uniq.values(),
        uniq.keys(),
        loc="outside upper right",
        ncol=5,
        fontsize=8,
        frameon=False,
        labelcolor=INK2,
    )
    fig.suptitle(family_title(family), x=0.01, ha="left", fontsize=12, color=INK)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def family_title(family: str) -> str:
    return {
        "sift": "SIFT (l2)",
        "glove": "GloVe (angular)",
        "nytimes": "NYTimes (angular, cleaned)",
    }[family]


def table(family: str, data: dict) -> str:
    rows = [
        "| set | verdict | LID | contrast | hubness | IVF Gini |",
        "|---|---|---|---|---|---|",
    ]
    for name, v in data["verdicts"].items():
        st = {s["statistic"]: s for s in v["statistics"]}
        cells = [
            f"{st[s]['value']:.3f}" + ("" if st[s]["status"] == "pass" else " ✗")
            for s in STATS
        ]
        rows.append(f"| {name} | {v['verdict']} | " + " | ".join(cells) + " |")
    b = data["bands"]
    rows.append(
        "| band | | " + " | ".join(f"{b[s]['min']}–{b[s]['max']}" for s in STATS) + " |"
    )
    return "\n".join(rows)


def main() -> None:
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    parts, md = [], []
    for family in FAMILIES:
        data = load_family(results, family)
        if data is None:
            continue
        passed = sorted(
            n
            for n, v in data["verdicts"].items()
            if v["verdict"] == "pass" and n != "real"
        )
        parts.append(
            f"<h2>{family_title(family)}</h2><p>Sets passing all four bands: "
            f"{', '.join(passed) or 'none'}.</p>"
            f'<img alt="{family} gate statistics" src="data:image/png;base64,{figure(family, data)}">'
        )
        md.append(f"### {family_title(family)}\n\n{table(family, data)}\n")
    html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Shallow baselines through the gates"
        "</title><style>body{font-family:system-ui,sans-serif;color:#191919;max-width:1200px;"
        "margin:2em auto;padding:0 1em}img{width:100%}p{color:#666}</style></head><body>"
        "<h1>Shallow baselines through the SIFT, GloVe and NYTimes gates</h1>"
        "<p>Grey span: the gate band. Black line: real. Orange: the GAN rung the band admits. "
        "Aqua: one full-covariance Gaussian. Blue: MPPCA at C clusters and rank r, one dot per "
        "k-means seed. Every set is 50,000 samples measured at n 20,000, k 100, k_hub 10, "
        "nlist 256. See README.md.</p>" + "".join(parts) + "</body></html>"
    )
    (results / "report.html").write_text(html)
    print("\n".join(md))


if __name__ == "__main__":
    main()
