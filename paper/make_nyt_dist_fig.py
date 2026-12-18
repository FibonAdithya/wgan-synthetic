"""Draw the NYTimes distribution figures from scripts/nytimes_dist_panels.py output.

    python paper/make_nyt_dist_fig.py \
        --panels docs/results/nytimes-v0-retrain-seed42-100k/panels.json \
        --weakness-out paper/figures/png/fig_nyt_base.png \
        --out paper/figures/png/fig_nyt_dist.png

The samples behind panels.json are also on the laptop, in the main checkout's
gitignored data/ (sha256 matches the box, pulled 2026-09-29), so the panels
can be recomputed or extended locally without the GPU box, in a few minutes:

    D=/home/fibonadithya/TIG/wgan-synthetic/data
    python scripts/nytimes_dist_panels.py \
        --real-path $D/nytimes_250k_l2_clean.npy \
        --synthetic-path v0_step30000=$D/nytimes_v0r_step30000_50k.npy \
        --synthetic-path v0_step100000=$D/nytimes_v0r_step100000_50k.npy \
        --synthetic-path v3_best=$D/nytimes_v3_best_50k.npy \
        --out <panels.json>

That local run reproduces the committed panels.json to within 4e-14.
$D/nytimes_v3_step30000_50k.npy (the spherical generator's last 30k-run
checkpoint) is there too, unused by these figures.

Two figures, the NYTimes counterparts of the SIFT overlay and distribution
figures:

  --weakness-out  real vs the base WGAN at step 30,000 (the Basic WGAN table):
                  covariance spectrum and per-row LID. The base WGAN's failure
                  on NYTimes is rank and local dimension, not support.
  --out           real vs the base WGAN at step 100,000 vs the spherical
                  generator's selected checkpoint (the Results table): the
                  spectrum plus the four distributions whose summaries are the
                  gate statistics.

Colour: slots 1-3 of the reference categorical palette (#2a78d6, #eb6834,
#1baf7a), the same slots and dash patterns as the SIFT figure, so "base WGAN"
and "custom architecture" look the same in both sections. Series are also
distinguished by line style, so the figure survives greyscale printing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REAL = {"color": "#2a78d6", "ls": "-", "label": "real NYTimes"}
BASE = {"color": "#eb6834", "ls": "--", "label": "base WGAN"}
CUSTOM = {"color": "#1baf7a", "ls": "-.", "label": "custom architecture"}

# Which corpus in the JSON plays which role in each figure.
WEAKNESS = {"real": REAL, "v0_step30000": BASE}
RESULTS = {"real": REAL, "v0_step100000": BASE, "v3_best": CUSTOM}

INK = "#1a1a19"
INK_MUTED = "#52514e"
GRID = "#dcdcd8"


def _style_axes(ax) -> None:
    """Recessive grid and axes; text in ink tokens, never a series colour."""
    ax.grid(True, color=GRID, linewidth=0.5, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_MUTED, labelsize=7, width=0.8, length=3)
    ax.xaxis.label.set_color(INK_MUTED)
    ax.yaxis.label.set_color(INK_MUTED)
    ax.title.set_color(INK)


def _line(ax, x, y, style) -> None:
    ax.plot(x, y, color=style["color"], linestyle=style["ls"], linewidth=1.3,
            label=style["label"])


def panel_spectrum(ax, corpora: dict, roles: dict, title: str) -> None:
    """Normalised covariance eigenvalues, descending, log y; effective rank in the legend."""
    for i, (name, style) in enumerate(roles.items()):
        s = corpora[name]["spectrum"]
        p = np.asarray(s["normalised_eigenvalues"])
        keep = p > 0
        idx = np.arange(1, p.size + 1)
        _line(ax, idx[keep], p[keep], style)
        # Stacked in the corner rather than placed on the curves: real and a
        # good generator end within a few eigenvalues of each other, and labels
        # at the curve ends would overlap.
        ax.text(0.98, 0.95 - 0.09 * i, f"eff. rank {s['effective_rank']:.0f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=6,
                color=style["color"])
    ax.set_yscale("log")
    # Eigenvalues below this are float round-off, not structure, and would
    # stretch the axis over many empty decades.
    ax.set_ylim(bottom=max(ax.get_ylim()[0], 1e-7))
    ax.set_xlabel("eigenvalue index")
    ax.set_ylabel("share of variance")
    ax.set_title(title, fontsize=8, loc="left")
    _style_axes(ax)


def _hist(ax, corpora: dict, roles: dict, key: str) -> None:
    for name, style in roles.items():
        h = corpora[name][key]
        edges = np.asarray(h["edges"])
        mid = 0.5 * (edges[:-1] + edges[1:])
        dens = np.asarray(h["density"])
        _line(ax, mid, dens, style)
        ax.axvline(h["median"], color=style["color"], linewidth=0.7, linestyle=":")


def panel_lid(ax, corpora: dict, roles: dict, title: str) -> None:
    _hist(ax, corpora, roles, "lid")
    ax.set_xlabel("per-row LID ($k = 100$)")
    ax.set_ylabel("density")
    ax.set_title(title, fontsize=8, loc="left")
    _style_axes(ax)


def panel_contrast(ax, corpora: dict, roles: dict, title: str) -> None:
    _hist(ax, corpora, roles, "contrast")
    ax.set_xscale("log")
    # The binning runs to 20 so a collapsed run still fits. Below 1% of any
    # corpus drawn here lies above 4 (real 0.89%, mostly near-duplicate pairs;
    # base 0.5%; custom 0), and the near-empty decade would squash the rest.
    ax.set_xlim(1.0, 4.0)
    ax.set_xticks([1, 1.5, 2, 3, 4])
    ax.set_xticklabels(["1", "1.5", "2", "3", "4"])
    ax.set_xlabel("per-row relative contrast")
    ax.set_ylabel("density")
    ax.set_title(title, fontsize=8, loc="left")
    _style_axes(ax)


def panel_koccurrence(ax, corpora: dict, roles: dict, title: str) -> None:
    """Fraction of rows with 10-NN k-occurrence >= c, log y: the tail is the hubs.

    Drawn as a survival curve rather than a histogram. Past c of about 40 each
    histogram bin holds one or two rows, so the histogram's tail is noise; the
    survival curve is monotone and its tail is exactly where the hubs are.
    """
    for name, style in roles.items():
        k = corpora[name]["koccurrence"]
        sup = np.asarray(k["support"])
        frac = np.asarray(k["fraction"])
        surv = np.cumsum(frac[::-1])[::-1]
        keep = surv > 0
        _line(ax, sup[keep], surv[keep], style)
    ax.set_yscale("log")
    ax.set_xlabel("times in another row's 10-NN list, $c$")
    ax.set_ylabel(r"fraction of rows $\geq c$")
    ax.set_title(title, fontsize=8, loc="left")
    _style_axes(ax)


def panel_cells(ax, corpora: dict, roles: dict, title: str) -> None:
    """IVF cell sizes, largest first, as a share of all rows."""
    for name, style in roles.items():
        sizes = np.asarray(corpora[name]["cells"]["sizes_descending"], dtype=float)
        _line(ax, np.arange(1, sizes.size + 1), sizes / sizes.sum(), style)
    ax.set_yscale("log")
    ax.set_xlabel("IVF cell, largest first")
    ax.set_ylabel("share of rows")
    ax.set_title(title, fontsize=8, loc="left")
    _style_axes(ax)


def _legend(fig, roles: dict, **kw) -> None:
    handles = [Line2D([], [], color=s["color"], linestyle=s["ls"], linewidth=1.3)
               for s in roles.values()]
    fig.legend(handles, [s["label"] for s in roles.values()], frameon=False,
               fontsize=7.5, labelcolor=INK_MUTED, **kw)


def _save(fig, out: str) -> None:
    dest = Path(out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, bbox_inches="tight")
    print(f"wrote {dest} ({dest.stat().st_size} bytes)")


def weakness_figure(corpora: dict, out: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.4))
    panel_spectrum(axes[0], corpora, WEAKNESS, "(a) Covariance spectrum")
    panel_lid(axes[1], corpora, WEAKNESS, "(b) Local intrinsic dimension")
    _legend(fig, WEAKNESS, loc="lower center", ncol=len(WEAKNESS),
            bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    _save(fig, out)


def results_figure(corpora: dict, out: str) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 4.4))
    panel_spectrum(axes[0][0], corpora, RESULTS, "(a) Covariance spectrum")
    panel_lid(axes[0][1], corpora, RESULTS, "(b) LID")
    panel_contrast(axes[0][2], corpora, RESULTS, "(c) Relative contrast")
    panel_koccurrence(axes[1][0], corpora, RESULTS, "(d) Hubness")
    panel_cells(axes[1][1], corpora, RESULTS, "(e) IVF cell sizes")
    # The sixth slot holds the legend rather than a sixth panel.
    axes[1][2].axis("off")
    handles = [Line2D([], [], color=s["color"], linestyle=s["ls"], linewidth=1.3)
               for s in RESULTS.values()]
    axes[1][2].legend(handles, [s["label"] for s in RESULTS.values()],
                      loc="center", frameon=False, fontsize=7.5,
                      labelcolor=INK_MUTED)
    fig.tight_layout()
    _save(fig, out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", required=True)
    ap.add_argument("--weakness-out")
    ap.add_argument("--out")
    args = ap.parse_args()

    corpora = json.loads(Path(args.panels).read_text())["corpora"]
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "figure.dpi": 200,
    })
    for label, roles, out, draw in (
        ("weakness", WEAKNESS, args.weakness_out, weakness_figure),
        ("results", RESULTS, args.out, results_figure),
    ):
        if not out:
            continue
        missing = [n for n in roles if n not in corpora]
        if missing:
            raise SystemExit(f"{label} figure needs {missing}; {args.panels} has {list(corpora)}")
        draw(corpora, out)


if __name__ == "__main__":
    main()
