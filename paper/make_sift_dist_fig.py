"""Draw the SIFT distribution figure from scripts/sift_dist_panels.py output.

    python paper/make_sift_dist_fig.py --panels <panels.json> \
        --out paper/figures/fig_sift_dist.pdf

Draws whatever corpora the JSON holds, so it runs with real alone while the
generator runs are still training, and again with all three afterwards.

Colour: slots 1-3 of the reference categorical palette (#2a78d6, #eb6834,
#1baf7a), validated for CVD separation and contrast against a white surface.
Series are ALSO distinguished by line style and every series is directly
labelled, so the figure survives greyscale printing and the aqua slot's
sub-3:1 contrast.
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

# Fixed slot order, never cycled. A corpus keeps its colour in every panel.
STYLE = {
    "real": {"color": "#2a78d6", "ls": "-", "label": "real"},
    "v0": {"color": "#eb6834", "ls": "--", "label": "$v_0$"},
    "v4": {"color": "#1baf7a", "ls": "-.", "label": "$v_4$"},
}
ORDER = ["real", "v0", "v4"]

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


def panel_support(ax, corpora: dict, names: list[str]) -> None:
    """Point masses: the fraction of coordinates exactly zero, and below zero."""
    groups = ["exactly zero", "negative"]
    width = 0.8 / max(len(names), 1)
    xs = np.arange(len(groups))
    for i, name in enumerate(names):
        v = corpora[name]["values"]
        heights = [v["zero_fraction"], v["negative_fraction"]]
        pos = xs - 0.4 + width * (i + 0.5)
        ax.bar(pos, heights, width * 0.86, color=STYLE[name]["color"],
               edgecolor="white", linewidth=0.8, label=STYLE[name]["label"])
        for p, h in zip(pos, heights):
            ax.annotate(f"{h:.3f}", (p, h), textcoords="offset points",
                        xytext=(0, 2), ha="center", fontsize=6, color=INK_MUTED)
    ax.set_xticks(xs)
    ax.set_xticklabels(groups)
    ax.set_ylabel("fraction of coordinates")
    ax.set_title("(a) Support", fontsize=8, loc="left")
    ax.set_ylim(0, 0.30)
    _style_axes(ax)


def panel_values(ax, corpora: dict, names: list[str]) -> None:
    """Density of the non-zero coordinate values, log y."""
    for name in names:
        v = corpora[name]["values"]
        edges = np.asarray(v["edges"])
        mid = 0.5 * (edges[:-1] + edges[1:])
        dens = np.asarray(v["density"])
        keep = dens > 0
        ax.plot(mid[keep], dens[keep], color=STYLE[name]["color"],
                linestyle=STYLE[name]["ls"], linewidth=1.3,
                label=STYLE[name]["label"])
    ax.axvline(0.0, color=INK_MUTED, linewidth=0.7, linestyle=":")
    ax.set_yscale("log")
    ax.set_xlabel("coordinate value")
    ax.set_ylabel("density (non-zero only)")
    ax.set_title("(b) Coordinate values", fontsize=8, loc="left")
    _style_axes(ax)


def panel_counts(ax, corpora: dict, names: list[str]) -> None:
    """Distribution of the per-row non-zero count."""
    floor = None
    for name in names:
        c = corpora[name]["counts"]
        sup = np.asarray(c["support"])
        frac = np.asarray(c["fraction"])
        keep = frac > 0
        x, y = sup[keep], frac[keep]
        if x.size <= 2:
            # A generator with no exact zeros puts every row at exactly d
            # non-zero coordinates. That is a point mass, and a line through
            # one point draws nothing, so draw it as a stem with a marker.
            if floor is None:
                floor = min(f[f > 0].min() for f in
                            (np.asarray(corpora[n]["counts"]["fraction"]) for n in names))
            ax.vlines(x, floor, y, color=STYLE[name]["color"], linewidth=1.3)
            ax.plot(x, y, marker="o", markersize=3.5, linestyle="none",
                    color=STYLE[name]["color"])
        else:
            ax.plot(x, y, color=STYLE[name]["color"],
                    linestyle=STYLE[name]["ls"], linewidth=1.3)
    # Log y. A generator with no exact zeros puts every row at exactly d
    # non-zero coordinates, so its distribution is a point mass of height 1.0
    # that would flatten the others off a linear axis.
    ax.set_yscale("log")
    ax.set_xlabel("non-zero coordinates per row")
    ax.set_ylabel("fraction of rows")
    ax.set_title("(c) Non-zero count", fontsize=8, loc="left")
    _style_axes(ax)


def panel_profile(ax, corpora: dict, names: list[str]) -> None:
    """Mean log(r_m / r_k) against m.

    The m = k point is log(r_k / r_k) = 0 for every corpus by construction, so
    it is dropped: plotting it forces all curves through one point and hides
    where they actually differ, which is at small m.
    """
    for name in names:
        p = corpora[name]["profile"]
        ax.plot(p["m"][:-1], p["mean_log_ratio"][:-1], color=STYLE[name]["color"],
                linestyle=STYLE[name]["ls"], linewidth=1.3,
                label=STYLE[name]["label"])
    ax.set_xlabel("neighbour rank $m$")
    ax.set_ylabel(r"mean $\log(r_m / r_k)$")
    ax.set_title("(d) Neighbour profile", fontsize=8, loc="left")
    _style_axes(ax)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    data = json.loads(Path(args.panels).read_text())
    corpora = data["corpora"]
    names = [n for n in ORDER if n in corpora]
    missing = [n for n in ORDER if n not in corpora]
    if missing:
        print(f"note: drawing without {', '.join(missing)} (not in {args.panels})")

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 8,
        "axes.titlesize": 8,
        "axes.labelsize": 7.5,
        "figure.dpi": 200,
    })
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.4))
    panel_support(axes[0][0], corpora, names)
    panel_values(axes[0][1], corpora, names)
    panel_counts(axes[1][0], corpora, names)
    panel_profile(axes[1][1], corpora, names)

    # No direct labels on (d): the three measured profiles differ by at most
    # 0.022 in log-ratio, so any label placed on a curve overlaps its
    # neighbours. Identity there comes from the legend and the dash pattern,
    # and the coincidence of the curves is itself the result.

    # Build the legend from line proxies, not panel (a)'s bars, so it carries
    # the dash pattern as well as the colour. That is what identifies a series
    # when the paper is printed in greyscale.
    handles = [Line2D([], [], color=STYLE[n]["color"], linestyle=STYLE[n]["ls"],
                      linewidth=1.3) for n in names]
    fig.legend(handles, [STYLE[n]["label"] for n in names], loc="lower center",
               ncol=len(names), frameon=False, fontsize=7.5,
               labelcolor=INK_MUTED, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out} ({out.stat().st_size} bytes), corpora: {', '.join(names)}")


if __name__ == "__main__":
    main()
