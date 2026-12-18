"""Overlay the real SIFT and base-WGAN coordinate-value distributions.

    python paper/make_sift_overlay_fig.py \
        --panels <panels.json> --out paper/figures/fig_sift_overlay.pdf

Both curves come from the same binning in one panels.json, so they are
directly comparable. The palette and axis styling are imported from
make_sift_dist_fig so a corpus keeps one colour across every figure.

The curves cover the NON-ZERO coordinates only, normalised over all of them:
a density cannot carry the mass sitting at exactly zero, which is 23% of real
SIFT and none of the base WGAN's. That difference is reported on the figure
rather than drawn, because drawing it would mean putting a point mass on a
density axis.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_sift_dist_fig import GRID, INK, INK_MUTED, STYLE, _style_axes  # noqa: E402

# Which corpora to draw, and what to call them here. v0 is the plain WGAN-GP.
SERIES = [("real", "real SIFT"), ("v0", "base WGAN")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    corpora = json.loads(Path(args.panels).read_text())["corpora"]
    missing = [k for k, _ in SERIES if k not in corpora]
    if missing:
        raise SystemExit(f"{args.panels} has no {', '.join(missing)}")

    plt.rcParams.update({
        "font.family": "serif", "font.size": 8,
        "axes.titlesize": 8, "axes.labelsize": 7.5, "figure.dpi": 200,
    })
    fig, ax = plt.subplots(figsize=(6.5, 2.9))

    lo = min(np.asarray(corpora[k]["values"]["edges"]).min() for k, _ in SERIES)
    ax.axvspan(lo, 0.0, color=GRID, alpha=0.35, zorder=0, linewidth=0)

    handles, labels = [], []
    for key, label in SERIES:
        v = corpora[key]["values"]
        edges = np.asarray(v["edges"])
        mid = 0.5 * (edges[:-1] + edges[1:])
        dens = np.asarray(v["density"])
        keep = dens > 0
        ax.plot(mid[keep], dens[keep], color=STYLE[key]["color"],
                linestyle=STYLE[key]["ls"], linewidth=1.4)
        handles.append(Line2D([], [], color=STYLE[key]["color"],
                              linestyle=STYLE[key]["ls"], linewidth=1.4))
        labels.append(
            f"{label}  (zero {v['zero_fraction']:.3f}, "
            f"negative {v['negative_fraction']:.3f})")
        print(f"{key}: zero {v['zero_fraction']:.4f} "
              f"negative {v['negative_fraction']:.4f}")

    ax.set_yscale("log")
    ax.set_xlim(lo, max(np.asarray(corpora[k]["values"]["edges"]).max()
                        for k, _ in SERIES))
    ax.set_xlabel("coordinate value after L2 normalisation")
    ax.set_ylabel("density, non-zero coordinates")
    ax.annotate("impossible for a\nSIFT descriptor", xy=(lo / 2.0, 3e-4),
                fontsize=7, color=INK_MUTED, ha="center", va="center",
                linespacing=1.4)
    ax.legend(handles, labels, frameon=False, fontsize=7.5,
              labelcolor=INK_MUTED, loc="upper right")
    _style_axes(ax)
    ax.title.set_color(INK)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
