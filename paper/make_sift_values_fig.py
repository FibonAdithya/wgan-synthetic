"""Draw the real-SIFT coordinate-value distribution from the corpus itself.

    python paper/make_sift_values_fig.py \
        --real-path data/sift_1m.npy --out paper/figures/fig_sift_values.pdf

Real SIFT coordinates are integers, so their distribution is DISCRETE, not a
density. This draws the exact probability mass on each level rather than a
binned density: no smoothing, and the mass at exactly zero is simply the
leftmost atom rather than a point mass that has to be carried separately.

The x axis is the coordinate value after L2 normalisation, which is what the
rest of the paper works in. Row norms span well under 1%, so a raw level k maps
to a sharp position k / <norm>; the script checks that and refuses to draw an
exact lattice if the spread is wide enough to smear the levels together.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REAL = "#2a78d6"
INK = "#1a1a19"
INK_MUTED = "#52514e"
GRID = "#dcdcd8"

# A raw level k lands at k/norm. If the norms spread by more than this, the
# levels overlap and an exact-lattice plot would be a lie.
MAX_NORM_SPREAD = 0.05


def _style(ax) -> None:
    """Recessive grid and axes; text in ink tokens, never the series colour."""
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-path", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    x = np.load(args.real_path)
    if not np.all(x == np.rint(x)):
        raise SystemExit("corpus is not integer-valued; this figure assumes raw SIFT")
    norms = np.linalg.norm(x.astype(np.float64), axis=1)
    spread = (norms.max() - norms.min()) / norms.mean()
    if spread > MAX_NORM_SPREAD:
        raise SystemExit(f"norm spread {spread:.3f} too wide for an exact lattice plot")

    levels = x.astype(np.int64).reshape(-1)
    counts = np.bincount(levels)
    pmf = counts / counts.sum()
    k = np.arange(counts.size)
    pos = k / norms.mean()          # where level k sits after L2 normalisation
    occupied = counts > 0

    zero_mass = pmf[0]
    nz = pmf[1:][counts[1:] > 0]
    print(f"levels occupied: {occupied.sum()} of {counts.size}; "
          f"norm spread {spread*100:.2f}%; zero mass {zero_mass:.4f}; "
          f"largest non-zero atom {nz.max():.2e}")

    plt.rcParams.update({
        "font.family": "serif", "font.size": 8,
        "axes.titlesize": 8, "axes.labelsize": 7.5, "figure.dpi": 200,
    })
    fig, ax = plt.subplots(figsize=(6.5, 2.6))

    # Every occupied level as its own atom. Stems, because the distribution is
    # discrete: there is no mass between two levels, and a joining line would
    # claim there is.
    ax.vlines(pos[occupied], 1e-8, pmf[occupied], color=REAL, linewidth=0.7)
    ax.plot(pos[occupied], pmf[occupied], linestyle="none", marker="o",
            markersize=1.6, color=REAL)

    ax.set_yscale("log")
    top = pos[occupied].max()
    # Show a stretch of the negative axis, so its emptiness is visible rather
    # than merely asserted: the region left of zero is the one a dense
    # generator fills and this corpus cannot.
    ax.set_xlim(-0.12, top * 1.03)
    ax.set_ylim(max(nz.min() * 0.5, 1e-8), 1.4)
    ax.set_xlabel("coordinate value after L2 normalisation")
    ax.set_ylabel("fraction of coordinates")

    ax.axvspan(-0.12, 0.0, color=GRID, alpha=0.35, zorder=0, linewidth=0)
    # Two lines: at this figure width the shaded region is about 1.2 inches,
    # and the phrase on one line runs into the y-axis.
    ax.annotate("no coordinate\nis negative", xy=(-0.06, 0.02),
                fontsize=7, color=INK_MUTED, ha="center", va="center",
                linespacing=1.4)
    ax.annotate(f"exactly zero: {zero_mass:.3f}", xy=(0.0, zero_mass),
                xytext=(26, 8), textcoords="offset points", fontsize=7,
                color=INK, va="center",
                arrowprops=dict(arrowstyle="-", color=INK_MUTED, linewidth=0.6))

    _style(ax)

    # Inset over a flat stretch of the range. At full width the 213 atoms are
    # about three points apart and merge into a block; the lattice is only
    # legible when a few of them are given room.
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
