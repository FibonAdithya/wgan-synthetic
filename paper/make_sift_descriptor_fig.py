"""Draw example real SIFT descriptors, as glyphs and as raw numbers.

    python paper/make_sift_descriptor_fig.py \
        --real-path data/sift_1m.npy --out paper/figures/fig_sift_descriptor.pdf

The glyph geometry comes from src/eval/descriptor_glyph.py rather than being
reimplemented here, so the paper uses the same index and angle convention the
repository's own descriptor panel is pinned to by tests. That module's caveat
applies: scan order and the zero direction of the orientation bins differ
between SIFT implementations and we do not know which extractor produced
SIFT1M, so a glyph may be rotated or transposed relative to true patch
geometry. Nothing here claims otherwise.

Descriptors are drawn at random under a fixed seed and never selected, so the
figure cannot be a flattering pick.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.descriptor_glyph import (  # noqa: E402
    CELL_ROWS,
    descriptor_to_cells,
    glyph_segments,
    shared_scale,
)

REAL = "#2a78d6"
NEG = "#eb6834"
INK = "#1a1a19"
GRID = "#dcdcd8"
SEED = 42
N_GLYPHS = 3
PITCH = 1.0


def draw_glyph(ax, vec: np.ndarray, scale: float, title: str) -> None:
    cells = descriptor_to_cells(vec)
    pos_x, pos_y, neg_x, neg_y = glyph_segments(
        cells, origin=(0.0, 0.0), pitch=PITCH, scale=scale)
    # Cell boundaries, so the 4x4 layout is visible rather than inferred.
    half = CELL_ROWS * PITCH / 2.0
    for i in range(CELL_ROWS + 1):
        off = -half + i * PITCH
        ax.plot([-half, half], [off, off], color=GRID, linewidth=0.6, zorder=0)
        ax.plot([off, off], [-half, half], color=GRID, linewidth=0.6, zorder=0)
    ax.plot(pos_x, pos_y, color=REAL, linewidth=0.9, solid_capstyle="round")
    if neg_x.size:
        # Impossible for real SIFT; drawn in a warning colour if it ever fires.
        ax.plot(neg_x, neg_y, color=NEG, linewidth=0.9)
    ax.set_xlim(-half * 1.04, half * 1.04)
    ax.set_ylim(-half * 1.04, half * 1.04)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines:
        ax.spines[side].set_visible(False)
    ax.set_title(title, fontsize=7.5, color=INK, pad=4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-path", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    x = np.load(args.real_path)
    rng = np.random.default_rng(SEED)
    picks = rng.choice(x.shape[0], size=N_GLYPHS, replace=False)
    chosen = x[picks].astype(np.float64)
    print("row indices (random, seed %d): %s" % (SEED, picks.tolist()))
    for i, v in zip(picks, chosen):
        print(f"  row {i}: non-zero {int((v != 0).sum())}/128, max {v.max():g}")

    # One ray-length scale across all three glyphs, so they compare honestly.
    scale = shared_scale(chosen)

    plt.rcParams.update({
        "font.family": "serif", "font.size": 8,
        "axes.titlesize": 8, "axes.labelsize": 7.5, "figure.dpi": 200,
    })
    fig, axes = plt.subplots(1, N_GLYPHS, figsize=(6.5, 2.3))
    for ax, vec, row in zip(np.atleast_1d(axes), chosen, picks):
        draw_glyph(ax, vec, scale, f"row {row}")
    fig.subplots_adjust(wspace=0.10)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
