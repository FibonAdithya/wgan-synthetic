"""Draw example SIFT descriptors from real, base WGAN (v0) and custom (v4).

    python paper/make_sift_descriptor_compare_fig.py \
        --real-path data/sift_1m.npy --gen-rows <sift_glyph_rows.npz> \
        --out paper/figures/png/fig_sift_descriptor_compare.png

`--gen-rows` holds three rows from each generator's 50k sample file on the box
(/workspace/sift-v4/v0_sift1m_x100k/synthetic_50k_best.npy for v0 and
synthetic_50k_v4_best.npy for v4, the same files scripts/sift_dist_panels.py
read), keys v0, v4, v0_idx, v4_idx. The rows were drawn with
np.random.default_rng(42).choice(50000, 3) on the box, so only 4 KB leaves it.

Real rows use the same seed-42 draw as make_sift_descriptor_fig.py, so the real
row of this figure is that figure's three glyphs. Nothing is hand-picked.

Every row is L2-normalised first, as in the distribution panels: generator
output lives on that scale and raw SIFT does not. One ray scale is shared by
all nine glyphs, so ray lengths compare across corpora.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.eval.descriptor_glyph import (  # noqa: E402
    CELL_ROWS,
    descriptor_to_cells,
    glyph_segments,
    shared_scale,
)

# Series colours match make_sift_dist_fig.py, so a corpus keeps one colour.
CORPORA = [
    ("real", "real SIFT", "#2a78d6"),
    ("v0", "base WGAN", "#eb6834"),
    ("v4", "custom architecture", "#1baf7a"),
]
# Negative bins are impossible in real SIFT. They are drawn in ink, not a
# series colour, so they cannot be read as belonging to a corpus.
NEG = "#1a1a19"
INK = "#1a1a19"
INK_MUTED = "#52514e"
GRID = "#dcdcd8"
SEED = 42
N_COLS = 3
PITCH = 1.0


def l2(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def draw_glyph(ax, vec, scale, color, title) -> None:
    pos_x, pos_y, neg_x, neg_y = glyph_segments(
        descriptor_to_cells(vec), origin=(0.0, 0.0), pitch=PITCH, scale=scale)
    half = CELL_ROWS * PITCH / 2.0
    for i in range(CELL_ROWS + 1):
        off = -half + i * PITCH
        ax.plot([-half, half], [off, off], color=GRID, linewidth=0.6, zorder=0)
        ax.plot([off, off], [-half, half], color=GRID, linewidth=0.6, zorder=0)
    ax.plot(pos_x, pos_y, color=color, linewidth=0.9, solid_capstyle="round")
    if neg_x.size:
        ax.plot(neg_x, neg_y, color=NEG, linewidth=0.9)
    ax.set_xlim(-half * 1.04, half * 1.04)
    ax.set_ylim(-half * 1.04, half * 1.04)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines:
        ax.spines[side].set_visible(False)
    ax.set_title(title, fontsize=6.5, color=INK_MUTED, pad=3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-path", required=True)
    ap.add_argument("--gen-rows", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    real = np.load(args.real_path, mmap_mode="r")
    real_idx = np.random.default_rng(SEED).choice(real.shape[0], size=N_COLS, replace=False)
    gen = np.load(args.gen_rows)
    rows = {
        "real": (l2(np.asarray(real[real_idx], dtype=np.float64)), real_idx),
        "v0": (l2(gen["v0"].astype(np.float64)), gen["v0_idx"]),
        "v4": (l2(gen["v4"].astype(np.float64)), gen["v4_idx"]),
    }
    scale = shared_scale(np.concatenate([rows[k][0] for k, _, _ in CORPORA]))

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "figure.dpi": 200})
    fig, axes = plt.subplots(len(CORPORA), N_COLS, figsize=(6.0, 6.4))
    any_neg = False
    for r, (key, label, color) in enumerate(CORPORA):
        vecs, idx = rows[key]
        for c in range(N_COLS):
            v = vecs[c]
            nz, neg = int((v != 0).sum()), int((v < 0).sum())
            any_neg |= neg > 0
            sub = f"row {idx[c]}\n{nz}/128 non-zero"
            if neg:
                sub += f", {neg} negative"
            print(f"{key} {sub.replace(chr(10), ': ')}")
            draw_glyph(axes[r][c], v, scale, color, sub)
        axes[r][0].text(-0.08, 0.5, label, transform=axes[r][0].transAxes,
                        rotation=90, ha="right", va="center", fontsize=9, color=INK)

    handles = [Line2D([], [], color=c, linewidth=1.3) for _, _, c in CORPORA]
    labels = [l for _, l, _ in CORPORA]
    if any_neg:
        handles.append(Line2D([], [], color=NEG, linewidth=1.3))
        labels.append("negative bin (impossible in real SIFT)")
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               fontsize=7.5, labelcolor=INK_MUTED, bbox_to_anchor=(0.5, -0.01))
    fig.subplots_adjust(wspace=0.08, hspace=0.26, bottom=0.08)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    print(f"wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
