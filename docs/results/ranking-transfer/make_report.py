"""Build report.html and the README tables for the ranking-transfer check.

Reads only docs/results/ranking-transfer/<family>/analysis.json (written by
`src.eval.ranking_transfer` inside each job) and writes a self-contained
report.html (figures base64-inlined) beside this file. Prints the markdown
tables the README quotes.

    PYTHONPATH=. python docs/results/ranking-transfer/make_report.py [results_dir]
"""

from __future__ import annotations

import base64
import html
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

from src.eval.ranking_transfer import tau_ablation  # noqa: E402

HERE = Path(__file__).resolve().parent
STATS = ["lid_median", "relative_contrast_median", "hubness_skew", "ivf_gini"]
STAT_TITLE = {
    "lid_median": "LID median",
    "relative_contrast_median": "relative contrast",
    "hubness_skew": "hubness skew",
    "ivf_gini": "IVF Gini",
}
COSTS = ["ivf_scan@0.90", "ivf_scan@0.95", "hnsw_ndis@0.90", "hnsw_ndis@0.95"]
COST_TITLE = {
    "ivf_scan@0.90": "IVF fraction scanned, recall 0.90",
    "ivf_scan@0.95": "IVF fraction scanned, recall 0.95",
    "hnsw_ndis@0.90": "HNSW distances / query, recall 0.90",
    "hnsw_ndis@0.95": "HNSW distances / query, recall 0.95",
}
FAMILIES = ["sift", "glove", "nytimes"]
FAMILY_TITLE = {"sift": "SIFT", "glove": "GloVe", "nytimes": "NYTimes"}
INK, INK2, FLOOR, BANDLINE = "#191919", "#666666", "#e4e4e4", "#999999"
# Shallow-baselines colours for real, MPPCA, Gaussian and the first rung; three more for
# the other rungs. v0r is v0 retrained, so it shares v0's hue, lighter.
GROUP_STYLE = {
    "real": ("#191919", "o", "real draws"),
    "v0": ("#f47230", "s", "GAN v0"),
    "v0r": ("#f9b48a", "s", "GAN v0 retrain"),
    "v1": ("#8e44ad", "D", "GAN v1"),
    "v3": ("#c0392b", "^", "GAN v3"),
    "gaussian": ("#00b894", "P", "Gaussian"),
    "mppca": ("#257de0", "o", "MPPCA"),
    "v4": ("#c0392b", "v", "GAN v4"),  # v3 hue: no family has both
    "twin": ("#e1a100", "X", "tier-2 twin"),
    "c": ("#d63384", "*", "generic arm C"),
}


def _plain_log_ticks(axis) -> None:
    """Label a log axis at 1, 2 and 5 times each power of ten, as plain numbers."""
    axis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def style(group: str):
    # Raise rather than fall back: the panels plot only the groups listed in
    # GROUP_STYLE, so an unlisted group would vanish from every figure. load()
    # calls this for every corpus, so such a group stops the report.
    if group not in GROUP_STYLE:
        raise KeyError(f"no GROUP_STYLE entry for group {group!r}; add one")
    return GROUP_STYLE[group]


def load(results: Path) -> dict:
    out = {}
    for family in FAMILIES:
        p = results / family / "analysis.json"
        if p.exists():
            out[family] = json.loads(p.read_text())
            for c in out[family]["corpora"]:
                style(c["group"])  # every group must have a style to be plotted
    return out


def _b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def figure(family: str, a: dict) -> str:
    """4 x 4 grid: each statistic (rows) against each cost (columns)."""
    corpora = a["corpora"]
    fig, axes = plt.subplots(4, 4, figsize=(16, 14))
    for i, stat in enumerate(STATS):
        for j, cost in enumerate(COSTS):
            ax = axes[i][j]
            reached = [
                c["costs"][cost] for c in corpora if c["costs"][cost] is not None
            ]
            if not reached:
                ax.set_axis_off()
                continue
            lo, hi = min(reached), max(reached)
            log = hi / lo > 10
            # Unreached corpora sit just above the top of the reached range.
            top = hi * (1.6 if log else 1.0) + (0 if log else 0.08 * (hi - lo or hi))
            fl = a["real_floor"][cost]
            sf = a["real_floor"][stat]
            if fl["min"] is not None:
                ax.axhspan(fl["min"], fl["max"], color=FLOOR, zorder=0)
            ax.axvspan(sf["min"], sf["max"], color=FLOOR, zorder=0)
            bmin, bmax = a["bands"][stat]
            for b in (bmin, bmax):
                ax.axvline(b, color=BANDLINE, lw=0.8, ls="--", zorder=1)
            for group in GROUP_STYLE:
                pts = [c for c in corpora if c["group"] == group]
                if not pts:
                    continue
                colour, marker, _ = style(group)
                xs = [c["stats"][stat] for c in pts if c["costs"][cost] is not None]
                ys = [c["costs"][cost] for c in pts if c["costs"][cost] is not None]
                ax.scatter(xs, ys, s=22, color=colour, marker=marker, zorder=3, lw=0)
                un = [c["stats"][stat] for c in pts if c["costs"][cost] is None]
                if un:
                    ax.scatter(
                        un, [top] * len(un), s=40, color=colour, marker="x", zorder=3
                    )
            if log:
                ax.set_yscale("log")
                _plain_log_ticks(ax.yaxis)
            # One far outlier (NYTimes v1_step100k, contrast 15) squeezes the
            # rest of a linear axis; a statistic can be zero or negative, so
            # log only when every value is positive.
            xvals = [c["stats"][stat] for c in corpora]
            if min(xvals) > 0 and max(xvals) / min(xvals) > 10:
                ax.set_xscale("log")
                _plain_log_ticks(ax.xaxis)
            rho = a["spearman"][stat][cost]
            ax.set_title(
                f"rho {rho:+.2f}" if rho is not None else "rho n/a",
                fontsize=9,
                color=INK2,
                loc="right",
            )
            if i == 3:
                ax.set_xlabel(STAT_TITLE[stat], fontsize=9)
            else:
                ax.set_xlabel(STAT_TITLE[stat], fontsize=8, color=INK2)
            if j == 0:
                ax.set_ylabel(COST_TITLE[cost], fontsize=8)
            else:
                ax.set_ylabel(COST_TITLE[cost], fontsize=7, color=INK2)
            ax.tick_params(labelsize=7, colors=INK2)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
    handles = [
        plt.Line2D(
            [], [], color=style(g)[0], marker=style(g)[1], ls="", label=style(g)[2]
        )
        for g in GROUP_STYLE
        if any(c["group"] == g for c in corpora)
    ]
    handles.append(
        plt.Line2D([], [], color=INK2, marker="x", ls="", label="target not reached")
    )
    fig.legend(
        handles=handles, loc="upper right", ncol=len(handles), fontsize=9, frameon=False
    )
    fig.suptitle(
        f"{FAMILY_TITLE[family]}: gate statistics against index cost",
        x=0.01,
        ha="left",
        fontsize=13,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _b64(fig)


def fmt(v, digits=3) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float) and (abs(v) >= 100 or (v != 0 and abs(v) < 0.01)):
        return f"{v:.4g}"
    return f"{v:.{digits}f}" if isinstance(v, float) else str(v)


def md_tables(family: str, a: dict) -> str:
    lines = [f"### {FAMILY_TITLE[family]}", ""]
    lines.append(
        f"Real verdict: {a['real_verdict']}. Real draws: {a['n_real_draws']}. "
        f"Synthetic corpora: {a['n_synthetic']}."
    )
    lines += ["", "Real floor (over the real draws):", ""]
    lines.append("| quantity | mean | min | max | n | unreached |")
    lines.append("|---|---|---|---|---|---|")
    for k in STATS + COSTS:
        f = a["real_floor"][k]
        lines.append(
            f"| {k} | {fmt(f['mean'], 4)} | {fmt(f['min'], 4)} | {fmt(f['max'], 4)} "
            f"| {f['n']} | {f['unreached']} |"
        )
    lines += [
        "",
        "Spearman rho, statistic against cost, over real draws and synthetic corpora:",
        "",
    ]
    lines.append("| statistic | " + " | ".join(COSTS) + " |")
    lines.append("|---|" + "---|" * len(COSTS))
    for s in STATS:
        row = [fmt(a["spearman"][s][c], 2) for c in COSTS]
        lines.append(f"| {s} | " + " | ".join(row) + " |")
    lines += ["", "Kendall tau-b, D_gate against D_cost, over synthetic corpora:", ""]
    lines.append("| cost | tau | n | unreached |")
    lines.append("|---|---|---|---|")
    for c in COSTS:
        t = a["tau"][c]
        if t is None:
            lines.append(f"| {c} | n/a | | |")
        else:
            lines.append(f"| {c} | {fmt(t['tau'], 2)} | {t['n']} | {t['unreached']} |")
    lines += [
        "",
        "Kendall tau-b as above, with D_gate built from a subset of the statistics:",
        "",
    ]
    lines.append("| D_gate from | " + " | ".join(COSTS) + " |")
    lines.append("|---|" + "---|" * len(COSTS))
    for r in a.get("tau_ablation") or tau_ablation(a):
        used = r["stats"]
        if len(used) == len(STATS):
            name = "all four"
        elif len(used) == len(STATS) - 1:
            name = "without " + STAT_TITLE[next(s for s in STATS if s not in used)]
        else:
            name = " + ".join(STAT_TITLE[s] for s in used) + " only"
        lines.append(
            f"| {name} | " + " | ".join(fmt(r["tau"][c], 2) for c in COSTS) + " |"
        )
    lines += ["", "Gate verdict against the real cost floor (synthetic corpora):", ""]
    lines.append(
        "| cost | pass, in floor | pass, outside | fail, in floor | fail, outside |"
    )
    lines.append("|---|---|---|---|---|")
    for c in COSTS:
        p = a["pass_vs_floor"][c]
        if p is None:
            lines.append(f"| {c} | n/a | n/a | n/a | n/a |")
            continue
        cells = []
        for k in ("pass_in", "pass_out", "fail_in", "fail_out"):
            names = ", ".join(p[k])
            cells.append(
                f"{len(p[k])}" + (f" ({names})" if p[k] and k != "fail_out" else "")
            )
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    lines += ["", "Per corpus (GAN rungs and real draws):", ""]
    lines.append(
        "| label | verdict | D_gate | "
        + " | ".join(STAT_TITLE[s] for s in STATS)
        + " | "
        + " | ".join(COSTS)
        + " |"
    )
    lines.append("|---|---|---|" + "---|" * (len(STATS) + len(COSTS)))
    for c in a["corpora"]:
        if c["group"] in ("mppca", "gaussian"):
            continue
        lines.append(
            f"| {c['label']} | {c['verdict']} | {fmt(c['d_gate'], 2)} | "
            + " | ".join(fmt(c["stats"][s], 4) for s in STATS)
            + " | "
            + " | ".join(fmt(c["costs"][k], 4) for k in COSTS)
            + " |"
        )
    return "\n".join(lines) + "\n"


def md_to_html_table(md: str) -> str:
    """The markdown tables above, as HTML, so the report and README show the same numbers."""
    out, rows = [], []

    def flush():
        if rows:
            head, body = rows[0], rows[2:]
            out.append(
                "<table><tr>"
                + "".join(f"<th>{html.escape(x)}</th>" for x in head)
                + "</tr>"
                + "".join(
                    "<tr>" + "".join(f"<td>{html.escape(x)}</td>" for x in r) + "</tr>"
                    for r in body
                )
                + "</table>"
            )
            rows.clear()

    for line in md.splitlines():
        if line.startswith("|"):
            rows.append([x.strip() for x in line.strip("|").split("|")])
            continue
        flush()
        if line.startswith("### "):
            continue
        if line.strip():
            out.append(f"<p>{html.escape(line)}</p>")
    flush()
    return "".join(out)


def main() -> None:
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE
    data = load(results)
    parts, md = [], []
    for family, a in data.items():
        tables = md_tables(family, a)
        md.append(tables)
        parts.append(
            f"<h2>{FAMILY_TITLE[family]}</h2>"
            f'<img alt="{family}: statistics against index cost" '
            f'src="data:image/png;base64,{figure(family, a)}">'
            + md_to_html_table(tables)
        )
    page = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<title>Do the gate statistics rank corpora as index cost does?</title>"
        "<style>body{font-family:system-ui,sans-serif;color:#191919;max-width:1300px;"
        "margin:2em auto;padding:0 1em}img{width:100%}p{color:#444}"
        "table{border-collapse:collapse;font-size:13px;margin:0.5em 0 1.5em}"
        "td,th{border-bottom:1px solid #ddd;padding:3px 8px;text-align:left}"
        "th{font-weight:600}</style></head><body>"
        "<h1>Do the gate statistics rank corpora as index cost does?</h1>"
        "<p>Every corpus is a 20,000-row base and 1,000 queries, L2-normalised. The four "
        "statistics are eda_report's at n 20,000, k 100, k_hub 10, nlist 256, on the base. "
        "Costs: IVF-Flat (nlist 256) fraction of the base scanned, and HNSW-Flat (M 32, "
        "efConstruction 200) distance computations per query, to reach recall@10 of 0.90 "
        "and 0.95, single-threaded faiss. Grey spans: the range over the real draws, on "
        "both axes. Dashed lines: the gate band. Crosses at the top: corpora that never "
        "reached the target. rho: Spearman over real draws and synthetic corpora. "
        "See README.md.</p>" + "".join(parts) + "</body></html>"
    )
    (results / "report.html").write_text(page)
    print("\n".join(md))


if __name__ == "__main__":
    main()
