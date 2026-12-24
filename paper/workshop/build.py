"""Build every table and inline number of the workshop paper from pinned JSON.

The only inputs are the final ranking-transfer run's files under
paper/sources/ranking-transfer/<family>/ (analysis.json, COMMIT), listed in
paper/sources/PROVENANCE.txt. Before writing anything we check that all three
families were copied from one commit and ran at one code commit, and that each
holds the corpora the 2026-12-20 run did not have (the twin, and SIFT v4), so a
stale result cannot reach the paper. Run from the worktree root:

    /home/fibonadithya/TIG/wgan-synthetic/.venv/bin/python paper/workshop/build.py

Writes paper/workshop/generated/{numbers.tex,claims.tsv,tables/*.tex} and
paper/workshop/figures/*.pdf.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORKSHOP = ROOT / "paper" / "workshop"
SOURCES = ROOT / "paper" / "sources"
RT = SOURCES / "ranking-transfer"
OUT = WORKSHOP / "generated"
TABLES = OUT / "tables"
FIGURES = WORKSHOP / "figures"

FAMILIES = ("sift", "glove", "nytimes")
FAMILY_TEX = {"sift": "SIFT", "glove": "GloVe", "nytimes": "NYTimes"}
FAMILY_MACRO = {"sift": "Sift", "glove": "Glove", "nytimes": "Nyt"}
STATS = ("lid_median", "relative_contrast_median", "hubness_skew", "ivf_gini")
STAT_TEX = {
    "lid_median": "LID",
    "relative_contrast_median": "Contrast",
    "hubness_skew": "Hubness skew",
    "ivf_gini": "IVF Gini",
}
STAT_MACRO = {
    "lid_median": "Lid",
    "relative_contrast_median": "Rc",
    "hubness_skew": "Hub",
    "ivf_gini": "Gini",
}
COSTS = ("ivf_scan@0.90", "hnsw_ndis@0.90", "ivf_scan@0.95", "hnsw_ndis@0.95")
COST_TEX = {
    "ivf_scan@0.90": "IVF",
    "hnsw_ndis@0.90": "HNSW",
    "ivf_scan@0.95": "IVF",
    "hnsw_ndis@0.95": "HNSW",
}
COST_MACRO = {
    "ivf_scan@0.90": "IvfNinety",
    "hnsw_ndis@0.90": "HnswNinety",
    "ivf_scan@0.95": "IvfNinetyFive",
    "hnsw_ndis@0.95": "HnswNinetyFive",
}
CELLS = ("pass_in", "pass_out", "fail_in", "fail_out")
CELL_MACRO = {
    "pass_in": "PassIn",
    "pass_out": "PassOut",
    "fail_in": "FailIn",
    "fail_out": "FailOut",
}
GROUP_MACRO = {
    "gaussian": "Gauss",
    "mppca": "Mppca",
    "twin": "Twin",
    "c": "Armc",
    "v0": "Vzero",
    "v0r": "Vzeror",
    "v1": "Vone",
    "v3": "Vthree",
    "v4": "Vfour",
}
RETRAIN_MACRO = {
    "v0": "Vzero",
    "v1": "Vone",
    "v4_best": "VfourBest",
    "v4_step100k": "VfourLast",
    "v0_step30k": "VzeroThirty",
    "v0_step100k": "VzeroHundred",
    "c_best": "ArmcBest",
    "c_last": "ArmcLast",
}
# How the floors table names a retrain group whose key is not readable as is.
RETRAIN_TEX = {"c_best": "arm C best", "c_last": "arm C last"}
GROUP_TEX = {
    "real": "Real draws",
    "gaussian": "Full Gaussian",
    "mppca": "MPPCA (cuVS-style)",
    "twin": "Tier-2 twin",
    "c": "Generic arm C",
    "v0": "GAN v0",
    "v0r": "GAN v0 (retrain)",
    "v1": "GAN v1",
    "v3": "GAN v3",
    "v4": "GAN v4",
}

# The retrain floor: for each family, groups of corpora that differ only in
# the generator's training seed (or, for NYTimes v0, a second run of one
# config), at the same checkpoint rule.
RETRAIN_GROUPS: dict[str, dict[str, list[str]]] = {
    "glove": {
        "v0": [f"v0_s{s}" for s in range(42, 47)],
        "v1": [f"v1_s{s}" for s in range(42, 47)],
        "c_best": ["c_s42_best", "c_s1_best"],
        "c_last": ["c_s42_last", "c_s1_last"],
    },
    "sift": {
        "v4_best": ["v4_s42_best", "v4_s43_best"],
        "v4_step100k": ["v4_s42_step100k", "v4_s43_step100k"],
        "c_best": ["c_s42_best", "c_s1_best"],
        "c_last": ["c_s42_last", "c_s1_last"],
    },
    "nytimes": {
        "v0_step30k": ["v0_step30k", "v0r_step30k"],
        "v0_step100k": ["v0_step100k", "v0r_step100k"],
    },
}

# The groups the final run has and the 2026-12-20 run does not.
REQUIRED_GROUPS = {"sift": ("twin", "v4"), "glove": ("twin",), "nytimes": ("twin",)}


def is_real_draw(label: str) -> bool:
    return label.startswith("real_d") and label[len("real_d") :].isdigit()


# ------------------------------------------------------------------ checks --


def check_provenance(lines: list[str]) -> str:
    """The one commit every ranking-transfer line of PROVENANCE.txt names."""
    by_sha: dict[str, list[str]] = {}
    for line in lines:
        if not line.startswith("ranking-transfer@"):
            continue
        head, path = line.split()[:2]
        by_sha.setdefault(head.split("@", 1)[1], []).append(path)
    if not by_sha:
        raise ValueError("PROVENANCE.txt has no ranking-transfer lines")
    if len(by_sha) > 1:
        detail = "; ".join(f"{sha}: {', '.join(p)}" for sha, p in by_sha.items())
        raise ValueError(f"ranking-transfer files come from several commits: {detail}")
    return next(iter(by_sha))


def check_source_hashes(lines: list[str], root: Path, required: list[str]) -> None:
    """Every file the build reads (as `<family>/<name>` under
    paper/sources/ranking-transfer/) has a ranking-transfer PROVENANCE line,
    and its sha256 prefix matches the file on disk."""
    recorded = {}
    for line in lines:
        if not line.startswith("ranking-transfer@"):
            continue
        _, path, digest = line.split()[:3]
        recorded[path.removeprefix("docs/results/ranking-transfer/")] = (
            digest.removeprefix("sha256:")
        )
    problems = []
    for rel in required:
        if rel not in recorded:
            problems.append(f"{rel}: no PROVENANCE line")
            continue
        data = (root / "paper" / "sources" / "ranking-transfer" / rel).read_bytes()
        actual = hashlib.sha256(data).hexdigest()[: len(recorded[rel])]
        if actual != recorded[rel]:
            problems.append(
                f"{rel}: sha256 {actual} on disk, {recorded[rel]} in PROVENANCE"
            )
    if problems:
        raise ValueError("sources do not match PROVENANCE.txt: " + "; ".join(problems))


def check_final_run(analyses: dict[str, dict], commits: dict[str, str]) -> str:
    """The code commit all families ran at; refuses stale or mixed results."""
    for family in sorted(analyses):
        groups = {c["group"] for c in analyses[family]["corpora"]}
        missing = [g for g in REQUIRED_GROUPS.get(family, ()) if g not in groups]
        if missing:
            raise ValueError(
                f"{family}: no {missing} corpora, so this is not the final run "
                "(the 2026-12-20 run had neither the twin nor SIFT v4)"
            )
    unknown = sorted(f for f, c in commits.items() if c == "unknown")
    if unknown:
        raise ValueError(
            f"{unknown}: COMMIT is unknown, so the run commit cannot be checked"
        )
    distinct = sorted(set(commits.values()))
    if len(distinct) != 1:
        detail = ", ".join(f"{f} at {c}" for f, c in sorted(commits.items()))
        raise ValueError(f"families ran at different commits: {detail}")
    return distinct[0]


# ------------------------------------------------------------------ floors --


def floor_rows(analysis: dict, groups: dict[str, list[str]]) -> list[dict]:
    """Per statistic: band width, the spread over the real draws, and the
    spread over each retrain group (max - min)."""
    by_label = {c["label"]: c for c in analysis["corpora"]}
    missing = [lab for labs in groups.values() for lab in labs if lab not in by_label]
    if missing:
        raise ValueError(f"retrain group labels not in the analysis: {missing}")
    draws = [c for c in analysis["corpora"] if is_real_draw(c["label"])]
    rows = []
    for s in STATS:
        lo, hi = analysis["bands"][s]
        reals = [c["stats"][s] for c in draws]
        rows.append(
            {
                "stat": s,
                "band_width": None if lo is None or hi is None else hi - lo,
                "redraw_range": max(reals) - min(reals),
                "retrain_range": {
                    g: max(by_label[lab]["stats"][s] for lab in labs)
                    - min(by_label[lab]["stats"][s] for lab in labs)
                    for g, labs in groups.items()
                },
            }
        )
    return rows


def _g(x: float | None, nd: int = 3) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "--"
    return f"{x:.{nd}g}"


def floors_table(rows_by_family: dict[str, list[dict]]) -> str:
    out = [
        "\\begin{tabular}{llrrp{0.42\\textwidth}}",
        "\\toprule",
        "Family & Statistic & Band width & Redraw range & Retrain range \\\\",
        "\\midrule",
    ]
    for family, rows in rows_by_family.items():
        for i, r in enumerate(rows):
            width = "one-sided" if r["band_width"] is None else _g(r["band_width"])
            retrain = ", ".join(
                f"{RETRAIN_TEX.get(g, g.replace('_', ' '))} {_g(v)}"
                for g, v in r["retrain_range"].items()
            )
            name = FAMILY_TEX.get(family, family) if i == 0 else ""
            out.append(
                f"{name} & {STAT_TEX[r['stat']]} & {width} & "
                f"{_g(r['redraw_range'])} & {retrain} \\\\"
            )
        out.append("\\midrule")
    out[-1] = "\\bottomrule"
    out.append("\\end{tabular}")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------ numbers file --


class Numbers:
    """Inline numbers as LaTeX macros, each with a claims.tsv row."""

    def __init__(self) -> None:
        self.macros: list[str] = []
        self.claims: list[tuple[str, str, str]] = []

    def add(self, macro: str, value, source: str, fmt: str = "{:.3g}") -> str:
        if not macro.isalpha():
            raise ValueError(f"macro name {macro!r} must be letters only")
        if any(m == macro for m, _, _ in self.claims):
            raise ValueError(f"macro {macro} defined twice")
        text = value if isinstance(value, str) else fmt.format(value)
        # A true minus sign, in text or math mode, so "-0.66" never breaks
        # after its hyphen.
        tex = "\\ensuremath{-}" + text[1:] if text.startswith("-") else text
        self.macros.append(f"\\newcommand{{\\{macro}}}{{{tex}}} % {source}")
        self.claims.append((macro, text, source))
        return text

    def write(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        head = "% generated by paper/workshop/build.py; do not edit\n"
        (out / "numbers.tex").write_text(head + "\n".join(self.macros) + "\n")
        with (out / "claims.tsv").open("w") as fh:
            fh.write("macro\tvalue\tstatus\tsource\n")
            for m, v, s in self.claims:
                fh.write(f"{m}\t{v}\tMEASURED\t{s}\n")


def write_table(name: str, body: str, sources: list[str]) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    head = "".join(f"% source: {s}\n" for s in sources)
    (TABLES / f"{name}.tex").write_text(
        head + "% generated by paper/workshop/build.py; do not edit\n" + body
    )


# ------------------------------------------------------------------ tables --


def _pct(value: float, ref: float) -> float:
    return 100.0 * (value / ref - 1.0)


def group_cost_range(
    analysis: dict, group: str, cost: str, verdict: str | None = None
) -> tuple[float, float] | None:
    """Min and max of a group's cost, in percent from the real mean, over the
    group's corpora with the given gate verdict (all of them if None); None if
    no such corpus reached the target."""
    ref = analysis["real_floor"][cost]["mean"]
    vals = [
        _pct(c["costs"][cost], ref)
        for c in analysis["corpora"]
        if c["group"] == group
        and c["costs"][cost] is not None
        and (verdict is None or c["verdict"] == verdict)
    ]
    return (min(vals), max(vals)) if vals else None


def _f2(x: float | None) -> str:
    if x is None:
        return "--"
    return f"$-${-x:.2f}" if x < 0 else f"{x:.2f}"


def spearman_table(analyses: dict[str, dict], costs: tuple[str, str]) -> str:
    cols = "".join("rr" for _ in analyses)
    out = [f"\\begin{{tabular}}{{l{cols}}}", "\\toprule"]
    out.append(
        " & "
        + " & ".join(f"\\multicolumn{{2}}{{c}}{{{FAMILY_TEX[f]}}}" for f in analyses)
        + " \\\\"
    )
    out.append(
        "Statistic & "
        + " & ".join(COST_TEX[k] for _ in analyses for k in costs)
        + " \\\\"
    )
    out.append("\\midrule")
    for s in STATS:
        vals = [_f2(analyses[f]["spearman"][s][k]) for f in analyses for k in costs]
        out.append(f"{STAT_TEX[s]} & " + " & ".join(vals) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def _subset_name(used: list[str]) -> str:
    if len(used) == len(STATS):
        return "All four"
    if len(used) == len(STATS) - 1:
        return "Without " + STAT_TEX[next(s for s in STATS if s not in used)]
    return " + ".join(STAT_TEX[s] for s in used) + " only"


def tau_table(analyses: dict[str, dict], costs: tuple[str, str]) -> str:
    cols = "".join("rr" for _ in analyses)
    out = [f"\\begin{{tabular}}{{l{cols}}}", "\\toprule"]
    out.append(
        " & "
        + " & ".join(f"\\multicolumn{{2}}{{c}}{{{FAMILY_TEX[f]}}}" for f in analyses)
        + " \\\\"
    )
    out.append(
        "$D_\\mathrm{gate}$ from & "
        + " & ".join(COST_TEX[k] for _ in analyses for k in costs)
        + " \\\\"
    )
    out.append("\\midrule")
    first = next(iter(analyses.values()))["tau_ablation"]
    for i, row in enumerate(first):
        vals = []
        for f in analyses:
            r = analyses[f]["tau_ablation"][i]
            if r["stats"] != row["stats"]:
                raise ValueError(f"{f}: tau_ablation rows are in a different order")
            vals += [_f2(r["tau"][k]) for k in costs]
        out.append(f"{_subset_name(row['stats'])} & " + " & ".join(vals) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def gate_cost_table(analyses: dict[str, dict], costs: tuple[str, str]) -> str:
    out = [
        "\\begin{tabular}{l" + "rrrr" * len(costs) + "}",
        "\\toprule",
        " & "
        + " & ".join(
            f"\\multicolumn{{4}}{{c}}{{{COST_TEX[k]}, recall {k.split('@')[1]}}}"
            for k in costs
        )
        + " \\\\",
        "Family & "
        + " & ".join("pass in & pass out & fail in & fail out" for _ in costs)
        + " \\\\",
        "\\midrule",
    ]
    for f, a in analyses.items():
        vals = [str(len(a["pass_vs_floor"][k][cell])) for k in costs for cell in CELLS]
        out.append(f"{FAMILY_TEX[f]} & " + " & ".join(vals) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def generators_table(analyses: dict[str, dict]) -> str:
    groups: list[str] = []
    for a in analyses.values():
        for c in a["corpora"]:
            if c["group"] not in groups:
                groups.append(c["group"])
    order = [g for g in GROUP_TEX if g in groups] + [
        g for g in groups if g not in GROUP_TEX
    ]
    out = [
        "\\begin{tabular}{l" + "r" * len(analyses) + "}",
        "\\toprule",
        "Generator & " + " & ".join(FAMILY_TEX[f] for f in analyses) + " \\\\",
        "\\midrule",
    ]
    for g in order:
        cells = []
        for a in analyses.values():
            cs = [c for c in a["corpora"] if c["group"] == g]
            n_pass = sum(c["verdict"] == "pass" for c in cs)
            cells.append(f"{n_pass}/{len(cs)}" if cs else "--")
        out.append(f"{GROUP_TEX.get(g, g)} & " + " & ".join(cells) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ figure --

# Three categorical slots of the reference palette (the dataviz skill's
# palette.md, validated for scatter at three slots), plus ink for real. Members
# of one slot differ by marker, and the legend names each.
INK, INK2, GRID, FLOOR = "#0b0b0b", "#52514e", "#e4e3df", "#e4e3df"
SLOT = {"shallow": "#2a78d6", "gan": "#eb6834", "c": "#1baf7a"}
FIG_STYLE = {
    "real": (INK, "o", "Real draws"),
    "gaussian": (SLOT["shallow"], "P", "Full Gaussian"),
    "mppca": (SLOT["shallow"], "o", "MPPCA"),
    "twin": (SLOT["shallow"], "X", "Tier-2 twin"),
    "v0": (SLOT["gan"], "s", "GAN v0"),
    "v0r": (SLOT["gan"], "s", "GAN v0"),
    "v1": (SLOT["gan"], "D", "GAN v1"),
    "v3": (SLOT["gan"], "^", "GAN v3"),
    "v4": (SLOT["gan"], "v", "GAN v4"),
    "c": (SLOT["c"], "*", "Generic arm C"),
}


def fig_rank_transfer(analyses: dict[str, dict], out: Path) -> None:
    """Median LID against HNSW work to recall 0.90, one panel per family."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 7,
            "axes.edgecolor": INK2,
            "axes.labelcolor": INK,
            "axes.linewidth": 0.6,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )
    cost = "hnsw_ndis@0.90"
    fig, axes = plt.subplots(1, len(analyses), figsize=(7.0, 2.3))
    seen: dict[str, object] = {}
    for ax, (f, a) in zip(axes, analyses.items()):
        fl = a["real_floor"][cost]
        ax.axhspan(fl["min"], fl["max"], color=FLOOR, zorder=0, lw=0)
        reached = [
            c["costs"][cost] for c in a["corpora"] if c["costs"][cost] is not None
        ]
        top = max(reached) * 1.6
        for c in a["corpora"]:
            colour, marker, name = FIG_STYLE[c["group"]]
            y = c["costs"][cost]
            unreached = y is None
            h = ax.scatter(
                c["stats"]["lid_median"],
                top if unreached else y,
                s=26 if marker == "*" else 16,
                marker=marker,
                facecolors="none" if unreached else colour,
                edgecolors=colour if unreached or marker in "PX*" else "white",
                linewidths=0.8 if unreached else 0.3,
                zorder=3 if c["group"] != "real" else 4,
            )
            seen.setdefault(name, h)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(FAMILY_TEX[f], fontsize=8, color=INK)
        ax.set_xlabel("Median LID")
        if ax is axes[0]:
            ax.set_ylabel("HNSW distances / query\n(recall 0.90)")
    names = [n for n in dict.fromkeys(s[2] for s in FIG_STYLE.values()) if n in seen]
    fig.legend(
        [seen[n] for n in names],
        names,
        loc="lower center",
        ncol=math.ceil(len(names) / 2),
        fontsize=6.5,
        bbox_to_anchor=(0.5, -0.02),
        handletextpad=0.2,
        columnspacing=0.9,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    # No creation date, so a rebuild from the same data gives the same bytes.
    fig.savefig(out, metadata={"CreationDate": None})
    fig.savefig(out.with_suffix(".png"), dpi=150)
    plt.close(fig)


# -------------------------------------------------------------------- main --


def load_inputs() -> tuple[dict[str, dict], str, str]:
    lines = (SOURCES / "PROVENANCE.txt").read_text().splitlines()
    copied_from = check_provenance(lines)
    check_source_hashes(
        lines, ROOT, [f"{f}/{n}" for f in FAMILIES for n in ("analysis.json", "COMMIT")]
    )
    analyses = {f: json.loads((RT / f / "analysis.json").read_text()) for f in FAMILIES}
    commits = {f: (RT / f / "COMMIT").read_text().strip() for f in FAMILIES}
    for f, a in analyses.items():
        if "tau_ablation" not in a:
            raise ValueError(f"{f}: analysis.json has no tau_ablation")
    run_commit = check_final_run(analyses, commits)
    return analyses, copied_from, run_commit


def add_numbers(nums: Numbers, analyses: dict[str, dict], run_commit: str) -> None:
    nums.add("runCommit", run_commit[:12], "paper/sources/ranking-transfer/*/COMMIT")
    for f, a in analyses.items():
        F = FAMILY_MACRO[f]
        src = f"paper/sources/ranking-transfer/{f}/analysis.json"
        synth = [c for c in a["corpora"] if not is_real_draw(c["label"])]
        nums.add(f"n{F}Synthetic", len(synth), f"{src} corpora", "{:d}")
        nums.add(f"n{F}RealDraws", a["n_real_draws"], f"{src} n_real_draws", "{:d}")
        n_pass = sum(c["verdict"] == "pass" for c in synth)
        nums.add(f"n{F}Pass", n_pass, f"{src} corpora[].verdict", "{:d}")
        draws = [c for c in a["corpora"] if is_real_draw(c["label"])]
        nums.add(
            f"n{F}RealDrawsFail",
            sum(c["verdict"] != "pass" for c in draws),
            f"{src} corpora[real_d*].verdict",
            "{:d}",
        )
        for s in STATS:
            S = STAT_MACRO[s]
            for k in COSTS:
                nums.add(
                    f"sp{F}{S}{COST_MACRO[k]}",
                    a["spearman"][s][k],
                    f"{src} spearman.{s}.{k}",
                    "{:.2f}",
                )
        for k in COSTS:
            K = COST_MACRO[k]
            t = a["tau"][k]["tau"]
            nums.add(f"tau{F}{K}", "--" if t is None else f"{t:.2f}", f"{src} tau.{k}")
            for cell in CELLS:
                nums.add(
                    f"n{F}{CELL_MACRO[cell]}{K}",
                    len(a["pass_vs_floor"][k][cell]),
                    f"{src} pass_vs_floor.{k}.{cell}",
                    "{:d}",
                )
            # How far the gate passes sit from the real mean on this cost.
            real = a["real_floor"][k]["mean"]
            pcts = [
                _pct(c["costs"][k], real)
                for c in synth
                if c["verdict"] == "pass" and c["costs"][k] is not None
            ]
            if pcts and real:
                nums.add(
                    f"pct{F}PassMin{K}",
                    min(pcts),
                    f"{src} corpora[pass].costs.{k} / real_floor",
                    "{:.0f}",
                )
                nums.add(
                    f"pct{F}PassMax{K}",
                    max(pcts),
                    f"{src} corpora[pass].costs.{k} / real_floor",
                    "{:.0f}",
                )
    # Per-group cost ranges, in percent from the real mean, for the groups the
    # prose discusses.
    for f, a in analyses.items():
        F = FAMILY_MACRO[f]
        src = f"paper/sources/ranking-transfer/{f}/analysis.json"
        for g in sorted({c["group"] for c in a["corpora"]} - {"real"}):
            G = GROUP_MACRO[g]
            cs = [c for c in a["corpora"] if c["group"] == g]
            nums.add(f"n{F}{G}", len(cs), f"{src} corpora[group={g}]", "{:d}")
            nums.add(
                f"n{F}{G}Pass",
                sum(c["verdict"] == "pass" for c in cs),
                f"{src} corpora[group={g}].verdict",
                "{:d}",
            )
            lid = [c["stats"]["lid_median"] for c in cs]
            nums.add(
                f"lid{F}{G}Min", min(lid), f"{src} corpora[group={g}].stats", "{:.1f}"
            )
            nums.add(
                f"lid{F}{G}Max", max(lid), f"{src} corpora[group={g}].stats", "{:.1f}"
            )
            for k in ("ivf_scan@0.90", "hnsw_ndis@0.90"):
                r = group_cost_range(a, g, k)
                if r is not None:
                    K = COST_MACRO[k]
                    s = f"{src} corpora[group={g}].costs.{k} / real_floor"
                    nums.add(f"pct{F}{G}Min{K}", r[0], s, "{:+.0f}")
                    nums.add(f"pct{F}{G}Max{K}", r[1], s, "{:+.0f}")
                r = group_cost_range(a, g, k, verdict="pass")
                if r is not None:
                    K = COST_MACRO[k]
                    s = f"{src} corpora[group={g},verdict=pass].costs.{k} / real_floor"
                    nums.add(f"pct{F}{G}PassMin{K}", r[0], s, "{:+.0f}")
                    nums.add(f"pct{F}{G}PassMax{K}", r[1], s, "{:+.0f}")
        lid = a["real_floor"]["lid_median"]
        nums.add(f"lid{F}RealMin", lid["min"], f"{src} real_floor.lid_median", "{:.1f}")
        nums.add(f"lid{F}RealMax", lid["max"], f"{src} real_floor.lid_median", "{:.1f}")
        # tau with statistics left out
        for r in a["tau_ablation"]:
            used = r["stats"]
            if len(used) == len(STATS):
                continue
            if len(used) == len(STATS) - 1:
                name = "Without" + STAT_MACRO[next(s for s in STATS if s not in used)]
            else:
                name = "Only" + "".join(STAT_MACRO[s] for s in used)
            for k in ("ivf_scan@0.90", "hnsw_ndis@0.90"):
                nums.add(
                    f"tau{F}{name}{COST_MACRO[k]}",
                    _f2(r["tau"][k]),
                    f"{src} tau_ablation[{'+'.join(used)}].{k}",
                )

    # NYTimes v3_best, the rung the owner pinned as clearing the gate's bar.
    ny = analyses["nytimes"]
    v3 = next((c for c in ny["corpora"] if c["label"] == "v3_best"), None)
    if v3 is not None:
        src = "paper/sources/ranking-transfer/nytimes/analysis.json"
        for k in ("hnsw_ndis@0.90", "ivf_scan@0.90"):
            nums.add(
                f"pctNytVthreeBest{COST_MACRO[k]}",
                _pct(v3["costs"][k], ny["real_floor"][k]["mean"]),
                f"{src} corpora[v3_best].costs.{k} / real_floor",
                "{:.0f}",
            )
        nums.add(
            "nytVthreeBestVerdict", v3["verdict"], f"{src} corpora[v3_best].verdict"
        )


def main() -> None:
    analyses, copied_from, run_commit = load_inputs()
    srcs = [f"paper/sources/ranking-transfer/{f}/analysis.json" for f in FAMILIES]
    nums = Numbers()
    nums.add("rtCopiedFrom", copied_from, "paper/sources/PROVENANCE.txt")
    add_numbers(nums, analyses, run_commit)
    floors = {f: floor_rows(analyses[f], RETRAIN_GROUPS[f]) for f in FAMILIES}
    write_table("floors", floors_table(floors), srcs)
    for f, rows in floors.items():
        for r in rows:
            F, S = FAMILY_MACRO[f], STAT_MACRO[r["stat"]]
            src = f"paper/sources/ranking-transfer/{f}/analysis.json bands/corpora"
            nums.add(f"redraw{F}{S}", r["redraw_range"], src)
            if r["band_width"] is not None:
                nums.add(f"band{F}{S}", r["band_width"], src)
                nums.add(
                    f"ratio{F}{S}", r["band_width"] / r["redraw_range"], src, "{:.1f}"
                )
            for g, v in r["retrain_range"].items():
                nums.add(f"retrain{F}{S}{RETRAIN_MACRO[g]}", v, src)
    ninety = ("ivf_scan@0.90", "hnsw_ndis@0.90")
    ninety_five = ("ivf_scan@0.95", "hnsw_ndis@0.95")
    write_table("spearman", spearman_table(analyses, ninety), srcs)
    write_table("spearman_95", spearman_table(analyses, ninety_five), srcs)
    write_table("tau", tau_table(analyses, ninety), srcs)
    write_table("tau_95", tau_table(analyses, ninety_five), srcs)
    write_table("gate_cost", gate_cost_table(analyses, ninety), srcs)
    write_table("gate_cost_95", gate_cost_table(analyses, ninety_five), srcs)
    write_table("generators", generators_table(analyses), srcs)
    fig_rank_transfer(analyses, FIGURES / "fig_rank_transfer.pdf")
    nums.write(OUT)
    print(f"wrote {len(nums.claims)} numbers and the tables to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
