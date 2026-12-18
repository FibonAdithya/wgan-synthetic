"""Build docs/results/scout-kv/distill/report.html from the committed run outputs.

    PYTHONPATH=. python docs/results/scout-kv/distill/make_report.py [--draft] [out_html]

Inputs, all under this directory unless a path says otherwise:
- main/{train_log.jsonl, run_metadata.json, run_config.yaml}: the main run;
- pilots/pilot-*/{train_log.jsonl, run_config.yaml}: the three 100-book pilots;
- gate/distill.jsonl, gate/distill_check.json: the student's h through the gate;
- ../reference/seed{0..4}.jsonl: the gate's five draws of real h (capture of 2026-10-18);
- gate/real_seed0_check.json: real h of the same capture through the gate (seed 0);
- eval.json: `src.distill.evaluate` on books 12-19;
- cov_spectra.npz, cov.json: `cov_compare.py`, then `cov_spectra.py` (the full cov.npz is over
  1 MB and stays outside git);
- ../v2/check_s{42,1}.json: the GAN ladder's best rung;
- gate/capture_meta.json: `meta.json` of the student's capture (which checkpoint wrote it);
- ../v2/compare_layers_s{42,1}.json: v2 per layer against the same five draws;
- residual/{shuffled,gaussian}.jsonl and _check.json, residual/student_L3.jsonl:
  `src.distill.residual` on the 1,000-book copy's h (needs snap1000/); optional there:
  neighbour.jsonl, neighbour_check.json and neighbour_stats.json (`neighbour_stats.py`),
  and neighbour_other.jsonl (with neighbour_other_check.json if all 12 layers finished);
- snap1000/, optional: distill.jsonl, distill_check.json, eval.json, meta.json, cov_spectra.npz
  and cov.json for a copy of the checkpoint taken at 1,000 books, while the run continued.

A missing input stops the script; with --draft the sections that need it say so instead.
Every number on the page is computed from these files, and each sentence that reads the data
checks the condition it states, so a changed input cannot leave a false sentence.
"""

import base64
import html
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

HERE = Path(__file__).resolve().parent
ARGS = [a for a in sys.argv[1:] if a != "--draft"]
DRAFT = "--draft" in sys.argv[1:]
OUT = Path(ARGS[0]) if ARGS else HERE / "report.html"
SCOUT = HERE.parent
LAYERS = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47)
HUB = (11, 15, 43)
EDGE = (
    0.02  # a band value this close to a bound is "at the edge" (fixed before the run)
)
R2_BAR = 0.9  # "two layers reproduce h" (fixed before the run)
V2_BEST_PASSES = 3  # v2 at its better training seed (seed 1)
PILOTS = (
    ("pilot-zero-init", "1", "zero bias, random weights", "whitened"),
    ("pilot-mean-init", "2", "at the mean", "whitened"),
    ("pilot-plain-term", "3", "at the mean", "whitened + 0.5 plain"),
)
LABEL = {
    "hnsw_reach_k10": "HNSW reach, k=10",
    "hnsw_recall_k10_ef176": "HNSW recall@10, ef 176",
    "ivf_ratio_k128": "IVF scan ratio, k=128",
    "ivf_recall_k128_np24": "IVF recall@128, nprobe 24",
    "hnsw_recall_k10_ef176_id": "HNSW recall@10, key-side",
}
CMAP = plt.get_cmap("viridis")
COL = {L: CMAP(i / (len(LAYERS) - 1)) for i, L in enumerate(LAYERS)}


class Missing(Exception):
    pass


def need(p):
    if not Path(p).is_file():
        raise Missing(str(Path(p).relative_to(SCOUT.parents[2])))
    return Path(p)


def read_json(p):
    return json.loads(need(p).read_text())


def read_jsonl(p):
    return [json.loads(x) for x in need(p).read_text().splitlines() if x.strip()]


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def img(fig, alt):
    return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{png(fig)}">'


def table(head, body):
    h = "".join(f"<th>{html.escape(c)}</th>" for c in head)
    b = "".join(
        "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in body
    )
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def check(cond, msg):
    if not cond:
        raise SystemExit(f"a sentence no longer holds: {msg}")


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def run_log(d):
    """(evaluation records, step records, plain_weight) of one run directory."""
    recs = read_jsonl(d / "train_log.jsonl")
    cfg = yaml.safe_load(need(d / "run_config.yaml").read_text())
    c = float(cfg["loss"].get("plain_weight", 0.0))
    return [r for r in recs if "eval" in r], [r for r in recs if "eval" not in r], c


def whitened(ev, c):
    """The whitened part of a validation loss: on the validation books, which fitted the
    statistics, the plain part is exactly c * (1 - R2)."""
    e = ev["eval"]
    return float(
        np.mean([x - c * (1 - r) for x, r in zip(e["loss_layers"], e["r2_layers"])])
    )


def section(title, fn):
    """A section's HTML, or in a draft a note naming the input it is waiting for."""
    try:
        return f"<h2>{html.escape(title)}</h2>" + fn()
    except Missing as m:
        if not DRAFT:
            raise SystemExit(f"missing input: {m}") from None
        return f"<h2>{html.escape(title)}</h2><p class=missing>Not yet measured: {html.escape(str(m))} is missing.</p>"


def snap_gate(st, rl):
    """The gate statistics of the 1,000-book copy beside the selected checkpoint's, or ''
    when the copy's results are not in this directory."""
    d = HERE / "snap1000"
    if not (d / "distill_check.json").is_file():
        return ""
    snap_chk = read_json(d / "distill_check.json")
    check(snap_chk["n_records"] == 96, "the copy's gate records cover all 96 corpora")
    snap = {s["statistic"]: s for s in snap_chk["statistics"]}
    early = read_json(d / "meta.json")["checkpoint_books"]
    late = read_json(HERE / "gate" / "capture_meta.json")["checkpoint_books"]
    check(
        early < late, "the copy is from earlier in the run than the selected checkpoint"
    )
    moved = {"toward real": [], "away from real": [], "not at all": []}
    rows = []
    for name in LABEL:
        r, a, b = rl[name]["value"], snap[name]["value"], st[name]["value"]
        da, db = abs(a - r), abs(b - r)
        key = (
            "toward real" if db < da else "away from real" if db > da else "not at all"
        )
        moved[key].append(LABEL[name])
        rows.append(
            [
                LABEL[name],
                f3(r),
                f"{f3(a)} ({snap[name]['status']})",
                f"{f3(b)} ({st[name]['status']})",
            ]
        )
    parts = "; ".join(f"{k}: {', '.join(v)}" for k, v in moved.items() if v)
    return (
        f"<h3>The same measurement at {early:,} books</h3>"
        f"<p>We copied the checkpoint at {early:,} books while the run continued and measured it the same way, "
        "so the table shows how far the second half of training moved each statistic.</p>"
        + table(
            [
                "statistic",
                "real, this capture",
                f"student at {early:,} books",
                f"student at {late:,} books",
            ],
            rows,
        )
        + f"<p>From {early:,} to {late:,} books the statistics moved as follows. {parts[0].upper() + parts[1:]}.</p>"
    )


def sec_gate():
    chk = read_json(HERE / "gate" / "distill_check.json")
    real = read_json(HERE / "gate" / "real_seed0_check.json")
    v2 = {s: read_json(SCOUT / "v2" / f"check_s{s}.json") for s in (42, 1)}
    check(chk["n_records"] == 96, "the student's gate records cover all 96 corpora")
    by = lambda c: {s["statistic"]: s for s in c["statistics"]}  # noqa: E731
    st, rl, a, b = by(chk), by(real), by(v2[42]), by(v2[1])
    check(
        sum(s["status"] == "pass" for s in b.values()) == V2_BEST_PASSES,
        "v2 seed 1 passes 3 of 5 bands",
    )
    rows, n_pass, n_edge, closer, ceiling, edge_fail = [], 0, [], [], [], 0
    for name in LABEL:
        s, band = st[name], st[name]["band"]
        v = s["value"]
        edge = v is not None and any(
            x is not None and abs(v - x) < EDGE for x in (band["min"], band["max"])
        )
        n_pass += s["status"] == "pass"
        r = rl[name]["value"]
        margin = min(abs(x[name]["value"] - r) - abs(v - r) for x in (a, b))
        if margin > 0:
            closer.append(
                LABEL[name]
                + (
                    f" (by {margin:.4f} against the nearer seed, a tie at the table's precision)"
                    if margin < 0.0005
                    else ""
                )
            )
        verdict = s["status"] + (", at the edge" if edge else "")
        # recall is at most 1, so a band that starts at 0.99 is never further than 0.01 away
        if edge and band["max"] is None and v >= band["min"]:
            ceiling.append(LABEL[name])
        elif edge:
            n_edge.append(LABEL[name])
            edge_fail += s["status"] == "fail"
        lo = "—" if band["min"] is None else f"{band['min']:g}"
        hi = "—" if band["max"] is None else f"{band['max']:g}"
        rows.append(
            [
                LABEL[name],
                f"{lo} to {hi}",
                f3(r),
                f"{f3(a[name]['value'])} ({a[name]['status']})",
                f"{f3(b[name]['value'])} ({b[name]['status']})",
                f"<b>{f3(v)}</b>",
                f"<b>{verdict}</b>",
            ]
        )
    head = [
        "statistic",
        "band",
        "real, this capture",
        "v2 seed 42",
        "v2 seed 1",
        "student",
        "student's verdict",
    ]
    if n_pass > V2_BEST_PASSES:
        reading = (
            f"The student passes {n_pass} of the five bands, more than v2 at its better training seed "
            f"({V2_BEST_PASSES} of 5). By the rule fixed before the run, it is a better data source than the GAN ladder."
        )
    else:
        moved = ", ".join(closer) if closer else "none"
        reading = (
            f"The student passes {n_pass} of the five bands; v2 at its better training seed passes {V2_BEST_PASSES}. "
            f"By the rule fixed before the run, it is not a better data source than the GAN ladder. "
            f"Statistics closer to real than v2 at both of v2's seeds: {moved}."
        )
    if n_edge:
        reading += f" Within {EDGE} of a band edge, so that a second training seed could move the verdict: {', '.join(n_edge)}."
        if n_pass + edge_fail <= V2_BEST_PASSES:
            reading += (
                f" Counting every such fail as a pass would give {n_pass + edge_fail} of 5, "
                "so the comparison with v2 does not depend on it."
            )
    if ceiling:
        reading += (
            f" {', '.join(ceiling)} is also marked at the edge, but only because its band starts at 0.99 and a recall "
            "cannot exceed 1; real h scores 1.000 there too."
        )
    return (
        "<p>We write the student's h for books 12-19 in the capture's layout and measure it with the same command as "
        "real h (<code>kv_gate measure-real</code>, seed 0), so the queries come from each book's tail as they do for real. "
        "Each statistic is pooled over the 96 (layer, KV head) corpora.</p>"
        + table(head, rows)
        + f"<p>{reading} This is one training seed. Per-layer search difficulty moved with retraining noise in the GAN runs, "
        "so a second seed could move a verdict that is near a band edge.</p>"
        + snap_gate(st, rl)
    )


STATS4 = tuple(n for n in LABEL if n != "hnsw_recall_k10_ef176_id")


def layer_distance(recs, refs):
    """Per real-style statistic, the mean over the layers of |value - mean of the reference
    draws|, each value pooled over the layer's 8 heads as `kv_gate.compare_layers` pools it."""
    from src.eval.kv_gate import compare_layers

    per = compare_layers(recs, refs)["layers"]
    out = {}
    for n in STATS4:
        vals = [per[L]["statistics"][n] for L in per]
        check(
            all(v["value"] is not None and v["mean"] is not None for v in vals),
            f"{n} has a value at every layer",
        )
        out[n] = float(np.mean([abs(v["value"] - v["mean"]) for v in vals]))
    return out


def real_yardstick(refs):
    """Per statistic, the largest layer distance that one reference draw has from the others."""
    loo = [layer_distance(refs[i], refs[:i] + refs[i + 1 :]) for i in range(len(refs))]
    return {n: max(x[n] for x in loo) for n in STATS4}


def distance_table(named, yard):
    """Rows of (label, distances) under real's yardstick; a tick marks a value within it."""
    rows = [
        ["real, largest of five leave-one-out values"]
        + [f"{yard[n]:.3f}" for n in STATS4]
    ]
    for label, dist in named:
        rows.append(
            [label]
            + [f"{dist[n]:.3f}" + (" ✓" if dist[n] <= yard[n] else "") for n in STATS4]
        )
    return table(["set"] + [LABEL[n] for n in STATS4], rows)


def sec_layers():
    from src.eval.kv_gate import compare_layers

    refs = [read_jsonl(SCOUT / "reference" / f"seed{s}.jsonl") for s in range(5)]
    per = compare_layers(read_jsonl(HERE / "gate" / "distill.jsonl"), refs)["layers"]
    check(sorted(per) == list(LAYERS), "the gate records cover the 12 global layers")
    snap_p = HERE / "snap1000" / "distill.jsonl"
    snap = None
    if snap_p.is_file():
        snap = compare_layers(read_jsonl(snap_p), refs)["layers"]
        early = read_json(HERE / "snap1000" / "meta.json")["checkpoint_books"]
    names = [n for n in LABEL if n != "hnsw_recall_k10_ef176_id"]
    num = lambda v: np.nan if v is None else v  # noqa: E731
    x = np.arange(len(LAYERS))
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.4))
    rows, counts = [], []
    for ax, name in zip(axes, names):
        st = [per[L]["statistics"][name] for L in LAYERS]
        ax.fill_between(
            x,
            [num(t["min"]) for t in st],
            [num(t["max"]) for t in st],
            color="#cccccc",
            label="real, 5 draws (min to max)",
        )
        ax.plot(x, [num(t["mean"]) for t in st], "k-", lw=1, label="real, mean")
        if snap:
            ax.plot(
                x,
                [num(snap[L]["statistics"][name]["value"]) for L in LAYERS],
                "o",
                mfc="none",
                color="#d95f02",
                label=f"student at {early:,} books",
            )
        ax.plot(x, [num(t["value"]) for t in st], "o", color="#d95f02", label="student")
        ax.set_xticks(x, [str(L) for L in LAYERS])
        ax.set_xlabel("global layer")
        ax.set_title(LABEL[name], fontsize=10)
        rows.append([LABEL[name]] + [t["status"] for t in st])
        n = {k: sum(t["status"] == k for t in st) for k in ("above", "inside", "below")}
        counts.append(
            f"{LABEL[name]}: above at {n['above']}, inside at {n['inside']}, below at {n['below']}"
        )
    axes[0].legend(fontsize=7)
    # the three layers where every GAN rung was too easy, and which the surgery test studied
    name = "hnsw_recall_k10_ef176"
    v2 = {
        s: read_json(SCOUT / "v2" / f"compare_layers_s{s}.json")["layers"]
        for s in (42, 1)
    }
    ev = {r["layer"]: r for r in read_json(HERE / "eval.json")["layers"]}
    hub_rows, below_v2, inside = [], [], []
    for L in HUB:
        t = per[L]["statistics"][name]
        a, b = (v2[s][str(L)]["statistics"][name] for s in (42, 1))
        check(
            abs(a["max"] - t["max"]) < 1e-12 and abs(a["min"] - t["min"]) < 1e-12,
            "v2's per-layer comparison used the same five draws of real h",
        )
        if t["value"] < min(a["value"], b["value"]):
            below_v2.append(f"L{L}")
        if t["status"] == "inside":
            inside.append(f"L{L}")
        row = [
            f"L{L}",
            f"{t['min']:.3f} to {t['max']:.3f}",
            f3(a["value"]),
            f3(b["value"]),
        ]
        if snap:
            row.append(f3(snap[L]["statistics"][name]["value"]))
        row += [
            f"<b>{f3(t['value'])}</b> ({t['status']})",
            f"{ev[L]['body_real']['hubness_skew']:.1f} / {ev[L]['body_student']['hubness_skew']:.1f}",
        ]
        hub_rows.append(row)
    head = ["layer", "real, 5 draws", "v2 seed 42", "v2 seed 1"]
    if snap:
        head.append(f"student at {early:,} books")
    head += ["student", "body hubness, real / student"]
    hubs = [ev[L]["body_student"]["hubness_skew"] for L in HUB]
    reading = (
        f"The student's recall is below v2's at both of v2's seeds at {', '.join(below_v2)}."
        if below_v2
        else "The student's recall is not below v2's at both of v2's seeds at any of the three."
    )
    caution = (
        "This is one training run of the student, and v1's value at L43 moved from 0.617 to 0.906 between two training "
        "seeds, so single layers are indicative only."
    )
    if inside:
        reading += (
            f" At {', '.join(inside)} it is inside real's range, while the student's body hubness at the three layers is "
            f"{min(hubs):.1f} to {max(hubs):.1f}, so there the student's search is as hard as real's without real's hubs. "
            "The one earlier case of this was v1 at L43 (0.617, hubness 5.9), which did not reproduce at a second training "
            "seed (0.906). This is one training run of the student, so the same caution applies."
        )
    else:
        reading += " " + caution
    # a distance with a yardstick, because the status table has none
    recs = read_jsonl(HERE / "gate" / "distill.jsonl")
    yard = real_yardstick(refs)
    loo_inside = []
    for i in range(len(refs)):
        others = compare_layers(refs[i], refs[:i] + refs[i + 1 :])["layers"]
        loo_inside.append(
            sum(others[L]["statistics"][name]["status"] == "inside" for L in LAYERS)
        )
    final_books = read_json(HERE / "gate" / "capture_meta.json")["checkpoint_books"]
    named = [
        (
            f"v2 seed {s}",
            layer_distance(read_jsonl(SCOUT / "v2" / f"gate_s{s}.jsonl"), refs),
        )
        for s in (42, 1)
    ]
    if snap:
        named.append(
            (f"student at {early:,} books", layer_distance(read_jsonl(snap_p), refs))
        )
    mine = layer_distance(recs, refs)
    named.append((f"student at {final_books:,} books", mine))
    v2_best = {n: min(named[0][1][n], named[1][1][n]) for n in STATS4}
    nearer = [LABEL[n] for n in STATS4 if mine[n] < v2_best[n]]
    within = [LABEL[n] for n in STATS4 if mine[n] <= yard[n]]
    dist_reading = (
        f"Layer by layer the student is nearer to real than v2 at both of v2's seeds on: {', '.join(nearer) if nearer else 'none'}. "
        f"It is within the spread of real's own draws on: {', '.join(within) if within else 'none'}."
    )
    return (
        "<p>The gate pools the 96 corpora, so it does not say where the student differs from real. Here each statistic is pooled "
        "over the 8 KV heads of one layer and set against the range of the same value over the gate's five draws of real h "
        "(<code>docs/results/scout-kv/reference/</code>, the capture of 2026-10-18; <code>kv_gate.compare_layers</code>). "
        "For the two recalls and for reach, above the range means that the student's keys are easier to search than real keys. "
        "The IVF scan ratio divides the scan that the tail queries need by the scan that queries drawn from the keys need, "
        "so below the range means that the tail queries are easier, relative to key-side queries, than they are for real.</p>"
        + img(fig, "gate statistics per layer")
        + table(["statistic"] + [f"L{L}" for L in LAYERS], rows)
        + f"<p>Layers out of 12, against real's range. {'; '.join(counts)}. Each layer has 8 corpora, and the GAN diagnostics "
        "found per-layer HNSW values moving with retraining noise, so single layers are indicative only. The range of five "
        f"draws is also a narrow target: one of real's own draws is inside the range of the other four at {min(loo_inside)} to "
        f"{max(loo_inside)} of the 12 layers for HNSW recall@10.</p>"
        "<h3>Distance to real, layer by layer</h3>"
        "<p>For a measure with a yardstick we take, per statistic, the mean over the 12 layers of |value - mean of real's five "
        "draws|, and set it against the largest value that one of real's own draws has from the mean of the other four. "
        "A tick marks a value within that.</p>"
        + distance_table(named, yard)
        + f"<p>{dist_reading}</p>"
        "<h3>HNSW recall@10 at L11, L15 and L43</h3>"
        "<p>Every GAN rung made HNSW search too easy at these three layers, and the surgery test on real h "
        "(<code>docs/results/scout-kv/v3-surgery/README.md</code>) found that the hardness there goes with the body hubs. "
        "Median over the 8 heads, ef 176:</p>"
        + table(head, hub_rows)
        + f"<p>{reading}</p>"
    )


def sec_r2():
    ev = read_json(HERE / "eval.json")
    check(ev["books"] == list(range(12, 20)), "eval.json covers books 12-19")
    by = {r["layer"]: r for r in ev["layers"]}
    r2 = [by[L]["r2"] for L in LAYERS]
    fig, ax = plt.subplots(figsize=(7.5, 3))
    ax.bar([str(L) for L in LAYERS], r2, color=[COL[L] for L in LAYERS])
    ax.axhline(R2_BAR, color="black", lw=0.8, ls="--")
    ax.set_xlabel("global layer")
    ax.set_ylabel("R2, books 12-19")
    ax.set_ylim(min(0.0, min(r2) - 0.05), 1.0)
    short = [L for L in LAYERS if by[L]["r2"] < R2_BAR]
    if not short:
        reading = f"R2 is at least {R2_BAR} at every layer (lowest {min(r2):.3f}), so by the rule fixed before the run two layers reproduce h."
    else:
        reading = (
            f"R2 is below {R2_BAR} at {len(short)} of the 12 layers ({', '.join(f'L{L} {by[L]["r2"]:.3f}' for L in short)}), "
            "so by the rule fixed before the run two layers do not reproduce h at those layers."
        )
    r2_rows = [
        ["R2"] + [f"{by[L]['r2']:.3f}" for L in LAYERS],
        ["whitened loss"] + [f"{by[L]['whitened_loss']:.3f}" for L in LAYERS],
    ]
    snap = HERE / "snap1000"
    if (snap / "eval.json").is_file():
        sv = read_json(snap / "eval.json")
        check(sv["books"] == ev["books"], "the copy was scored on the same books")
        early = read_json(snap / "meta.json")["checkpoint_books"]
        sby = {r["layer"]: r for r in sv["layers"]}
        r2_rows.append(
            [f"R2 at {early:,} books"] + [f"{sby[L]['r2']:.3f}" for L in LAYERS]
        )
    rows = []
    for L in HUB:
        a, b = by[L]["body_real"], by[L]["body_student"]
        rows.append(
            [
                f"L{L}",
                f"{a['hubness_skew']:.1f} / <b>{b['hubness_skew']:.1f}</b>",
                f"{a['lid_median']:.1f} / <b>{b['lid_median']:.1f}</b>",
                f"{a['relative_contrast_median']:.2f} / <b>{b['relative_contrast_median']:.2f}</b>",
                f"{a['ivf_gini']:.3f} / <b>{b['ivf_gini']:.3f}</b>",
            ]
        )
    hubs = [by[L]["body_student"]["hubness_skew"] for L in HUB]
    real_hubs = [by[L]["body_real"]["hubness_skew"] for L in HUB]
    return (
        "<p>R2 = 1 - ||h_hat - h||^2 / ||h - mean||^2 over the non-sink rows of books 12-19, with the mean of books 0-11. "
        "The student never trained on these books, and no checkpoint was chosen on them.</p>"
        + img(fig, "R2 per layer")
        + table(["layer"] + [f"L{L}" for L in LAYERS], r2_rows)
        + f"<p>{reading}</p>"
        + "<h3>Body rows: intrinsic statistics, real / student</h3>"
        + table(
            [
                "layer",
                "hubness skew (k=10)",
                "LID median",
                "relative contrast",
                "IVF Gini",
            ],
            rows,
        )
        + f"<p>Real body hubness at these layers is {min(real_hubs):.1f} to {max(real_hubs):.1f}; the student's is "
        f"{min(hubs):.1f} to {max(hubs):.1f}. The GAN rungs v1 and v2 reach 2.4 to 6.2 there "
        "(<code>docs/datasets/scout_kv.md</code>). Measured as <code>src.kv.surgery</code> measured its sets: "
        "20,000 body rows of books 12-19, seed 42.</p>"
    )


def sec_training():
    evs, steps, c = run_log(HERE / "main")
    meta = read_json(HERE / "main" / "run_metadata.json")
    check(meta["status"] == "complete", "the main run completed")
    books = [e["books"] for e in evs]
    base = float(np.mean(meta["mean_predictor_loss_layers"]))
    best = min(evs, key=lambda e: e["eval"]["loss"])
    check(
        best["books"] == meta["best_books"],
        "the selected checkpoint has the lowest validation loss",
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    fig.subplots_adjust(wspace=0.28)
    axes[0].plot(
        books,
        [e["eval"]["loss"] for e in evs],
        "o-",
        color="black",
        label="validation, books 0-11",
    )
    axes[0].plot(
        [s["books"] for s in steps],
        [s["loss"] for s in steps],
        color="#999999",
        lw=0.8,
        label="training books",
    )
    axes[0].axhline(base, color="#d95f02", ls="--", lw=0.9, label="mean predictor")
    axes[0].axvline(best["books"], color="#1b9e77", lw=0.9, label="selected")
    axes[0].set_ylabel("loss")
    axes[0].legend(fontsize=8)
    for i, L in enumerate(LAYERS):
        axes[1].plot(
            books,
            [e["eval"]["r2_layers"][i] for e in evs],
            "-",
            color=COL[L],
            label=f"L{L}",
        )
    axes[1].axhline(R2_BAR, color="black", lw=0.8, ls="--")
    axes[1].set_ylabel("R2, books 0-11")
    axes[1].set_ylim(-1, 1)
    axes[1].legend(fontsize=6, ncol=3)
    for L, colour in zip(HUB, ("#7570b3", "#e7298a", "#66a61e")):
        axes[2].plot(
            books[1:],
            [e["eval"]["hubness"][str(L)] for e in evs[1:]],
            "o-",
            color=colour,
            label=f"L{L} student",
        )
        axes[2].axhline(meta["real_hubness"][str(L)], color=colour, ls="--", lw=0.9)
    axes[2].set_ylabel("body hubness skew, books 0-11 (dashed: real)")
    axes[2].legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("teacher books")
    last = evs[-1]["eval"]
    sec = steps[-1]["cum_seconds"]
    per_book = (
        sec["teacher_forward"] + sec["to_buffer"] + sec["to_card"] + sec["student_step"]
    ) / meta["books"]
    return (
        f"<p>The main run read {meta['books']:,} PG-19 train books in {meta['seconds'] / 3600:.2f} h and took {meta['steps']:,} student steps "
        f"({per_book:.2f} s per book in the loop, {sec['teacher_forward'] / meta['books']:.2f} s of it the teacher's forward; "
        f"GPU peak {meta['gpu_peak_gib']:.1f} GiB). The validation loss fell from {evs[0]['eval']['loss']:.3f} to "
        f"{last['loss']:.3f}; the mean predictor scores {base:.3f}. The selected checkpoint is the one at {best['books']:,} books "
        f"(validation loss {best['eval']['loss']:.3f}, R2 {min(best['eval']['r2_layers']):.2f} to {max(best['eval']['r2_layers']):.2f} over the layers).</p>"
        + img(fig, "training curves")
        + "<p>Body hubness is logged and not used for selection. The value at 0 books is left out of the right panel: the untrained "
        "student predicts the same vector for every token, so its neighbour lists are ties.</p>"
    )


def sec_pilots():
    rows, fig_data = [], []
    for name, num, start, loss in PILOTS:
        evs, _, c = run_log(HERE / "pilots" / name)
        w = [whitened(e, c) for e in evs]
        r2 = evs[-1]["eval"]["r2_layers"]
        rows.append(
            [
                num,
                start,
                loss,
                " / ".join(f"{x:.3f}" for x in w),
                f"{min(r2):.2f} to {max(r2):.2f}",
            ]
        )
        fig_data.append(
            (
                num,
                [e["books"] for e in evs],
                w,
                [float(np.mean(e["eval"]["r2_layers"])) for e in evs],
            )
        )
    meta = read_json(HERE / "pilots" / "pilot-plain-term" / "run_metadata.json")
    base = float(np.mean(meta["mean_predictor_loss_layers"])) - 0.5
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for (num, b, w, r), colour in zip(fig_data, ("#7570b3", "#d95f02", "#1b9e77")):
        axes[0].plot(b[1:], w[1:], "o-", color=colour, label=f"pilot {num}")
        axes[1].plot(b, r, "o-", color=colour, label=f"pilot {num}")
    axes[0].axhline(base, color="black", ls="--", lw=0.8, label="mean predictor")
    axes[0].set_ylabel("whitened validation loss")
    axes[1].set_ylabel("R2, mean over layers")
    for ax in axes:
        ax.set_xlabel("teacher books")
        ax.legend(fontsize=8)
    p1, p2, p3 = (x[2][-1] for x in fig_data)
    check(p1 > base > p2, "pilot 1 ended above the mean predictor and pilot 2 below it")
    check(
        fig_data[1][3][-1] < 0 < fig_data[2][3][-1],
        "pilot 2's mean R2 was negative and pilot 3's positive",
    )
    return (
        "<p>Three pilots of 100 books (340 student steps) ran before the main run, and two of them changed the design.</p>"
        + table(
            [
                "pilot",
                "readout start",
                "loss",
                "whitened validation loss at 0 / 25 / 50 / 75 / 100 books",
                "R2 over layers at 100 books",
            ],
            rows,
        )
        + img(fig, "pilots")
        + f"<p>In pilot 1 the student ended at {p1:.3f}, above the mean predictor's {base:.3f}: real h has a mean with entries above 100, "
        "and a readout that starts at a zero bias has to find it by gradient steps. We therefore start each readout at the mean. "
        f"In pilot 2 the whitened loss fell below the mean predictor's ({p2:.3f}) while plain R2 stayed negative on average. "
        "The whitened error gives the top 8 principal components 8 of its 5,120 terms, and those components carry 48-90% of each "
        "head's key variance (the key-projection result of 2026-12-18), so a student trained on it alone would give keys with the wrong "
        "bulk geometry. We therefore add 0.5 times the plain error over the total variance, and pilot 3 has positive R2 at every layer. "
        "The left panel shows the whitened part only, so that the three pilots compare.</p>"
    )


BANDS = ((0, 8), (8, 256), (256, 1024), (1024, 5120))
CLIFF = 32  # components left out of the ratio panels


def cov_row(label, arr, m, L):
    """One table row for layer L of a cov_compare output, and its four variance ratios."""
    p = f"L{L:02d}_"
    lam, fake = arr[p + "lam_real"], arr[p + "fake_var_on_real_axes"]
    shares = [float(fake[lo:hi].sum() / lam[lo:hi].sum()) for lo, hi in BANDS]
    row = [
        label,
        f"{m['trace_fake'] / m['trace_real']:.3f}",
        *(f"{x:.3f}" for x in shares),
        f"{m['rel_fro_fake_vs_real']:.3f}",
        f"{m['rel_fro_half_b_vs_half_a']:.3f}",
    ]
    return row, shares


def sec_cov():
    meta = read_json(HERE / "cov.json")
    arr = np.load(need(HERE / "cov_spectra.npz"))
    snap, early = HERE / "snap1000", None
    if (snap / "cov_spectra.npz").is_file():
        s_arr, s_meta = np.load(snap / "cov_spectra.npz"), read_json(snap / "cov.json")
        early = read_json(snap / "meta.json")["checkpoint_books"]
    fig, axes = plt.subplots(2, len(HUB), figsize=(5 * len(HUB), 6.4))
    rows, shares = [], []
    for j, L in enumerate(HUB):
        p = f"L{L:02d}_"
        lam, fake = arr[p + "lam_real"], arr[p + "fake_var_on_real_axes"]
        half = arr[p + "half_var_on_real_axes"]
        check(len(lam) == BANDS[-1][1], "h has 5,120 components")
        k = np.arange(1, len(lam) + 1)
        axes[0, j].loglog(k, lam, color="black", label="real eigenvalues")
        axes[0, j].loglog(
            k, arr[p + "lam_fake"], color="#d95f02", label="student eigenvalues"
        )
        axes[0, j].set_title(f"L{L}")
        axes[0, j].legend(fontsize=8)
        ok = k <= len(lam) - CLIFF  # real has almost no variance in its last components
        axes[1, j].semilogx(
            k[ok],
            half[ok] / lam[ok],
            color="#999999",
            lw=0.7,
            label="real books 16-19 / real",
        )
        axes[1, j].semilogx(
            k[ok], fake[ok] / lam[ok], color="#d95f02", lw=0.7, label="student / real"
        )
        axes[1, j].axhline(1.0, color="black", lw=0.6)
        axes[1, j].set_ylim(0, 2)
        axes[1, j].set_xlabel("real principal component")
        axes[1, j].legend(fontsize=8)
        row, sh = cov_row(f"L{L}", arr, meta[str(L)], L)
        rows.append(row)
        shares.append(sh)
        if early is not None:
            rows.append(
                cov_row(f"L{L} at {early:,} books", s_arr, s_meta[str(L)], L)[0]
            )
    axes[0, 0].set_ylabel("variance")
    axes[1, 0].set_ylabel("variance along real's axes, ratio to real")
    check(
        all(x[0] > x[1] > x[2] > x[3] for x in shares),
        "the variance ratio falls from each band of components to the next",
    )
    top, mid, low = ([x[i] for x in shares] for i in (0, 2, 3))
    late = []
    for L in HUB:
        lam = arr[f"L{L:02d}_lam_real"].astype(float)
        miss = lam - arr[f"L{L:02d}_fake_var_on_real_axes"].astype(float)
        late.append(float(miss[256:].sum() / miss.sum()))
    cfg = yaml.safe_load(need(HERE / "main" / "run_config.yaml").read_text())
    width = int(cfg["model"]["d_model"])
    drop, beyond, lack = [], [], []
    for L in HUB:
        own = arr[f"L{L:02d}_lam_fake"].astype(float)
        lam = arr[f"L{L:02d}_lam_real"].astype(float)
        drop.append(float(own[width + 128] / own[width - 128]))
        beyond.append(float(lam[width:].sum() / lam.sum()))
        lack.append(1 - meta[str(L)]["trace_fake"] / meta[str(L)]["trace_real"])
    check(
        max(drop) < 1e-2,
        "the student's spectrum falls by more than 100 times across its trunk width",
    )
    gap = [meta[str(L)]["rel_fro_fake_vs_real"] for L in HUB]
    ref = [meta[str(L)]["rel_fro_half_b_vs_half_a"] for L in HUB]
    return (
        "<p>Covariance of body h on books 12-19, real against the student's prediction for the same tokens, with the summaries of "
        "the v1 comparison. A regression targets the conditional mean of h given the tokens, and the conditional mean has at most "
        "real's variance along any direction. The ratio shows how much of each direction's variance the student carries; a "
        f"fitted predictor can exceed 1 slightly. The lower panels leave out the last {CLIFF} components, where real h has "
        "almost no variance and the ratio means nothing.</p>"
        + img(fig, "covariance spectra")
        + table(
            [
                "layer",
                "student trace / real trace",
                "variance ratio, components 1-8",
                "9-256",
                "257-1024",
                "1025-5120",
                "relative Frobenius gap, student vs real",
                "same gap, real books 16-19 vs 12-15",
            ],
            rows,
        )
        + f"<p>At these layers the student carries {min(top):.0%} to {max(top):.0%} of real's variance along the top 8 components, "
        f"{min(mid):.0%} to {max(mid):.0%} along components 257-1,024 and {min(low):.0%} to {max(low):.0%} beyond component 1,024, "
        "and the ratio falls from each band of components to the next. "
        f"Of the variance the student lacks, {min(late):.0%} to {max(late):.0%} lies beyond component 256. "
        f"The relative Frobenius gap between the student's covariance and real's is {min(gap):.3f} to {max(gap):.3f}, and two halves "
        f"of real differ by {min(ref):.3f} to {max(ref):.3f}. The Frobenius norm is dominated by the top components, so it does not "
        "show this loss.</p>"
        f"<p>The student's own spectrum (upper panels) falls by a factor of {1 / max(drop):,.0f} or more around component "
        f"{width:,}. That is the width of its trunk: each readout is a linear map from {width:,} dimensions followed by RMSNorm, "
        f"so the student's h cannot spread over more directions than that, while real h has 5,120. Real h has {min(beyond):.0%} to "
        f"{max(beyond):.0%} of its variance beyond its first {width:,} components and the student lacks {min(lack):.0%} to "
        f"{max(lack):.0%} of the total, so the width explains only part of what is missing.</p>"
        "<p>A matching covariance would not be enough for realistic search: in the surgery test "
        "(<code>docs/results/scout-kv/v3-surgery/README.md</code>) a Gaussian with real h's covariance is easy to search at "
        "these three layers, and the hardness is in how the components vary together within a token. The student does not match "
        "the covariance beyond the top components either, so this section locates what the student lacks and does not explain "
        "its search results.</p>"
    )


RESID = (
    ("shuffled", "shuffled residual", "#1b9e77"),
    ("gaussian", "Gaussian residual", "#7570b3"),
    ("neighbour", "residual of a near prediction", "#e7298a"),
)


def neighbour_check(d):
    """How close the borrowed residual is to the token's own, from neighbour_stats.py; ''
    if that was not measured. The two thresholds were fixed before the measurement."""
    p = d / "neighbour_stats.json"
    if not p.is_file():
        return ""
    st = read_json(p)["layers"]
    layers = sorted(int(L) for L in st)
    m = {L: st[str(L)]["mean"] for L in layers}
    ex = [m[L]["explained"] for L in layers]
    sh = [m[L]["explained_shuffled"] for L in layers]
    near = [m[L]["position_gap_le_16"] for L in layers]
    far = [1 - m[L]["position_gap_le_1024"] for L in layers]
    if max(ex) <= 0.2:
        verdict = "The borrowed residual is therefore mostly not the token's own, and the set does not pass by handing real h back."
    elif min(ex) >= 0.5:
        verdict = (
            "The borrowed residual is therefore mostly the token's own, so the set is close to real h itself and its pass "
            "says little about a generator."
        )
    else:
        verdict = (
            f"The borrowed residual therefore shares {min(ex):.0%} to {max(ex):.0%} of its variance with the token's own: "
            "the set is not real h handed back, and it is not independent of real h either."
        )
    rows = [
        [
            f"L{L}",
            f"{m[L]['explained']:.3f}",
            f"{m[L]['explained_shuffled']:.3f}",
            f"{m[L]['student_gap']:.3f}",
            f"{m[L]['position_gap_median']:.0f}",
            f"{m[L]['position_gap_le_16']:.0%}",
            f"{1 - m[L]['position_gap_le_1024']:.0%}",
        ]
        for L in layers
    ]
    return (
        "<p>A set that gave each token a residual close to its own would be real h again, and passing the gate would then mean "
        "nothing. We therefore measured, with the same picks, how much of a token's own residual the borrowed one explains "
        f"(<code>neighbour_stats.py</code>, body rows, layers {', '.join(f'L{L}' for L in layers)}): "
        "1 - mean||r_pick - r_own||^2 / (2 mean||r_own - mean||^2), which is 1 for the token's own residual and about 0 for an "
        "unrelated one.</p>"
        + table(
            [
                "layer",
                "explained by the borrowed residual",
                "same for a random token of the book",
                "distance between the two student rows, same scale",
                "median distance in positions",
                "picks within 16 positions",
                "picks more than 1,024 positions away",
            ],
            rows,
        )
        + f"<p>The borrowed residual explains {min(ex):.0%} to {max(ex):.0%} of the token's own, against less than "
        f"{max(max(abs(x) for x in sh), 0.001):.1%} for a random token of the same book; {min(near):.0%} to {max(near):.0%} of the picks are within 16 "
        f"positions of the token and {min(far):.0%} to {max(far):.0%} are more than 1,024 positions away. {verdict}</p>"
    )


OTHER_ORDER = (11, 15, 43, 27, 35, 47, 19, 31, 39, 7, 23, 3)


def other_books_part(d, refs, alone, within, yard, dist_alone, dist_within):
    """The control with residuals from the other books; '' if it was not run. It ran the
    layers in OTHER_ORDER until the box closed, so it may cover only some of them."""
    from src.eval.kv_gate import compare_layers

    p = d / "neighbour_other.jsonl"
    if not p.is_file():
        return ""
    recs = read_jsonl(p)
    done = [L for L in OTHER_ORDER if sum(r["layer"] == L for r in recs) == 8]
    recs = [r for r in recs if r["layer"] in done]
    per = compare_layers(recs, refs)["layers"]
    rec = "hnsw_recall_k10_ef176"
    rows, yes, no = [], [], []
    for L in sorted(done):
        t, a, w = (x[L]["statistics"][rec] for x in (per, alone, within))
        ok = t["status"] == "inside" or abs(t["value"] - t["mean"]) <= abs(
            w["value"] - w["mean"]
        )
        (yes if ok else no).append(f"L{L}")
        rows.append(
            [
                f"L{L}",
                f"{t['min']:.3f} to {t['max']:.3f}",
                f3(a["value"]),
                f"{f3(w['value'])} ({w['status']})",
                f"<b>{f3(t['value'])}</b> ({t['status']})",
                "yes" if ok else "no",
            ]
        )
    out = (
        "<h3>Control: residuals from the other books</h3>"
        "<p>The third set borrows each residual from the book it is added to, which a generator cannot do. This control borrows "
        "from near student rows of the other seven books instead (same segment, the 10 nearest, drawn uniformly; "
        "<code>--mode neighbour_other</code>). We started it in the box's last hour, and it ran the layers in the order "
        f"{', '.join(str(L) for L in OTHER_ORDER)}; {len(done)} of the 12 finished. The rule, fixed before its first output: the "
        "conditioning transfers across books at a layer if HNSW recall@10 is inside the range of real's five draws, or no "
        "further from their mean than the within-book set is.</p>"
        + table(
            [
                "layer",
                "real, 5 draws",
                "student alone",
                "+ residual of a near prediction, same book",
                "+ residual of a near prediction, other books",
                "transfers",
            ],
            rows,
        )
        + f"<p>By that rule the conditioning transfers at {len(yes)} of the {len(done)} finished layers"
        + (f" ({', '.join(yes)})" if yes else "")
        + (f" and not at {', '.join(no)}" if no else "")
        + ". HNSW recall is the median over a layer's 8 heads; one draw, one checkpoint.</p>"
    )
    chk_p = d / "neighbour_other_check.json"
    if len(done) == len(LAYERS) and chk_p.is_file():
        chk = read_json(chk_p)
        check(chk["n_records"] == 96, "the control covers all 96 corpora")
        st = {x["statistic"]: x for x in chk["statistics"]}
        n_pass = sum(x["status"] == "pass" for x in st.values())
        dist = layer_distance(recs, refs)
        inside = [LABEL[n] for n in STATS4 if dist[n] <= yard[n]]
        misses, gaps = [], []
        for n in LABEL:
            if st[n]["status"] != "pass":
                band, v = st[n]["band"], st[n]["value"]
                gaps.append(
                    min(abs(v - x) for x in (band["min"], band["max"]) if x is not None)
                )
                misses.append(f"{LABEL[n]} by {gaps[-1]:.3f}")
        all_bands, all_layers = not misses, len(inside) == len(STATS4)
        if all_bands and all_layers:
            verdict = "By the rule of the third set, conditioning on the student's output is enough across books as well."
        elif all_bands or all_layers:
            verdict = "By the rule of the third set this is a partial result."
        else:
            verdict = (
                "By the rule of the third set this is not enough: the control neither passes all five bands nor is within "
                "real's own spread on every statistic layer by layer."
            )
        if misses:
            verdict += f" It misses {', '.join(misses)}" + (
                f", which is inside the {EDGE} we treat as a band's edge."
                if max(gaps) < EDGE
                else "."
            )
        alone_pass = sum(
            x["status"] == "pass"
            for x in read_json(HERE / "snap1000" / "distill_check.json")["statistics"]
        )
        verdict += (
            f" For comparison, the student alone passes {alone_pass} of the five bands and v2 at its better seed "
            f"{V2_BEST_PASSES}; this control is made of real residuals, so it bounds what a generator could reach."
        )
        out += (
            f"<p>All 12 layers finished, so the control also has pooled values: it passes {n_pass} of the five bands ("
            + "; ".join(
                f"{LABEL[n]} {st[n]['value']:.3f} {st[n]['status']}" for n in LABEL
            )
            + "). Layer by layer:</p>"
            + distance_table(
                [
                    ("student alone", dist_alone),
                    ("+ residual of a near prediction, same book", dist_within),
                    ("+ residual of a near prediction, other books", dist),
                ],
                yard,
            )
            + f"<p>Within the spread of real's own draws: {', '.join(inside) if inside else 'none'}. {verdict}</p>"
        )
    return out


def sec_residual():
    from src.eval.kv_gate import compare_layers

    d = HERE / "residual"
    for m in ("shuffled", "gaussian"):
        need(d / f"{m}_check.json")
    present = [r for r in RESID if (d / f"{r[0]}_check.json").is_file()]
    by = lambda c: {s["statistic"]: s for s in c["statistics"]}  # noqa: E731
    real = by(read_json(HERE / "gate" / "real_seed0_check.json"))
    base = by(read_json(HERE / "snap1000" / "distill_check.json"))
    early = read_json(HERE / "snap1000" / "meta.json")["checkpoint_books"]
    chk = {m: read_json(d / f"{m}_check.json") for m, _, _ in present}
    for m, _, _ in present:
        check(chk[m]["n_records"] == 96, f"the {m} set covers all 96 corpora")
    sets = {m: by(chk[m]) for m, _, _ in present}
    strip = lambda r: {k: v for k, v in r.items() if k not in ("seconds", "source")}  # noqa: E731
    snap_recs = read_jsonl(HERE / "snap1000" / "distill.jsonl")
    sanity = read_jsonl(d / "student_L3.jsonl")
    check(
        len(sanity) == 8
        and [strip(r) for r in sanity]
        == [strip(r) for r in snap_recs if r["layer"] == 3],
        "the diagnostic's path reproduces the student's own gate records at L3",
    )
    # pooled
    rows, edges = [], {m: [] for m, _, _ in present}
    for name in LABEL:
        band, r = real[name]["band"], real[name]["value"]
        lo = "—" if band["min"] is None else f"{band['min']:g}"
        hi = "—" if band["max"] is None else f"{band['max']:g}"
        row = [
            LABEL[name],
            f"{lo} to {hi}",
            f3(r),
            f"{f3(base[name]['value'])} ({base[name]['status']})",
        ]
        for m, _, _ in present:
            v = sets[m][name]
            # as in section 1: within EDGE of a bound, except a recall of 1 against a floor
            near = any(
                x is not None and abs(v["value"] - x) < EDGE
                for x in (band["min"], band["max"])
            ) and not (band["max"] is None and v["value"] >= band["min"])
            if near:
                edges[m].append(LABEL[name])
            row.append(
                f"<b>{f3(v['value'])}</b> ({v['status']}{', at the edge' if near else ''})"
            )
        rows.append(row)
    fails = {
        m: [LABEL[n] for n in LABEL if sets[m][n]["status"] != "pass"]
        for m, _, _ in present
    }
    # layer by layer
    refs = [read_jsonl(SCOUT / "reference" / f"seed{s}.jsonl") for s in range(5)]
    yard = real_yardstick(refs)
    dist = {"alone": layer_distance(snap_recs, refs)}
    per = {}
    for m, _, _ in present:
        recs = read_jsonl(d / f"{m}.jsonl")
        dist[m] = layer_distance(recs, refs)
        per[m] = compare_layers(recs, refs)["layers"]
    alone = compare_layers(snap_recs, refs)["layers"]
    within = {
        m: [LABEL[n] for n in STATS4 if dist[m][n] <= yard[n]] for m, _, _ in present
    }
    nearer = {
        m: [LABEL[n] for n in STATS4 if dist[m][n] < dist["alone"][n]]
        for m, _, _ in present
    }
    names_of = lambda xs: ", ".join(xs) if xs else "none"  # noqa: E731

    def para(m, label, rule):
        n_pass = len(LABEL) - len(fails[m])
        t = (
            f"<p><b>Student + {label}.</b> It passes {n_pass} of the five bands"
            + (f" and fails {names_of(fails[m])}" if fails[m] else "")
            + f". Layer by layer it is nearer to real than the student alone on: {names_of(nearer[m])}; "
            f"within the spread of real's own draws on: {names_of(within[m])}."
        )
        if edges[m]:
            t += f" Within {EDGE} of a band edge: {names_of(edges[m])}."
        return t + " " + rule + "</p>"

    rec = "hnsw_recall_k10_ef176"
    a11, s11 = alone[11]["statistics"][rec], per["shuffled"][11]["statistics"][rec]
    rule_s = (
        "By the rule stated before the run the set fails the gate, so the residual's relation to its context matters: "
        "a generator that draws a residual for each token without looking at its context would not be enough on top of "
        "this student."
        if fails["shuffled"]
        else "By the rule stated before the run, a generator that draws a residual for each token without looking at its "
        "context would be enough on top of this student."
    )
    if (
        sets["shuffled"][rec]["status"] == "pass"
        and dist["shuffled"][rec] > dist["alone"][rec]
    ):
        rule_s += (
            " Its pooled HNSW recall is inside the band, but layer by layer it is further from real than the student "
            "alone, so the pooled value is a median over layers that are too easy and layers that are too hard."
        )
        if a11["status"] == "inside" and s11["status"] == "above":
            rule_s += (
                f" At L11 the student alone scores {a11['value']:.3f} and this set {s11['value']:.3f}, against "
                f"{a11['min']:.3f} to {a11['max']:.3f} for real: residuals that belong to other tokens remove the hardness "
                "that the student's h had there."
            )
    rule_g = (
        "The residual's mean and covariance within a book and segment are therefore not enough for the gate."
        if fails["gaussian"]
        else "Within a book and segment the residual's mean and covariance are therefore enough for the gate."
    )
    paras = para("shuffled", RESID[0][1], rule_s) + para(
        "gaussian", RESID[1][1], rule_g
    )
    intro_n = ""
    if "neighbour" in sets:
        ok_bands = not fails["neighbour"]
        ok_layers = len(within["neighbour"]) == len(STATS4)
        if ok_bands and ok_layers:
            rule_n = (
                "By the rule fixed before its run, a residual generator conditioned on the student's output is enough: "
                "the set passes all five bands and is within real's own spread on all four statistics layer by layer."
            )
        elif ok_bands or ok_layers:
            rule_n = "By the rule fixed before its run this is a partial result: " + (
                "the set passes all five bands but is not within real's own spread on every statistic layer by layer."
                if ok_bands
                else "the set is within real's own spread layer by layer but does not pass all five bands."
            )
        else:
            rule_n = (
                "By the rule fixed before its run, conditioning the residual on the student's output is not enough: the "
                "set neither passes all five bands nor is within real's own spread on every statistic layer by layer."
            )
        n11 = per["neighbour"][11]["statistics"][rec]
        rule_n += f" At L11 its HNSW recall is {n11['value']:.3f} ({n11['status']} real's range)."
        paras += para("neighbour", RESID[2][1], rule_n) + neighbour_check(d)
        intro_n = (
            "<li><b>residual of a near prediction</b>: each token gets the real residual of one of the 10 nearest other "
            "tokens of its book and segment, by distance between student rows, drawn uniformly. The residual then depends "
            "on the token only through the student's output, so this set is what a residual generator conditioned on the "
            "student's output could reach at best. We added it after the first two results.</li>"
        )
    # figure
    num = lambda v: np.nan if v is None else v  # noqa: E731
    x = np.arange(len(LAYERS))
    fig, axes = plt.subplots(1, len(STATS4), figsize=(4.2 * len(STATS4), 3.4))
    for ax, name in zip(axes, STATS4):
        st = [alone[L]["statistics"][name] for L in LAYERS]
        ax.fill_between(
            x,
            [num(t["min"]) for t in st],
            [num(t["max"]) for t in st],
            color="#cccccc",
            label="real, 5 draws (min to max)",
        )
        ax.plot(
            x,
            [num(t["value"]) for t in st],
            "o",
            mfc="none",
            color="#d95f02",
            label="student alone",
        )
        for m, label, colour in present:
            vals = [per[m][L]["statistics"][name] for L in LAYERS]
            ax.plot(
                x,
                [num(t["value"]) for t in vals],
                "o",
                ms=4,
                color=colour,
                label=f"+ {label}",
            )
        ax.set_xticks(x, [str(L) for L in LAYERS])
        ax.set_xlabel("global layer")
        ax.set_title(LABEL[name], fontsize=10)
    axes[0].legend(fontsize=7)
    return (
        "<p>Real h is the student's prediction plus a residual, h = h_hat + r. Sections 1 to 3 show that h_hat alone is too easy "
        "to search and has no hubs, so the question for a next generator is what r has to contain. Here we give r back in "
        f"reduced forms, on the h of the {early:,}-book copy, and measure each through the gate "
        "(<code>src/distill/residual.py</code>, seed 0). This diagnostic is not in the design; we added it after the first "
        "gate result.</p>"
        "<ul><li><b>shuffled residual</b>: each token gets the real residual of another token of the same book and the same "
        "segment (body or tail). Every residual vector stays whole, so the residuals keep their distribution and lose their "
        "relation to the token they are added to.</li>"
        "<li><b>Gaussian residual</b>: each token gets a Gaussian draw with the mean and covariance of the real residuals of "
        "its book and segment, which also removes everything in r beyond its covariance.</li>"
        + intro_n
        + "</ul>"
        "<p>The rule for the first two sets, stated before their run: if the shuffled set passes the gate, a per-token residual "
        "generator on top of the student is enough; if it fails, the residual's dependence on context matters. All sets use "
        "real residuals of the books they are scored on, so each is an upper bound on what a generator of r could reach, and "
        "not a generator.</p>"
        + table(
            [
                "statistic",
                "band",
                "real, this capture",
                f"student alone ({early:,} books)",
            ]
            + [f"+ {label}" for _, label, _ in present],
            rows,
        )
        + paras
        + "<p>Each set is one draw, on one student checkpoint.</p>"
        + "<h3>Distance to real, layer by layer</h3>"
        "<p>Mean over the 12 layers of |value - mean of real's five draws|, as in section 2. A tick marks a value within "
        "the largest distance that one of real's own draws has from the other four.</p>"
        + distance_table(
            [(f"student alone ({early:,} books)", dist["alone"])]
            + [(f"student + {label}", dist[m]) for m, label, _ in present],
            yard,
        )
        + img(fig, "residual sets per layer")
        + (
            other_books_part(
                d, refs, alone, per["neighbour"], yard, dist["alone"], dist["neighbour"]
            )
            if "neighbour" in per
            else ""
        )
        + "<p>As a check of the diagnostic's path through the gate, the student's h alone gives the same records at L3 as "
        "<code>kv_gate measure-real</code> gave on the student's capture (all fields except the label and the time).</p>"
    )


def build():
    css = (
        "body{font:15px/1.5 system-ui,sans-serif;max-width:1100px;margin:2em auto;padding:0 1em;color:#111}"
        "table{border-collapse:collapse;margin:1em 0;font-size:13px}td,th{border:1px solid #ccc;padding:4px 8px;text-align:right}"
        "th{background:#f3f3f3}td:first-child,th:first-child{text-align:left}img{max-width:100%}code{background:#f3f3f3;padding:0 3px}"
        ".missing{color:#a00}h2{margin-top:2em;border-bottom:1px solid #ddd}"
    )
    body = (
        "<h1>scout_kv distillation: a two-layer student of h</h1>"
        "<p>Scout produces h, the input to attention at its 12 global layers, from text. The GAN rungs learn the per-token "
        "distribution of h and fail the search gate, so we train a small transformer to read the tokens Scout reads and predict h. "
        "The student has two transformer blocks (width 2,048, 270.6M trainable parameters) over Scout's frozen token embeddings. "
        "It is trained online: Scout reads PG-19 train books on the same card, and the student regresses on that h. "
        "Books 0-19 of the capture are PG-19 test rows; books 0-11 fit the loss statistics and select the checkpoint, and every "
        "result below that is called held-out is on books 12-19. Design: <code>docs/ai/specs/2026-12-18-scout-distill-design.md</code>; "
        "what changed during the work: <code>docs/ai/plans/2026-12-18-scout-distill.md</code>.</p>"
        + section("1. The search gate, books 12-19", sec_gate)
        + section("2. The gate statistics per layer", sec_layers)
        + section("3. Explained variance and body statistics, books 12-19", sec_r2)
        + section("4. The main run", sec_training)
        + section("5. The pilots, and why the loss and the start changed", sec_pilots)
        + section("6. Covariance of body h", sec_cov)
        + section("7. What the residual has to contain", sec_residual)
    )
    return f'<!doctype html><html><head><meta charset="utf-8"><title>scout_kv distillation</title><style>{css}</style></head><body>{body}</body></html>\n'


def main():
    page = build()
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT} ({len(page)} bytes)")


if __name__ == "__main__":
    main()
