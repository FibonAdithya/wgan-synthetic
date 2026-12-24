"""Tests for src.eval.ranking_transfer: gate statistics against index cost."""

from __future__ import annotations

import json
import math

import pytest

from src.eval.index_cost import COST_NAMES
from src.eval.ranking_transfer import (
    ABLATION_SUBSETS,
    STATS,
    analyse,
    d_cost,
    d_gate,
    group_of,
    is_real_draw,
    main,
    rank_key,
    tau_ablation,
)

BANDS = {s: (0.0, 2.0) for s in STATS}


def _stats(lid, rc=1.0, hub=1.0, gini=1.0):
    return dict(zip(STATS, (lid, rc, hub, gini)))


def _costs(value):
    """The same cost on every metric, or a per-metric dict."""
    if isinstance(value, dict):
        return {c: value.get(c, 1.0) for c in COST_NAMES}
    return {c: value for c in COST_NAMES}


def write_family(d, rows, real_stats=None, real_verdict="pass", extra_costs=()):
    """rows: (label, stats, verdict, costs). Writes summary.json, gate/*.json, costs.jsonl."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "gate").mkdir(exist_ok=True)
    real_stats = real_stats or _stats(1.0)
    summary = [{"name": "real", **real_stats}]
    summary += [{"name": label, **st} for label, st, _, _ in rows]
    (d / "summary.json").write_text(json.dumps({"stats": summary}))

    def verdict(label, st, v):
        return {
            "verdict": v,
            "stats_name": label,
            "statistics": [
                {
                    "statistic": s,
                    "value": st[s],
                    "band": {"min": BANDS[s][0], "max": BANDS[s][1]},
                    "status": "pass",
                }
                for s in STATS
            ],
        }

    (d / "gate" / "real.json").write_text(
        json.dumps(verdict("real", real_stats, real_verdict))
    )
    lines = []
    for label, st, v, costs in rows:
        (d / "gate" / f"{label}.json").write_text(json.dumps(verdict(label, st, v)))
        if costs is not None:
            cs = _costs(costs)
            lines.append(
                json.dumps(
                    {
                        "label": label,
                        "costs": cs,
                        "reached": {c: cs[c] is not None for c in COST_NAMES},
                    }
                )
            )
    for label, cost in extra_costs:
        lines.append(json.dumps({"label": label, "costs": _costs(cost), "reached": {}}))
    (d / "costs.jsonl").write_text("\n".join(lines) + "\n")
    return d


def test_labels_and_groups():
    assert is_real_draw("real_d3") and not is_real_draw("real")
    assert not is_real_draw("v0_s42")
    assert group_of("real_d0") == "real"
    assert group_of("v0r_step30k") == "v0r"
    assert group_of("mppca_c64_r8_s0") == "mppca"
    assert group_of("gaussian") == "gaussian"


def test_rank_key():
    assert rank_key(None) == math.inf and rank_key(2.5) == 2.5
    assert rank_key(0.0) == 0.0  # a zero cost is a value, not "unreached"


def test_d_gate_hand_computed():
    bands = {s: (0.0, 2.0) for s in STATS}
    mean = {s: 1.0 for s in STATS}
    st = {
        "lid_median": 2.0,
        "relative_contrast_median": 0.5,
        "hubness_skew": 1.0,
        "ivf_gini": 1.0,
    }
    # 1.0/2.0 + 0.5/2.0: catches half-width scaling and a missing abs
    assert d_gate(st, mean, bands) == pytest.approx(0.5 + 0.25)


def test_d_cost_symmetric_in_log_and_inf_when_unreached():
    assert d_cost(2.0, 1.0) == pytest.approx(d_cost(0.5, 1.0))
    assert d_cost(2.0, 1.0) == pytest.approx(math.log(2))
    assert d_cost(None, 1.0) == math.inf


def _tau_family(tmp_path, reverse):
    # Real draws at LID 1.0, cost 1.0. Synthetic LIDs 1.2..1.8, so d_gate = 0.1..0.4,
    # with costs above the real mean so |log(c / mean)| keeps the order of c.
    rows = [
        ("real_d0", _stats(1.0), "pass", 1.0),
        ("real_d1", _stats(1.0), "pass", 1.0),
    ]
    costs = [2.0, 3.0, 4.0, 5.0]
    if reverse:
        costs = costs[::-1]
    for i, (lid, c) in enumerate(zip((1.2, 1.4, 1.6, 1.8), costs)):
        rows.append((f"v{i}_s0", _stats(lid), "pass", c))
    return write_family(tmp_path / ("rev" if reverse else "fwd"), rows)


def test_tau_is_one_on_matching_order_and_minus_one_reversed(tmp_path):
    fwd = analyse(_tau_family(tmp_path, reverse=False))
    rev = analyse(_tau_family(tmp_path, reverse=True))
    for c in COST_NAMES:
        assert fwd["tau"][c]["tau"] == pytest.approx(1.0)
        assert rev["tau"][c]["tau"] == pytest.approx(-1.0)
        assert fwd["tau"][c]["n"] == 4 and fwd["tau"][c]["unreached"] == 0


def test_unreached_ranks_last_in_spearman_and_tau(tmp_path):
    # Real draws: low LID, low cost, rising together. Synthetic costs rise with LID,
    # and the largest LID never reaches hnsw_ndis@0.95.
    rows = [
        ("real_d0", _stats(0.9), "pass", 1.0),
        ("real_d1", _stats(1.1), "pass", 1.2),
        ("v0_s0", _stats(1.3), "pass", 2.0),
        ("v0_s1", _stats(1.5), "pass", 3.0),
        ("v0_s2", _stats(1.7), "fail", {c: 4.0 for c in COST_NAMES}),
        (
            "v1_s0",
            _stats(1.9),
            "fail",
            {**{c: 5.0 for c in COST_NAMES}, "hnsw_ndis@0.95": None},
        ),
    ]
    a = analyse(write_family(tmp_path / "f", rows))
    assert a["spearman"]["lid_median"]["hnsw_ndis@0.95"] == pytest.approx(1.0)
    t = a["tau"]["hnsw_ndis@0.95"]
    assert t["unreached"] == 1 and t["n"] == 4
    assert t["tau"] == pytest.approx(1.0)
    corpus = {c["label"]: c for c in a["corpora"]}["v1_s0"]
    assert corpus["d_cost"]["hnsw_ndis@0.95"] is None  # JSON-safe, not Infinity


def test_pass_vs_floor_one_corpus_per_cell(tmp_path):
    rows = [
        ("real_d0", _stats(1.0), "pass", 1.0),
        ("real_d1", _stats(1.0), "pass", 1.2),
        ("p_in", _stats(1.0), "pass", 1.1),
        ("p_out", _stats(1.0), "pass", 5.0),
        ("f_in", _stats(1.0), "fail", 1.1),
        ("f_none", _stats(1.0), "fail", {c: None for c in COST_NAMES}),
    ]
    t = analyse(write_family(tmp_path / "f", rows))["pass_vs_floor"]["ivf_scan@0.90"]
    # catches a floor computed from all corpora instead of the real draws (5.0 would fall inside)
    assert (t["pass_in"], t["pass_out"], t["fail_in"], t["fail_out"]) == (
        ["p_in"],
        ["p_out"],
        ["f_in"],
        ["f_none"],
    )


def test_real_floor_uses_only_real_draws(tmp_path):
    rows = [
        ("real_d0", _stats(1.0), "pass", 1.0),
        ("real_d1", _stats(1.4), "pass", 1.2),
        ("v0_s0", _stats(1.9), "pass", 9.0),
    ]
    a = analyse(write_family(tmp_path / "f", rows))
    f = a["real_floor"]["ivf_scan@0.90"]
    assert f == {
        "mean": pytest.approx(1.1),
        "min": 1.0,
        "max": 1.2,
        "n": 2,
        "unreached": 0,
    }
    g = a["real_floor"]["lid_median"]
    assert (g["mean"], g["min"], g["max"], g["n"]) == (pytest.approx(1.2), 1.0, 1.4, 2)


def test_real_floor_skips_an_unreached_real_draw(tmp_path):
    rows = [
        ("real_d0", _stats(1.0), "pass", 1.0),
        ("real_d1", _stats(1.0), "pass", 1.2),
        ("real_d2", _stats(1.0), "pass", {"hnsw_ndis@0.95": None}),
        ("v0_s0", _stats(1.5), "pass", 2.0),
    ]
    # real_d2's costs: 1.0 on the other metrics, None on hnsw_ndis@0.95
    a = analyse(write_family(tmp_path / "f", rows))
    f = a["real_floor"]["hnsw_ndis@0.95"]
    assert (f["min"], f["max"], f["n"], f["unreached"]) == (1.0, 1.2, 2, 1)


def test_cost_with_no_reached_real_draw_is_none_not_a_crash(tmp_path):
    rows = [
        ("real_d0", _stats(1.0), "pass", {"hnsw_ndis@0.95": None}),
        ("real_d1", _stats(1.0), "pass", {"hnsw_ndis@0.95": None}),
        ("v0_s0", _stats(1.5), "pass", 2.0),
    ]
    a = analyse(write_family(tmp_path / "f", rows))
    assert a["real_floor"]["hnsw_ndis@0.95"]["mean"] is None
    assert a["tau"]["hnsw_ndis@0.95"] is None
    assert a["pass_vs_floor"]["hnsw_ndis@0.95"] is None
    assert a["tau"]["ivf_scan@0.90"] is not None


def test_analyse_refuses_mismatched_labels(tmp_path):
    rows = [
        ("real_d0", _stats(1.0), "pass", 1.0),
        ("real_d1", _stats(1.0), "pass", 1.2),
        ("mppca_c9_r9_s9", _stats(1.5), "pass", None),  # in summary, no cost record
    ]
    # A distinctive label, because match="x" would match almost any message.
    with pytest.raises(ValueError, match="mppca_c9_r9_s9"):
        analyse(write_family(tmp_path / "a", rows))
    rows2 = rows[:2]
    with pytest.raises(ValueError, match="v9_s99"):
        analyse(write_family(tmp_path / "b", rows2, extra_costs=[("v9_s99", 1.0)]))


def test_analyse_reports_the_canonical_real_and_excludes_it(tmp_path):
    rows = [
        ("real_d0", _stats(1.0), "pass", 1.0),
        ("real_d1", _stats(1.0), "pass", 1.2),
        ("v0_s0", _stats(1.5), "pass", 2.0),
    ]
    a = analyse(write_family(tmp_path / "f", rows, real_verdict="fail"))
    assert a["real_verdict"] == "fail"
    assert [c["label"] for c in a["corpora"]] == ["real_d0", "real_d1", "v0_s0"]
    assert a["bands"]["lid_median"] == [0.0, 2.0]


def test_cli_writes_json(tmp_path):
    d = _tau_family(tmp_path, reverse=False)
    main(["--family-dir", str(d), "--out", str(d / "analysis.json")])
    a = json.loads((d / "analysis.json").read_text())
    assert a["tau"]["ivf_scan@0.90"]["tau"] == pytest.approx(1.0)


def test_unreached_is_placed_last_not_dropped(tmp_path):
    # The unreached corpus has a middle LID, so placing it last and dropping it give
    # different answers. Costs on hnsw_ndis@0.95 in LID order: 1.0, 1.2, 2, None, 4, 5.
    rows = [
        ("real_d0", _stats(0.9), "pass", 1.0),
        ("real_d1", _stats(1.1), "pass", 1.2),
        ("v0_s0", _stats(1.3), "pass", 2.0),
        (
            "v0_s1",
            _stats(1.5),
            "pass",
            {**{c: 3.0 for c in COST_NAMES}, "hnsw_ndis@0.95": None},
        ),
        ("v0_s2", _stats(1.7), "fail", 4.0),
        ("v1_s0", _stats(1.9), "fail", 5.0),
    ]
    a = analyse(write_family(tmp_path / "f", rows))
    # Ranks 1..6 against 1,2,3,6,4,5: sum d^2 = 6, rho = 1 - 6*6/(6*35). Dropped: 1.0.
    assert a["spearman"]["lid_median"]["hnsw_ndis@0.95"] == pytest.approx(1 - 36 / 210)
    # Synthetic d_gate order 1,2,3,4 against d_cost ranks 1,4,2,3: 4 concordant, 2
    # discordant pairs, tau = 2/6. Dropped: 1.0.
    assert a["tau"]["hnsw_ndis@0.95"]["tau"] == pytest.approx(2 / 6)
    assert a["spearman"]["lid_median"]["hnsw_ndis@0.90"] == pytest.approx(1.0)


def test_real_draw_label_pattern():
    assert is_real_draw("real_d12")
    assert not is_real_draw("real_dedup") and not is_real_draw("real_d")


def test_analyse_names_a_corpus_with_a_null_statistic(tmp_path):
    rows = [
        ("real_d0", _stats(1.0), "pass", 1.0),
        ("real_d1", _stats(1.0), "pass", 1.2),
        ("v7_s0", {**_stats(1.5), "lid_median": None}, "fail", 2.0),
    ]
    with pytest.raises(ValueError, match="v7_s0.*lid_median"):
        analyse(write_family(tmp_path / "f", rows))


def test_analyse_refuses_duplicate_cost_records(tmp_path):
    rows = [
        ("real_d0", _stats(1.0), "pass", 1.0),
        ("real_d1", _stats(1.0), "pass", 1.2),
        ("v0_s7", _stats(1.5), "pass", 2.0),
    ]
    d = write_family(tmp_path / "f", rows, extra_costs=[("v0_s7", 3.0)])
    with pytest.raises(ValueError, match="v0_s7"):
        analyse(d)


def test_analyse_names_a_missing_gate_verdict(tmp_path):
    rows = [
        ("real_d0", _stats(1.0), "pass", 1.0),
        ("real_d1", _stats(1.0), "pass", 1.2),
        ("v0_s8", _stats(1.5), "pass", 2.0),
    ]
    d = write_family(tmp_path / "f", rows)
    (d / "gate" / "v0_s8.json").unlink()
    with pytest.raises(ValueError, match="v0_s8"):
        analyse(d)


def test_analyse_names_an_empty_gate_verdict(tmp_path):
    # check_gate writes nothing to stdout on a GateError, so the job leaves an empty file.
    rows = [
        ("real_d0", _stats(1.0), "pass", 1.0),
        ("real_d1", _stats(1.0), "pass", 1.2),
        ("v0_s9", _stats(1.5), "pass", 2.0),
    ]
    d = write_family(tmp_path / "f", rows)
    (d / "gate" / "v0_s9.json").write_text("")
    with pytest.raises(ValueError, match="v0_s9"):
        analyse(d)


def _ablation_rows():
    # Real draws at LID 1, hubness 1. Synthetic cost rises with the LID offset,
    # while the hubness offset is ten times larger and falls, so hubness alone
    # reverses the order of D_gate.
    rows = [
        ("real_d0", _stats(1.0, hub=1.0), "pass", 1.0),
        ("real_d1", _stats(1.0, hub=1.0), "pass", 1.0),
    ]
    for i in range(1, 5):
        rows.append(
            (f"v0_s{i}", _stats(1.0 + 0.1 * i, hub=1.0 + 10 * (5 - i)), "fail", 1.0 + i)
        )
    return rows


def test_tau_ablation_drops_one_statistic_at_a_time(tmp_path):
    a = analyse(write_family(tmp_path / "f", _ablation_rows()))
    by = {tuple(r["stats"]): r["tau"] for r in tau_ablation(a)}
    assert set(by) == {
        STATS,
        *(tuple(s for s in STATS if s != drop) for drop in STATS),
        ("lid_median", "relative_contrast_median"),
    }
    no_hub = tuple(s for s in STATS if s != "hubness_skew")
    no_lid = tuple(s for s in STATS if s != "lid_median")
    for c in COST_NAMES:
        assert by[STATS][c] == pytest.approx(-1.0)
        assert by[no_hub][c] == pytest.approx(1.0)
        assert by[no_lid][c] == pytest.approx(-1.0)
        assert by[("lid_median", "relative_contrast_median")][c] == pytest.approx(1.0)


def test_tau_ablation_with_all_four_matches_analyse(tmp_path):
    # The corpus closest to real on cost never reaches hnsw_ndis@0.95, so it
    # must move from first to last there; dropping it, or reading None as
    # zero, gives a different tau from analyse's.
    rows = [
        ("real_d0", _stats(0.9), "pass", 1.0),
        ("real_d1", _stats(1.1), "pass", 1.2),
        (
            "v0_s0",
            _stats(1.3, hub=1.4),
            "pass",
            {**{c: 2.0 for c in COST_NAMES}, "hnsw_ndis@0.95": None},
        ),
        ("v0_s1", _stats(1.5, hub=0.2), "pass", 3.0),
        ("v0_s2", _stats(1.7, hub=1.9), "fail", 4.0),
        ("v1_s0", _stats(1.9, hub=0.6), "fail", 5.0),
    ]
    a = analyse(write_family(tmp_path / "f", rows))
    full = {tuple(r["stats"]): r["tau"] for r in tau_ablation(a)}[STATS]
    for c in COST_NAMES:
        assert full[c] == pytest.approx(a["tau"][c]["tau"])
    assert full["hnsw_ndis@0.95"] != pytest.approx(full["hnsw_ndis@0.90"])


def test_tau_ablation_is_none_for_a_cost_with_no_real_floor(tmp_path):
    rows = [
        ("real_d0", _stats(1.0), "pass", {"ivf_scan@0.90": None}),
        ("v0_s1", _stats(1.2), "fail", 2.0),
        ("v0_s2", _stats(1.4), "fail", 3.0),
    ]
    a = analyse(write_family(tmp_path / "f", rows))
    # The corpora differ only in LID, so a subset without LID has a constant
    # D_gate and no rank correlation.
    for r in tau_ablation(a):
        assert r["tau"]["ivf_scan@0.90"] is None
        if "lid_median" in r["stats"]:
            assert r["tau"]["ivf_scan@0.95"] == pytest.approx(1.0)
        else:
            assert r["tau"]["ivf_scan@0.95"] is None


def test_cli_writes_the_tau_ablation(tmp_path):
    # The paper build reads the ablation from analysis.json, because the
    # writeup-latex branch has no src.eval.ranking_transfer to recompute it.
    # Catches: the key missing, or computed before corpora is filled.
    d = _tau_family(tmp_path, reverse=False)
    main(["--family-dir", str(d), "--out", str(d / "analysis.json")])
    a = json.loads((d / "analysis.json").read_text())
    ablation = a.pop("tau_ablation")
    assert len(ablation) == len(ABLATION_SUBSETS)
    assert ablation == json.loads(json.dumps(tau_ablation(a)))
    assert ablation[0]["tau"]["ivf_scan@0.90"] == pytest.approx(1.0)
