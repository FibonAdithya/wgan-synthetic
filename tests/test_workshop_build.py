"""Tests for paper/workshop/build.py: the floors table and the provenance checks.

Each test names the mutation of the build it exists to catch; see
docs/ai/plans/2026-12-24-evaluation-workshop-paper.md, Task 5.
"""

from __future__ import annotations

import pytest
from paper.workshop.build import (
    check_final_run,
    check_provenance,
    floor_rows,
    floors_table,
)

STATS = ("lid_median", "relative_contrast_median", "hubness_skew", "ivf_gini")


def _corpus(label: str, group: str, lid: float) -> dict:
    return {
        "label": label,
        "group": group,
        "stats": {s: (lid if s == "lid_median" else 1.0) for s in STATS},
    }


def toy(lid_band=(9.0, 13.0), drop: str | None = None) -> dict:
    corpora = [_corpus(f"real_d{i}", "real", v) for i, v in enumerate((10, 11, 12))]
    corpora.append(_corpus("gaussian", "gaussian", 50.0))  # not a draw
    for s, v in zip(range(42, 47), (20, 21, 22, 23, 25)):
        corpora.append(_corpus(f"v1_s{s}", "v1", v))
    corpora = [c for c in corpora if c["label"] != drop]
    bands = {s: [0.0, 2.0] for s in STATS}
    bands["lid_median"] = list(lid_band)
    return {"bands": bands, "corpora": corpora}


V1 = {"v1": [f"v1_s{s}" for s in range(42, 47)]}


def test_floor_rows_reports_band_redraw_and_retrain_widths():
    # Three different values, so swapping any two fields fails. Catches: max
    # instead of max - min, a redraw range over every corpus (the gaussian at 50
    # would widen it), and fields swapped.
    row = next(r for r in floor_rows(toy(), V1) if r["stat"] == "lid_median")
    assert row["band_width"] == pytest.approx(4.0)
    assert row["redraw_range"] == pytest.approx(2.0)
    assert row["retrain_range"] == {"v1": pytest.approx(5.0)}


def test_floor_rows_names_a_missing_retrain_label():
    # Catches: a retrain floor silently computed from the labels that are present.
    with pytest.raises(ValueError, match="v1_s46"):
        floor_rows(toy(drop="v1_s46"), V1)


def test_one_sided_band_has_no_width():
    # Catches: a crash on a null band end, or a width computed against 0.
    rows = floor_rows(toy(lid_band=(None, 13.0)), V1)
    row = next(r for r in rows if r["stat"] == "lid_median")
    assert row["band_width"] is None
    tex = floors_table({"glove": rows})
    assert "one-sided" in tex


def test_floors_table_names_the_arm_c_retrain_groups():
    # Catches: the group key printed as is ("c best"), which names nothing.
    from paper.workshop.build import floors_table

    row = {
        "stat": "hubness_skew",
        "band_width": 0.3,
        "redraw_range": 0.16,
        "retrain_range": {"c_best": 0.35, "v4_best": 0.09},
    }
    tex = floors_table({"sift": [row]})
    assert "arm C best 0.35" in tex
    assert "v4 best 0.09" in tex
    assert "c best" not in tex.replace("arm C best", "")


def _line(sha: str, path: str) -> str:
    return f"ranking-transfer@{sha} paper/sources/ranking-transfer/{path} sha256:0123456789abcdef"


def test_check_provenance_refuses_mixed_commits():
    # Catches: a check that compares nothing, and one that always raises.
    same = [_line("aaaaaaaaaaaa", f"{f}/analysis.json") for f in ("sift", "glove")]
    other = ["benchmark-algos@5eb35374840c docs/results/x.json sha256:ca12b3b55935957f"]
    assert check_provenance(same + other) == "aaaaaaaaaaaa"
    mixed = same + [_line("bbbbbbbbbbbb", "nytimes/analysis.json")]
    with pytest.raises(ValueError, match="nytimes/analysis.json"):
        check_provenance(mixed)


def _analysis(groups: list[str]) -> dict:
    return {"corpora": [_corpus(f"{g}_x", g, 1.0) for g in groups]}


def _final():
    analyses = {
        "sift": _analysis(["real", "twin", "v4"]),
        "glove": _analysis(["real", "twin", "v1"]),
        "nytimes": _analysis(["real", "twin", "v3"]),
    }
    commits = {f: "c0ffee" for f in analyses}
    return analyses, commits


def test_check_final_run_accepts_one_commit_with_the_new_corpora():
    analyses, commits = _final()
    assert check_final_run(analyses, commits) == "c0ffee"


def test_check_final_run_refuses_a_family_at_another_commit():
    analyses, commits = _final()
    commits["glove"] = "beef"
    with pytest.raises(ValueError, match="glove"):
        check_final_run(analyses, commits)


def test_check_final_run_refuses_an_unknown_commit():
    analyses, commits = _final()
    commits = {f: "unknown" for f in commits}
    with pytest.raises(ValueError, match="unknown"):
        check_final_run(analyses, commits)


def test_check_final_run_refuses_results_without_the_twin():
    # The 2026-12-20 results have no twin; catches the twin check deleted.
    analyses, commits = _final()
    analyses["nytimes"] = _analysis(["real", "v3"])
    with pytest.raises(ValueError, match="nytimes"):
        check_final_run(analyses, commits)


def test_check_final_run_refuses_sift_without_v4():
    analyses, commits = _final()
    analyses["sift"] = _analysis(["real", "twin"])
    with pytest.raises(ValueError, match="sift"):
        check_final_run(analyses, commits)


def test_group_cost_range_is_percent_from_the_real_mean():
    # Catches: a range taken over every corpus, or not relative to the real mean.
    from paper.workshop.build import group_cost_range

    a = {
        "real_floor": {"hnsw_ndis@0.90": {"mean": 100.0}},
        "corpora": [
            {
                "label": "twin_k64_s0",
                "group": "twin",
                "costs": {"hnsw_ndis@0.90": 120.0},
            },
            {
                "label": "twin_k64_s1",
                "group": "twin",
                "costs": {"hnsw_ndis@0.90": 150.0},
            },
            {
                "label": "gaussian",
                "group": "gaussian",
                "costs": {"hnsw_ndis@0.90": 300.0},
            },
            {
                "label": "twin_k64_s2",
                "group": "twin",
                "costs": {"hnsw_ndis@0.90": None},
            },
        ],
    }
    assert group_cost_range(a, "twin", "hnsw_ndis@0.90") == pytest.approx((20.0, 50.0))
    assert group_cost_range(a, "c", "hnsw_ndis@0.90") is None


def test_group_cost_range_can_keep_only_gate_passes():
    # Catches: the verdict filter ignored (range over every arm C corpus), or
    # applied with the wrong sense (range over the failures).
    from paper.workshop.build import group_cost_range

    def corpus(label, cost, verdict):
        return {
            "label": label,
            "group": "c",
            "verdict": verdict,
            "costs": {"hnsw_ndis@0.90": cost},
        }

    a = {
        "real_floor": {"hnsw_ndis@0.90": {"mean": 100.0}},
        "corpora": [
            corpus("c_s42_best", 101.0, "pass"),
            corpus("c_s42_last", 102.0, "pass"),
            corpus("c_s1_best", 104.0, "fail"),
            corpus("c_s1_last", 90.0, "fail"),
        ],
    }
    got = group_cost_range(a, "c", "hnsw_ndis@0.90", verdict="pass")
    assert got == pytest.approx((1.0, 2.0))
    assert group_cost_range(a, "c", "hnsw_ndis@0.90") == pytest.approx((-10.0, 4.0))
    a["corpora"] = a["corpora"][2:]
    assert group_cost_range(a, "c", "hnsw_ndis@0.90", verdict="pass") is None


def test_check_source_hashes_refuses_a_file_that_differs_from_provenance(tmp_path):
    # Catches: a re-copied analysis.json that PROVENANCE no longer describes,
    # and a file the build reads with no PROVENANCE line at all.
    import hashlib

    from paper.workshop.build import check_source_hashes

    f = tmp_path / "paper/sources/ranking-transfer/sift/analysis.json"
    f.parent.mkdir(parents=True)
    f.write_text("{}")
    h = hashlib.sha256(b"{}").hexdigest()[:16]
    line = f"ranking-transfer@aaaaaaaaaaaa docs/results/ranking-transfer/sift/analysis.json sha256:{h}"
    check_source_hashes([line], tmp_path, ["sift/analysis.json"])  # matches: no error
    f.write_text('{"x": 1}')
    with pytest.raises(ValueError, match="sift/analysis.json"):
        check_source_hashes([line], tmp_path, ["sift/analysis.json"])
    with pytest.raises(ValueError, match="glove/COMMIT"):
        check_source_hashes([line], tmp_path, ["glove/COMMIT"])
