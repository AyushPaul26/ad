"""Phase 1 tests: CSV/JSON round-trip, NaN rejection, dataset integrity, and CLI input flow."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from adverdict.briefs import BriefStore
from adverdict.config import load_config
from adverdict.csv_io import (
    OUTPUT_HEADER,
    read_and_validate_output_csv,
    strict_json_dumps,
    strict_json_loads,
    write_output_csv,
)
from adverdict.schemas import (
    AllocationItem,
    ComparisonItem,
    CreativeRecommendationItem,
    DecisionMetricItem,
    EvidenceRefItem,
    OutputRecord,
    PrimaryMetric,
    ScopeRef,
    SecondaryMetric,
)
from main import main as cli_main, resolve_output_path, validate_dataset_counts


def test_dataset_counts_and_header() -> None:
    cfg = load_config()
    sample_reqs, scored_reqs = validate_dataset_counts(cfg)
    assert len(sample_reqs) == 37
    assert len(scored_reqs) == 500
    assert len({r.case_id for r in scored_reqs}) == 500

    briefs = BriefStore(cfg.dataset_dir / "campaign_briefs")
    for req in sample_reqs + scored_reqs:
        brief = briefs.get(req.campaign_id)
        assert brief.campaign_id == req.campaign_id


def test_sample_output_paths_never_touch_root_or_template() -> None:
    cfg = load_config()
    sample_path = resolve_output_path(cfg, "sample", "run_test_1", None)
    assert sample_path != cfg.repo_root / "output.csv"
    assert sample_path != cfg.dataset_dir / "output.csv"
    assert "sample" in sample_path.parts

    with pytest.raises(ValueError):
        resolve_output_path(cfg, "scored", "run_test_2", cfg.dataset_dir / "output.csv")


def test_strict_csv_json_round_trip(tmp_path: Path) -> None:
    rec_unicode_and_zero = OutputRecord(
        case_id="case_rt_1",
        allocations_json=[
            AllocationItem(
                ad_variant_id="ad_01",
                scope=ScopeRef(scope_id="scope_10"),
                allocation_usd=0,
            )
        ],
        unallocated_budget_usd=100,
        decision_metrics_json=[
            DecisionMetricItem(
                ad_variant_id="ad_01",
                scope=ScopeRef(scope_id="scope_10"),
                spend_usd=0,
                qualifying_outcomes=0,
                primary=PrimaryMetric(name="cost_per_outcome", value=None, unit="USD", status="unavailable"),
                secondary=SecondaryMetric(
                    name="return_rate",
                    value=0,
                    unit="percent",
                    status="confirmed",
                    operator="<=",
                    limit=8,
                    meets_limit=True,
                ),
            )
        ],
        creative_recommendations_json=[
            CreativeRecommendationItem(
                ad_variant_id=None,
                element="headline, with comma",
                proposed_change='Use “Order now, save 10%” — café promo',
                reference="00:03–00:04",
            )
        ],
        comparisons_json=[
            ComparisonItem(
                status="proposed",
                comparison_id=None,
                arms=["A: control, base", "B: café variant"],
                varied=["headline, punctuation"],
                held_fixed=["audience", "offer"],
                decision_rule="Switch if CPA drops.",
                estimated_cost_usd=50,
                available_for_test_usd=100,
                fits_budget=True,
            )
        ],
        evidence_refs_json=[
            EvidenceRefItem(source_id="case_rt_1", detail="Zero outcomes, measured 0% returns, commas & Unicode — kept intact")
        ],
        rationale="Hold $100, because zero outcomes makes CPA unavailable.",
    )
    rec_empty_arrays = OutputRecord(
        case_id="case_rt_2",
        allocations_json=[],
        unallocated_budget_usd=50.5,
        decision_metrics_json=[],
        creative_recommendations_json=[],
        comparisons_json=[],
        evidence_refs_json=[],
        rationale="No eligible placements.",
    )

    out_csv = tmp_path / "roundtrip.csv"
    write_output_csv(out_csv, [rec_unicode_and_zero, rec_empty_arrays])
    raw = out_csv.read_bytes()
    assert b"\r\n" not in raw
    lines = raw.decode("utf-8").splitlines()
    assert lines[0] == ",".join(OUTPUT_HEADER)
    assert len(lines) == 3

    loaded = read_and_validate_output_csv(out_csv)
    assert len(loaded) == 2
    assert loaded[0].decision_metrics_json[0].primary.value is None
    assert loaded[0].decision_metrics_json[0].secondary.value == 0
    assert loaded[0].creative_recommendations_json[0].ad_variant_id is None
    assert "café" in loaded[0].creative_recommendations_json[0].proposed_change
    assert loaded[1].allocations_json == []
    assert loaded[1].unallocated_budget_usd == 50.5


def test_nan_and_inf_rejected() -> None:
    with pytest.raises(ValueError):
        OutputRecord(
            case_id="bad_nan",
            allocations_json=[],
            unallocated_budget_usd=float("nan"),
            decision_metrics_json=[],
            creative_recommendations_json=[],
            comparisons_json=[],
            evidence_refs_json=[],
            rationale="Invalid",
        )
    with pytest.raises(ValueError):
        strict_json_dumps({"x": float("nan")})
    with pytest.raises(ValueError):
        strict_json_loads('[{"x": NaN}]')
    with pytest.raises(ValueError):
        strict_json_loads('[{"x": Infinity}]')


def test_cli_inspect_only_single_sample(capsys) -> None:
    rc = cli_main(["--mode", "sample", "--case-id", "case_01", "--inspect-only"])
    assert rc == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["sample_count"] == 37
    assert data["scored_unique_count"] == 500
    assert data["selected_count"] == 1
    assert data["summaries"][0]["case_id"] == "case_01"
    assert data["summaries"][0]["campaign_id"] == "campaign_03"
    assert data["summaries"][0]["brief_file"] == "starbucks.md"
