"""Phase 3 tests: boundary equality, combined rates, infeasible holds, fees, blocks, and delayed data."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from adverdict.config import load_config
from adverdict.csv_io import load_marketing_requests
from adverdict.metrics import check_secondary_limit, compute_combined_secondary, compute_placement_metrics
from adverdict.parser import BlockQuote, ParsedCaseRules, parse_rules_deterministic
from adverdict.schemas import CampaignBrief, MarketingRequest
from adverdict.solver import solve_budget_allocation
from adverdict.tools import EvidenceToolbox


def _dummy_brief(cid: str = "campaign_test") -> CampaignBrief:
    return CampaignBrief(
        campaign_id=cid,
        title="Test",
        source_path="test.md",
        summary="Test",
        raw_markdown="# Test",
    )


def _dummy_req(**overrides) -> MarketingRequest:
    base = {
        "case_id": "case_test",
        "campaign_id": "campaign_test",
        "question": "Allocate budget.",
        "as_of": date(2026, 6, 5),
        "decision_deadline": date(2026, 6, 7),
        "budget_usd": Decimal("100"),
        "objective": "cost_per_outcome",
        "success_event": "order",
        "outcome_value_usd": None,
        "incentive_cost_usd": None,
        "secondary_metric": "return_rate",
        "secondary_operator": "<=",
        "secondary_limit_pct": Decimal("6"),
    }
    base.update(overrides)
    return MarketingRequest(**base)


def test_boundary_equality_and_strict_override() -> None:
    assert check_secondary_limit(Decimal("6"), "<=", Decimal("6")) is True
    assert check_secondary_limit(Decimal("6.0001"), "<=", Decimal("6")) is False
    assert check_secondary_limit(Decimal("92"), ">=", Decimal("92")) is True
    assert check_secondary_limit(Decimal("6"), "<=", Decimal("6"), strict=True) is False
    assert check_secondary_limit(Decimal("92"), ">=", Decimal("92"), strict=True) is False


def test_combined_rates_and_multi_delivery_aggregation() -> None:
    req = _dummy_req(secondary_limit_pct=Decimal("10"))
    rules = parse_rules_deterministic(req, _dummy_brief(), {})
    bundle = {
        "scopes": [{"scope_id": "s1", "eligible": 1, "max_spend_usd": 100.0}],
        "deliveries": [
            {"delivery_id": "d1", "scope_id": "s1", "ad_id": "ad_1", "delivery_date": "2026-05-01", "impressions": 1000, "clicks": 50, "spend_usd": 50.0},
            {"delivery_id": "d2", "scope_id": "s1", "ad_id": "ad_1", "delivery_date": "2026-05-02", "impressions": 1000, "clicks": 50, "spend_usd": 50.0},
        ],
        "outcomes_by_delivery": {
            "d1": [{"report_id": "o1", "event": "order", "stage": "outcome", "count": 10}],
            "d2": [{"report_id": "o2", "event": "order", "stage": "outcome", "count": 10}],
        },
        "secondary_by_delivery": {
            # 1/10 = 10% and 1/15 = 6.67% -> aggregated 2/25 = 8.00%
            "d1": [{"report_id": "sr1", "metric": "return_rate", "numerator": 1, "denominator": 10, "observation_window_complete": True}],
            "d2": [{"report_id": "sr2", "metric": "return_rate", "numerator": 1, "denominator": 15, "observation_window_complete": True}],
        },
        "limits_by_scope_ad": {},
    }
    placements = compute_placement_metrics(bundle, rules)
    assert len(placements) == 1
    p = placements[0]
    assert p.qualifying_outcomes == 20
    assert p.primary_value == Decimal("5")
    assert p.secondary_numerator == 2
    assert p.secondary_denominator == 25
    assert p.secondary_value_pct == Decimal("8")

    # Portfolio combined secondary across two placements where one individual exceeds 10%
    p_a = p
    bundle2 = {
        "scopes": [{"scope_id": "s2", "eligible": 1, "max_spend_usd": 100.0}],
        "deliveries": [{"delivery_id": "d3", "scope_id": "s2", "ad_id": "ad_2", "delivery_date": "2026-05-01", "impressions": 1000, "clicks": 50, "spend_usd": 50.0}],
        "outcomes_by_delivery": {"d3": [{"report_id": "o3", "event": "order", "stage": "outcome", "count": 10}]},
        "secondary_by_delivery": {"d3": [{"report_id": "sr3", "metric": "return_rate", "numerator": 2, "denominator": 15, "observation_window_complete": True}]},
        "limits_by_scope_ad": {},
    }
    p_b = compute_placement_metrics(bundle2, rules)[0]
    assert p_b.secondary_meets_limit is False  # 13.33% > 10%
    rate, st, meets = compute_combined_secondary([p_a, p_b], rules)
    assert st == "confirmed"
    assert rate == Decimal("10")  # (2+2)/(25+15) = 4/40 = 10%
    assert meets is True


def test_no_feasible_ad_zero_denominator_and_delayed_results() -> None:
    req = _dummy_req(budget_usd=Decimal("150"))
    rules = parse_rules_deterministic(req, _dummy_brief(), {})
    bundle = {
        "scopes": [
            {"scope_id": "s_pending", "eligible": 1, "max_spend_usd": 100.0},
            {"scope_id": "s_zeroden", "eligible": 1, "max_spend_usd": 100.0},
            {"scope_id": "s_zeroout", "eligible": 1, "max_spend_usd": 100.0},
        ],
        "deliveries": [
            {"delivery_id": "dp", "scope_id": "s_pending", "ad_id": "ad_p", "delivery_date": "2026-06-03", "impressions": 500, "clicks": 10, "spend_usd": 40.0},
            {"delivery_id": "dz", "scope_id": "s_zeroden", "ad_id": "ad_z", "delivery_date": "2026-05-20", "impressions": 500, "clicks": 10, "spend_usd": 40.0},
            {"delivery_id": "do", "scope_id": "s_zeroout", "ad_id": "ad_o", "delivery_date": "2026-05-20", "impressions": 500, "clicks": 10, "spend_usd": 0.0},
        ],
        "outcomes_by_delivery": {
            "dp": [{"report_id": "op", "event": "order", "stage": "outcome", "count": 10}],
            "dz": [{"report_id": "oz", "event": "order", "stage": "outcome", "count": 10}],
            "do": [{"report_id": "oo", "event": "order", "stage": "outcome", "count": 0}],
        },
        "secondary_by_delivery": {
            "dp": [{"report_id": "sp", "metric": "return_rate", "numerator": None, "denominator": 10, "observation_window_complete": False, "settles_on": "2026-06-08"}],
            "dz": [{"report_id": "sz", "metric": "return_rate", "numerator": 0, "denominator": 0, "observation_window_complete": True}],
            "do": [{"report_id": "so", "metric": "return_rate", "numerator": 0, "denominator": 10, "observation_window_complete": True}],
        },
        "limits_by_scope_ad": {},
    }
    placements = compute_placement_metrics(bundle, rules)
    by_ad = {p.ad_variant_id: p for p in placements}
    assert by_ad["ad_p"].secondary_status == "pending"
    assert by_ad["ad_z"].secondary_status == "unavailable"
    assert by_ad["ad_o"].primary_status == "unavailable"  # avoids vacuous zero-spend CPA win

    sol = solve_budget_allocation(placements, rules)
    assert sol.allocations == []
    assert sol.unallocated_budget_usd == Decimal("150")


def test_fees_and_block_rounding_net_value() -> None:
    # Block floor rounding + incentive_cost_usd + unprofitable hold
    req = _dummy_req(
        budget_usd=Decimal("135"),
        objective="net_value",
        incentive_cost_usd=Decimal("0.55"),
        secondary_limit_pct=Decimal("10"),
        question="A useful comparison requires at least $27 of media per arm plus a one-time $6 setup fee. The reservations are full-budget alternatives. Use at most one and leave the budget unallocated if neither offers positive net value. Round down.",
    )
    rules = ParsedCaseRules(
        case_id=req.case_id,
        objective="net_value",
        qualifying_event="order",
        budget_usd=Decimal("135"),
        per_ad_outcome_value_usd={"ad_1": Decimal("9.20"), "ad_2": Decimal("4.00")},
        incentive_cost_usd=Decimal("0.55"),
        secondary_metric="return_rate",
        secondary_operator="<=",
        secondary_limit_pct=Decimal("10"),
        indivisible_blocks=True,
        max_one_block=True,
        forecast_mode="floor_ratio",
        block_quotes=[
            BlockQuote(option_id="s1:ad_1", ad_variant_id="ad_1", scope_id="s1", cost_usd=Decimal("135"), source_id="lim1"),
            BlockQuote(option_id="s1:ad_2", ad_variant_id="ad_2", scope_id="s1", cost_usd=Decimal("135"), source_id="lim2"),
        ],
    )
    # ad_1: hist spend=100, outcomes=15 -> floor(135 * 15 / 100) = floor(20.25) = 20
    # net_unit = 9.20 - 0.55 = 8.65 -> net_value = 20 * 8.65 - 135 = 173 - 135 = +$38
    # ad_2: hist spend=100, outcomes=15 -> proj=20 -> 20 * (4.00 - 0.55) - 135 = 69 - 135 = -$66 (rejected)
    bundle = {
        "scopes": [{"scope_id": "s1", "eligible": 1, "max_spend_usd": 135.0}],
        "deliveries": [
            {"delivery_id": "d1", "scope_id": "s1", "ad_id": "ad_1", "delivery_date": "2026-05-01", "impressions": 1000, "clicks": 50, "spend_usd": 100.0},
            {"delivery_id": "d2", "scope_id": "s1", "ad_id": "ad_2", "delivery_date": "2026-05-01", "impressions": 1000, "clicks": 50, "spend_usd": 100.0},
        ],
        "outcomes_by_delivery": {
            "d1": [{"report_id": "o1", "event": "order", "stage": "outcome", "count": 15}],
            "d2": [{"report_id": "o2", "event": "order", "stage": "outcome", "count": 15}],
        },
        "secondary_by_delivery": {
            "d1": [{"report_id": "sr1", "metric": "return_rate", "numerator": 1, "denominator": 20, "observation_window_complete": True}],
            "d2": [{"report_id": "sr2", "metric": "return_rate", "numerator": 1, "denominator": 20, "observation_window_complete": True}],
        },
        "limits_by_scope_ad": {},
    }
    placements = compute_placement_metrics(bundle, rules)
    sol = solve_budget_allocation(placements, rules)
    assert len(sol.allocations) == 1
    assert sol.allocations[0].ad_variant_id == "ad_1"
    assert sol.allocations[0].allocation_usd == 135
    assert sol.unallocated_budget_usd == Decimal("0")
    assert sol.selected_alternative.objective_score == Decimal("38.00")


def test_real_sample_hand_checked_case01_and_case636_fees() -> None:
    cfg = load_config()
    samples = {r.case_id: r for r in load_marketing_requests(cfg.dataset_dir / "sample_marketing_requests.csv")}
    tb = EvidenceToolbox(cfg.dataset_dir)

    # Hand-checked case_01:
    # scope_110 (Boston) cap=None, ad_13 fails uninstall (3/25=12% > 10%), ad_12 passes (1/25=4%) capped at $55
    # scope_29 (Seattle) cap=$110, ad_13 passes (1/30=3.33%, $6/order), ad_12 uninstall pending -> $110 to Seattle ad_13, $55 to Boston ad_12, $15 unallocated
    b1 = tb.build_case_evidence_bundle(samples["case_01"])
    r1 = parse_rules_deterministic(samples["case_01"], tb.get_campaign_brief("campaign_03"), {tuple(k.split(":")): v for k, v in b1["limits_by_scope_ad"].items()})
    m1 = compute_placement_metrics(b1, r1)
    s1 = solve_budget_allocation(m1, r1)
    alloc_map = {(a.scope.scope_id, a.ad_variant_id): a.allocation_usd for a in s1.allocations}
    assert alloc_map == {("scope_29", "ad_13"): 110, ("scope_110", "ad_12"): 55}
    assert s1.unallocated_budget_usd == Decimal("15.0")

    # Hand-checked case_636: $90 rollout cap -> $60 unallocated, test cost $25*2=$50 -> fits_budget=True
    b636 = tb.build_case_evidence_bundle(samples["case_636"])
    r636 = parse_rules_deterministic(samples["case_636"], tb.get_campaign_brief("campaign_30"), {tuple(k.split(":")): v for k, v in b636["limits_by_scope_ad"].items()})
    m636 = compute_placement_metrics(b636, r636)
    s636 = solve_budget_allocation(m636, r636)
    assert s636.unallocated_budget_usd == Decimal("60")
    assert s636.test_feasibility["estimated_cost_usd"] == 50
    assert s636.test_feasibility["fits_budget"] is True
