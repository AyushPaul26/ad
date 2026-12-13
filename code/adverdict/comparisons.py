"""Completed A/B comparison analysis, confounding checks, peer benchmarks, and follow-up test design."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

from .metrics import check_secondary_limit
from .parser import ExperimentSlotSpec, ParsedCaseRules
from .schemas import ComparisonItem


def _r2(val: Decimal) -> str:
    return str(val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


@dataclass(frozen=True)
class ArmEvaluation:
    arm_id: str
    ad_ids: list[str]
    delivery_ids: list[str]
    poolable: bool
    pool_issue: str | None
    spend_usd: Decimal
    outcomes: int | None
    outcome_status: str
    cpa_usd: Decimal | None
    sec_numerator: int | None
    sec_denominator: int | None
    sec_rate_pct: Decimal | None
    sec_status: str
    sec_meets_limit: bool | None


@dataclass(frozen=True)
class AnalyzedComparison:
    comparison_id: str
    arms: list[ArmEvaluation]
    varied: list[str]
    held_fixed: list[str]
    is_confounded: bool
    confound_reasons: list[str]
    claim_scope: str  # "isolated_element" | "bundle_only" | "unpoolable_deliveries"
    finding: str
    item: ComparisonItem


_MULTI_CHANGE_HINTS = (
    " and ",
    " both ",
    "plus ",
    ". the ",
)


def _extract_varied_and_fixed(arm_rows: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    """Extract varied and held_fixed descriptors from ab_tests metadata + ad/scope diffs."""
    changed_texts = [a.get("changed_element", "") for a in arm_rows]
    held_texts = [a.get("held_fixed", "") for a in arm_rows]

    varied_items: list[str] = []
    for txt in changed_texts:
        # Look for explicit change sentences after 'Arm B contains the change.' or 'Added ...' or 'The ... changed ...'
        for sent in re.split(r"(?<=[.!?])\s+", txt.strip()):
            low = sent.lower()
            if any(
                k in low
                for k in (
                    "changed from",
                    "changed in",
                    "added an opening",
                    "replaced",
                    "switched",
                    "different",
                    "removed",
                )
            ):
                clean = sent.strip().rstrip(".")
                if clean and clean not in varied_items:
                    varied_items.append(clean)
    if not varied_items and changed_texts:
        varied_items = [changed_texts[-1].strip()]

    # Split compound changes like "both cup composition and featured flavor" or multiple sentences
    expanded_varied: list[str] = []
    for v in varied_items:
        m_both = re.search(r"changed in both (.+?) and (.+)", v, re.IGNORECASE)
        if m_both:
            expanded_varied.append(m_both.group(1).strip())
            expanded_varied.append(m_both.group(2).strip())
        else:
            expanded_varied.append(v)

    # Check actual scope & ad field differences across arms
    if len(arm_rows) >= 2:
        arm0_delivs = arm_rows[0].get("deliveries", [])
        arm1_delivs = arm_rows[1].get("deliveries", [])
        if arm0_delivs and arm1_delivs:
            s0 = arm0_delivs[0].get("scope") or {}
            s1 = arm1_delivs[0].get("scope") or {}
            for dim in ("platform", "channel", "region", "language", "audience", "age_band"):
                if s0.get(dim) != s1.get(dim):
                    tag = f"{dim}: {s0.get(dim)} vs {s1.get(dim)}"
                    if tag not in expanded_varied:
                        expanded_varied.append(tag)

    fixed_items: list[str] = []
    for txt in held_texts:
        m_shared = re.search(r"Both arms shared ([^.]+)\.", txt, re.IGNORECASE)
        if m_shared:
            parts = re.split(r",\s*(?:and\s+)?|\s+and\s+", m_shared.group(1))
            for part in parts:
                p = part.strip()
                if p and p not in fixed_items:
                    fixed_items.append(p)
    if not fixed_items and held_texts:
        fixed_items = [held_texts[0].strip()]

    return expanded_varied, fixed_items


def _check_arm_poolability(arm: dict[str, Any]) -> tuple[bool, str | None]:
    """Detect non-disjoint / automatic-expansion deliveries that cannot be pooled."""
    methods = " ".join(arm.get("assignment_methods", [])).lower()
    if (
        "automatic audience expansion" in methods
        or "never used the" in methods
        or "cannot be pooled" in methods
        or "overlap" in methods
        or "contaminated" in methods
    ):
        return False, "Delivery assignment used audience expansion or broke randomization roster; cannot pool deliveries."
    return True, None


def analyze_ab_test(ab_test: dict[str, Any], rules: ParsedCaseRules) -> AnalyzedComparison:
    """Evaluate a completed A/B test with exact metrics, poolability, and confounding guards."""
    cmp_id = ab_test["comparison_id"]
    arm_rows = ab_test["arms"]
    varied, held_fixed = _extract_varied_and_fixed(arm_rows)

    arm_evals: list[ArmEvaluation] = []
    confound_reasons: list[str] = []

    if len(varied) > 1:
        confound_reasons.append(
            f"Multiple variables changed simultaneously ({len(varied)}: {', '.join(varied)}); credit cannot be isolated to a single element."
        )

    for arm in arm_rows:
        poolable, pool_issue = _check_arm_poolability(arm)
        if not poolable and pool_issue:
            confound_reasons.append(f"{arm['arm_id']}: {pool_issue}")

        delivs = arm.get("deliveries", [])
        deliv_ids = [d["delivery_id"] for d in delivs]
        ad_ids = sorted({d["delivery"]["ad_id"] for d in delivs if d.get("delivery")})
        spend = sum((Decimal(str(d["delivery"]["spend_usd"])) for d in delivs if d.get("delivery")), Decimal("0"))

        # Sum qualifying outcomes across deliveries in arm (only if all confirmed & poolable)
        out_counts: list[int] = []
        out_pending = False
        out_missing = False
        for d in delivs:
            matched = [o for o in d.get("outcomes", []) if o["event"] == rules.qualifying_event]
            if not matched:
                out_missing = True
            elif matched[-1]["count"] is None:
                out_pending = True
            else:
                out_counts.append(int(matched[-1]["count"]))

        if out_pending:
            out_status = "pending"
            outcomes: int | None = None
        elif out_missing or not delivs:
            out_status = "unavailable"
            outcomes = None
        else:
            out_status = "confirmed"
            outcomes = sum(out_counts)

        cpa = (spend / Decimal(outcomes)) if (outcomes and outcomes > 0 and spend > 0) else None

        # Sum secondary numerators & denominators
        sec_nums: list[int] = []
        sec_dens: list[int] = []
        sec_pending = False
        sec_missing = False
        for d in delivs:
            matched_s = [s for s in d.get("secondary_reports", []) if s["metric"] == rules.secondary_metric]
            if not matched_s:
                sec_missing = True
            elif matched_s[-1]["numerator"] is None or matched_s[-1]["denominator"] is None:
                sec_pending = True
            elif int(matched_s[-1]["denominator"]) == 0:
                sec_missing = True
            else:
                sec_nums.append(int(matched_s[-1]["numerator"]))
                sec_dens.append(int(matched_s[-1]["denominator"]))

        if sec_pending:
            sec_status = "pending"
            s_num = s_den = None
            s_rate = None
            s_meets = None
        elif sec_missing or not delivs:
            sec_status = "unavailable"
            s_num = s_den = None
            s_rate = None
            s_meets = None
        else:
            sec_status = "confirmed"
            s_num = sum(sec_nums)
            s_den = sum(sec_dens)
            s_rate = (Decimal(s_num) * Decimal("100")) / Decimal(s_den)
            s_meets = check_secondary_limit(
                s_rate,
                rules.secondary_operator,
                rules.secondary_limit_pct,
                strict=rules.strict_less_than_override,
            )

        arm_evals.append(
            ArmEvaluation(
                arm_id=arm["arm_id"],
                ad_ids=ad_ids,
                delivery_ids=deliv_ids,
                poolable=poolable,
                pool_issue=pool_issue,
                spend_usd=spend,
                outcomes=outcomes,
                outcome_status=out_status,
                cpa_usd=cpa,
                sec_numerator=s_num,
                sec_denominator=s_den,
                sec_rate_pct=s_rate,
                sec_status=sec_status,
                sec_meets_limit=s_meets,
            )
        )

    is_confounded = len(confound_reasons) > 0
    if any(not a.poolable for a in arm_evals):
        claim_scope = "unpoolable_deliveries"
    elif is_confounded:
        claim_scope = "bundle_only"
    else:
        claim_scope = "isolated_element"

    parts: list[str] = []
    for a in arm_evals:
        cpa_str = f"${_r2(a.cpa_usd)}/outcome" if a.cpa_usd is not None else f"primary {a.outcome_status}"
        if a.sec_status == "confirmed" and a.sec_rate_pct is not None:
            sec_str = f"{_r2(a.sec_rate_pct)}% ({a.sec_numerator}/{a.sec_denominator}, {'passes' if a.sec_meets_limit else 'fails'} {rules.secondary_operator} {rules.secondary_limit_pct}%)"
        else:
            sec_str = f"secondary {a.sec_status}"
        parts.append(
            f"{a.arm_id} ({','.join(a.ad_ids)}; deliveries {','.join(a.delivery_ids)}): spend ${_r2(a.spend_usd)}, {a.outcomes} outcomes ({cpa_str}), {sec_str}"
        )
    if is_confounded:
        parts.append("Confounding note: " + " ".join(confound_reasons) + " Limit conclusions to the full bundle.")
    finding = "; ".join(parts) + "."

    item = ComparisonItem(
        status="analyzed",
        comparison_id=cmp_id,
        arms=[a.arm_id for a in arm_evals],
        varied=varied,
        held_fixed=held_fixed,
        finding=finding,
    )
    return AnalyzedComparison(
        comparison_id=cmp_id,
        arms=arm_evals,
        varied=varied,
        held_fixed=held_fixed,
        is_confounded=is_confounded,
        confound_reasons=confound_reasons,
        claim_scope=claim_scope,
        finding=finding,
        item=item,
    )


def evaluate_peer_comparability(
    peer_entry: dict[str, Any],
    *,
    client_objective: str,
    client_scopes: list[dict[str, Any]],
    required_window_days: int | None = None,
) -> dict[str, Any]:
    """Distinguish peer creative inspiration from comparable performance benchmarks."""
    peer_scope = peer_entry.get("scope") or {}
    peer_sec = peer_entry.get("secondary_reports") or []
    peer_win = peer_sec[0].get("window_days") if peer_sec else None

    same_platform = any(s.get("platform") == peer_scope.get("platform") for s in client_scopes)
    same_country = any(s.get("country") == peer_scope.get("country") for s in client_scopes)
    window_match = required_window_days is None or peer_win is None or peer_win == required_window_days

    comparable_benchmark = bool(same_platform and same_country and window_match)
    return {
        "ad_id": peer_entry["ad"]["ad_id"],
        "brand": peer_entry["ad"]["brand"],
        "use_as": "comparable_benchmark_and_inspiration" if comparable_benchmark else "creative_inspiration_only",
        "comparable_benchmark": comparable_benchmark,
        "reasons": {
            "same_platform": same_platform,
            "same_country": same_country,
            "window_match": window_match,
            "peer_window_days": peer_win,
            "client_objective": client_objective,
        },
    }


def compute_experiment_schedule(
    slot: ExperimentSlotSpec,
    *,
    start_date: date,
    decision_deadline: date | None = None,
) -> dict[str, Any]:
    """Compute experiment capacity feasibility, full delivery days, review days, and result date."""
    total_cost = slot.per_arm_cost_usd * Decimal(slot.num_arms) + slot.setup_fee_usd
    capacity_ok: bool | None = None
    if slot.needed_per_arm is not None and slot.available_per_arm is not None:
        capacity_ok = slot.needed_per_arm <= slot.available_per_arm
    delivery_days: int | None = None
    if slot.needed_per_arm is not None and slot.daily_per_arm is not None and slot.daily_per_arm > 0:
        delivery_days = math.ceil(slot.needed_per_arm / slot.daily_per_arm)
    review_days = slot.review_days or 0
    total_days = (delivery_days + review_days) if delivery_days is not None else None
    result_date = (start_date + timedelta(days=total_days)) if total_days is not None else None
    fits_deadline = (result_date <= decision_deadline) if (result_date is not None and decision_deadline is not None) else None
    return {
        "slot_name": slot.slot_name,
        "estimated_cost_usd": float(total_cost),
        "capacity_feasible": capacity_ok,
        "delivery_days": delivery_days,
        "review_days": review_days,
        "total_days": total_days,
        "result_date": result_date.isoformat() if result_date else None,
        "fits_deadline": fits_deadline,
    }


def build_proposed_followup_test(
    *,
    arms: list[str],
    varied_element: str,
    held_fixed: list[str],
    rules: ParsedCaseRules,
    available_for_test_usd: Decimal,
    reporting_delay_days: int | None = None,
    test_deadline_ok: bool | None = None,
) -> ComparisonItem:
    """Design a single-variable follow-up A/B test kept separate from current rollout spend."""
    est_cost: int | float | None = None
    fits_budget: bool | None = None
    if rules.test_requirements and rules.test_requirements.per_arm_cost_usd is not None:
        tr = rules.test_requirements
        cost_dec = tr.per_arm_cost_usd * Decimal(tr.num_arms) + tr.setup_fee_usd
        est_cost = int(cost_dec) if cost_dec == cost_dec.to_integral_value() else float(cost_dec)
        fits_budget = available_for_test_usd >= cost_dec

    avail_num = int(available_for_test_usd) if available_for_test_usd == available_for_test_usd.to_integral_value() else float(available_for_test_usd)
    delay_note = f" Wait {reporting_delay_days} days for both arms to settle." if reporting_delay_days else ""
    rule = (
        f"Split the eligible audience randomly. Switch only if the variant improves {rules.objective} "
        f"and {rules.secondary_metric} remains {rules.secondary_operator} {rules.secondary_limit_pct}% after both arms settle.{delay_note}"
    )

    return ComparisonItem(
        status="proposed",
        comparison_id=None,
        arms=arms,
        varied=[varied_element],
        held_fixed=held_fixed,
        decision_rule=rule,
        estimated_cost_usd=est_cost,
        available_for_test_usd=avail_num if est_cost is not None else None,
        fits_budget=fits_budget,
        fits_deadline=test_deadline_ok,
    )
