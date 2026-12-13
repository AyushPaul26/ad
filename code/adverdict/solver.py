"""Feasible budget & allocation solver with exact Decimal arithmetic and alternative comparison."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal, ROUND_FLOOR
from itertools import combinations
from typing import Any

from .metrics import PlacementMetrics, check_secondary_limit
from .parser import BlockQuote, BlockQuoteLeg, ParsedCaseRules
from .schemas import AllocationItem, ScopeRef


def _dec_to_num(val: Decimal) -> int | float:
    if val == val.to_integral_value():
        return int(val)
    return float(val.quantize(Decimal("0.01")))


@dataclass(frozen=True)
class CandidateStatus:
    placement: PlacementMetrics
    eligible: bool
    ineligible_reasons: list[str]
    effective_cap_usd: Decimal
    unit_efficiency: Decimal | None


@dataclass(frozen=True)
class SolverAlternative:
    name: str
    allocations: list[tuple[str, str, Decimal]]
    total_allocated_usd: Decimal
    unallocated_usd: Decimal
    objective_score: Decimal
    feasible: bool
    note: str


@dataclass(frozen=True)
class SolveResult:
    allocations: list[AllocationItem]
    unallocated_budget_usd: Decimal
    candidates: list[CandidateStatus]
    selected_alternative: SolverAlternative
    alternatives: list[SolverAlternative]
    tie_break_note: str
    held_reason: str | None = None
    test_feasibility: dict[str, Any] = field(default_factory=dict)


def _scope_and_ad_cap(p: PlacementMetrics, rules: ParsedCaseRules) -> tuple[bool, Decimal, list[str]]:
    reasons: list[str] = []
    if int(p.scope.get("eligible") or 0) != 1:
        reasons.append(f"Scope {p.scope_id} is ineligible (eligible=0).")
    scope_cap_raw = p.scope.get("max_spend_usd")
    scope_cap = Decimal(str(scope_cap_raw)) if scope_cap_raw is not None else rules.budget_usd
    if scope_cap <= Decimal("0"):
        reasons.append(f"Scope {p.scope_id} has max_spend_usd={scope_cap}.")
    ad_cap = rules.budget_usd
    if p.active_limit is not None:
        if p.active_limit.get("remaining_capacity") == 0:
            ad_cap = Decimal("0")
            reasons.append(f"Active limit {p.active_limit['limit_id']} reports remaining_capacity=0.")
        elif p.active_limit.get("max_spend_usd") is not None:
            ad_cap = min(ad_cap, Decimal(str(p.active_limit["max_spend_usd"])))
            if ad_cap <= Decimal("0"):
                reasons.append(f"Active limit {p.active_limit['limit_id']} caps spend at $0.")
    eff_cap = max(Decimal("0"), min(rules.budget_usd, scope_cap, ad_cap))
    return (len(reasons) == 0 and eff_cap > Decimal("0")), eff_cap, reasons


def _evaluate_candidate(p: PlacementMetrics, rules: ParsedCaseRules) -> CandidateStatus:
    cap_ok, eff_cap, reasons = _scope_and_ad_cap(p, rules)

    if p.primary_status != "confirmed" or p.primary_value is None:
        reasons.append(f"Primary metric is {p.primary_status} (not confirmed).")
    if rules.min_confirmed_outcomes is not None:
        if p.qualifying_outcomes is None or p.qualifying_outcomes < rules.min_confirmed_outcomes:
            reasons.append(
                f"Confirmed outcomes ({p.qualifying_outcomes}) below minimum required ({rules.min_confirmed_outcomes})."
            )

    if rules.secondary_enforcement == "per_placement":
        if p.secondary_status != "confirmed" or p.secondary_meets_limit is not True:
            reasons.append(
                f"Secondary metric status={p.secondary_status}, meets_limit={p.secondary_meets_limit}."
            )
    else:
        if (
            p.secondary_status != "confirmed"
            or p.secondary_numerator is None
            or p.secondary_denominator is None
            or p.secondary_denominator <= 0
        ):
            reasons.append(f"Secondary metric status={p.secondary_status} (not confirmed for combined portfolio check).")
        elif rules.per_placement_secondary_override_pct is not None and p.secondary_value_pct is not None:
            if not check_secondary_limit(
                p.secondary_value_pct,
                rules.secondary_operator,
                rules.per_placement_secondary_override_pct,
                strict=rules.strict_less_than_override,
            ):
                reasons.append(
                    f"Secondary metric {p.secondary_value_pct:.2f}% violates per-placement override {rules.per_placement_secondary_override_pct}%."
                )

    eff: Decimal | None = None
    if not reasons and p.primary_value is not None and p.spend_usd > Decimal("0"):
        if rules.objective == "cost_per_outcome":
            eff = p.primary_value
        elif rules.objective == "max_confirmed_outcomes":
            assert p.qualifying_outcomes is not None
            eff = Decimal(p.qualifying_outcomes) / p.spend_usd
        elif rules.objective == "net_value":
            if p.primary_value <= Decimal("0"):
                reasons.append(f"Observed net_value={p.primary_value} <= 0 (unprofitable).")
            else:
                eff = p.primary_value / p.spend_usd

    return CandidateStatus(
        placement=p,
        eligible=(cap_ok and len(reasons) == 0),
        ineligible_reasons=reasons,
        effective_cap_usd=eff_cap,
        unit_efficiency=eff,
    )


def _solve_discrete_blocks(
    candidates: list[CandidateStatus],
    rules: ParsedCaseRules,
) -> tuple[SolverAlternative, list[SolverAlternative], str]:
    """Solve indivisible / fixed-block reservations (including multi-leg bundles and dual limits)."""
    cand_map = {(c.placement.scope_id, c.placement.ad_variant_id): c for c in candidates}
    quotes: list[BlockQuote] = list(rules.block_quotes)

    if not quotes:
        for c in candidates:
            if c.eligible:
                quotes.append(
                    BlockQuote(
                        option_id=f"{c.placement.scope_id}:{c.placement.ad_variant_id}",
                        ad_variant_id=c.placement.ad_variant_id,
                        scope_id=c.placement.scope_id,
                        cost_usd=c.effective_cap_usd,
                        source_id=f"{c.placement.scope_id}:{c.placement.ad_variant_id}",
                    )
                )

    options_eval: list[tuple[BlockQuote, list[tuple[str, str, Decimal]], int, Decimal, int, int]] = []
    for bq in quotes:
        legs_spec: list[BlockQuoteLeg] = (
            list(bq.legs)
            if bq.legs
            else [
                BlockQuoteLeg(
                    scope_id=bq.scope_id or "",
                    ad_variant_id=bq.ad_variant_id or "",
                    cost_usd=bq.cost_usd,
                    projected_outcomes=bq.projected_outcomes,
                    projected_sec_num=bq.projected_sec_num,
                    projected_sec_den=bq.projected_sec_den,
                )
            ]
        )
        allocs: list[tuple[str, str, Decimal]] = []
        valid = bq.cost_usd <= rules.budget_usd
        total_outcomes = 0
        total_net = Decimal("0")
        sec_num = 0
        sec_den = 0

        for leg in legs_spec:
            sid = leg.scope_id
            aid = leg.ad_variant_id
            leg_cost = leg.cost_usd
            c = cand_map.get((sid, aid))
            if c is None:
                valid = False
                break
            p = c.placement
            cap_ok, eff_cap, _ = _scope_and_ad_cap(p, rules)
            has_proj_sec = leg.projected_sec_num is not None and leg.projected_sec_den is not None
            # If option carries explicit projected metrics under combined_portfolio, check scope/ad caps + per-leg override
            if has_proj_sec and rules.secondary_enforcement == "combined_portfolio":
                if not cap_ok or leg_cost > eff_cap:
                    valid = False
                    break
            else:
                if not c.eligible or leg_cost > c.effective_cap_usd:
                    valid = False
                    break

            if leg.projected_outcomes is not None:
                proj_out = leg.projected_outcomes
            else:
                if p.qualifying_outcomes is None or p.spend_usd <= Decimal("0"):
                    valid = False
                    break
                proj_out = int((leg_cost * Decimal(p.qualifying_outcomes) / p.spend_usd).to_integral_value(rounding=ROUND_FLOOR))

            if has_proj_sec:
                assert leg.projected_sec_num is not None and leg.projected_sec_den is not None
                if leg.projected_sec_den <= 0:
                    valid = False
                    break
                leg_rate = (Decimal(leg.projected_sec_num) * Decimal("100")) / Decimal(leg.projected_sec_den)
                if rules.per_placement_secondary_override_pct is not None:
                    if not check_secondary_limit(leg_rate, rules.secondary_operator, rules.per_placement_secondary_override_pct, strict=rules.strict_less_than_override):
                        valid = False
                        break
                elif rules.secondary_enforcement == "per_placement":
                    if not check_secondary_limit(leg_rate, rules.secondary_operator, rules.secondary_limit_pct, strict=rules.strict_less_than_override):
                        valid = False
                        break
                sec_num += leg.projected_sec_num
                sec_den += leg.projected_sec_den
            else:
                if p.secondary_numerator is None or p.secondary_denominator is None or p.secondary_denominator <= 0:
                    valid = False
                    break
                if rules.per_placement_secondary_override_pct is not None and p.secondary_value_pct is not None:
                    if not check_secondary_limit(p.secondary_value_pct, rules.secondary_operator, rules.per_placement_secondary_override_pct, strict=rules.strict_less_than_override):
                        valid = False
                        break
                sec_num += p.secondary_numerator
                sec_den += p.secondary_denominator

            if rules.objective == "net_value":
                unit_val = rules.per_ad_outcome_value_usd.get(aid) or rules.outcome_value_usd or Decimal("0")
                net_leg = Decimal(proj_out) * (unit_val - rules.incentive_cost_usd) - leg_cost
                total_net += net_leg
            total_outcomes += proj_out
            allocs.append((aid, sid, leg_cost))

        if valid:
            options_eval.append((bq, allocs, total_outcomes, total_net, sec_num, sec_den))

    max_k = 1 if rules.max_one_block else len(options_eval)
    feasible_alts: list[SolverAlternative] = [
        SolverAlternative(
            name="hold_all",
            allocations=[],
            total_allocated_usd=Decimal("0"),
            unallocated_usd=rules.budget_usd,
            objective_score=Decimal("0"),
            feasible=True,
            note="Hold entire budget unallocated.",
        )
    ]

    # Map scope max_spend_usd directly from candidate placements
    scope_max_caps: dict[str, Decimal] = {}
    for (csid, _), cobj in cand_map.items():
        if csid not in scope_max_caps:
            raw_cap = cobj.placement.scope.get("max_spend_usd")
            scope_max_caps[csid] = Decimal(str(raw_cap)) if raw_cap is not None else rules.budget_usd

    for k in range(1, max_k + 1):
        for combo in combinations(options_eval, k):
            opt_ids = {item[0].option_id for item in combo}
            if any(oid in item[0].overlaps_with for item in combo for oid in opt_ids):
                continue
            total_spend = sum((item[0].cost_usd for item in combo), Decimal("0"))
            if total_spend > rules.budget_usd:
                continue

            scope_totals: dict[str, Decimal] = {}
            pair_totals: dict[tuple[str, str], Decimal] = {}
            all_allocs: list[tuple[str, str, Decimal]] = []
            for item in combo:
                for aid, sid, amt in item[1]:
                    scope_totals[sid] = scope_totals.get(sid, Decimal("0")) + amt
                    pair_totals[(sid, aid)] = pair_totals.get((sid, aid), Decimal("0")) + amt
                    all_allocs.append((aid, sid, amt))

            if any(amt > scope_max_caps.get(sid, rules.budget_usd) for sid, amt in scope_totals.items()):
                continue
            if any(amt > cand_map[pair].effective_cap_usd for pair, amt in pair_totals.items()):
                continue

            total_out = sum(item[2] for item in combo)
            total_net = sum((item[3] for item in combo), Decimal("0"))
            comb_num = sum(item[4] for item in combo)
            comb_den = sum(item[5] for item in combo)

            if rules.secondary_enforcement == "combined_portfolio":
                if comb_den <= 0:
                    continue
                comb_rate = (Decimal(comb_num) * Decimal("100")) / Decimal(comb_den)
                if not check_secondary_limit(comb_rate, rules.secondary_operator, rules.secondary_limit_pct, strict=rules.strict_less_than_override):
                    continue

            if rules.objective == "net_value":
                if total_net <= Decimal("0"):
                    continue
                score = total_net
            elif rules.objective == "max_confirmed_outcomes":
                score = Decimal(total_out)
            else:
                if total_out <= 0:
                    continue
                score = -total_spend / Decimal(total_out)

            feasible_alts.append(
                SolverAlternative(
                    name="+".join(sorted(opt_ids)),
                    allocations=all_allocs,
                    total_allocated_usd=total_spend,
                    unallocated_usd=rules.budget_usd - total_spend,
                    objective_score=score,
                    feasible=True,
                    note=f"outcomes={total_out}, net={total_net}, spend={total_spend}, sec={comb_num}/{comb_den}",
                )
            )

    best = max(
        feasible_alts,
        key=lambda a: (a.objective_score, a.total_allocated_usd, -len(a.allocations)),
    )
    return best, sorted(feasible_alts, key=lambda a: a.objective_score, reverse=True), "Ranked indivisible block portfolios by primary objective, honoring scope/ad caps, per-market overrides, combined portfolio limits, and positive net value."


def _run_greedy_ranked(
    ranked: list[CandidateStatus],
    rules: ParsedCaseRules,
) -> tuple[list[tuple[str, str, Decimal]], Decimal, Decimal, int, int]:
    """Allocate budget greedily in ranked order while honoring budget, scope, and ad caps."""
    remaining_budget = rules.budget_usd
    scope_remaining: dict[str, Decimal] = {}
    for c in ranked:
        sid = c.placement.scope_id
        if sid not in scope_remaining:
            raw_cap = c.placement.scope.get("max_spend_usd")
            scope_remaining[sid] = Decimal(str(raw_cap)) if raw_cap is not None else rules.budget_usd

    alloc_tuples: list[tuple[str, str, Decimal]] = []
    score = Decimal("0")
    comb_num = 0
    comb_den = 0
    for c in ranked:
        if remaining_budget <= Decimal("0"):
            break
        sid = c.placement.scope_id
        avail_scope = scope_remaining.get(sid, Decimal("0"))
        if avail_scope <= Decimal("0"):
            continue
        alloc = min(remaining_budget, avail_scope, c.effective_cap_usd)
        if alloc > Decimal("0"):
            alloc_tuples.append((c.placement.ad_variant_id, sid, alloc))
            remaining_budget -= alloc
            scope_remaining[sid] = avail_scope - alloc
            if rules.objective == "cost_per_outcome" and c.placement.primary_value and c.placement.primary_value > Decimal("0"):
                score += alloc / c.placement.primary_value
            elif c.unit_efficiency is not None:
                score += alloc * c.unit_efficiency
            if c.placement.secondary_numerator is not None and c.placement.secondary_denominator is not None:
                comb_num += c.placement.secondary_numerator
                comb_den += c.placement.secondary_denominator
    total_alloc = sum((x[2] for x in alloc_tuples), Decimal("0"))
    return alloc_tuples, total_alloc, score, comb_num, comb_den


def _solve_continuous_ranked(
    candidates: list[CandidateStatus],
    rules: ParsedCaseRules,
) -> tuple[SolverAlternative, list[SolverAlternative], str]:
    """Solve continuous/cap-constrained allocation, enforcing combined_portfolio constraints if active."""
    eligible = [c for c in candidates if c.eligible]
    if rules.objective == "cost_per_outcome":
        ranked = sorted(
            eligible,
            key=lambda c: (
                c.unit_efficiency if c.unit_efficiency is not None else Decimal("Infinity"),
                -(c.placement.qualifying_outcomes or 0),
                c.placement.scope_id,
                c.placement.ad_variant_id,
            ),
        )
        tie_note = "Ranked eligible placements by lowest cost_per_outcome, breaking ties by higher qualifying_outcomes then scope_id/ad_variant_id."
    else:
        ranked = sorted(
            eligible,
            key=lambda c: (
                -(c.unit_efficiency if c.unit_efficiency is not None else Decimal("0")),
                -(c.placement.qualifying_outcomes or 0),
                c.placement.scope_id,
                c.placement.ad_variant_id,
            ),
        )
        tie_note = f"Ranked eligible placements by highest {rules.objective} per dollar, breaking ties by higher qualifying_outcomes then scope_id/ad_variant_id."

    hold_alt = SolverAlternative(
        name="hold_all",
        allocations=[],
        total_allocated_usd=Decimal("0"),
        unallocated_usd=rules.budget_usd,
        objective_score=Decimal("0"),
        feasible=True,
        note="Zero-spend fallback.",
    )

    if rules.secondary_enforcement == "per_placement":
        alloc_tuples, total_alloc, _, _, _ = _run_greedy_ranked(ranked, rules)
        best = SolverAlternative(
            name="optimal_greedy_constrained",
            allocations=alloc_tuples,
            total_allocated_usd=total_alloc,
            unallocated_usd=rules.budget_usd - total_alloc,
            objective_score=total_alloc,
            feasible=True,
            note="Constrained greedy allocation honoring scope caps, ad limits, and secondary metric compliance.",
        )
        alts = [best, hold_alt] if alloc_tuples else [hold_alt]
        return best, alts, tie_note

    # Enforce combined_portfolio constraint over feasible subsets in continuous mode
    best = hold_alt
    feasible_alts: list[SolverAlternative] = [hold_alt]
    subsets: list[tuple[CandidateStatus, ...]] = []
    if len(ranked) <= 12:
        for k in range(len(ranked), 0, -1):
            subsets.extend(combinations(ranked, k))
    else:
        cur = list(ranked)
        while cur:
            subsets.append(tuple(cur))
            worst_idx = max(
                range(len(cur)),
                key=lambda i: (
                    cur[i].placement.secondary_value_pct if rules.secondary_operator == "<=" else -(cur[i].placement.secondary_value_pct or Decimal("0"))
                ),
            )
            cur = [c for i, c in enumerate(cur) if i != worst_idx]

    seen_allocs: set[tuple[tuple[str, str, Decimal], ...]] = set()
    for sub in subsets:
        alloc_tuples, total_alloc, score, comb_num, comb_den = _run_greedy_ranked(list(sub), rules)
        key = tuple(alloc_tuples)
        if not alloc_tuples or key in seen_allocs or comb_den <= 0:
            continue
        seen_allocs.add(key)
        comb_rate = (Decimal(comb_num) * Decimal("100")) / Decimal(comb_den)
        if not check_secondary_limit(comb_rate, rules.secondary_operator, rules.secondary_limit_pct, strict=rules.strict_less_than_override):
            continue
        cand_alt = SolverAlternative(
            name="combined_portfolio_constrained",
            allocations=alloc_tuples,
            total_allocated_usd=total_alloc,
            unallocated_usd=rules.budget_usd - total_alloc,
            objective_score=score,
            feasible=True,
            note=f"Combined portfolio secondary={comb_rate:.2f}% ({comb_num}/{comb_den}).",
        )
        feasible_alts.append(cand_alt)

    if len(feasible_alts) > 1:
        best = max(feasible_alts, key=lambda a: (a.objective_score, a.total_allocated_usd, -len(a.allocations)))
    tie_note = f"{tie_note} Filtered to portfolios satisfying combined {rules.secondary_metric} {rules.secondary_operator} {rules.secondary_limit_pct}%."
    return best, sorted(feasible_alts, key=lambda a: (a.objective_score, a.total_allocated_usd), reverse=True), tie_note


def solve_budget_allocation(
    placements: list[PlacementMetrics],
    rules: ParsedCaseRules,
) -> SolveResult:
    """Solve the constrained budget allocation problem using exact Decimal math."""
    candidates = [_evaluate_candidate(p, rules) for p in placements]

    if rules.indivisible_blocks or rules.block_quotes:
        best, alts, tie_note = _solve_discrete_blocks(candidates, rules)
    else:
        best, alts, tie_note = _solve_continuous_ranked(candidates, rules)

    alloc_items = [
        AllocationItem(ad_variant_id=aid, scope=ScopeRef(scope_id=sid), allocation_usd=_dec_to_num(amt))
        for aid, sid, amt in best.allocations
    ]
    unallocated = rules.budget_usd - best.total_allocated_usd
    assert unallocated >= Decimal("0")
    assert best.total_allocated_usd + unallocated == rules.budget_usd

    held_reason = None
    if not alloc_items:
        held_reason = "No eligible placement satisfied all secondary limits, maturity checks, and caps."
    elif unallocated > Decimal("0"):
        held_reason = f"${_dec_to_num(unallocated)} remains unallocated due to active scope/ad caps or ineligible alternatives."

    test_feasibility: dict[str, Any] = {}
    if rules.test_requirements and rules.test_requirements.per_arm_cost_usd is not None:
        tr = rules.test_requirements
        est_cost = tr.per_arm_cost_usd * Decimal(tr.num_arms) + tr.setup_fee_usd
        test_feasibility = {
            "estimated_cost_usd": _dec_to_num(est_cost),
            "available_for_test_usd": _dec_to_num(unallocated),
            "fits_budget": unallocated >= est_cost,
            "shortfall_usd": _dec_to_num(max(Decimal("0"), est_cost - unallocated)),
            "surplus_usd": _dec_to_num(max(Decimal("0"), unallocated - est_cost)),
        }
        if tr.testing_allowance_usd is not None:
            test_feasibility["within_testing_allowance"] = est_cost <= tr.testing_allowance_usd

    return SolveResult(
        allocations=alloc_items,
        unallocated_budget_usd=unallocated,
        candidates=candidates,
        selected_alternative=best,
        alternatives=alts,
        tie_break_note=tie_note,
        held_reason=held_reason,
        test_feasibility=test_feasibility,
    )
