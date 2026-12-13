"""Exact Decimal metrics computation engine for AdVerdict."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

from .parser import ParsedCaseRules
from .schemas import (
    DecisionMetricItem,
    MetricStatus,
    PrimaryMetric,
    ScopeRef,
    SecondaryMetric,
)


def _round_2(val: Decimal) -> Decimal:
    return val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _dec_to_num(val: Decimal) -> int | float:
    if val == val.to_integral_value():
        return int(val)
    return float(_round_2(val))


@dataclass(frozen=True)
class PlacementMetrics:
    """Aggregated exact-Decimal metrics for one (scope_id, ad_variant_id) pair."""

    scope_id: str
    ad_variant_id: str
    scope: dict[str, Any]
    delivery_ids: list[str]
    spend_usd: Decimal
    impressions: int
    clicks: int
    qualifying_outcomes: int | None
    primary_value: Decimal | None
    primary_status: MetricStatus
    primary_unit: str
    secondary_numerator: int | None
    secondary_denominator: int | None
    secondary_value_pct: Decimal | None
    secondary_status: MetricStatus
    secondary_meets_limit: bool | None
    outcome_report_ids: list[str]
    secondary_report_ids: list[str]
    active_limit: dict[str, Any] | None
    scheduled_limits: list[dict[str, Any]]
    settles_on_dates: list[str]

    def to_decision_metric_item(self, rules: ParsedCaseRules) -> DecisionMetricItem:
        prim_val: int | float | None = None
        if self.primary_value is not None:
            prim_val = _dec_to_num(self.primary_value)
        sec_val: int | float | None = None
        if self.secondary_value_pct is not None:
            sec_val = _dec_to_num(self.secondary_value_pct)
        return DecisionMetricItem(
            ad_variant_id=self.ad_variant_id,
            scope=ScopeRef(scope_id=self.scope_id),
            spend_usd=_dec_to_num(self.spend_usd),
            qualifying_outcomes=self.qualifying_outcomes,
            primary=PrimaryMetric(
                name=rules.objective,
                value=prim_val,
                unit=self.primary_unit,
                status=self.primary_status,
            ),
            secondary=SecondaryMetric(
                name=rules.secondary_metric,
                value=sec_val,
                unit=rules.secondary_unit,
                status=self.secondary_status,
                operator=rules.secondary_operator,
                limit=_dec_to_num(rules.secondary_limit_pct),
                meets_limit=self.secondary_meets_limit,
                numerator=self.secondary_numerator,
                denominator=self.secondary_denominator,
            ),
        )


def check_secondary_limit(
    rate_pct: Decimal,
    operator: str,
    limit_pct: Decimal,
    *,
    strict: bool = False,
) -> bool:
    """Compare exact Decimal percentage against threshold."""
    if operator == "<=":
        return rate_pct < limit_pct if strict else rate_pct <= limit_pct
    if operator == ">=":
        return rate_pct > limit_pct if strict else rate_pct >= limit_pct
    raise ValueError(f"Unsupported secondary operator: {operator!r}")


def compute_placement_metrics(
    bundle: dict[str, Any],
    rules: ParsedCaseRules,
) -> list[PlacementMetrics]:
    """Compute aggregated metrics per (scope_id, ad_id) without treating missing as zero."""
    scope_by_id = {s["scope_id"]: s for s in bundle["scopes"]}
    deliveries_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for d in bundle["deliveries"]:
        deliveries_by_pair.setdefault((d["scope_id"], d["ad_id"]), []).append(d)

    outcomes_by_deliv: dict[str, list[dict[str, Any]]] = bundle["outcomes_by_delivery"]
    sec_by_deliv: dict[str, list[dict[str, Any]]] = bundle["secondary_by_delivery"]
    limits_map: dict[str, dict[str, Any]] = bundle["limits_by_scope_ad"]

    results: list[PlacementMetrics] = []
    for (scope_id, ad_id), delivs in sorted(deliveries_by_pair.items()):
        scope = scope_by_id[scope_id]
        deliv_ids = [d["delivery_id"] for d in delivs]
        total_spend = sum((Decimal(str(d["spend_usd"])) for d in delivs), Decimal("0"))
        total_impr = sum(int(d["impressions"]) for d in delivs)
        total_clicks = sum(int(d["clicks"]) for d in delivs)

        # Aggregate qualifying outcomes across deliveries before computing ratios
        outcome_counts: list[int] = []
        outcome_statuses: list[MetricStatus] = []
        outcome_rids: list[str] = []
        settles_dates: list[str] = []

        for did in deliv_ids:
            matched = [r for r in outcomes_by_deliv.get(did, []) if r["event"] == rules.qualifying_event]
            if not matched:
                outcome_statuses.append("unavailable")
            else:
                rep = matched[-1]
                outcome_rids.append(rep["report_id"])
                if rep["count"] is None:
                    outcome_statuses.append("pending")
                    if rep.get("settles_on"):
                        settles_dates.append(rep["settles_on"])
                else:
                    outcome_counts.append(int(rep["count"]))
                    outcome_statuses.append("confirmed")

        if all(st == "confirmed" for st in outcome_statuses) and outcome_counts:
            qual_outcomes: int | None = sum(outcome_counts)
            out_status: MetricStatus = "confirmed"
        elif any(st == "pending" for st in outcome_statuses):
            qual_outcomes = None
            out_status = "pending"
        else:
            qual_outcomes = None
            out_status = "unavailable"

        # Aggregate secondary counts BEFORE dividing
        sec_nums: list[int] = []
        sec_dens: list[int] = []
        sec_statuses: list[MetricStatus] = []
        sec_rids: list[str] = []

        for did in deliv_ids:
            matched_s = [r for r in sec_by_deliv.get(did, []) if r["metric"] == rules.secondary_metric]
            if not matched_s:
                sec_statuses.append("unavailable")
            else:
                rep = matched_s[-1]
                sec_rids.append(rep["report_id"])
                if rep["numerator"] is None or rep["denominator"] is None:
                    sec_statuses.append("pending")
                    if rep.get("settles_on"):
                        settles_dates.append(rep["settles_on"])
                elif int(rep["denominator"]) == 0:
                    sec_statuses.append("unavailable")
                elif rep.get("observation_window_complete") is False:
                    sec_nums.append(int(rep["numerator"]))
                    sec_dens.append(int(rep["denominator"]))
                    sec_statuses.append("partial_window")
                else:
                    sec_nums.append(int(rep["numerator"]))
                    sec_dens.append(int(rep["denominator"]))
                    sec_statuses.append("confirmed")

        sec_num_total: int | None = sum(sec_nums) if sec_nums and len(sec_nums) == len(deliv_ids) else None
        sec_den_total: int | None = sum(sec_dens) if sec_dens and len(sec_dens) == len(deliv_ids) else None
        sec_val_pct: Decimal | None = None
        sec_meets: bool | None = None

        if any(st == "pending" for st in sec_statuses):
            sec_status: MetricStatus = "pending"
        elif any(st == "unavailable" for st in sec_statuses) or not sec_den_total:
            sec_status = "unavailable"
        elif any(st == "partial_window" for st in sec_statuses):
            sec_status = "partial_window"
            assert sec_num_total is not None and sec_den_total is not None
            sec_val_pct = (Decimal(sec_num_total) * Decimal("100")) / Decimal(sec_den_total)
        else:
            sec_status = "confirmed"
            assert sec_num_total is not None and sec_den_total is not None
            sec_val_pct = (Decimal(sec_num_total) * Decimal("100")) / Decimal(sec_den_total)
            sec_meets = check_secondary_limit(
                sec_val_pct,
                rules.secondary_operator,
                rules.secondary_limit_pct,
                strict=rules.strict_less_than_override,
            )

        # Primary metric computation
        unit = "count" if rules.objective == "max_confirmed_outcomes" else "USD"
        primary_val: Decimal | None = None
        primary_status: MetricStatus = out_status

        if out_status == "confirmed":
            assert qual_outcomes is not None
            if rules.objective == "cost_per_outcome":
                if qual_outcomes <= 0 or total_spend <= Decimal("0"):
                    # Zero outcomes (or zero spend) prevents valid CPA ranking; avoid vacuous zero-spend win
                    primary_val = None
                    primary_status = "unavailable"
                else:
                    primary_val = total_spend / Decimal(qual_outcomes)
            elif rules.objective == "max_confirmed_outcomes":
                primary_val = Decimal(qual_outcomes)
            elif rules.objective == "net_value":
                unit_val = rules.per_ad_outcome_value_usd.get(ad_id) or rules.outcome_value_usd
                if unit_val is None:
                    primary_val = None
                    primary_status = "unavailable"
                else:
                    net_unit = unit_val - rules.incentive_cost_usd
                    primary_val = Decimal(qual_outcomes) * net_unit - total_spend

        lim_entry = limits_map.get(f"{scope_id}:{ad_id}", {})
        results.append(
            PlacementMetrics(
                scope_id=scope_id,
                ad_variant_id=ad_id,
                scope=scope,
                delivery_ids=deliv_ids,
                spend_usd=total_spend,
                impressions=total_impr,
                clicks=total_clicks,
                qualifying_outcomes=qual_outcomes,
                primary_value=primary_val,
                primary_status=primary_status,
                primary_unit=unit,
                secondary_numerator=sec_num_total,
                secondary_denominator=sec_den_total,
                secondary_value_pct=sec_val_pct,
                secondary_status=sec_status,
                secondary_meets_limit=sec_meets,
                outcome_report_ids=outcome_rids,
                secondary_report_ids=sec_rids,
                active_limit=lim_entry.get("active"),
                scheduled_limits=lim_entry.get("scheduled_future", []),
                settles_on_dates=sorted(set(settles_dates)),
            )
        )
    return results


def compute_combined_secondary(
    placements: list[PlacementMetrics],
    rules: ParsedCaseRules,
) -> tuple[Decimal | None, MetricStatus, bool | None]:
    """Compute portfolio-wide secondary rate by aggregating numerators and denominators first."""
    if not placements:
        return None, "unavailable", None
    if any(p.secondary_status != "confirmed" or p.secondary_numerator is None or p.secondary_denominator is None for p in placements):
        if any(p.secondary_status == "pending" for p in placements):
            return None, "pending", None
        return None, "unavailable", None
    total_num = sum(p.secondary_numerator or 0 for p in placements)
    total_den = sum(p.secondary_denominator or 0 for p in placements)
    if total_den <= 0:
        return None, "unavailable", None
    rate = (Decimal(total_num) * Decimal("100")) / Decimal(total_den)
    meets = check_secondary_limit(
        rate,
        rules.secondary_operator,
        rules.secondary_limit_pct,
        strict=rules.strict_less_than_override,
    )
    return rate, "confirmed", meets
