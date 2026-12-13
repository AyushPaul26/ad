"""Structured request & brief interpretation with explicit field cross-validation."""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .schemas import CampaignBrief, MarketingRequest, ObjectiveType, SecondaryOperator


class BlockQuoteLeg(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope_id: str
    ad_variant_id: str
    cost_usd: Decimal
    projected_outcomes: int | None = None
    projected_sec_num: int | None = None
    projected_sec_den: int | None = None


class BlockQuote(BaseModel):
    """Discrete or indivisible booking option extracted from limits or request text."""

    model_config = ConfigDict(extra="forbid")

    option_id: str
    ad_variant_id: str | None = None
    scope_id: str | None = None
    legs: list[BlockQuoteLeg] = Field(default_factory=list)
    cost_usd: Decimal
    projected_outcomes: int | None = None
    projected_sec_num: int | None = None
    projected_sec_den: int | None = None
    overlaps_with: list[str] = Field(default_factory=list)
    source_id: str


class ExperimentSlotSpec(BaseModel):
    """Structured experiment slot capacity and delivery-timing parameters."""

    model_config = ConfigDict(extra="forbid")

    slot_name: str
    per_arm_cost_usd: Decimal
    setup_fee_usd: Decimal = Decimal("0")
    num_arms: int = 2
    needed_per_arm: int | None = None
    available_per_arm: int | None = None
    daily_per_arm: int | None = None
    review_days: int | None = None
    start_date: date | None = None
    mutually_exclusive: bool = True
    source_id: str | None = None


class TestRequirements(BaseModel):
    """Test budget, fee, and reporting timing requirements extracted from the request/brief."""

    model_config = ConfigDict(extra="forbid")

    per_arm_cost_usd: Decimal | None = None
    setup_fee_usd: Decimal = Decimal("0")
    num_arms: int = 2
    testing_allowance_usd: Decimal | None = None
    required_reporting_days: int | None = None
    result_deadline: date | None = None
    slots: list[ExperimentSlotSpec] = Field(default_factory=list)


class ParsedCaseRules(BaseModel):
    """Validated operational rules governing metric calculation and budget solving."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    objective: ObjectiveType
    qualifying_event: str
    budget_usd: Decimal
    outcome_value_usd: Decimal | None = None
    per_ad_outcome_value_usd: dict[str, Decimal] = Field(default_factory=dict)
    incentive_cost_usd: Decimal = Decimal("0")
    secondary_metric: str
    secondary_operator: SecondaryOperator
    secondary_limit_pct: Decimal
    secondary_unit: str = "percent"
    secondary_enforcement: Literal["per_placement", "combined_portfolio"] = "per_placement"
    per_placement_secondary_override_pct: Decimal | None = None
    min_confirmed_outcomes: int | None = None
    indivisible_blocks: bool = False
    max_one_block: bool = False
    block_quotes: list[BlockQuote] = Field(default_factory=list)
    forecast_mode: Literal["none", "floor_ratio"] = "none"
    tz_offset_hours: int = 0
    strict_less_than_override: bool = False
    test_requirements: TestRequirements | None = None
    conflicts: list[str] = Field(default_factory=list)
    interpretation_source: Literal["deterministic", "llm_validated"] = "deterministic"


class AdValueOverride(BaseModel):
    """Gemini-schema-safe key-value override for per-ad outcome contribution."""

    model_config = ConfigDict(extra="forbid")

    ad_variant_id: str
    outcome_value_usd: float


class DiscreteLegDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scope_id: str
    ad_variant_id: str
    cost_usd: float
    projected_outcomes: int | None = None
    projected_sec_num: int | None = None
    projected_sec_den: int | None = None


class DiscreteOptionDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    option_id: str
    legs: list[DiscreteLegDraft]
    overlaps_with: list[str] = Field(default_factory=list)


class LLMRuleExtraction(BaseModel):
    """Gemini-schema-safe structured schema requested when interpreting request + brief + limits."""

    model_config = ConfigDict(extra="forbid")

    objective_direction: Literal["minimize", "maximize"]
    secondary_enforcement: Literal["per_placement", "combined_portfolio"] = "per_placement"
    per_placement_secondary_override_pct: float | None = None
    min_confirmed_outcomes: int | None = None
    indivisible_blocks: bool = False
    max_one_block: bool = False
    forecast_mode: Literal["none", "floor_ratio"] = "none"
    per_ad_outcome_values: list[AdValueOverride] = Field(default_factory=list)
    discrete_options: list[DiscreteOptionDraft] = Field(default_factory=list)
    per_arm_test_cost_usd: float | None = None
    test_setup_fee_usd: float = 0.0
    test_num_arms: int = 2
    test_reporting_days: int | None = None
    test_result_deadline_iso: str | None = None
    tz_offset_hours: int = 0
    notes: str = Field(
        default="",
        description="Optional short tag (<=12 words) or empty string ''. Do NOT write explanations or math here.",
    )


_CONTRIB_RE = re.compile(
    r"Contribution is \$([0-9]+(?:\.[0-9]+)?) per qualifying", re.IGNORECASE
)
_Q_PER_AD_CONTRIB_RE = re.compile(
    r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:per qualifying [a-z]+)?\s*for\s*(ad_\d+)", re.IGNORECASE
)
_Q_PER_AD_CONTRIB_ALT_RE = re.compile(
    r"\$([0-9]+(?:\.[0-9]+)?)\s*for\s*(ad_\d+)", re.IGNORECASE
)
_MIN_OUTCOMES_RE = re.compile(
    r"at least\s+(\d+)\s+confirmed\s+outcomes", re.IGNORECASE
)
_COMBINED_ENFORCEMENT_RE = re.compile(
    r"(?:account[- ]wide|portfolio|blended|combined\s+(?:projected|secondary|limit|cap|threshold|ceiling|floor|rate|(?:failure|cancellation|return|rejection|uninstall|no-show)\s+rate))",
    re.IGNORECASE,
)
_ARM_COST_RE = re.compile(
    r"(?:at least\s+)?\$([0-9]+(?:\.[0-9]+)?)\s+(?:of\s+media\s+)?(?:per\s+arm|for\s+each\s+arm)",
    re.IGNORECASE,
)
_ARM_COST_HYPHEN_RE = re.compile(r"\$([0-9]+(?:\.[0-9]+)?)-per-arm", re.IGNORECASE)
_SETUP_FEE_RE = re.compile(
    r"(?:one-time|setup)\s+\$([0-9]+(?:\.[0-9]+)?)\s*(?:setup\s+)?fee|\$([0-9]+(?:\.[0-9]+)?)\s+setup\s+fee",
    re.IGNORECASE,
)
_BRIEF_ALLOWANCE_RE = re.compile(r"Up to USD\s+([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_TZ_OFFSET_RE = re.compile(r"UTC\s*([+-]\d+)", re.IGNORECASE)


def _extract_effective_clause_values(question: str, as_of: date) -> dict[str, Decimal]:
    """Extract per-ad signed contribution values from request text when effective on or before as_of."""
    out: dict[str, Decimal] = {}
    eff_match = re.search(r"effective on (\d{4}-\d{2}-\d{2})", question, re.IGNORECASE)
    if eff_match:
        eff_date = date.fromisoformat(eff_match.group(1))
        if eff_date > as_of:
            return out
    for m in _Q_PER_AD_CONTRIB_RE.finditer(question):
        out[m.group(2)] = Decimal(m.group(1))
    for m in _Q_PER_AD_CONTRIB_ALT_RE.finditer(question):
        out.setdefault(m.group(2), Decimal(m.group(1)))
    return out


def _extract_slots_from_limit_reason(reason: str, default_year: int, source_id: str) -> list[ExperimentSlotSpec]:
    """Parse structured experiment capacity and schedule parameters from ad_limits.reason."""
    slots: list[ExperimentSlotSpec] = []
    # Pattern 1: single slot in reason (e.g. "agreed media floor is $22 for each arm ... setup is $6 once. Each arm must book 15 ... with 34 available ... 18 assigned per arm per day. Allow two days")
    m_single = re.search(
        r"(?:agreed media floor is|Media is)\s+\$([0-9]+(?:\.[0-9]+)?).*?(?:setup (?:is|charge is)\s+\$([0-9]+(?:\.[0-9]+)?)|no setup charge).*?"
        r"(?:must book|takes)\s+(\d+)\s+[^.]*?with\s+(\d+)\s+available[^.]*?(?:and\s+|to assign\s+)(\d+)\s+(?:assigned\s+)?per arm",
        reason,
        re.IGNORECASE,
    )
    if m_single:
        media_cost = Decimal(m_single.group(1))
        setup = Decimal(m_single.group(2) or "0")
        needed = int(m_single.group(3))
        avail = int(m_single.group(4))
        daily = int(m_single.group(5))
        rev_days = 2 if "two days" in reason.lower() else None
        m_rev = re.search(r"Allow\s+(\d+)\s+days", reason, re.IGNORECASE)
        if m_rev:
            rev_days = int(m_rev.group(1))
        slots.append(
            ExperimentSlotSpec(
                slot_name="primary_slot",
                per_arm_cost_usd=media_cost,
                setup_fee_usd=setup,
                needed_per_arm=needed,
                available_per_arm=avail,
                daily_per_arm=daily,
                review_days=rev_days,
                source_id=source_id,
            )
        )
    return slots


def parse_rules_deterministic(
    req: MarketingRequest,
    brief: CampaignBrief,
    active_limits: dict[tuple[str, str], dict[str, Any]],
) -> ParsedCaseRules:
    """Parse deterministic rules from CSV fields, brief, and active limits."""
    q = req.question
    q_low = q.lower()
    conflicts: list[str] = []

    if brief.total_budget_text:
        m = re.search(r"USD\s+([0-9]+(?:\.[0-9]+)?)", brief.total_budget_text)
        if m and Decimal(m.group(1)) < req.budget_usd:
            conflicts.append(
                f"Request budget_usd ({req.budget_usd}) exceeds brief total budget ({m.group(1)})."
            )

    sec_enf: Literal["per_placement", "combined_portfolio"] = "per_placement"
    if _COMBINED_ENFORCEMENT_RE.search(q):
        sec_enf = "combined_portfolio"

    per_place_override: Decimal | None = None
    m_per_mkt = re.search(r"also a\s+([0-9]+(?:\.[0-9]+)?)%\s+[^.]+cap in every funded market", q_low)
    if m_per_mkt:
        per_place_override = Decimal(m_per_mkt.group(1))

    min_outcomes: int | None = None
    m_min = _MIN_OUTCOMES_RE.search(q)
    if m_min:
        min_outcomes = int(m_min.group(1))

    indivisible = any(
        kw in q_low
        for kw in (
            "no partial",
            "complete block",
            "full-budget alternative",
            "full placement",
            "fixed booking option",
            "cannot be prorated",
        )
    )
    max_one_block = any(
        kw in q_low
        for kw in (
            "at most one",
            "use at most one",
            "book just one",
            "one more $",
            "one california",
            "one los angeles",
        )
    )

    forecast_mode: Literal["none", "floor_ratio"] = "none"
    if "rounding down" in q_low or "round the projected count down" in q_low:
        forecast_mode = "floor_ratio"

    per_ad_val = _extract_effective_clause_values(q, req.as_of)
    block_quotes: list[BlockQuote] = []
    parsed_slots: list[ExperimentSlotSpec] = []
    for (scope_id, ad_id), bucket in sorted(active_limits.items()):
        lim = bucket.get("active")
        if not lim:
            continue
        reason = lim.get("reason") or ""
        m_c = _CONTRIB_RE.search(reason)
        if m_c:
            per_ad_val[ad_id] = Decimal(m_c.group(1))
        if (
            "indivisible booking" in reason.lower()
            or "full block price" in reason.lower()
            or "full $" in reason.lower()
        ):
            indivisible = True
            max_one_block = True
            if lim.get("max_spend_usd") is not None:
                block_quotes.append(
                    BlockQuote(
                        option_id=f"{scope_id}:{ad_id}",
                        ad_variant_id=ad_id,
                        scope_id=scope_id,
                        cost_usd=Decimal(str(lim["max_spend_usd"])),
                        source_id=lim["limit_id"],
                    )
                )
        parsed_slots.extend(_extract_slots_from_limit_reason(reason, req.as_of.year, lim["limit_id"]))

    tz_offset = 0
    m_tz = _TZ_OFFSET_RE.search(q)
    if m_tz:
        tz_offset = int(m_tz.group(1))

    per_arm_cost: Decimal | None = None
    m_arm = _ARM_COST_RE.search(q) or _ARM_COST_HYPHEN_RE.search(q)
    if m_arm:
        per_arm_cost = Decimal(m_arm.group(1))
    setup_fee = Decimal("0")
    m_fee = _SETUP_FEE_RE.search(q)
    if m_fee:
        fee_str = m_fee.group(1) or m_fee.group(2)
        if fee_str:
            setup_fee = Decimal(fee_str)
    if per_arm_cost is None and parsed_slots:
        per_arm_cost = parsed_slots[0].per_arm_cost_usd
        setup_fee = parsed_slots[0].setup_fee_usd

    testing_allowance: Decimal | None = None
    if brief.testing_allowance_text:
        m_ta = _BRIEF_ALLOWANCE_RE.search(brief.testing_allowance_text)
        if m_ta:
            testing_allowance = Decimal(m_ta.group(1))

    test_reqs: TestRequirements | None = None
    if per_arm_cost is not None or setup_fee > 0 or parsed_slots or "test" in q_low or "comparison" in q_low:
        test_reqs = TestRequirements(
            per_arm_cost_usd=per_arm_cost,
            setup_fee_usd=setup_fee,
            num_arms=2,
            testing_allowance_usd=testing_allowance,
            result_deadline=req.decision_deadline if "review date" in q_low or "settle in time" in q_low or parsed_slots else None,
            slots=parsed_slots,
        )

    strict_override = "strictly less than" in q_low or "strictly greater than" in q_low

    return ParsedCaseRules(
        case_id=req.case_id,
        objective=req.objective,
        qualifying_event=req.success_event,
        budget_usd=req.budget_usd,
        outcome_value_usd=req.outcome_value_usd,
        per_ad_outcome_value_usd=per_ad_val,
        incentive_cost_usd=req.incentive_cost_usd or Decimal("0"),
        secondary_metric=req.secondary_metric,
        secondary_operator=req.secondary_operator,
        secondary_limit_pct=req.secondary_limit_pct,
        secondary_enforcement=sec_enf,
        per_placement_secondary_override_pct=per_place_override,
        min_confirmed_outcomes=min_outcomes,
        indivisible_blocks=indivisible,
        max_one_block=max_one_block,
        block_quotes=block_quotes,
        forecast_mode=forecast_mode,
        tz_offset_hours=tz_offset,
        strict_less_than_override=strict_override,
        test_requirements=test_reqs,
        conflicts=conflicts,
        interpretation_source="deterministic",
    )


def merge_and_validate_llm_rules(
    req: MarketingRequest,
    brief: CampaignBrief,
    active_limits: dict[tuple[str, str], dict[str, Any]],
    llm_extraction: LLMRuleExtraction,
) -> ParsedCaseRules:
    """Validate LLM structured interpretation against explicit CSV/brief fields and merge safely."""
    base = parse_rules_deterministic(req, brief, active_limits)
    conflicts = list(base.conflicts)

    expected_dir = "minimize" if req.objective == "cost_per_outcome" else "maximize"
    if llm_extraction.objective_direction != expected_dir:
        conflicts.append(
            f"LLM objective_direction={llm_extraction.objective_direction!r} conflicts with CSV objective={req.objective!r}; kept {expected_dir!r}."
        )

    per_ad_merged = dict(base.per_ad_outcome_value_usd)
    for item in llm_extraction.per_ad_outcome_values:
        if item.ad_variant_id not in per_ad_merged:
            per_ad_merged[item.ad_variant_id] = Decimal(str(item.outcome_value_usd))

    merged_blocks = list(base.block_quotes)
    # Only accept LLM discrete_options when the request text actually contains discrete/indivisible/fixed-option phrasing
    q_low = req.question.lower()
    allows_discrete = base.indivisible_blocks or any(
        kw in q_low
        for kw in (
            "fixed booking option",
            "booking options",
            "cannot be prorated",
            "complete block",
            "no partial",
            "full-budget",
            "indivisible",
        )
    )
    if llm_extraction.discrete_options:
        if not allows_discrete:
            conflicts.append(
                "Ignored LLM discrete_options because request describes standard cap-constrained continuous allocation."
            )
        elif not merged_blocks:
            for opt in llm_extraction.discrete_options:
                legs = [
                    BlockQuoteLeg(
                        scope_id=leg.scope_id,
                        ad_variant_id=leg.ad_variant_id,
                        cost_usd=Decimal(str(leg.cost_usd)),
                        projected_outcomes=leg.projected_outcomes,
                        projected_sec_num=leg.projected_sec_num,
                        projected_sec_den=leg.projected_sec_den,
                    )
                    for leg in opt.legs
                ]
                total_cost = sum((l.cost_usd for l in legs), Decimal("0"))
                merged_blocks.append(
                    BlockQuote(
                        option_id=opt.option_id,
                        legs=legs,
                        cost_usd=total_cost,
                        overlaps_with=list(opt.overlaps_with),
                        source_id=req.case_id,
                    )
                )

    test_reqs = base.test_requirements
    if llm_extraction.per_arm_test_cost_usd is not None or llm_extraction.test_setup_fee_usd > 0:
        prev_allowance = test_reqs.testing_allowance_usd if test_reqs else None
        prev_slots = test_reqs.slots if test_reqs else []
        per_arm = (
            base.test_requirements.per_arm_cost_usd
            if test_reqs and test_reqs.per_arm_cost_usd is not None
            else (Decimal(str(llm_extraction.per_arm_test_cost_usd)) if llm_extraction.per_arm_test_cost_usd is not None else None)
        )
        fee = (
            base.test_requirements.setup_fee_usd
            if test_reqs and test_reqs.setup_fee_usd > 0
            else Decimal(str(llm_extraction.test_setup_fee_usd))
        )
        deadline = base.test_requirements.result_deadline if test_reqs else None
        if deadline is None and llm_extraction.test_result_deadline_iso:
            try:
                deadline = date.fromisoformat(llm_extraction.test_result_deadline_iso)
            except ValueError:
                conflicts.append(f"Invalid LLM test_result_deadline_iso={llm_extraction.test_result_deadline_iso!r}")
        test_reqs = TestRequirements(
            per_arm_cost_usd=per_arm,
            setup_fee_usd=fee,
            num_arms=max(2, llm_extraction.test_num_arms),
            testing_allowance_usd=prev_allowance,
            required_reporting_days=llm_extraction.test_reporting_days,
            result_deadline=deadline,
            slots=prev_slots,
        )

    per_place_override = base.per_placement_secondary_override_pct
    if per_place_override is None and llm_extraction.per_placement_secondary_override_pct is not None:
        cand_pct = Decimal(str(llm_extraction.per_placement_secondary_override_pct))
        if base.secondary_enforcement == "combined_portfolio" or llm_extraction.secondary_enforcement == "combined_portfolio":
            # Reject accidental decimal-fraction confusion (e.g., 0.1 instead of 10%)
            if cand_pct < Decimal("1") and req.secondary_limit_pct >= Decimal("1"):
                conflicts.append(
                    f"Ignored fractional per_placement_secondary_override_pct={cand_pct} (likely fraction of {req.secondary_limit_pct}%)."
                )
            else:
                per_place_override = cand_pct
        elif cand_pct != req.secondary_limit_pct:
            conflicts.append(
                f"Ignored per_placement_secondary_override_pct={llm_extraction.per_placement_secondary_override_pct} because secondary_enforcement is per_placement."
            )

    sec_enf = base.secondary_enforcement
    if sec_enf == "per_placement" and llm_extraction.secondary_enforcement == "combined_portfolio":
        if _COMBINED_ENFORCEMENT_RE.search(q_low):
            sec_enf = "combined_portfolio"
        else:
            conflicts.append("Ignored LLM combined_portfolio enforcement without portfolio/combined-threshold phrasing in request.")

    min_outcomes = base.min_confirmed_outcomes
    if min_outcomes is None and llm_extraction.min_confirmed_outcomes is not None:
        if re.search(
            r"(?:at least|minimum(?:\s+of)?)\s+\d+\s+(?:confirmed\s+)?(?:outcomes|orders|conversions|demos|purchases)",
            q_low,
        ):
            min_outcomes = llm_extraction.min_confirmed_outcomes
        else:
            conflicts.append(
                f"Ignored LLM min_confirmed_outcomes={llm_extraction.min_confirmed_outcomes} because request specifies no rollout minimum outcomes floor."
            )

    return base.model_copy(
        update={
            "secondary_enforcement": sec_enf,
            "per_placement_secondary_override_pct": per_place_override,
            "min_confirmed_outcomes": min_outcomes,
            "indivisible_blocks": base.indivisible_blocks or (allows_discrete and llm_extraction.indivisible_blocks) or bool(merged_blocks),
            "max_one_block": base.max_one_block or (allows_discrete and llm_extraction.max_one_block),
            "block_quotes": merged_blocks,
            "forecast_mode": llm_extraction.forecast_mode if base.forecast_mode == "none" else base.forecast_mode,
            "per_ad_outcome_value_usd": per_ad_merged,
            "tz_offset_hours": base.tz_offset_hours if "utc" not in q_low else (base.tz_offset_hours or llm_extraction.tz_offset_hours),
            "test_requirements": test_reqs,
            "conflicts": conflicts,
            "interpretation_source": "llm_validated",
        }
    )
