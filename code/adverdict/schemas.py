"""Typed data models for AdVerdict inputs, evidence, and output.csv contract."""

from __future__ import annotations

import math
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


MetricStatus = Literal["confirmed", "pending", "unavailable", "partial_window", "projected"]
SecondaryOperator = Literal["<=", ">="]
ObjectiveType = Literal["cost_per_outcome", "max_confirmed_outcomes", "net_value"]


def ensure_finite_decimal(value: Any, *, allow_none: bool = False) -> Decimal | None:
    """Convert a scalar numeric input into a finite Decimal, rejecting NaN/Inf."""
    if value is None or value == "":
        if allow_none:
            return None
        raise ValueError("Missing numeric value where finite number is required")
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid numeric value")
    try:
        dec = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"Invalid numeric value: {value!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"Non-finite numeric value is disallowed: {value!r}")
    return dec


def ensure_finite_number(value: Any, *, allow_none: bool = False) -> int | float | None:
    """Validate that a numeric field is finite and return clean int/float."""
    if value is None:
        if allow_none:
            return None
        raise ValueError("Missing numeric value")
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid numeric value")
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"Non-finite Decimal is disallowed: {value!r}")
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float is disallowed: {value!r}")
        return int(value) if value.is_integer() else value
    dec = ensure_finite_decimal(value, allow_none=allow_none)
    assert dec is not None
    return int(dec) if dec == dec.to_integral_value() else float(dec)


class MarketingRequest(BaseModel):
    """Validated row from marketing_requests.csv or sample_marketing_requests.csv."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    campaign_id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    as_of: date
    decision_deadline: date
    budget_usd: Decimal
    objective: ObjectiveType
    success_event: str = Field(min_length=1)
    outcome_value_usd: Decimal | None = None
    incentive_cost_usd: Decimal | None = None
    secondary_metric: str = Field(min_length=1)
    secondary_operator: SecondaryOperator
    secondary_limit_pct: Decimal

    @field_validator("budget_usd", "secondary_limit_pct", mode="before")
    @classmethod
    def _val_req_dec(cls, v: Any) -> Decimal:
        d = ensure_finite_decimal(v, allow_none=False)
        assert d is not None
        return d

    @field_validator("outcome_value_usd", "incentive_cost_usd", mode="before")
    @classmethod
    def _val_opt_dec(cls, v: Any) -> Decimal | None:
        return ensure_finite_decimal(v, allow_none=True)

    @field_validator("budget_usd")
    @classmethod
    def _non_negative_budget(cls, v: Decimal) -> Decimal:
        if v < Decimal("0"):
            raise ValueError("budget_usd cannot be negative")
        return v


class CampaignBrief(BaseModel):
    """Parsed campaign brief from dataset/campaign_briefs/*.md."""

    model_config = ConfigDict(extra="forbid")

    campaign_id: str
    title: str
    source_path: str
    summary: str
    primary_metric_text: str | None = None
    qualifying_outcome_text: str | None = None
    total_budget_text: str | None = None
    testing_allowance_text: str | None = None
    decision_deadline_text: str | None = None
    raw_markdown: str


class ScopeRef(BaseModel):
    model_config = ConfigDict(extra="allow")

    scope_id: str = Field(min_length=1)


class AllocationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ad_variant_id: str = Field(min_length=1)
    scope: ScopeRef
    allocation_usd: int | float

    @field_validator("allocation_usd", mode="before")
    @classmethod
    def _val_amount(cls, v: Any) -> int | float:
        num = ensure_finite_number(v, allow_none=False)
        assert num is not None
        if num < 0:
            raise ValueError("allocation_usd must be >= 0")
        return num


class PrimaryMetric(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    value: int | float | None = None
    unit: str = Field(min_length=1)
    status: MetricStatus

    @field_validator("value", mode="before")
    @classmethod
    def _val_value(cls, v: Any) -> int | float | None:
        return ensure_finite_number(v, allow_none=True)


class SecondaryMetric(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    value: int | float | None = None
    unit: str = Field(min_length=1)
    status: MetricStatus
    operator: SecondaryOperator
    limit: int | float
    meets_limit: bool | None = None
    numerator: int | None = None
    denominator: int | None = None

    @field_validator("value", mode="before")
    @classmethod
    def _val_value(cls, v: Any) -> int | float | None:
        return ensure_finite_number(v, allow_none=True)

    @field_validator("limit", mode="before")
    @classmethod
    def _val_limit(cls, v: Any) -> int | float:
        num = ensure_finite_number(v, allow_none=False)
        assert num is not None
        return num


class DecisionMetricItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    ad_variant_id: str = Field(min_length=1)
    scope: ScopeRef
    spend_usd: int | float | None = None
    qualifying_outcomes: int | None = None
    primary: PrimaryMetric
    secondary: SecondaryMetric

    @field_validator("spend_usd", mode="before")
    @classmethod
    def _val_spend(cls, v: Any) -> int | float | None:
        return ensure_finite_number(v, allow_none=True)


class CreativeRecommendationItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    ad_variant_id: str | None = None
    element: str = Field(min_length=1)
    proposed_change: str = Field(min_length=1)
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None


class ComparisonItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    status: Literal["analyzed", "proposed"]
    comparison_id: str | None = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: int | float | None = None
    available_for_test_usd: int | float | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None

    @field_validator("estimated_cost_usd", "available_for_test_usd", mode="before")
    @classmethod
    def _val_opt_num(cls, v: Any) -> int | float | None:
        return ensure_finite_number(v, allow_none=True)


class EvidenceRefItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(min_length=1)
    detail: str = Field(min_length=1)


class OutputRecord(BaseModel):
    """Typed output record matching one row of output.csv."""

    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=1)
    allocations_json: list[AllocationItem]
    unallocated_budget_usd: int | float
    decision_metrics_json: list[DecisionMetricItem]
    creative_recommendations_json: list[CreativeRecommendationItem]
    comparisons_json: list[ComparisonItem]
    evidence_refs_json: list[EvidenceRefItem]
    rationale: str = Field(min_length=1)

    @field_validator("unallocated_budget_usd", mode="before")
    @classmethod
    def _val_unalloc(cls, v: Any) -> int | float:
        num = ensure_finite_number(v, allow_none=False)
        assert num is not None
        if num < 0:
            raise ValueError("unallocated_budget_usd cannot be negative")
        return num
