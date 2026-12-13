"""Bounded model-driven AdVerdict agent loop with challenge-the-winner verification."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .comparisons import (
    AnalyzedComparison,
    analyze_ab_test,
    build_proposed_followup_test,
    compute_experiment_schedule,
    evaluate_peer_comparability,
)
from .llm import CallUsageRecord, LLMClient
from .media import MediaInspectionResult, MediaInspector, MediaSpec
from .metrics import PlacementMetrics, compute_placement_metrics
from .parser import LLMRuleExtraction, ParsedCaseRules, merge_and_validate_llm_rules
from .schemas import (
    ComparisonItem,
    CreativeRecommendationItem,
    EvidenceRefItem,
    MarketingRequest,
    OutputRecord,
)
from .solver import SolveResult, solve_budget_allocation
from .tools import EvidenceToolbox


PROMPT_VERSION = "adverdict_prompts_v1"


class RetrievalPlan(BaseModel):
    """Structured tool-selection plan emitted by the model before targeted inspection."""

    model_config = ConfigDict(extra="forbid")

    inspect_media_ad_ids: list[str] = Field(default_factory=list)
    inspect_video_segments: bool = True
    inspect_peer_benchmarks: bool = False
    preferred_audio_setting: str = "unknown"
    tz_offset_hours: int = 0
    focus_summary: str = ""


class LeaderObjection(BaseModel):
    """Model challenge against the current winning allocation."""

    model_config = ConfigDict(extra="forbid")

    has_material_objection: bool
    objection_summary: str
    target_scope_id: str | None = None
    target_ad_variant_id: str | None = None
    recommended_action: Literal["none", "inspect_media", "check_peer", "adjust_tz"] = "none"
    could_change_funding: bool = False


class CreativeActionDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ad_variant_id: str | None = None
    element: str
    proposed_change: str
    reference: str | None = None
    reason: str | None = None
    source_id: str | None = None


class ProposedTestDraft(BaseModel):
    model_config = ConfigDict(extra="forbid")

    arms: list[str]
    varied_element: str
    held_fixed: list[str]
    reporting_delay_days: int | None = None


class FinalNarrativeDraft(BaseModel):
    """Structured synthesis of creative actions, optional follow-up test, and rationale."""

    model_config = ConfigDict(extra="forbid")

    creative_recommendations: list[CreativeActionDraft] = Field(default_factory=list)
    proposed_test: ProposedTestDraft | None = None
    rationale: str


class CombinedInterpretAndPlan(BaseModel):
    """Two-call mode step 1: combined rule interpretation and selective retrieval plan."""

    model_config = ConfigDict(extra="forbid")

    rules: LLMRuleExtraction
    retrieval_plan: RetrievalPlan


class CombinedChallengeAndSynthesize(BaseModel):
    """Two-call mode step 2: combined winner objection and grounded narrative synthesis."""

    model_config = ConfigDict(extra="forbid")

    objection: LeaderObjection
    narrative: FinalNarrativeDraft


@dataclass
class CaseExecutionResult:
    record: OutputRecord
    trace: dict[str, Any]
    usage_records: list[CallUsageRecord] = field(default_factory=list)


def _format_ms_range(start_ms: int, end_ms: int) -> str:
    def _fmt(ms: int) -> str:
        s = ms // 1000
        return f"{s // 60:02d}:{s % 60:02d}"

    return f"{_fmt(start_ms)}–{_fmt(end_ms)}"


class AdVerdictAgent:
    """Bounded model-driven campaign analyst enforcing deterministic math and citation checks."""

    def __init__(
        self,
        *,
        toolbox: EvidenceToolbox,
        llm: LLMClient,
        media_inspector: MediaInspector,
        use_vision_for_media: bool = False,
        arch: str = "4call",
    ) -> None:
        self.toolbox = toolbox
        self.llm = llm
        self.media_inspector = media_inspector
        self.use_vision_for_media = use_vision_for_media
        self.arch = arch

    def run_case(self, req: MarketingRequest, *, run_id: str) -> CaseExecutionResult:
        usage_all: list[CallUsageRecord] = []
        trace_steps: list[dict[str, Any]] = []

        # Tool step 1: Retrieve brief, scopes, deliveries, and active limits visible by as_of
        brief = self.toolbox.get_campaign_brief(req.campaign_id)
        bundle = self.toolbox.build_case_evidence_bundle(req)
        raw_limits = {tuple(k.split(":")): v for k, v in bundle["limits_by_scope_ad"].items()}
        trace_steps.append(
            {
                "step": "retrieve_case_bundle",
                "case_id": req.case_id,
                "as_of": req.as_of.isoformat(),
                "scopes": [s["scope_id"] for s in bundle["scopes"]],
                "deliveries": [d["delivery_id"] for d in bundle["deliveries"]],
                "ab_tests": [t["comparison_id"] for t in bundle["ab_tests"]],
            }
        )

        active_limit_notes = [
            {"limit_id": v["active"]["limit_id"], "scope_id": k.split(":")[0], "ad_id": k.split(":")[1], "max_spend_usd": v["active"]["max_spend_usd"], "reason": v["active"]["reason"]}
            for k, v in bundle["limits_by_scope_ad"].items()
            if v.get("active")
        ]
        ad_catalog_brief = [
            {
                "ad_id": aid,
                "ad_source": ad["ad_source"],
                "has_media": bool(ad["media_path"]),
                "cta": ad["cta"],
                "copy_preview": (ad["ad_copy"] or "")[:120],
            }
            for aid, ad in sorted(bundle["ads"].items())
        ]

        if self.arch == "2call":
            comb1, u12 = self.llm.complete_structured(
                run_id=run_id,
                case_id=req.case_id,
                step="interpret_and_plan",
                system_prompt=(
                    "1) Extract structured operational rules strictly aligned with the explicit CSV fields. "
                    "Always use secondary_enforcement='per_placement' unless the secondary threshold/limit itself applies "
                    "across the combined/account-wide/portfolio pool rather than each placement individually (never choose "
                    "combined_portfolio merely because the question asks to report a combined count or cohort rate). Leave discrete_options=[] and "
                    "indivisible_blocks=false for normal cap-constrained budgets; only populate discrete_options when "
                    "fixed non-proratable options/bundles are stated. Leave per_placement_secondary_override_pct=null "
                    "unless a second distinct per-market percentage cap is stated (as 0-100 percent, e.g. 12.0, NEVER 0.12). "
                    "Set tz_offset_hours=0 unless a non-UTC offset is explicitly named. "
                    "Leave min_confirmed_outcomes=null unless the request specifies a minimum confirmed outcome floor for rollout funding (never copy test-arm needed_per_arm targets). "
                    "2) In retrieval_plan, select ONLY the ad_ids whose image/video/audio media must be inspected to answer the question. "
                    "3) CRITICAL BREVITY RULE: Set rules.notes='' and retrieval_plan.focus_summary='' (or <=8 words); NEVER write step-by-step explanations or prose inside any string field."
                ),
                user_prompt=json.dumps(
                    {
                        "case_id": req.case_id,
                        "question": req.question,
                        "as_of": req.as_of.isoformat(),
                        "decision_deadline": req.decision_deadline.isoformat(),
                        "objective": req.objective,
                        "budget_usd": str(req.budget_usd),
                        "secondary_metric": req.secondary_metric,
                        "secondary_operator": req.secondary_operator,
                        "secondary_limit_pct": str(req.secondary_limit_pct),
                        "brief_summary": brief.summary,
                        "active_limits": active_limit_notes,
                        "ads": ad_catalog_brief,
                        "has_video_segments": bool(bundle["video_segments_by_delivery"]),
                        "peer_count": len(bundle["peer_benchmarks"]),
                    },
                    ensure_ascii=False,
                ),
                response_model=CombinedInterpretAndPlan,
            )
            usage_all.extend(u12)
            rule_ext = comb1.rules
            plan = comb1.retrieval_plan
            rules: ParsedCaseRules = merge_and_validate_llm_rules(req, brief, raw_limits, rule_ext)
            trace_steps.append({"step": "interpret_request", "rules": rules.model_dump(mode="json"), "conflicts": rules.conflicts})
            trace_steps.append({"step": "select_retrieval_plan", "plan": plan.model_dump(mode="json")})
        else:
            # Model step 1: Interpret request + brief + active limits into validated operational rules
            rule_ext, u1 = self.llm.complete_structured(
                run_id=run_id,
                case_id=req.case_id,
                step="interpret_request",
                system_prompt=(
                    "Extract structured operational rules from the marketing request, brief, and active limits. "
                    "Align strictly with the explicit CSV fields. Always use secondary_enforcement='per_placement' "
                    "unless the secondary threshold/limit itself applies across the combined/account-wide/portfolio pool rather than each placement individually "
                    "(never choose combined_portfolio merely because the question asks to report a combined count or cohort rate). "
                    "Leave discrete_options=[] and indivisible_blocks=false for normal cap-constrained budgets; only populate "
                    "discrete_options when fixed non-proratable options/bundles are stated. Leave per_placement_secondary_override_pct=null "
                    "unless a second distinct per-market percentage cap is stated (expressed as 0-100 percent, e.g. 12.0, NEVER 0.12). "
                    "Set tz_offset_hours=0 unless a non-UTC offset is explicitly named. "
                    "Leave min_confirmed_outcomes=null unless the request specifies a minimum confirmed outcome floor for rollout funding (never copy test-arm needed_per_arm targets)."
                ),
                user_prompt=json.dumps(
                    {
                        "case_id": req.case_id,
                        "question": req.question,
                        "as_of": req.as_of.isoformat(),
                        "decision_deadline": req.decision_deadline.isoformat(),
                        "objective": req.objective,
                        "budget_usd": str(req.budget_usd),
                        "secondary_metric": req.secondary_metric,
                        "secondary_operator": req.secondary_operator,
                        "secondary_limit_pct": str(req.secondary_limit_pct),
                        "brief_summary": brief.summary,
                        "active_limits": active_limit_notes,
                    },
                    ensure_ascii=False,
                ),
                response_model=LLMRuleExtraction,
            )
            usage_all.extend(u1)
            rules = merge_and_validate_llm_rules(req, brief, raw_limits, rule_ext)
            trace_steps.append(
                {
                    "step": "interpret_request",
                    "rules": rules.model_dump(mode="json"),
                    "conflicts": rules.conflicts,
                }
            )

        # Re-query bundle if timezone offset differs from default UTC 0
        if rules.tz_offset_hours != 0:
            bundle = self.toolbox.build_case_evidence_bundle(req, tz_offset_hours=rules.tz_offset_hours)

        if self.arch != "2call":
            # Model step 2: Choose selective creative/peer inspection plan
            plan, u2 = self.llm.complete_structured(
                run_id=run_id,
                case_id=req.case_id,
                step="select_retrieval_plan",
                system_prompt=(
                    "Decide which ad creatives, video segments, or peer benchmarks require inspection "
                    "to answer the client request accurately."
                ),
                user_prompt=json.dumps(
                    {
                        "question": req.question,
                        "ads": ad_catalog_brief,
                        "has_video_segments": bool(bundle["video_segments_by_delivery"]),
                        "peer_count": len(bundle["peer_benchmarks"]),
                    },
                    ensure_ascii=False,
                ),
                response_model=RetrievalPlan,
            )
            usage_all.extend(u2)
            trace_steps.append({"step": "select_retrieval_plan", "plan": plan.model_dump(mode="json")})

        # Deterministic step 3: Compute exact placement metrics & solve feasible allocation
        placements: list[PlacementMetrics] = compute_placement_metrics(bundle, rules)
        solve_res: SolveResult = solve_budget_allocation(placements, rules)
        trace_steps.append(
            {
                "step": "solve_allocation",
                "allocations": [a.model_dump(mode="json") for a in solve_res.allocations],
                "unallocated_budget_usd": str(solve_res.unallocated_budget_usd),
                "tie_break_note": solve_res.tie_break_note,
                "held_reason": solve_res.held_reason,
            }
        )

        # Tool step 4: Selective creative & A/B inspection
        media_results: dict[str, MediaInspectionResult] = {}
        deliv_by_ad = {d["ad_id"]: d for d in bundle["deliveries"]}
        scope_by_id = {s["scope_id"]: s for s in bundle["scopes"]}
        for ad_id in plan.inspect_media_ad_ids:
            ad = bundle["ads"].get(ad_id)
            if not ad:
                continue
            d = deliv_by_ad.get(ad_id)
            sc = scope_by_id.get(d["scope_id"], {}) if d else {}
            vsegs = bundle["video_segments_by_delivery"].get(d["delivery_id"], []) if d else []
            win_ms = (vsegs[0]["segment_start_ms"], vsegs[0]["segment_end_ms"]) if vsegs else None
            spec = MediaSpec(
                ad_id=ad_id,
                media_rel_path=ad["media_path"],
                placement=sc.get("channel") or "",
                language=sc.get("language"),
                window_ms=win_ms,
                audio_setting=plan.preferred_audio_setting,
            )
            media_results[ad_id] = self.media_inspector.inspect(spec)

        ab_analyses: list[AnalyzedComparison] = [analyze_ab_test(t, rules) for t in bundle["ab_tests"]]
        peer_checks = [
            evaluate_peer_comparability(
                p,
                client_objective=rules.objective,
                client_scopes=[s for s in bundle["scopes"] if s.get("eligible") == 1],
            )
            for p in bundle["peer_benchmarks"]
        ] if plan.inspect_peer_benchmarks else []

        # Prepare rich context used by challenge & narrative steps
        vseg_flat = [
            seg
            for segs in bundle["video_segments_by_delivery"].values()
            for seg in segs
        ]
        funnel_events = {
            did: [o for o in olist if o.get("stage") == "funnel"]
            for did, olist in bundle["outcomes_by_delivery"].items()
            if any(o.get("stage") == "funnel" for o in olist)
        }
        experiment_schedules = []
        if rules.test_requirements and rules.test_requirements.slots:
            for slot in rules.test_requirements.slots:
                start_d = slot.start_date or req.as_of
                experiment_schedules.append(
                    compute_experiment_schedule(slot, start_date=start_d, decision_deadline=req.decision_deadline)
                )

        import re as _re
        for k_str, v_lim in bundle["limits_by_scope_ad"].items():
            act = v_lim.get("active")
            if act and act.get("reason"):
                m_crop = _re.search(r"top\s+(\d+)%\s+of\s+its\s+height", act["reason"], _re.IGNORECASE)
                if m_crop:
                    _, aid_crop = k_str.split(":", 1)
                    if aid_crop in bundle["ads"] and bundle["ads"][aid_crop]["media_path"]:
                        media_results[f"{aid_crop}_crop"] = self.media_inspector.inspect(
                            MediaSpec(
                                ad_id=aid_crop,
                                media_rel_path=bundle["ads"][aid_crop]["media_path"],
                                top_fraction=int(m_crop.group(1)) / 100.0,
                            )
                        )

        candidates_summary_payload = [
            {
                "scope_id": c.placement.scope_id,
                "region": c.placement.scope.get("region"),
                "ad_id": c.placement.ad_variant_id,
                "eligible": c.eligible,
                "ineligible_reasons": c.ineligible_reasons,
                "spend_usd": str(c.placement.spend_usd),
                "outcomes": c.placement.qualifying_outcomes,
                "primary": str(c.placement.primary_value) if c.placement.primary_value is not None else None,
                "unit_efficiency": str(c.unit_efficiency) if c.unit_efficiency is not None else None,
                "secondary_pct": str(c.placement.secondary_value_pct) if c.placement.secondary_value_pct is not None else None,
                "secondary_num": c.placement.secondary_numerator,
                "secondary_den": c.placement.secondary_denominator,
                "secondary_status": c.placement.secondary_status,
                "secondary_limit_pct": str(rules.secondary_limit_pct),
                "secondary_margin_pp": (
                    str((c.placement.secondary_value_pct - rules.secondary_limit_pct).quantize(Decimal("0.01")))
                    if c.placement.secondary_value_pct is not None
                    else None
                ),
                "max_tolerated_numerator": (
                    int((Decimal(c.placement.secondary_denominator) * rules.secondary_limit_pct / Decimal("100")).to_integral_value())
                    if (c.placement.secondary_denominator and rules.secondary_operator == "<=")
                    else None
                ),
                "active_limit_reason": c.placement.active_limit.get("reason") if c.placement.active_limit else None,
                "scheduled_limits": c.placement.scheduled_limits,
                "settles_on": c.placement.settles_on_dates,
            }
            for c in solve_res.candidates
        ]

        if self.arch == "2call":
            comb2, u34 = self.llm.complete_structured(
                run_id=run_id,
                case_id=req.case_id,
                step="challenge_and_synthesize",
                system_prompt=(
                    "1) In `objection`, challenge the leading allocation using ONLY retrieved evidence (check pending reports, "
                    "confounded comparisons, or uninspected media). Set recommended_action='none' unless a targeted media/peer/tz check is needed; keep objection_summary <=20 words. "
                    "2) In `narrative`, write crisp, concise, strictly evidence-grounded creative recommendations, an optional one-change "
                    "follow-up test (if requested or justified), and a concise rationale (<=120 words) covering: (a) the EXACT funded "
                    "allocations and unallocated_budget_usd from `allocations` (never invent different dollar amounts), "
                    "(b) the strongest rejected alternative and why it failed, (c) remaining uncertainty / pending reports, "
                    "and (d) what would release held budget. Check `ads` (`media_path`, `ad_copy`, `cta`) carefully so you "
                    "never confuse video vs text-only variants. In `creative_recommendations`, always include exact `source_id` "
                    "(`video-segment_02` or `ad_XX`) on every item, put human-readable timestamps "
                    "like `00:03–00:04` (from `video_segments`) or exact copy/visual detail in `reference`, never invent "
                    "unverified product attributes, and never propose changing a CTA to the exact value it already has. "
                    "For `proposed_test.arms`, name the control vs edited variant "
                    "(e.g., ['current opening', 'edited opening']). Only cite exact source_ids and values present in context."
                ),
                user_prompt=json.dumps(
                    {
                        "question": req.question,
                        "allocations": [a.model_dump(mode="json") for a in solve_res.allocations],
                        "unallocated_budget_usd": str(solve_res.unallocated_budget_usd),
                        "held_reason": solve_res.held_reason,
                        "tie_break_note": solve_res.tie_break_note,
                        "candidates_summary": candidates_summary_payload,
                        "funnel_events": funnel_events,
                        "test_feasibility": solve_res.test_feasibility,
                        "experiment_schedules": experiment_schedules,
                        "ads": bundle["ads"],
                        "scopes": bundle["scopes"],
                        "video_segments": vseg_flat,
                        "media_inspections": {
                            k: {
                                "media_kind": v.media_kind,
                                "technical_metadata": v.technical_metadata,
                                "visual_summary": v.visual_summary,
                                "audio_transcript": v.audio_transcript,
                                "inspection_gap": v.inspection_gap,
                            }
                            for k, v in media_results.items()
                        },
                        "ab_analyses": [a.finding for a in ab_analyses],
                        "peer_checks": peer_checks,
                    },
                    ensure_ascii=False,
                ),
                response_model=CombinedChallengeAndSynthesize,
            )
            usage_all.extend(u34)
            objection = comb2.objection
            draft = comb2.narrative
            trace_steps.append({"step": "challenge_winner", "objection": objection.model_dump(mode="json")})
            if objection.has_material_objection and objection.could_change_funding and objection.recommended_action != "none":
                if objection.recommended_action == "inspect_media" and objection.target_ad_variant_id:
                    aid = objection.target_ad_variant_id
                    if aid in bundle["ads"] and aid not in media_results:
                        media_results[aid] = self.media_inspector.inspect(
                            MediaSpec(ad_id=aid, media_rel_path=bundle["ads"][aid]["media_path"])
                        )
                elif objection.recommended_action == "check_peer" and not peer_checks:
                    peer_checks = [
                        evaluate_peer_comparability(
                            p,
                            client_objective=rules.objective,
                            client_scopes=[s for s in bundle["scopes"] if s.get("eligible") == 1],
                        )
                        for p in bundle["peer_benchmarks"]
                    ]
                solve_res = solve_budget_allocation(placements, rules)
                trace_steps.append(
                    {
                        "step": "targeted_recompute",
                        "action": objection.recommended_action,
                        "recomputed_unallocated_usd": str(solve_res.unallocated_budget_usd),
                    }
                )
        else:
            # Model step 5: Challenge the winning allocation (strongest evidence-based objection)
            objection, u3 = self.llm.complete_structured(
                run_id=run_id,
                case_id=req.case_id,
                step="challenge_winner",
                system_prompt=(
                    "Challenge the proposed leading allocation using ONLY the retrieved evidence. "
                    "Identify any uninspected cutoff, pending report, confounded comparison, or creative mismatch."
                ),
                user_prompt=json.dumps(
                    {
                        "question": req.question,
                        "allocations": [a.model_dump(mode="json") for a in solve_res.allocations],
                        "unallocated_budget_usd": str(solve_res.unallocated_budget_usd),
                        "candidates": [
                            {
                                "scope_id": c.placement.scope_id,
                                "ad_id": c.placement.ad_variant_id,
                                "eligible": c.eligible,
                                "ineligible_reasons": c.ineligible_reasons,
                                "primary_status": c.placement.primary_status,
                                "primary_value": str(c.placement.primary_value) if c.placement.primary_value is not None else None,
                                "secondary_status": c.placement.secondary_status,
                                "secondary_value_pct": str(c.placement.secondary_value_pct) if c.placement.secondary_value_pct is not None else None,
                                "secondary_meets": c.placement.secondary_meets_limit,
                                "settles_on": c.placement.settles_on_dates,
                            }
                            for c in solve_res.candidates
                        ],
                        "ab_analyses": [{"comparison_id": a.comparison_id, "claim_scope": a.claim_scope, "finding": a.finding} for a in ab_analyses],
                    },
                    ensure_ascii=False,
                ),
                response_model=LeaderObjection,
            )
            usage_all.extend(u3)
            trace_steps.append({"step": "challenge_winner", "objection": objection.model_dump(mode="json")})

            # Bounded 1-round targeted retrieval if objection could change funding
            if objection.has_material_objection and objection.could_change_funding:
                if objection.recommended_action == "inspect_media" and objection.target_ad_variant_id:
                    aid = objection.target_ad_variant_id
                    if aid in bundle["ads"] and aid not in media_results:
                        media_results[aid] = self.media_inspector.inspect(
                            MediaSpec(ad_id=aid, media_rel_path=bundle["ads"][aid]["media_path"])
                        )
                elif objection.recommended_action == "check_peer" and not peer_checks:
                    peer_checks = [
                        evaluate_peer_comparability(
                            p,
                            client_objective=rules.objective,
                            client_scopes=[s for s in bundle["scopes"] if s.get("eligible") == 1],
                        )
                        for p in bundle["peer_benchmarks"]
                    ]
                # Recompute solver cleanly after targeted inspection
                solve_res = solve_budget_allocation(placements, rules)
                trace_steps.append(
                    {
                        "step": "targeted_recompute",
                        "action": objection.recommended_action,
                        "recomputed_unallocated_usd": str(solve_res.unallocated_budget_usd),
                    }
                )

            # Model step 6: Draft creative recommendations, proposed test (if applicable), and concise rationale
            draft, u4 = self.llm.complete_structured(
                run_id=run_id,
                case_id=req.case_id,
                step="synthesize_narrative",
                system_prompt=(
                    "Write concise, strictly evidence-grounded creative recommendations, an optional one-change "
                    "follow-up test (if requested or justified), and a clear rationale explaining: (1) the EXACT funded "
                    "allocations and unallocated_budget_usd from `allocations` (never invent different dollar amounts), "
                    "(2) the strongest rejected alternative and why it failed, (3) remaining uncertainty / pending reports, "
                    "and (4) what would release held budget. Check `ads` (`media_path`, `ad_copy`, `cta`) carefully so you "
                    "never confuse video vs text-only variants. In `creative_recommendations`, always include exact `source_id` "
                    "(`video-segment_02` or `ad_XX`) on every item, put human-readable timestamps "
                    "like `00:03–00:04` (from `video_segments`) or exact copy/visual detail in `reference`, never invent "
                    "unverified product attributes, and never propose changing a CTA to the exact value it already has. "
                    "For `proposed_test.arms`, name the control vs edited variant "
                    "(e.g., ['current opening', 'edited opening']), keeping all other creative/audience/placement variables in `held_fixed`. "
                    "Only cite exact source_ids and values present in context."
                ),
                user_prompt=json.dumps(
                    {
                        "question": req.question,
                        "allocations": [a.model_dump(mode="json") for a in solve_res.allocations],
                        "unallocated_budget_usd": str(solve_res.unallocated_budget_usd),
                        "held_reason": solve_res.held_reason,
                        "tie_break_note": solve_res.tie_break_note,
                        "candidates_summary": candidates_summary_payload,
                        "funnel_events": funnel_events,
                        "test_feasibility": solve_res.test_feasibility,
                        "experiment_schedules": experiment_schedules,
                        "ads": bundle["ads"],
                        "scopes": bundle["scopes"],
                        "video_segments": vseg_flat,
                        "media_inspections": {
                            k: {
                                "media_kind": v.media_kind,
                                "technical_metadata": v.technical_metadata,
                                "visual_summary": v.visual_summary,
                                "audio_transcript": v.audio_transcript,
                                "inspection_gap": v.inspection_gap,
                            }
                            for k, v in media_results.items()
                        },
                        "ab_analyses": [a.finding for a in ab_analyses],
                        "peer_checks": peer_checks,
                        "objection": objection.objection_summary,
                    },
                    ensure_ascii=False,
                ),
                response_model=FinalNarrativeDraft,
            )
            usage_all.extend(u4)

        # Collect valid source IDs for strict citation validation before rendering
        valid_source_ids = self._collect_valid_source_ids(bundle, req.case_id)

        creative_items: list[CreativeRecommendationItem] = []
        for cr in draft.creative_recommendations:
            elem = (cr.element or "").strip()
            prop = (cr.proposed_change or "").strip()
            if not elem or not prop:
                continue
            sid = cr.source_id if (cr.source_id and cr.source_id in valid_source_ids) else None
            aid = cr.ad_variant_id if (cr.ad_variant_id and cr.ad_variant_id in bundle["ads"]) else None
            creative_items.append(
                CreativeRecommendationItem(
                    ad_variant_id=aid,
                    element=elem,
                    proposed_change=prop,
                    reference=cr.reference,
                    reason=cr.reason,
                    source_id=sid,
                )
            )

        comparison_items: list[ComparisonItem] = [a.item for a in ab_analyses]
        if draft.proposed_test is not None:
            pt = draft.proposed_test
            deadline_ok: bool | None = None
            if rules.test_requirements and rules.test_requirements.result_deadline and pt.reporting_delay_days is not None:
                from datetime import timedelta

                deadline_ok = (req.as_of + timedelta(days=pt.reporting_delay_days)) <= rules.test_requirements.result_deadline
            comparison_items.append(
                build_proposed_followup_test(
                    arms=pt.arms,
                    varied_element=pt.varied_element,
                    held_fixed=pt.held_fixed,
                    rules=rules,
                    available_for_test_usd=solve_res.unallocated_budget_usd,
                    reporting_delay_days=pt.reporting_delay_days,
                    test_deadline_ok=deadline_ok,
                )
            )

        decision_metrics = [p.to_decision_metric_item(rules) for p in placements]
        evidence_refs = self._build_verified_evidence_refs(req, bundle, placements, ab_analyses, vseg_flat, valid_source_ids)

        record = OutputRecord(
            case_id=req.case_id,
            allocations_json=solve_res.allocations,
            unallocated_budget_usd=float(solve_res.unallocated_budget_usd)
            if solve_res.unallocated_budget_usd != solve_res.unallocated_budget_usd.to_integral_value()
            else int(solve_res.unallocated_budget_usd),
            decision_metrics_json=decision_metrics,
            creative_recommendations_json=creative_items,
            comparisons_json=comparison_items,
            evidence_refs_json=evidence_refs,
            rationale=draft.rationale,
        )

        trace = {
            "run_id": run_id,
            "case_id": req.case_id,
            "campaign_id": req.campaign_id,
            "as_of": req.as_of.isoformat(),
            "provider": self.llm.provider_name,
            "model": self.llm.model_name,
            "prompt_version": PROMPT_VERSION,
            "steps": trace_steps,
            "valid_source_ids": sorted(valid_source_ids),
            "media_gaps": {k: v.inspection_gap for k, v in media_results.items() if v.inspection_gap},
        }
        return CaseExecutionResult(record=record, trace=trace, usage_records=usage_all)

    @staticmethod
    def _collect_valid_source_ids(bundle: dict[str, Any], case_id: str) -> set[str]:
        ids: set[str] = {case_id, bundle["brief"]["campaign_id"]}
        for s in bundle["scopes"]:
            ids.add(s["scope_id"])
        for d in bundle["deliveries"]:
            ids.add(d["delivery_id"])
        for aid in bundle["ads"]:
            ids.add(aid)
        for olist in bundle["outcomes_by_delivery"].values():
            for o in olist:
                ids.add(o["report_id"])
        for slist in bundle["secondary_by_delivery"].values():
            for s in slist:
                ids.add(s["report_id"])
        for bucket in bundle["limits_by_scope_ad"].values():
            if bucket.get("active"):
                ids.add(bucket["active"]["limit_id"])
        for segs in bundle["video_segments_by_delivery"].values():
            for seg in segs:
                ids.add(seg["segment_report_id"])
        for t in bundle["ab_tests"]:
            ids.add(t["comparison_id"])
        for p in bundle["peer_benchmarks"]:
            ids.add(p["ad"]["ad_id"])
            ids.add(p["delivery"]["delivery_id"])
        return ids

    @staticmethod
    def _build_verified_evidence_refs(
        req: MarketingRequest,
        bundle: dict[str, Any],
        placements: list[PlacementMetrics],
        ab_analyses: list[AnalyzedComparison],
        vsegs: list[dict[str, Any]],
        valid_source_ids: set[str],
    ) -> list[EvidenceRefItem]:
        refs: list[EvidenceRefItem] = [
            EvidenceRefItem(
                source_id=req.case_id,
                detail=f"Budget ${req.budget_usd}, objective={req.objective}, secondary={req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%, as_of={req.as_of.isoformat()}",
            )
        ]
        seen: set[str] = {req.case_id}

        for s in bundle["scopes"]:
            sid = s["scope_id"]
            if sid not in seen and sid in valid_source_ids:
                seen.add(sid)
                refs.append(
                    EvidenceRefItem(
                        source_id=sid,
                        detail=f"Region={s['region'] or s['country']}, eligible={s['eligible']}, max_spend_usd={s['max_spend_usd']}",
                    )
                )

        for p in placements:
            for did in p.delivery_ids:
                if did not in seen and did in valid_source_ids:
                    seen.add(did)
                    refs.append(
                        EvidenceRefItem(
                            source_id=did,
                            detail=f"{p.ad_variant_id} in {p.scope_id}: spend ${p.spend_usd}, impressions={p.impressions}, clicks={p.clicks}",
                        )
                    )
            for rid in p.outcome_report_ids:
                if rid not in seen and rid in valid_source_ids:
                    seen.add(rid)
                    refs.append(
                        EvidenceRefItem(
                            source_id=rid,
                            detail=f"Outcome status={p.primary_status}, qualifying_outcomes={p.qualifying_outcomes}",
                        )
                    )
            for rid in p.secondary_report_ids:
                if rid not in seen and rid in valid_source_ids:
                    seen.add(rid)
                    refs.append(
                        EvidenceRefItem(
                            source_id=rid,
                            detail=f"Secondary {p.secondary_numerator}/{p.secondary_denominator} (status={p.secondary_status})",
                        )
                    )
            if p.active_limit and p.active_limit["limit_id"] not in seen:
                lid = p.active_limit["limit_id"]
                seen.add(lid)
                refs.append(
                    EvidenceRefItem(
                        source_id=lid,
                        detail=f"Active cap for {p.scope_id}:{p.ad_variant_id}: max_spend_usd={p.active_limit['max_spend_usd']}",
                    )
                )

        for ab in ab_analyses:
            if ab.comparison_id not in seen and ab.comparison_id in valid_source_ids:
                seen.add(ab.comparison_id)
                refs.append(EvidenceRefItem(source_id=ab.comparison_id, detail=ab.finding[:200]))

        for seg in vsegs:
            srid = seg["segment_report_id"]
            if srid not in seen and srid in valid_source_ids:
                seen.add(srid)
                refs.append(
                    EvidenceRefItem(
                        source_id=srid,
                        detail=f"Video segment {_format_ms_range(seg['segment_start_ms'], seg['segment_end_ms'])}: {seg['playbacks_at_start']}->{seg['playbacks_at_end']} playbacks, {seg['cta_clicks']} CTA clicks",
                    )
                )
        return refs
