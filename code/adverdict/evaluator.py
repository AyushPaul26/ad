"""Independent source-reopening evaluator auditing traces and final output.csv."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from .comparisons import analyze_ab_test
from .db import open_readonly_sqlite
from .metrics import PlacementMetrics, check_secondary_limit, compute_combined_secondary, compute_placement_metrics
from .parser import ParsedCaseRules, parse_rules_deterministic
from .schemas import MarketingRequest, OutputRecord
from .solver import solve_budget_allocation
from .tools import EvidenceToolbox, is_on_or_before


VerdictStatus = Literal["PASS", "REVIEW", "FAIL"]


@dataclass
class AuditFinding:
    category: str  # retrieval | arithmetic | eligibility | budget | objective | creative_causal | test_feasibility | trace
    severity: Literal["error", "review"]
    message: str


@dataclass
class CaseAuditVerdict:
    case_id: str
    verdict: VerdictStatus
    findings: list[AuditFinding] = field(default_factory=list)
    relevant_steps: list[str] = field(default_factory=list)
    compared_with_sample: dict[str, Any] | None = None


class IndependentEvaluator:
    """Audits OutputRecord + optional CaseTrace by reopening raw SQLite sources independently."""

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = dataset_dir.resolve()
        self.toolbox = EvidenceToolbox(self.dataset_dir)

    def _lookup_source_metadata(self, source_id: str) -> tuple[str | None, dict[str, Any] | None]:
        """Reopen raw SQLite tables directly to resolve any cited source_id and its dates/scope."""
        if source_id.startswith("case_"):
            return "case", {"case_id": source_id}
        if source_id.startswith("campaign_"):
            return "campaign", {"campaign_id": source_id}
        if source_id.startswith("scope_"):
            with open_readonly_sqlite(self.dataset_dir / "case_scopes.sqlite") as conn:
                r = conn.execute("SELECT * FROM case_scopes WHERE scope_id = ?", (source_id,)).fetchone()
                return ("scope", dict(r)) if r else (None, None)
        if source_id.startswith("delivery_"):
            with open_readonly_sqlite(self.dataset_dir / "delivery_report.sqlite") as conn:
                r = conn.execute("SELECT * FROM delivery_report WHERE delivery_id = ?", (source_id,)).fetchone()
                return ("delivery", dict(r)) if r else (None, None)
        if source_id.startswith("ad-limit_"):
            with open_readonly_sqlite(self.dataset_dir / "ad_limits.sqlite") as conn:
                r = conn.execute("SELECT * FROM ad_limits WHERE limit_id = ?", (source_id,)).fetchone()
                return ("ad_limit", dict(r)) if r else (None, None)
        if source_id.startswith("ad_"):
            with open_readonly_sqlite(self.dataset_dir / "ads.sqlite") as conn:
                r = conn.execute("SELECT * FROM ads WHERE ad_id = ?", (source_id,)).fetchone()
                return ("ad", dict(r)) if r else (None, None)
        if source_id.startswith("outcome-report_"):
            with open_readonly_sqlite(self.dataset_dir / "outcome_reports.sqlite") as conn:
                r = conn.execute("SELECT * FROM outcome_reports WHERE report_id = ?", (source_id,)).fetchone()
                return ("outcome_report", dict(r)) if r else (None, None)
        if source_id.startswith("secondary-report_"):
            with open_readonly_sqlite(self.dataset_dir / "secondary_reports.sqlite") as conn:
                r = conn.execute("SELECT * FROM secondary_reports WHERE report_id = ?", (source_id,)).fetchone()
                return ("secondary_report", dict(r)) if r else (None, None)
        if source_id.startswith("ab-test_"):
            with open_readonly_sqlite(self.dataset_dir / "ab_tests.sqlite") as conn:
                rows = conn.execute("SELECT * FROM ab_tests WHERE comparison_id = ?", (source_id,)).fetchall()
                return ("ab_test", {"rows": [dict(x) for x in rows]}) if rows else (None, None)
        if source_id.startswith("video-segment_"):
            with open_readonly_sqlite(self.dataset_dir / "video_segment_metrics.sqlite") as conn:
                r = conn.execute("SELECT * FROM video_segment_metrics WHERE segment_report_id = ?", (source_id,)).fetchone()
                return ("video_segment", dict(r)) if r else (None, None)
        return None, None

    def audit_case(
        self,
        req: MarketingRequest,
        record: OutputRecord,
        trace: dict[str, Any] | None = None,
        sample_reference: OutputRecord | None = None,
    ) -> CaseAuditVerdict:
        """Independently audit one case against raw dataset records without trusting solver pass flags."""
        findings: list[AuditFinding] = []
        relevant_steps: list[str] = []

        if record.case_id != req.case_id:
            findings.append(AuditFinding("trace", "error", f"Output case_id {record.case_id!r} != request {req.case_id!r}."))

        # Re-query source bundle independently using req.as_of
        brief = self.toolbox.get_campaign_brief(req.campaign_id)
        bundle = self.toolbox.build_case_evidence_bundle(req)
        raw_limits = {tuple(k.split(":")): v for k, v in bundle["limits_by_scope_ad"].items()}
        rules: ParsedCaseRules = parse_rules_deterministic(req, brief, raw_limits)
        if trace and isinstance(trace.get("steps"), list):
            for st in trace["steps"]:
                relevant_steps.append(str(st.get("step")))
                if st.get("step") == "interpret_request":
                    tr_rules = st.get("rules") or {}
                    if tr_rules.get("tz_offset_hours", 0) != 0:
                        bundle = self.toolbox.build_case_evidence_bundle(req, tz_offset_hours=int(tr_rules["tz_offset_hours"]))
                        raw_limits = {tuple(k.split(":")): v for k, v in bundle["limits_by_scope_ad"].items()}
                        rules = parse_rules_deterministic(req, brief, raw_limits).model_copy(
                            update={"tz_offset_hours": int(tr_rules["tz_offset_hours"])}
                        )
                    if tr_rules.get("conflicts"):
                        findings.append(
                            AuditFinding("trace", "review", f"Rule interpretation conflicts flagged: {tr_rules['conflicts']}")
                        )

        expected_placements = compute_placement_metrics(bundle, rules)
        expected_map: dict[tuple[str, str], PlacementMetrics] = {
            (p.scope_id, p.ad_variant_id): p for p in expected_placements
        }
        scope_map = {s["scope_id"]: s for s in bundle["scopes"]}
        valid_case_delivery_ids = {d["delivery_id"] for d in bundle["deliveries"]}
        valid_peer_delivery_ids = {p["delivery"]["delivery_id"] for p in bundle["peer_benchmarks"]}
        valid_case_ad_ids = set(bundle["ads"].keys()) | {p["ad"]["ad_id"] for p in bundle["peer_benchmarks"]}

        # 1. Audit evidence_refs_json (reopen each cited source_id directly)
        for ev in record.evidence_refs_json:
            kind, meta = self._lookup_source_metadata(ev.source_id)
            if kind is None or meta is None:
                findings.append(AuditFinding("retrieval", "error", f"Cited source_id {ev.source_id!r} does not exist in dataset."))
                continue
            if kind == "case" and ev.source_id != req.case_id:
                findings.append(AuditFinding("retrieval", "error", f"Swapped case citation: cited {ev.source_id} for {req.case_id}."))
            elif kind == "scope" and meta["case_id"] is not None and meta["case_id"] != req.case_id:
                findings.append(AuditFinding("retrieval", "error", f"Swapped scope citation: {ev.source_id} belongs to {meta['case_id']}, not {req.case_id}."))
            elif kind == "delivery" and ev.source_id not in valid_case_delivery_ids and ev.source_id not in valid_peer_delivery_ids:
                findings.append(AuditFinding("retrieval", "error", f"Swapped delivery citation: {ev.source_id} is outside {req.case_id} scopes/peers."))
            elif kind in ("outcome_report", "secondary_report", "video_segment"):
                if not is_on_or_before(meta["reported_on"], req.as_of, tz_offset_hours=rules.tz_offset_hours):
                    findings.append(AuditFinding("retrieval", "error", f"Late report cited: {ev.source_id} reported_on={meta['reported_on']} > as_of={req.as_of}."))
                if meta["delivery_id"] not in valid_case_delivery_ids and meta["delivery_id"] not in valid_peer_delivery_ids:
                    findings.append(AuditFinding("retrieval", "error", f"Swapped report citation: {ev.source_id} belongs to unrelated delivery {meta['delivery_id']}."))
            elif kind == "ad_limit":
                if not is_on_or_before(meta["reported_on"], req.as_of, tz_offset_hours=rules.tz_offset_hours):
                    findings.append(AuditFinding("retrieval", "error", f"Late ad_limit cited: {ev.source_id} reported_on={meta['reported_on']} > as_of={req.as_of}."))
                if not is_on_or_before(meta["effective_on"], req.as_of, tz_offset_hours=rules.tz_offset_hours):
                    findings.append(AuditFinding("retrieval", "error", f"Future effective ad_limit treated as active: {ev.source_id} effective_on={meta['effective_on']} > as_of={req.as_of}."))
                if meta["scope_id"] not in scope_map:
                    findings.append(AuditFinding("retrieval", "error", f"Swapped ad_limit citation: {ev.source_id} scope {meta['scope_id']} not in {req.case_id}."))
            elif kind == "ab_test":
                rows = meta["rows"]
                if any(not is_on_or_before(r["reported_on"], req.as_of, tz_offset_hours=rules.tz_offset_hours) for r in rows):
                    findings.append(AuditFinding("retrieval", "error", f"Late A/B test cited: {ev.source_id} reported after {req.as_of}."))
                if not any(r["delivery_id"] in valid_case_delivery_ids for r in rows):
                    findings.append(AuditFinding("retrieval", "error", f"Swapped A/B test citation: {ev.source_id} has no delivery in {req.case_id}."))

        # 2. Audit decision_metrics_json arithmetic & status
        for dm in record.decision_metrics_json:
            key = (dm.scope.scope_id, dm.ad_variant_id)
            exp = expected_map.get(key)
            if exp is None:
                findings.append(AuditFinding("arithmetic", "error", f"Metric entry references unknown placement {key} for {req.case_id}."))
                continue
            exp_dm = exp.to_decision_metric_item(rules)
            if dm.primary.status != exp_dm.primary.status:
                findings.append(AuditFinding("arithmetic", "error", f"Primary status mismatch on {key}: got {dm.primary.status}, expected {exp_dm.primary.status}."))
            elif dm.primary.value is not None and exp_dm.primary.value is not None:
                if abs(Decimal(str(dm.primary.value)) - Decimal(str(exp_dm.primary.value))) > Decimal("0.02"):
                    findings.append(AuditFinding("arithmetic", "error", f"Incorrect primary metric on {key}: got {dm.primary.value}, expected {exp_dm.primary.value}."))
            elif (dm.primary.value is None) != (exp_dm.primary.value is None):
                findings.append(AuditFinding("arithmetic", "error", f"Primary value null mismatch on {key}."))

            if dm.secondary.status != exp_dm.secondary.status:
                findings.append(AuditFinding("arithmetic", "error", f"Secondary status mismatch on {key}: got {dm.secondary.status}, expected {exp_dm.secondary.status}."))
            elif dm.secondary.value is not None and exp_dm.secondary.value is not None:
                if abs(Decimal(str(dm.secondary.value)) - Decimal(str(exp_dm.secondary.value))) > Decimal("0.02"):
                    findings.append(AuditFinding("arithmetic", "error", f"Incorrect secondary rate on {key}: got {dm.secondary.value}, expected {exp_dm.secondary.value}."))
            if dm.secondary.meets_limit != exp_dm.secondary.meets_limit:
                findings.append(AuditFinding("arithmetic", "error", f"Incorrect meets_limit on {key}: got {dm.secondary.meets_limit}, expected {exp_dm.secondary.meets_limit}."))

        # 3 & 4. Audit allocations, eligibility, caps, secondary limit, and budget conservation
        total_alloc = Decimal("0")
        scope_spend: dict[str, Decimal] = {}
        allocated_placements: list[PlacementMetrics] = []
        for alloc in record.allocations_json:
            amt = Decimal(str(alloc.allocation_usd))
            total_alloc += amt
            sid = alloc.scope.scope_id
            aid = alloc.ad_variant_id
            scope_spend[sid] = scope_spend.get(sid, Decimal("0")) + amt

            sc = scope_map.get(sid)
            if sc is None:
                findings.append(AuditFinding("eligibility", "error", f"Allocated to wrong/unknown scope {sid}."))
                continue
            if int(sc.get("eligible") or 0) != 1:
                findings.append(AuditFinding("eligibility", "error", f"Allocated ${amt} to ineligible placement {sid} (eligible=0)."))

            p = expected_map.get((sid, aid))
            if p is None:
                findings.append(AuditFinding("eligibility", "error", f"No delivery evidence for {aid} in {sid}."))
                continue
            allocated_placements.append(p)
            if p.primary_status != "confirmed":
                findings.append(AuditFinding("eligibility", "error", f"Allocated to non-confirmed placement {(sid, aid)} (primary={p.primary_status})."))
            if rules.secondary_enforcement == "per_placement" and p.secondary_meets_limit is not True:
                findings.append(AuditFinding("eligibility", "error", f"Allocated to placement {(sid, aid)} violating secondary limit (status={p.secondary_status}, meets={p.secondary_meets_limit})."))
            if p.active_limit is not None:
                if p.active_limit.get("remaining_capacity") == 0:
                    findings.append(AuditFinding("budget", "error", f"Allocated to zero-capacity placement {(sid, aid)} ({p.active_limit['limit_id']})."))
                elif p.active_limit.get("max_spend_usd") is not None and amt > Decimal(str(p.active_limit["max_spend_usd"])):
                    findings.append(AuditFinding("budget", "error", f"Overspend on {(sid, aid)}: allocated ${amt} > active limit ${p.active_limit['max_spend_usd']}."))

        for sid, s_amt in scope_spend.items():
            sc = scope_map.get(sid)
            if sc and sc.get("max_spend_usd") is not None and s_amt > Decimal(str(sc["max_spend_usd"])):
                findings.append(AuditFinding("budget", "error", f"Overspend on scope {sid}: allocated ${s_amt} > scope max_spend_usd ${sc['max_spend_usd']}."))

        if rules.secondary_enforcement == "combined_portfolio" and allocated_placements:
            _, st, meets = compute_combined_secondary(allocated_placements, rules)
            if st != "confirmed" or meets is not True:
                findings.append(AuditFinding("eligibility", "error", f"Combined portfolio secondary limit failed (status={st}, meets={meets})."))

        unalloc = Decimal(str(record.unallocated_budget_usd))
        if total_alloc + unalloc != rules.budget_usd:
            findings.append(AuditFinding("budget", "error", f"Budget conservation failed: allocated ${total_alloc} + unallocated ${unalloc} != budget ${rules.budget_usd}."))
        if total_alloc > rules.budget_usd:
            findings.append(AuditFinding("budget", "error", f"Total allocated ${total_alloc} exceeds budget ${rules.budget_usd}."))

        # 5. Audit objective optimality vs solver
        expected_solve = solve_budget_allocation(expected_placements, rules)
        exp_total = sum((Decimal(str(a.allocation_usd)) for a in expected_solve.allocations), Decimal("0"))
        if not any(f.category in ("eligibility", "budget", "arithmetic") and f.severity == "error" for f in findings):
            got_set = {(a.scope.scope_id, a.ad_variant_id, Decimal(str(a.allocation_usd))) for a in record.allocations_json}
            exp_set = {(a.scope.scope_id, a.ad_variant_id, Decimal(str(a.allocation_usd))) for a in expected_solve.allocations}
            if got_set != exp_set:
                if abs(total_alloc - exp_total) <= Decimal("0.01"):
                    findings.append(AuditFinding("objective", "review", f"Alternative allocation differs from solver baseline ({sorted(got_set)} vs {sorted(exp_set)}); check tie-break justification."))
                else:
                    findings.append(AuditFinding("objective", "error", f"Suboptimal allocation: total ${total_alloc} vs optimal feasible ${exp_total}."))

        # 6. Audit creative recommendations & causal support in comparisons
        for cr in record.creative_recommendations_json:
            if cr.ad_variant_id is not None and cr.ad_variant_id not in valid_case_ad_ids:
                findings.append(AuditFinding("creative_causal", "error", f"Creative recommendation references invalid ad_variant_id {cr.ad_variant_id!r}."))
            if cr.source_id is not None:
                skind, _ = self._lookup_source_metadata(cr.source_id)
                if skind is None:
                    findings.append(AuditFinding("creative_causal", "error", f"Creative recommendation cites non-existent source_id {cr.source_id!r}."))

        ab_by_id = {t["comparison_id"]: t for t in bundle["ab_tests"]}
        for cmp_item in record.comparisons_json:
            if cmp_item.status == "analyzed":
                if not cmp_item.comparison_id or cmp_item.comparison_id not in ab_by_id:
                    findings.append(AuditFinding("creative_causal", "error", f"Analyzed comparison {cmp_item.comparison_id!r} not visible/valid for {req.case_id} by {req.as_of}."))
                    continue
                analyzed = analyze_ab_test(ab_by_id[cmp_item.comparison_id], rules)
                if analyzed.is_confounded:
                    finding_low = (cmp_item.finding or "").lower()
                    claims_isolated = ("isolated" in finding_low or "solely" in finding_low or "alone caused" in finding_low) and "bundle" not in finding_low
                    missing_varied = len(analyzed.varied) >= 2 and len(cmp_item.varied) < len(analyzed.varied)
                    discloses_confound = any(
                        kw in finding_low for kw in ("confound", "expansion", "randomiz", "bundle", "cannot isolate", "unpoolable")
                    )
                    if missing_varied or claims_isolated or not discloses_confound:
                        findings.append(
                            AuditFinding(
                                "creative_causal",
                                "error",
                                f"Unsupported causal claim on confounded comparison {cmp_item.comparison_id}: {analyzed.confound_reasons}",
                            )
                        )
            elif cmp_item.status == "proposed":
                if len(cmp_item.varied) > 1:
                    findings.append(AuditFinding("test_feasibility", "review", f"Proposed test varies multiple elements ({cmp_item.varied}); prefer single-variable test."))
                if cmp_item.available_for_test_usd is not None:
                    if Decimal(str(cmp_item.available_for_test_usd)) != unalloc:
                        findings.append(AuditFinding("test_feasibility", "error", f"Proposed test available_for_test_usd={cmp_item.available_for_test_usd} != unallocated_budget_usd={unalloc}."))
                if cmp_item.estimated_cost_usd is not None and cmp_item.available_for_test_usd is not None and cmp_item.fits_budget is not None:
                    expected_fit = Decimal(str(cmp_item.available_for_test_usd)) >= Decimal(str(cmp_item.estimated_cost_usd))
                    if cmp_item.fits_budget != expected_fit:
                        findings.append(AuditFinding("test_feasibility", "error", f"Test fits_budget={cmp_item.fits_budget} contradicts cost/available ({cmp_item.estimated_cost_usd} vs {cmp_item.available_for_test_usd})."))

        # Check trace media gap disclosure if creative rec touches an uninspected modality
        if trace and trace.get("media_gaps") and record.creative_recommendations_json:
            for cr in record.creative_recommendations_json:
                if cr.ad_variant_id and cr.ad_variant_id in trace["media_gaps"]:
                    gap_msg = str(trace["media_gaps"][cr.ad_variant_id]).lower()
                    elem_l = cr.element.lower()
                    muted_audio_only = "served muted" in gap_msg and "audio track ignored" in gap_msg
                    touches_audio = any(k in elem_l for k in ("audio", "sound", "voiceover", "music"))
                    if muted_audio_only:
                        if touches_audio:
                            findings.append(AuditFinding("creative_causal", "review", f"Creative rec touches audio element for {cr.ad_variant_id} while audio was muted/ignored."))
                    elif "visual" in elem_l or touches_audio:
                        findings.append(AuditFinding("creative_causal", "review", f"Creative rec touches visual element for {cr.ad_variant_id} while media gap recorded."))

        # Optional comparison against sample_output.csv (EVALUATION ONLY)
        sample_cmp: dict[str, Any] | None = None
        if sample_reference is not None:
            got_alloc = {(a.scope.scope_id, a.ad_variant_id): float(a.allocation_usd) for a in record.allocations_json}
            ref_alloc = {(a.scope.scope_id, a.ad_variant_id): float(a.allocation_usd) for a in sample_reference.allocations_json}
            alloc_match = got_alloc == ref_alloc and float(record.unallocated_budget_usd) == float(sample_reference.unallocated_budget_usd)
            sample_cmp = {
                "allocation_exact_match": alloc_match,
                "got_allocations": got_alloc,
                "ref_allocations": ref_alloc,
                "got_unallocated": float(record.unallocated_budget_usd),
                "ref_unallocated": float(sample_reference.unallocated_budget_usd),
                "classification": "exact_match" if alloc_match else ("valid_alternative" if not any(f.severity == "error" for f in findings) else "error"),
            }

        if any(f.severity == "error" for f in findings):
            verdict: VerdictStatus = "FAIL"
        elif any(f.severity == "review" for f in findings):
            verdict = "REVIEW"
        else:
            verdict = "PASS"

        return CaseAuditVerdict(
            case_id=req.case_id,
            verdict=verdict,
            findings=findings,
            relevant_steps=relevant_steps,
            compared_with_sample=sample_cmp,
        )


def evaluate_run(
    *,
    dataset_dir: Path,
    requests: list[MarketingRequest],
    records: list[OutputRecord],
    traces_by_case: dict[str, dict[str, Any]] | None = None,
    sample_references: dict[str, OutputRecord] | None = None,
) -> dict[str, Any]:
    """Audit all requests and summarize verdict counts and failure categories."""
    evaluator = IndependentEvaluator(dataset_dir)
    rec_by_id = {r.case_id: r for r in records}
    verdicts: list[CaseAuditVerdict] = []
    counts = {"PASS": 0, "REVIEW": 0, "FAIL": 0}
    category_counts: dict[str, int] = {}

    for req in requests:
        rec = rec_by_id.get(req.case_id)
        if rec is None:
            v = CaseAuditVerdict(
                case_id=req.case_id,
                verdict="FAIL",
                findings=[AuditFinding("trace", "error", "Missing output record for case_id.")],
            )
        else:
            v = evaluator.audit_case(
                req,
                rec,
                trace=(traces_by_case or {}).get(req.case_id),
                sample_reference=(sample_references or {}).get(req.case_id),
            )
        verdicts.append(v)
        counts[v.verdict] += 1
        for f in v.findings:
            if f.severity == "error":
                category_counts[f.category] = category_counts.get(f.category, 0) + 1

    return {
        "total": len(requests),
        "counts": counts,
        "error_categories": category_counts,
        "verdicts": verdicts,
    }
