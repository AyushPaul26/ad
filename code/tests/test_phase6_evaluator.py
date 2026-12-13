"""Phase 6 tests: corruption detection (6 failure modes), temporal invariance, and full 37-sample fixture audit."""

from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

from adverdict.agent import (
    AdVerdictAgent,
    CreativeActionDraft,
    FinalNarrativeDraft,
    LeaderObjection,
    ProposedTestDraft,
    RetrievalPlan,
)
from adverdict.config import load_config
from adverdict.csv_io import load_marketing_requests, read_and_validate_output_csv
from adverdict.evaluator import IndependentEvaluator, evaluate_run
from adverdict.llm import FixtureLLMClient
from adverdict.media import MediaInspector
from adverdict.parser import LLMRuleExtraction
from adverdict.runner import run_requests
from adverdict.schemas import AllocationItem, ComparisonItem, EvidenceRefItem, ScopeRef
from adverdict.tools import EvidenceToolbox


def _sample_fixture_handler(sys_p: str, user_p: str, response_model):
    if response_model is LLMRuleExtraction:
        payload = json.loads(user_p)
        return LLMRuleExtraction(
            objective_direction="minimize" if payload["objective"] == "cost_per_outcome" else "maximize",
            notes="phase6_sample_fixture",
        )
    if response_model is RetrievalPlan:
        return RetrievalPlan(inspect_media_ad_ids=[], inspect_video_segments=True, inspect_peer_benchmarks=False)
    if response_model is LeaderObjection:
        return LeaderObjection(has_material_objection=False, objection_summary="Verified against cutoff records.", could_change_funding=False)
    if response_model is FinalNarrativeDraft:
        payload = json.loads(user_p)
        vsegs = payload.get("video_segments") or []
        creatives = []
        if vsegs:
            creatives.append(
                CreativeActionDraft(
                    ad_variant_id=None,
                    element="video opening",
                    proposed_change="Test opening with the high-engagement segment.",
                    reference="00:03–00:04",
                    source_id=vsegs[0]["segment_report_id"],
                )
            )
        return FinalNarrativeDraft(
            creative_recommendations=creatives,
            proposed_test=None,
            rationale="Selected compliant placements within caps and secondary rules based on cutoff evidence.",
        )
    raise AssertionError(response_model)


def test_evaluator_detects_all_six_corruptions(tmp_path: Path) -> None:
    cfg = load_config()
    reqs = {r.case_id: r for r in load_marketing_requests(cfg.dataset_dir / "sample_marketing_requests.csv")}
    samples = {r.case_id: r for r in read_and_validate_output_csv(cfg.dataset_dir / "sample_output.csv", require_lf=False)}
    ev = IndependentEvaluator(cfg.dataset_dir)

    # Baseline clean sample_output row passes
    base_rec = samples["case_01"]
    assert ev.audit_case(reqs["case_01"], base_rec).verdict in ("PASS", "REVIEW")

    # 1. Swapped citation (scope from case_02 cited inside case_01)
    c_swapped = base_rec.model_copy(
        update={"evidence_refs_json": [EvidenceRefItem(source_id="scope_40", detail="Wrong case scope")]}
    )
    v1 = ev.audit_case(reqs["case_01"], c_swapped)
    assert v1.verdict == "FAIL"
    assert any(f.category == "retrieval" for f in v1.findings)

    # 2. Late report (outcome-report reported after as_of)
    ds_copy = tmp_path / "ds_late"
    ds_copy.mkdir()
    for db in cfg.dataset_dir.glob("*.sqlite"):
        shutil.copy2(db, ds_copy / db.name)
    shutil.copytree(cfg.dataset_dir / "campaign_briefs", ds_copy / "campaign_briefs")
    with sqlite3.connect(ds_copy / "outcome_reports.sqlite") as conn:
        conn.execute(
            "INSERT INTO outcome_reports VALUES ('outcome-report_late99', 'delivery_04', 'first_fulfilled_attributed_app_order', 'outcome', 50, '2026-06-12', NULL, NULL)"
        )
        conn.commit()
    ev_late = IndependentEvaluator(ds_copy)
    c_late = base_rec.model_copy(
        update={"evidence_refs_json": [EvidenceRefItem(source_id="outcome-report_late99", detail="Late future report")]}
    )
    v2 = ev_late.audit_case(reqs["case_01"], c_late)
    assert v2.verdict == "FAIL"
    assert any("Late report" in f.message for f in v2.findings)

    # 3. Overspend (exceeds budget)
    c_overspend = base_rec.model_copy(
        update={"allocations_json": [AllocationItem(ad_variant_id="ad_13", scope=ScopeRef(scope_id="scope_29"), allocation_usd=250)]}
    )
    v3 = ev.audit_case(reqs["case_01"], c_overspend)
    assert v3.verdict == "FAIL"
    assert any(f.category == "budget" for f in v3.findings)

    # 4. Incorrect rate in decision_metrics_json
    bad_dm = [dm.model_copy(deep=True) for dm in base_rec.decision_metrics_json]
    bad_dm[0].secondary.value = 1.23
    c_bad_rate = base_rec.model_copy(update={"decision_metrics_json": bad_dm})
    v4 = ev.audit_case(reqs["case_01"], c_bad_rate)
    assert v4.verdict == "FAIL"
    assert any(f.category == "arithmetic" for f in v4.findings)

    # 5. Unsupported causal claim on confounded ab-test_32
    reqs_all = {**{r.case_id: r for r in load_marketing_requests(cfg.dataset_dir / "marketing_requests.csv")}, **reqs}
    # Find case owning delivery_517 (ab-test_32)
    with sqlite3.connect(cfg.dataset_dir / "delivery_report.sqlite") as cd, sqlite3.connect(cfg.dataset_dir / "case_scopes.sqlite") as cs:
        sid_517 = cd.execute("SELECT scope_id FROM delivery_report WHERE delivery_id='delivery_517'").fetchone()[0]
        cid_32 = cs.execute("SELECT case_id FROM case_scopes WHERE scope_id=?", (sid_517,)).fetchone()[0]
    req_32 = reqs_all[cid_32]
    tb = EvidenceToolbox(cfg.dataset_dir)
    b32 = tb.build_case_evidence_bundle(req_32)
    from adverdict.metrics import compute_placement_metrics
    from adverdict.parser import parse_rules_deterministic
    from adverdict.solver import solve_budget_allocation
    from adverdict.schemas import OutputRecord

    r32 = parse_rules_deterministic(req_32, tb.get_campaign_brief(req_32.campaign_id), {tuple(k.split(":")): v for k, v in b32["limits_by_scope_ad"].items()})
    p32 = compute_placement_metrics(b32, r32)
    s32 = solve_budget_allocation(p32, r32)
    bad_causal_rec = OutputRecord(
        case_id=cid_32,
        allocations_json=s32.allocations,
        unallocated_budget_usd=float(s32.unallocated_budget_usd),
        decision_metrics_json=[p.to_decision_metric_item(r32) for p in p32],
        creative_recommendations_json=[],
        comparisons_json=[
            ComparisonItem(
                status="analyzed",
                comparison_id="ab-test_32",
                arms=["arm_01", "arm_02"],
                varied=["cup composition only"],  # Falsely omits second changed variable
                held_fixed=["audience", "placement"],
                finding="Cup composition alone caused the lift.",
            )
        ],
        evidence_refs_json=[EvidenceRefItem(source_id="ab-test_32", detail="Claimed single cause")],
        rationale="Unsupported single-variable causal claim.",
    )
    v5 = ev.audit_case(req_32, bad_causal_rec)
    assert v5.verdict == "FAIL"
    assert any(f.category == "creative_causal" for f in v5.findings)

    # 6. Invalid placement (eligible=0 scope funded)
    c_invalid_place = base_rec.model_copy(
        update={
            "allocations_json": [AllocationItem(ad_variant_id="ad_05", scope=ScopeRef(scope_id="scope_30"), allocation_usd=50)],
            "unallocated_budget_usd": 130,
        }
    )
    # case_16 owns ineligible scope_30
    v6 = ev.audit_case(reqs["case_16"], c_invalid_place)
    assert v6.verdict == "FAIL"
    assert any(f.category == "eligibility" for f in v6.findings)


def test_temporal_invariance_future_data_cannot_change_decision(tmp_path: Path) -> None:
    cfg = load_config()
    reqs = {r.case_id: r for r in load_marketing_requests(cfg.dataset_dir / "sample_marketing_requests.csv")}
    req1 = reqs["case_01"]

    ds_future = tmp_path / "ds_future"
    ds_future.mkdir()
    for db in cfg.dataset_dir.glob("*.sqlite"):
        shutil.copy2(db, ds_future / db.name)
    shutil.copytree(cfg.dataset_dir / "campaign_briefs", ds_future / "campaign_briefs")

    # Inject future outcome, future secondary correction, and future ad_limit after req1.as_of (2026-06-05)
    with sqlite3.connect(ds_future / "outcome_reports.sqlite") as conn:
        conn.execute(
            "INSERT INTO outcome_reports VALUES ('outcome-report_f1', 'delivery_04', 'first_fulfilled_attributed_app_order', 'outcome', 500, '2026-06-09', NULL, NULL)"
        )
        conn.commit()
    with sqlite3.connect(ds_future / "secondary_reports.sqlite") as conn:
        conn.execute(
            "INSERT INTO secondary_reports VALUES ('secondary-report_f1', 'delivery_01', 'seven_day_uninstall_rate', 0, 25, 7, '2026-06-09', NULL)"
        )
        conn.commit()
    with sqlite3.connect(ds_future / "ad_limits.sqlite") as conn:
        conn.execute(
            "INSERT INTO ad_limits VALUES ('ad-limit_f1', 'scope_29', 'ad_13', 5.0, NULL, '2026-06-09', '2026-06-09', 'Future cap')"
        )
        conn.commit()

    agent_orig = AdVerdictAgent(
        toolbox=EvidenceToolbox(cfg.dataset_dir),
        llm=FixtureLLMClient(_sample_fixture_handler),
        media_inspector=MediaInspector(dataset_dir=cfg.dataset_dir, cache_dir=tmp_path / "c1"),
    )
    agent_fut = AdVerdictAgent(
        toolbox=EvidenceToolbox(ds_future),
        llm=FixtureLLMClient(_sample_fixture_handler),
        media_inspector=MediaInspector(dataset_dir=ds_future, cache_dir=tmp_path / "c2"),
    )
    res_orig = agent_orig.run_case(req1, run_id="t1")
    res_fut = agent_fut.run_case(req1, run_id="t2")
    assert res_orig.record.model_dump() == res_fut.record.model_dump()


def test_all_37_samples_fixture_run_and_independent_audit(tmp_path: Path) -> None:
    base_cfg = load_config()
    cfg = type(base_cfg)(
        repo_root=base_cfg.repo_root,
        dataset_dir=base_cfg.dataset_dir,
        code_root=base_cfg.code_root,
        runs_dir=tmp_path / "runs",
        cache_dir=tmp_path / "cache",
        provider="fixture",
        model="fixture-deterministic-v1",
        vision_model="fixture-deterministic-v1",
        base_url="",
        max_budget_usd=base_cfg.max_budget_usd,
        timeout_seconds=10.0,
        max_retries=1,
        concurrency=4,
        media_inspection="off",
    )
    sample_csv = cfg.dataset_dir / "sample_marketing_requests.csv"
    reqs = load_marketing_requests(sample_csv)
    out_csv = tmp_path / "all_37_sample_fixture.csv"
    summary = run_requests(
        cfg=cfg,
        requests=reqs,
        input_csv_path=sample_csv,
        mode="sample",
        run_id="sample37_audit",
        output_csv_path=out_csv,
        llm_client=FixtureLLMClient(_sample_fixture_handler),
    )
    assert summary["completed"] == 37
    assert summary["failed"] == 0

    records = read_and_validate_output_csv(out_csv)
    sample_refs = {r.case_id: r for r in read_and_validate_output_csv(cfg.dataset_dir / "sample_output.csv", require_lf=False)}
    traces_by_case = {}
    for p in (tmp_path / "runs" / "sample" / "sample37_audit" / "cases").glob("*.json"):
        data = json.loads(p.read_text(encoding="utf-8"))
        traces_by_case[data["trace"]["case_id"]] = data["trace"]

    audit = evaluate_run(
        dataset_dir=cfg.dataset_dir,
        requests=reqs,
        records=records,
        traces_by_case=traces_by_case,
        sample_references=sample_refs,
    )
    assert audit["counts"]["FAIL"] == 0
    assert audit["counts"]["PASS"] + audit["counts"]["REVIEW"] == 37
    exact_matches = sum(1 for v in audit["verdicts"] if v.compared_with_sample and v.compared_with_sample["allocation_exact_match"])
    assert exact_matches == 37
