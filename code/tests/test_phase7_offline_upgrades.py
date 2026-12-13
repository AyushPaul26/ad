"""Offline regression tests for Gemini schema compatibility, discrete dual-cap bundles, fractional crops, and schedules."""

from __future__ import annotations

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

from google.genai import types

from adverdict.agent import (
    CombinedChallengeAndSynthesize,
    CombinedInterpretAndPlan,
    FinalNarrativeDraft,
    LeaderObjection,
    RetrievalPlan,
)
from adverdict.comparisons import compute_experiment_schedule
from adverdict.config import load_config
from adverdict.csv_io import load_marketing_requests, read_and_validate_output_csv
from adverdict.llm import FixtureLLMClient, OllamaLLMClient, QuotaExhaustedError, estimate_call_cost_usd, strip_additional_properties
from adverdict.media import MediaInspector, MediaSpec
from adverdict.metrics import check_secondary_limit, compute_combined_secondary, compute_placement_metrics
from adverdict.parser import (
    DiscreteLegDraft,
    DiscreteOptionDraft,
    LLMRuleExtraction,
    merge_and_validate_llm_rules,
    parse_rules_deterministic,
)
from adverdict.runner import run_requests
from adverdict.solver import solve_budget_allocation
from adverdict.tools import EvidenceToolbox


def test_gemini_response_json_schema_has_no_additional_properties() -> None:
    for cls in [
        LLMRuleExtraction,
        RetrievalPlan,
        LeaderObjection,
        FinalNarrativeDraft,
        CombinedInterpretAndPlan,
        CombinedChallengeAndSynthesize,
    ]:
        cleaned = strip_additional_properties(cls.model_json_schema())
        assert "additionalProperties" not in json.dumps(cleaned)
        cfg = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_json_schema=cleaned,
        )
        assert cfg.response_json_schema is not None


def test_discrete_bundle_case293_vs_case442_dual_cap() -> None:
    cfg = load_config()
    scored = {r.case_id: r for r in load_marketing_requests(cfg.dataset_dir / "marketing_requests.csv")}
    tb = EvidenceToolbox(cfg.dataset_dir)

    for cid, expected_unalloc in [
        ("case_293", Decimal("0")),   # Seattle $60 + Boston $60 = 20 orders, combined 4/40=10% <= 10%
        ("case_442", Decimal("20")),  # Per-market 12% cap kills Seattle $60 (15%), bundle ($42+$58) wins!
    ]:
        req = scored[cid]
        b = tb.build_case_evidence_bundle(req)
        brief = tb.get_campaign_brief(req.campaign_id)
        scopes_by_region = {s["region"]: s["scope_id"] for s in b["scopes"] if s.get("eligible") == 1}
        seattle_sid = scopes_by_region["Seattle"]
        boston_sid = scopes_by_region["Boston"]

        # Find ad_ids in Seattle and Boston deliveries
        seattle_ad = next(d["ad_id"] for d in b["deliveries"] if d["scope_id"] == seattle_sid)
        boston_ad = next(d["ad_id"] for d in b["deliveries"] if d["scope_id"] == boston_sid)

        ext = LLMRuleExtraction(
            objective_direction="maximize",
            secondary_enforcement="combined_portfolio",
            indivisible_blocks=True,
            max_one_block=False,
            discrete_options=[
                DiscreteOptionDraft(
                    option_id="seattle_solo",
                    legs=[DiscreteLegDraft(scope_id=seattle_sid, ad_variant_id=seattle_ad, cost_usd=60, projected_outcomes=12, projected_sec_num=3, projected_sec_den=20)],
                    overlaps_with=["bundle"],
                ),
                DiscreteOptionDraft(
                    option_id="boston_solo",
                    legs=[DiscreteLegDraft(scope_id=boston_sid, ad_variant_id=boston_ad, cost_usd=60, projected_outcomes=8, projected_sec_num=1, projected_sec_den=20)],
                    overlaps_with=["bundle"],
                ),
                DiscreteOptionDraft(
                    option_id="bundle",
                    legs=[
                        DiscreteLegDraft(scope_id=seattle_sid, ad_variant_id=seattle_ad, cost_usd=42, projected_outcomes=10, projected_sec_num=1, projected_sec_den=12),
                        DiscreteLegDraft(scope_id=boston_sid, ad_variant_id=boston_ad, cost_usd=58, projected_outcomes=7, projected_sec_num=1, projected_sec_den=18),
                    ],
                    overlaps_with=["seattle_solo", "boston_solo"],
                ),
            ],
        )
        rules = merge_and_validate_llm_rules(req, brief, {tuple(k.split(":")): v for k, v in b["limits_by_scope_ad"].items()}, ext)
        placements = compute_placement_metrics(b, rules)
        sol = solve_budget_allocation(placements, rules)
        chosen_scopes = {a.scope.scope_id for a in sol.allocations}
        assert chosen_scopes == {seattle_sid, boston_sid}
        assert sol.unallocated_budget_usd == expected_unalloc


def test_top_fraction_crop_and_experiment_schedule(tmp_path: Path) -> None:
    cfg = load_config()
    tb = EvidenceToolbox(cfg.dataset_dir)
    ads = tb.get_ad_catalog(ad_ids=["ad_71"])

    inspector = MediaInspector(dataset_dir=cfg.dataset_dir, cache_dir=tmp_path / "cache")
    res = inspector.inspect(
        MediaSpec(ad_id="ad_71", media_rel_path=ads["ad_71"]["media_path"], top_fraction=0.76)
    )
    assert res.media_kind == "image"
    assert res.technical_metadata["top_fraction"] == 0.76
    crop_box = res.technical_metadata["crop_box"]
    assert crop_box is not None
    assert crop_box[3] == round(res.technical_metadata["height"] * 0.76)
    assert len(res.extracted_artifacts) == 1

    # Experiment schedule parsing from ad-limit_698 / ad-limit_10
    scored = {r.case_id: r for r in load_marketing_requests(cfg.dataset_dir / "marketing_requests.csv")}
    # Find case owning scope_287 (ad-limit_10)
    import sqlite3
    with sqlite3.connect(cfg.dataset_dir / "case_scopes.sqlite") as cs:
        cid = cs.execute("SELECT case_id FROM case_scopes WHERE scope_id='scope_287'").fetchone()[0]
    req = scored[cid]
    b = tb.build_case_evidence_bundle(req)
    rules = parse_rules_deterministic(req, tb.get_campaign_brief(req.campaign_id), {tuple(k.split(":")): v for k, v in b["limits_by_scope_ad"].items()})
    assert rules.test_requirements is not None
    assert len(rules.test_requirements.slots) >= 1
    sched = compute_experiment_schedule(rules.test_requirements.slots[0], start_date=date(2026, 1, 28), decision_deadline=req.decision_deadline)
    assert sched["capacity_feasible"] is True
    assert sched["delivery_days"] == 1
    assert sched["review_days"] == 2
    assert sched["result_date"] == "2026-01-31"


def test_verified_gemini_pricing_table() -> None:
    cost, basis = estimate_call_cost_usd("gemini-3.8-flash", 1_000_000, 1_000_000)
    assert cost == Decimal("4.50")  # $0.75 + $3.75
    assert "2026-12-31" in basis

    lite_cost, _ = estimate_call_cost_usd("gemini-3.1-flash-lite", 1_000_000, 1_000_000)
    assert lite_cost == Decimal("1.75")  # $0.25 + $1.50


def test_case07_combined_reporting_keeps_per_placement_and_solver_enforces_combined_portfolio() -> None:
    cfg = load_config(load_env_file=False)
    samples = {r.case_id: r for r in load_marketing_requests(cfg.dataset_dir / "sample_marketing_requests.csv")}
    req7 = samples["case_07"]
    tb = EvidenceToolbox(cfg.dataset_dir)
    b7 = tb.build_case_evidence_bundle(req7)
    brief7 = tb.get_campaign_brief(req7.campaign_id)
    raw_limits7 = {tuple(k.split(":")): v for k, v in b7["limits_by_scope_ad"].items()}

    # Spurious LLM combined_portfolio triggered by "combined historical household count" must be rejected
    bad_llm = LLMRuleExtraction(objective_direction="minimize", secondary_enforcement="combined_portfolio")
    rules7 = merge_and_validate_llm_rules(req7, brief7, raw_limits7, bad_llm)
    assert rules7.secondary_enforcement == "per_placement"
    assert any("combined_portfolio" in c for c in rules7.conflicts)
    sol7 = solve_budget_allocation(compute_placement_metrics(b7, rules7), rules7)
    assert {(a.scope.scope_id, a.ad_variant_id): a.allocation_usd for a in sol7.allocations} == {
        ("scope_92", "ad_31"): 65,
        ("scope_48", "ad_28"): 78,
    }
    assert sol7.unallocated_budget_usd == Decimal("57.0")

    # When combined_portfolio IS genuinely forced in continuous mode, solver must STILL satisfy <= 14% pooled
    comb_rules = rules7.model_copy(update={"secondary_enforcement": "combined_portfolio"})
    p7 = compute_placement_metrics(b7, comb_rules)
    sol_comb = solve_budget_allocation(p7, comb_rules)
    pm_map = {(p.scope_id, p.ad_variant_id): p for p in p7}
    chosen = [pm_map[(a.scope.scope_id, a.ad_variant_id)] for a in sol_comb.allocations]
    rate, st, meets = compute_combined_secondary(chosen, comb_rules)
    assert st == "confirmed"
    assert meets is True
    assert rate <= Decimal("14")


def test_native_av_vision_dict_clears_audio_gap_for_unmuted_video(tmp_path: Path) -> None:
    cfg = load_config(load_env_file=False)
    tb = EvidenceToolbox(cfg.dataset_dir)
    ads = tb.get_ad_catalog(ad_ids=["ad_141"])

    def fake_av_vision(artifact: Path, spec: MediaSpec, meta: dict) -> dict[str, str]:
        return {
            "visual_summary": f"Dashboard clip ({meta['width']}x{meta['height']})",
            "audio_transcript": "Install Copilot and verify your workflow.",
        }

    inspector = MediaInspector(
        dataset_dir=cfg.dataset_dir,
        cache_dir=tmp_path / "media_av",
        vision_fn=fake_av_vision,
        model_version="gemini-3.1-flash-lite",
        video_model_version_suffix=":av2",
    )
    res_unmuted = inspector.inspect(
        MediaSpec(ad_id="ad_141", media_rel_path=ads["ad_141"]["media_path"], placement="facebook_feed", audio_setting="none")
    )
    assert res_unmuted.visual_summary is not None
    assert res_unmuted.audio_transcript == "Install Copilot and verify your workflow."
    assert res_unmuted.inspection_gap is None

    res_muted = inspector.inspect(
        MediaSpec(ad_id="ad_141", media_rel_path=ads["ad_141"]["media_path"], placement="facebook_feed", audio_setting="muted")
    )
    assert "muted" in (res_muted.inspection_gap or "").lower()


def test_carousel_newline_media_path_inspection(tmp_path: Path) -> None:
    cfg = load_config(load_env_file=False)
    tb = EvidenceToolbox(cfg.dataset_dir)
    ads = tb.get_ad_catalog(ad_ids=["ad_36", "ad_103"])
    seen_slides: list[int] = []

    def fake_carousel_vision(artifact: Path, spec: MediaSpec, meta: dict) -> str:
        seen_slides.append(int(meta.get("carousel_count", 1)))
        return f"Inspected {meta.get('carousel_count')} slides starting with {artifact.name}"

    inspector = MediaInspector(
        dataset_dir=cfg.dataset_dir,
        cache_dir=tmp_path / "media_carousel",
        vision_fn=fake_carousel_vision,
        model_version="gemini-3.1-flash-lite",
    )
    res36 = inspector.inspect(MediaSpec(ad_id="ad_36", media_rel_path=ads["ad_36"]["media_path"]))
    res103 = inspector.inspect(MediaSpec(ad_id="ad_103", media_rel_path=ads["ad_103"]["media_path"]))
    assert res36.media_kind == "image" and res36.inspection_gap is None
    assert res36.technical_metadata["carousel_count"] == 8
    assert res103.media_kind == "image" and res103.inspection_gap is None
    assert res103.technical_metadata["carousel_count"] == 3
    assert seen_slides == [8, 3]


def test_checkpoint_interruption_and_clean_resume(tmp_path: Path) -> None:
    base_cfg = load_config(load_env_file=False)
    cfg = type(base_cfg)(
        repo_root=base_cfg.repo_root,
        dataset_dir=base_cfg.dataset_dir,
        code_root=base_cfg.code_root,
        runs_dir=tmp_path / "runs",
        cache_dir=tmp_path / "cache",
        provider="fixture",
        model="fixture-resume-v1",
        vision_model="fixture-resume-v1",
        base_url="",
        max_budget_usd=base_cfg.max_budget_usd,
        timeout_seconds=10.0,
        max_retries=1,
        concurrency=1,
        media_inspection="off",
    )
    sample_csv = cfg.dataset_dir / "sample_marketing_requests.csv"
    reqs = [r for r in load_marketing_requests(sample_csv) if r.case_id in ("case_01", "case_02", "case_03")]
    out_csv = tmp_path / "resumed_final.csv"

    calls_1 = 0
    def interrupt_handler(sys_p, user_p, model_cls):
        nonlocal calls_1
        calls_1 += 1
        if calls_1 >= 3:
            raise QuotaExhaustedError("Simulated RPD interruption on case_02")
        if model_cls is CombinedInterpretAndPlan:
            return CombinedInterpretAndPlan(rules=LLMRuleExtraction(objective_direction="minimize"), retrieval_plan=RetrievalPlan())
        return CombinedChallengeAndSynthesize(
            objection=LeaderObjection(has_material_objection=False, objection_summary="OK"),
            narrative=FinalNarrativeDraft(rationale="Checkpoint 1."),
        )

    s1 = run_requests(
        cfg=cfg,
        requests=reqs,
        input_csv_path=sample_csv,
        mode="sample",
        run_id="resume_sim",
        output_csv_path=out_csv,
        llm_client=FixtureLLMClient(interrupt_handler),
        resume=False,
        arch="2call",
    )
    assert s1["completed"] == 1
    assert s1["quota_exhausted"] is True
    assert not out_csv.exists()
    partial_recs = read_and_validate_output_csv(Path(s1["run_dir"]) / "partial_output.csv")
    assert [r.case_id for r in partial_recs] == ["case_01"]

    resumed_calls = []
    def resume_handler(sys_p, user_p, model_cls):
        resumed_calls.append(model_cls.__name__)
        if model_cls is CombinedInterpretAndPlan:
            return CombinedInterpretAndPlan(rules=LLMRuleExtraction(objective_direction="minimize"), retrieval_plan=RetrievalPlan())
        return CombinedChallengeAndSynthesize(
            objection=LeaderObjection(has_material_objection=False, objection_summary="OK"),
            narrative=FinalNarrativeDraft(rationale="Checkpoint 2."),
        )

    s2 = run_requests(
        cfg=cfg,
        requests=reqs,
        input_csv_path=sample_csv,
        mode="sample",
        run_id="resume_sim",
        output_csv_path=out_csv,
        llm_client=FixtureLLMClient(resume_handler),
        resume=True,
        arch="2call",
    )
    assert s2["completed"] == 3
    assert s2["failed"] == 0
    assert len(resumed_calls) == 4  # Only case_02 + case_03 executed; 0 duplicate calls on case_01
    final_recs = read_and_validate_output_csv(out_csv)
    assert [r.case_id for r in final_recs] == ["case_01", "case_02", "case_03"]
    assert final_recs[0].rationale == "Checkpoint 1."
    assert final_recs[1].rationale == "Checkpoint 2."


def test_ollama_adapter_structured_output_refuses_media_and_costs_zero(monkeypatch, tmp_path: Path) -> None:
    import httpx
    from adverdict.llm import OllamaLLMClient

    seen_payloads = []

    def mock_post(self, url, json=None, **kwargs):
        seen_payloads.append((url, json))
        content = "```json\n{\"objective_direction\": \"minimize\", \"secondary_enforcement\": \"per_placement\"}\n```"
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": content}, "prompt_eval_count": 321, "eval_count": 45},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.Client, "post", mock_post)
    client = OllamaLLMClient(model_name="qwen3:4b", base_url="http://localhost:11434", num_ctx=6144, num_predict=1200, think=False)
    parsed, usage = client.complete_structured(
        run_id="t_ollama",
        case_id="case_01",
        step="interpret_request",
        system_prompt="Extract rules",
        user_prompt="Test prompt",
        response_model=LLMRuleExtraction,
    )
    assert parsed.objective_direction == "minimize"
    assert len(usage) == 1
    assert usage[0].provider == "ollama"
    assert usage[0].input_tokens == 321 and usage[0].output_tokens == 45
    assert usage[0].estimated_cost_usd == "0.000000"
    url, body = seen_payloads[0]
    assert url == "http://127.0.0.1:11434/api/chat"
    assert body["think"] is False
    assert body["options"]["num_ctx"] == 6144
    assert body["options"]["temperature"] == 0.0

    # Strictly refuses pretending a text-only local model can inspect media
    dummy_img = tmp_path / "x.jpg"
    dummy_img.write_bytes(b"fake")
    try:
        client.complete_structured(
            run_id="t_ollama",
            case_id="ad_1",
            step="inspect_media_vision",
            system_prompt="Inspect",
            user_prompt="Inspect",
            response_model=LLMRuleExtraction,
            media_paths=[dummy_img],
        )
        assert False, "Expected RuntimeError when passing media_paths to text-only OllamaLLMClient"
    except RuntimeError as exc:
        assert "cannot inspect" in str(exc).lower()


def test_case138_min_outcomes_guard_and_case219_single_varied_confound_audit(tmp_path: Path) -> None:
    from adverdict.comparisons import analyze_ab_test
    from adverdict.evaluator import IndependentEvaluator
    from adverdict.schemas import AllocationItem, ComparisonItem, EvidenceRefItem, OutputRecord, ScopeRef

    cfg = load_config(load_env_file=False)
    scored = {r.case_id: r for r in load_marketing_requests(cfg.dataset_dir / "marketing_requests.csv")}
    req138 = scored["case_138"]
    tb = EvidenceToolbox(cfg.dataset_dir)
    b138 = tb.build_case_evidence_bundle(req138)
    raw_lim138 = {tuple(k.split(":")): v for k, v in b138["limits_by_scope_ad"].items()}
    brief138 = tb.get_campaign_brief(req138.campaign_id)
    # LLM erroneously copied experiment slot needed_per_arm=19 into min_confirmed_outcomes=19
    rules138 = merge_and_validate_llm_rules(
        req138,
        brief138,
        raw_lim138,
        LLMRuleExtraction(objective_direction="minimize", min_confirmed_outcomes=19),
    )
    assert rules138.min_confirmed_outcomes is None
    sol138 = solve_budget_allocation(compute_placement_metrics(b138, rules138), rules138)
    tot138 = sum(Decimal(str(a.allocation_usd)) for a in sol138.allocations)
    assert tot138 == Decimal("135")

    # case_219 has 1 varied item in ab_tests.sqlite + assignment-method confounding -> honest bundle disclosure must PASS
    req219 = scored["case_219"]
    b219 = tb.build_case_evidence_bundle(req219)
    r219 = parse_rules_deterministic(req219, tb.get_campaign_brief(req219.campaign_id), {})
    p219 = compute_placement_metrics(b219, r219)
    s219 = solve_budget_allocation(p219, r219)
    ab219 = analyze_ab_test(b219["ab_tests"][0], r219)
    rec219 = OutputRecord(
        case_id="case_219",
        allocations_json=s219.allocations,
        unallocated_budget_usd=float(s219.unallocated_budget_usd),
        decision_metrics_json=[p.to_decision_metric_item(r219) for p in p219],
        creative_recommendations_json=[],
        comparisons_json=[ab219.item],
        evidence_refs_json=[EvidenceRefItem(source_id=ab219.item.comparison_id or "ab-test_219", detail="Honest expansion confound")],
        rationale="Allocated within caps; A/B comparison limited to bundle due to expansion confound.",
    )
    ev = IndependentEvaluator(cfg.dataset_dir)
    v219 = ev.audit_case(req219, rec219)
    assert v219.verdict == "PASS"


def test_hybrid_media_cache_reuse_and_quota_gap_fallback(tmp_path: Path) -> None:
    cfg = load_config(load_env_file=False)
    tb = EvidenceToolbox(cfg.dataset_dir)
    ads = tb.get_ad_catalog(ad_ids=["ad_28", "ad_31"])
    cache_dir = tmp_path / "hybrid_cache"

    # Populate cache under gemini-3.1-flash-lite
    insp_gem = MediaInspector(
        dataset_dir=cfg.dataset_dir,
        cache_dir=cache_dir,
        vision_fn=lambda a, s, m: "Gemini cached observation",
        model_version="gemini-3.1-flash-lite",
    )
    r1 = insp_gem.inspect(MediaSpec(ad_id="ad_28", media_rel_path=ads["ad_28"]["media_path"], placement="facebook_feed"))
    assert r1.visual_summary == "Gemini cached observation" and r1.cached is False

    # Even with vision_fn=None (e.g. local text-only), reuse_cache_model_versions reuses valid cached observation
    insp_local_reuse = MediaInspector(
        dataset_dir=cfg.dataset_dir,
        cache_dir=cache_dir,
        vision_fn=None,
        model_version="local_metadata_only",
        reuse_cache_model_versions=("gemini-3.1-flash-lite",),
    )
    r1_reused = insp_local_reuse.inspect(MediaSpec(ad_id="ad_28", media_rel_path=ads["ad_28"]["media_path"], placement="facebook_feed"))
    assert r1_reused.cached is True
    assert r1_reused.visual_summary == "Gemini cached observation"

    # Uncached image hitting transient quota gap keeps Pillow metadata without poisoning cache
    insp_gap = MediaInspector(
        dataset_dir=cfg.dataset_dir,
        cache_dir=cache_dir,
        vision_fn=lambda a, s, m: {"__quota_gap__": "Gemini multimodal quota exhausted; Pillow metadata only."},
        model_version="gemini-3.8-flash",
    )
    r2 = insp_gap.inspect(MediaSpec(ad_id="ad_31", media_rel_path=ads["ad_31"]["media_path"], placement="facebook_feed"))
    assert r2.visual_summary is None
    assert "quota exhausted" in (r2.inspection_gap or "").lower()
    assert r2.technical_metadata["width"] > 0
    assert not (cache_dir / f"{r2.cache_key}.json").exists()


def test_spurious_llm_discrete_options_and_fractional_override_rejected_on_case01() -> None:
    cfg = load_config(load_env_file=False)
    samples = {r.case_id: r for r in load_marketing_requests(cfg.dataset_dir / "sample_marketing_requests.csv")}
    req = samples["case_01"]
    tb = EvidenceToolbox(cfg.dataset_dir)
    b = tb.build_case_evidence_bundle(req)
    brief = tb.get_campaign_brief(req.campaign_id)
    bad_llm = LLMRuleExtraction(
        objective_direction="minimize",
        per_placement_secondary_override_pct=0.1,
        indivisible_blocks=True,
        discrete_options=[
            DiscreteOptionDraft(
                option_id="spurious",
                legs=[DiscreteLegDraft(scope_id="scope_110", ad_variant_id="ad_12", cost_usd=55.0)],
            )
        ],
    )
    rules = merge_and_validate_llm_rules(req, brief, {tuple(k.split(":")): v for k, v in b["limits_by_scope_ad"].items()}, bad_llm)
    assert rules.indivisible_blocks is False
    assert rules.block_quotes == []
    assert rules.per_placement_secondary_override_pct is None
    assert len(rules.conflicts) >= 2
    sol = solve_budget_allocation(compute_placement_metrics(b, rules), rules)
    alloc_map = {(a.scope.scope_id, a.ad_variant_id): a.allocation_usd for a in sol.allocations}
    assert alloc_map == {("scope_29", "ad_13"): 110, ("scope_110", "ad_12"): 55}
    assert sol.unallocated_budget_usd == Decimal("15.0")


def test_2call_arch_and_quota_exhaustion_recovery(tmp_path: Path) -> None:
    base_cfg = load_config(load_env_file=False)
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
        concurrency=1,
        media_inspection="off",
    )
    sample_csv = cfg.dataset_dir / "sample_marketing_requests.csv"
    reqs = [r for r in load_marketing_requests(sample_csv) if r.case_id in ("case_01", "case_02")]

    seen_calls = 0

    def handler_2call_with_quota(sys_p, user_p, model_cls):
        nonlocal seen_calls
        seen_calls += 1
        if seen_calls >= 3:
            raise QuotaExhaustedError("Simulated daily RPD exhaustion on case_02")
        if model_cls is CombinedInterpretAndPlan:
            return CombinedInterpretAndPlan(
                rules=LLMRuleExtraction(objective_direction="minimize"),
                retrieval_plan=RetrievalPlan(inspect_media_ad_ids=[]),
            )
        if model_cls is CombinedChallengeAndSynthesize:
            return CombinedChallengeAndSynthesize(
                objection=LeaderObjection(has_material_objection=False, objection_summary="OK"),
                narrative=FinalNarrativeDraft(rationale="2call fixture completed."),
            )
        raise AssertionError(model_cls)

    summary = run_requests(
        cfg=cfg,
        requests=reqs,
        input_csv_path=sample_csv,
        mode="sample",
        run_id="quota_2call_test",
        output_csv_path=tmp_path / "out_2call.csv",
        llm_client=FixtureLLMClient(handler_2call_with_quota),
        arch="2call",
    )
    assert summary["completed"] == 1
    assert summary["failed"] == 1
    assert summary["quota_exhausted"] is True
    assert (tmp_path / "runs" / "sample" / "quota_2call_test" / "partial_output.csv").is_file()
    assert (tmp_path / "runs" / "sample" / "quota_2call_test" / "cases" / "case_01.json").is_file()

    lite_cost, _ = estimate_call_cost_usd("gemini-3.1-flash-lite", 1_000_000, 1_000_000)
    assert lite_cost == Decimal("1.75")  # $0.25 + $1.50


def test_case07_combined_reporting_keeps_per_placement_and_solver_enforces_combined_portfolio() -> None:
    cfg = load_config(load_env_file=False)
    samples = {r.case_id: r for r in load_marketing_requests(cfg.dataset_dir / "sample_marketing_requests.csv")}
    req7 = samples["case_07"]
    tb = EvidenceToolbox(cfg.dataset_dir)
    b7 = tb.build_case_evidence_bundle(req7)
    brief7 = tb.get_campaign_brief(req7.campaign_id)
    raw_limits7 = {tuple(k.split(":")): v for k, v in b7["limits_by_scope_ad"].items()}

    # Spurious LLM combined_portfolio triggered by "combined historical household count" must be rejected
    bad_llm = LLMRuleExtraction(objective_direction="minimize", secondary_enforcement="combined_portfolio")
    rules7 = merge_and_validate_llm_rules(req7, brief7, raw_limits7, bad_llm)
    assert rules7.secondary_enforcement == "per_placement"
    assert any("combined_portfolio" in c for c in rules7.conflicts)
    sol7 = solve_budget_allocation(compute_placement_metrics(b7, rules7), rules7)
    assert {(a.scope.scope_id, a.ad_variant_id): a.allocation_usd for a in sol7.allocations} == {
        ("scope_92", "ad_31"): 65,
        ("scope_48", "ad_28"): 78,
    }
    assert sol7.unallocated_budget_usd == Decimal("57.0")

    # When combined_portfolio IS genuinely forced in continuous mode, solver must STILL satisfy <= 14% pooled
    comb_rules = rules7.model_copy(update={"secondary_enforcement": "combined_portfolio"})
    p7 = compute_placement_metrics(b7, comb_rules)
    sol_comb = solve_budget_allocation(p7, comb_rules)
    pm_map = {(p.scope_id, p.ad_variant_id): p for p in p7}
    chosen = [pm_map[(a.scope.scope_id, a.ad_variant_id)] for a in sol_comb.allocations]
    rate, st, meets = compute_combined_secondary(chosen, comb_rules)
    assert st == "confirmed"
    assert meets is True
    assert rate <= Decimal("14")


def test_native_av_vision_dict_clears_audio_gap_for_unmuted_video(tmp_path: Path) -> None:
    cfg = load_config(load_env_file=False)
    tb = EvidenceToolbox(cfg.dataset_dir)
    ads = tb.get_ad_catalog(ad_ids=["ad_141"])

    def fake_av_vision(artifact: Path, spec: MediaSpec, meta: dict) -> dict[str, str]:
        return {
            "visual_summary": f"Dashboard clip ({meta['width']}x{meta['height']})",
            "audio_transcript": "Install Copilot and verify your workflow.",
        }

    inspector = MediaInspector(
        dataset_dir=cfg.dataset_dir,
        cache_dir=tmp_path / "media_av",
        vision_fn=fake_av_vision,
        model_version="gemini-3.1-flash-lite",
        video_model_version_suffix=":av2",
    )
    res_unmuted = inspector.inspect(
        MediaSpec(ad_id="ad_141", media_rel_path=ads["ad_141"]["media_path"], placement="facebook_feed", audio_setting="none")
    )
    assert res_unmuted.visual_summary is not None
    assert res_unmuted.audio_transcript == "Install Copilot and verify your workflow."
    assert res_unmuted.inspection_gap is None

    res_muted = inspector.inspect(
        MediaSpec(ad_id="ad_141", media_rel_path=ads["ad_141"]["media_path"], placement="facebook_feed", audio_setting="muted")
    )
    assert "muted" in (res_muted.inspection_gap or "").lower()


def test_carousel_newline_media_path_inspection(tmp_path: Path) -> None:
    cfg = load_config(load_env_file=False)
    tb = EvidenceToolbox(cfg.dataset_dir)
    ads = tb.get_ad_catalog(ad_ids=["ad_36", "ad_103"])
    seen_slides: list[int] = []

    def fake_carousel_vision(artifact: Path, spec: MediaSpec, meta: dict) -> str:
        seen_slides.append(int(meta.get("carousel_count", 1)))
        return f"Inspected {meta.get('carousel_count')} slides starting with {artifact.name}"

    inspector = MediaInspector(
        dataset_dir=cfg.dataset_dir,
        cache_dir=tmp_path / "media_carousel",
        vision_fn=fake_carousel_vision,
        model_version="gemini-3.1-flash-lite",
    )
    res36 = inspector.inspect(MediaSpec(ad_id="ad_36", media_rel_path=ads["ad_36"]["media_path"]))
    res103 = inspector.inspect(MediaSpec(ad_id="ad_103", media_rel_path=ads["ad_103"]["media_path"]))
    assert res36.media_kind == "image" and res36.inspection_gap is None
    assert res36.technical_metadata["carousel_count"] == 8
    assert res103.media_kind == "image" and res103.inspection_gap is None
    assert res103.technical_metadata["carousel_count"] == 3
    assert seen_slides == [8, 3]


def test_checkpoint_interruption_and_clean_resume(tmp_path: Path) -> None:
    base_cfg = load_config(load_env_file=False)
    cfg = type(base_cfg)(
        repo_root=base_cfg.repo_root,
        dataset_dir=base_cfg.dataset_dir,
        code_root=base_cfg.code_root,
        runs_dir=tmp_path / "runs",
        cache_dir=tmp_path / "cache",
        provider="fixture",
        model="fixture-resume-v1",
        vision_model="fixture-resume-v1",
        base_url="",
        max_budget_usd=base_cfg.max_budget_usd,
        timeout_seconds=10.0,
        max_retries=1,
        concurrency=1,
        media_inspection="off",
    )
    sample_csv = cfg.dataset_dir / "sample_marketing_requests.csv"
    reqs = [r for r in load_marketing_requests(sample_csv) if r.case_id in ("case_01", "case_02", "case_03")]
    out_csv = tmp_path / "resumed_final.csv"

    calls_1 = 0
    def interrupt_handler(sys_p, user_p, model_cls):
        nonlocal calls_1
        calls_1 += 1
        if calls_1 >= 3:
            raise QuotaExhaustedError("Simulated RPD interruption on case_02")
        if model_cls is CombinedInterpretAndPlan:
            return CombinedInterpretAndPlan(rules=LLMRuleExtraction(objective_direction="minimize"), retrieval_plan=RetrievalPlan())
        return CombinedChallengeAndSynthesize(
            objection=LeaderObjection(has_material_objection=False, objection_summary="OK"),
            narrative=FinalNarrativeDraft(rationale="Checkpoint 1."),
        )

    s1 = run_requests(
        cfg=cfg,
        requests=reqs,
        input_csv_path=sample_csv,
        mode="sample",
        run_id="resume_sim",
        output_csv_path=out_csv,
        llm_client=FixtureLLMClient(interrupt_handler),
        resume=False,
        arch="2call",
    )
    assert s1["completed"] == 1
    assert s1["quota_exhausted"] is True
    assert not out_csv.exists()
    partial_recs = read_and_validate_output_csv(Path(s1["run_dir"]) / "partial_output.csv")
    assert [r.case_id for r in partial_recs] == ["case_01"]

    resumed_calls = []
    def resume_handler(sys_p, user_p, model_cls):
        resumed_calls.append(model_cls.__name__)
        if model_cls is CombinedInterpretAndPlan:
            return CombinedInterpretAndPlan(rules=LLMRuleExtraction(objective_direction="minimize"), retrieval_plan=RetrievalPlan())
        return CombinedChallengeAndSynthesize(
            objection=LeaderObjection(has_material_objection=False, objection_summary="OK"),
            narrative=FinalNarrativeDraft(rationale="Checkpoint 2."),
        )

    s2 = run_requests(
        cfg=cfg,
        requests=reqs,
        input_csv_path=sample_csv,
        mode="sample",
        run_id="resume_sim",
        output_csv_path=out_csv,
        llm_client=FixtureLLMClient(resume_handler),
        resume=True,
        arch="2call",
    )
    assert s2["completed"] == 3
    assert s2["failed"] == 0
    assert len(resumed_calls) == 4  # Only case_02 + case_03 executed; 0 duplicate calls on case_01
    final_recs = read_and_validate_output_csv(out_csv)
    assert [r.case_id for r in final_recs] == ["case_01", "case_02", "case_03"]
    assert final_recs[0].rationale == "Checkpoint 1."
    assert final_recs[1].rationale == "Checkpoint 2."


def test_ollama_adapter_structured_output_refuses_media_and_costs_zero(monkeypatch, tmp_path: Path) -> None:
    import httpx
    from adverdict.llm import OllamaLLMClient

    seen_payloads = []

    def mock_post(self, url, json=None, **kwargs):
        seen_payloads.append((url, json))
        content = "```json\n{\"objective_direction\": \"minimize\", \"secondary_enforcement\": \"per_placement\"}\n```"
        return httpx.Response(
            200,
            json={"message": {"role": "assistant", "content": content}, "prompt_eval_count": 321, "eval_count": 45},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.Client, "post", mock_post)
    client = OllamaLLMClient(model_name="qwen3:4b", base_url="http://localhost:11434", num_ctx=6144, num_predict=1200, think=False)
    parsed, usage = client.complete_structured(
        run_id="t_ollama",
        case_id="case_01",
        step="interpret_request",
        system_prompt="Extract rules",
        user_prompt="Test prompt",
        response_model=LLMRuleExtraction,
    )
    assert parsed.objective_direction == "minimize"
    assert len(usage) == 1
    assert usage[0].provider == "ollama"
    assert usage[0].input_tokens == 321 and usage[0].output_tokens == 45
    assert usage[0].estimated_cost_usd == "0.000000"
    url, body = seen_payloads[0]
    assert url == "http://127.0.0.1:11434/api/chat"
    assert body["think"] is False
    assert body["options"]["num_ctx"] == 6144
    assert body["options"]["temperature"] == 0.0

    # Strictly refuses pretending a text-only local model can inspect media
    dummy_img = tmp_path / "x.jpg"
    dummy_img.write_bytes(b"fake")
    try:
        client.complete_structured(
            run_id="t_ollama",
            case_id="ad_1",
            step="inspect_media_vision",
            system_prompt="Inspect",
            user_prompt="Inspect",
            response_model=LLMRuleExtraction,
            media_paths=[dummy_img],
        )
        assert False, "Expected RuntimeError when passing media_paths to text-only OllamaLLMClient"
    except RuntimeError as exc:
        assert "cannot inspect" in str(exc).lower()


def test_case138_min_outcomes_guard_and_case219_single_varied_confound_audit(tmp_path: Path) -> None:
    from adverdict.comparisons import analyze_ab_test
    from adverdict.evaluator import IndependentEvaluator
    from adverdict.schemas import AllocationItem, ComparisonItem, EvidenceRefItem, OutputRecord, ScopeRef

    cfg = load_config(load_env_file=False)
    scored = {r.case_id: r for r in load_marketing_requests(cfg.dataset_dir / "marketing_requests.csv")}
    req138 = scored["case_138"]
    tb = EvidenceToolbox(cfg.dataset_dir)
    b138 = tb.build_case_evidence_bundle(req138)
    raw_lim138 = {tuple(k.split(":")): v for k, v in b138["limits_by_scope_ad"].items()}
    brief138 = tb.get_campaign_brief(req138.campaign_id)
    # LLM erroneously copied experiment slot needed_per_arm=19 into min_confirmed_outcomes=19
    rules138 = merge_and_validate_llm_rules(
        req138,
        brief138,
        raw_lim138,
        LLMRuleExtraction(objective_direction="minimize", min_confirmed_outcomes=19),
    )
    assert rules138.min_confirmed_outcomes is None
    sol138 = solve_budget_allocation(compute_placement_metrics(b138, rules138), rules138)
    tot138 = sum(Decimal(str(a.allocation_usd)) for a in sol138.allocations)
    assert tot138 == Decimal("135")

    # case_219 has 1 varied item in ab_tests.sqlite + assignment-method confounding -> honest bundle disclosure must PASS
    req219 = scored["case_219"]
    b219 = tb.build_case_evidence_bundle(req219)
    r219 = parse_rules_deterministic(req219, tb.get_campaign_brief(req219.campaign_id), {})
    p219 = compute_placement_metrics(b219, r219)
    s219 = solve_budget_allocation(p219, r219)
    ab219 = analyze_ab_test(b219["ab_tests"][0], r219)
    rec219 = OutputRecord(
        case_id="case_219",
        allocations_json=s219.allocations,
        unallocated_budget_usd=float(s219.unallocated_budget_usd),
        decision_metrics_json=[p.to_decision_metric_item(r219) for p in p219],
        creative_recommendations_json=[],
        comparisons_json=[ab219.item],
        evidence_refs_json=[EvidenceRefItem(source_id=ab219.item.comparison_id or "ab-test_219", detail="Honest expansion confound")],
        rationale="Allocated within caps; A/B comparison limited to bundle due to expansion confound.",
    )
    ev = IndependentEvaluator(cfg.dataset_dir)
    v219 = ev.audit_case(req219, rec219)
    assert v219.verdict == "PASS"


def test_hybrid_media_cache_reuse_and_quota_gap_fallback(tmp_path: Path) -> None:
    cfg = load_config(load_env_file=False)
    tb = EvidenceToolbox(cfg.dataset_dir)
    ads = tb.get_ad_catalog(ad_ids=["ad_28", "ad_31"])
    cache_dir = tmp_path / "hybrid_cache"

    # Populate cache under gemini-3.1-flash-lite
    insp_gem = MediaInspector(
        dataset_dir=cfg.dataset_dir,
        cache_dir=cache_dir,
        vision_fn=lambda a, s, m: "Gemini cached observation",
        model_version="gemini-3.1-flash-lite",
    )
    r1 = insp_gem.inspect(MediaSpec(ad_id="ad_28", media_rel_path=ads["ad_28"]["media_path"], placement="facebook_feed"))
    assert r1.visual_summary == "Gemini cached observation" and r1.cached is False

    # Even with vision_fn=None (e.g. local text-only), reuse_cache_model_versions reuses valid cached observation
    insp_local_reuse = MediaInspector(
        dataset_dir=cfg.dataset_dir,
        cache_dir=cache_dir,
        vision_fn=None,
        model_version="local_metadata_only",
        reuse_cache_model_versions=("gemini-3.1-flash-lite",),
    )
    r1_reused = insp_local_reuse.inspect(MediaSpec(ad_id="ad_28", media_rel_path=ads["ad_28"]["media_path"], placement="facebook_feed"))
    assert r1_reused.cached is True
    assert r1_reused.visual_summary == "Gemini cached observation"

    # Uncached image hitting transient quota gap keeps Pillow metadata without poisoning cache
    insp_gap = MediaInspector(
        dataset_dir=cfg.dataset_dir,
        cache_dir=cache_dir,
        vision_fn=lambda a, s, m: {"__quota_gap__": "Gemini multimodal quota exhausted; Pillow metadata only."},
        model_version="gemini-3.8-flash",
    )
    r2 = insp_gap.inspect(MediaSpec(ad_id="ad_31", media_rel_path=ads["ad_31"]["media_path"], placement="facebook_feed"))
    assert r2.visual_summary is None
    assert "quota exhausted" in (r2.inspection_gap or "").lower()
    assert r2.technical_metadata["width"] > 0
    assert not (cache_dir / f"{r2.cache_key}.json").exists()


def test_empty_creative_rec_skipped_and_muted_audio_gap_allows_visual_rec(tmp_path: Path) -> None:
    from adverdict.agent import (
        AdVerdictAgent,
        CombinedChallengeAndSynthesize,
        CombinedInterpretAndPlan,
        CreativeActionDraft,
        FinalNarrativeDraft,
        LeaderObjection,
        RetrievalPlan,
    )
    from adverdict.evaluator import IndependentEvaluator
    from adverdict.llm import FixtureLLMClient
    from adverdict.media import MediaInspector
    from adverdict.parser import LLMRuleExtraction
    from adverdict.schemas import CreativeRecommendationItem, OutputRecord

    cfg = load_config(load_env_file=False)
    reqs = {r.case_id: r for r in load_marketing_requests(cfg.dataset_dir / "sample_marketing_requests.csv")}
    req = reqs["case_01"]

    def handler(_sys: str, _usr: str, model):
        if model is CombinedInterpretAndPlan:
            return CombinedInterpretAndPlan(
                rules=LLMRuleExtraction(objective_direction="minimize"),
                retrieval_plan=RetrievalPlan(),
            )
        if model is CombinedChallengeAndSynthesize:
            return CombinedChallengeAndSynthesize(
                objection=LeaderObjection(has_material_objection=False, objection_summary="OK"),
                narrative=FinalNarrativeDraft(
                    creative_recommendations=[
                        CreativeActionDraft(element="hook", proposed_change="", source_id="ad_13"),
                        CreativeActionDraft(ad_variant_id="ad_13", element="cta", proposed_change="Keep existing CTA", source_id="ad_13"),
                    ],
                    rationale="Funded allocations match solver constraints cleanly with held reserve explained.",
                ),
            )
        raise AssertionError(f"Unexpected schema: {model}")

    # Direct verification that empty proposed_change does not trigger ValidationError
    tb = EvidenceToolbox(cfg.dataset_dir)
    agent = AdVerdictAgent(
        toolbox=tb,
        llm=FixtureLLMClient(handler),
        media_inspector=MediaInspector(dataset_dir=cfg.dataset_dir, cache_dir=tmp_path / "media_cache"),
        arch="2call",
    )
    res = agent.run_case(req, run_id="t_empty_rec")
    assert len(res.record.creative_recommendations_json) == 1
    assert res.record.creative_recommendations_json[0].proposed_change == "Keep existing CTA"

    # Muted audio gap should permit visual recommendations cleanly, while flagging audio recs or uninspected visual gaps
    ev = IndependentEvaluator(cfg.dataset_dir)
    sample_refs = {r.case_id: r for r in read_and_validate_output_csv(cfg.dataset_dir / "sample_output.csv", require_lf=False)}
    base_rec = sample_refs["case_01"]
    rec_vis = base_rec.model_copy(
        update={
            "creative_recommendations_json": [
                CreativeRecommendationItem(ad_variant_id="ad_13", element="visual framing", proposed_change="Keep visual subject", source_id="ad_13")
            ]
        }
    )
    v_muted_vis = ev.audit_case(req, rec_vis, trace={"media_gaps": {"ad_13": "Served muted; audio track ignored per placement/audio setting."}, "steps": []})
    assert all(f.category != "creative_causal" for f in v_muted_vis.findings)

    rec_aud = rec_vis.model_copy(
        update={"creative_recommendations_json": [CreativeRecommendationItem(ad_variant_id="ad_13", element="audio voiceover", proposed_change="Add voiceover", source_id="ad_13")]}
    )
    v_muted_aud = ev.audit_case(req, rec_aud, trace={"media_gaps": {"ad_13": "Served muted; audio track ignored per placement/audio setting."}, "steps": []})
    assert any(f.category == "creative_causal" for f in v_muted_aud.findings)
    v_uninsp_vis = ev.audit_case(req, rec_vis, trace={"media_gaps": {"ad_13": "Visual unavailable"}, "steps": []})
    assert any(f.category == "creative_causal" for f in v_uninsp_vis.findings)
