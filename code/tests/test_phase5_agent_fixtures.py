"""Phase 5 tests: labeled offline fixture agent loop, challenge-winner flow, resume, and error isolation."""

from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path

import pytest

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
from adverdict.llm import FixtureLLMClient
from adverdict.parser import LLMRuleExtraction
from adverdict.runner import BudgetGuardError, run_requests
from main import main as cli_main


def _fixture_llm_handler(system_prompt: str, user_prompt: str, response_model):
    if response_model is LLMRuleExtraction:
        payload = json.loads(user_prompt)
        direction = "minimize" if payload["objective"] == "cost_per_outcome" else "maximize"
        return LLMRuleExtraction(objective_direction=direction, notes="labeled_fixture_test")
    if response_model is RetrievalPlan:
        payload = json.loads(user_prompt)
        ad_ids = [a["ad_id"] for a in payload["ads"] if a["has_media"]][:2]
        return RetrievalPlan(
            inspect_media_ad_ids=ad_ids,
            inspect_video_segments=True,
            inspect_peer_benchmarks=False,
            focus_summary="Inspect primary creative assets and video segments.",
        )
    if response_model is LeaderObjection:
        payload = json.loads(user_prompt)
        if payload["allocations"]:
            top = payload["allocations"][0]
            return LeaderObjection(
                has_material_objection=True,
                objection_summary="Verify visual creative asset and pending competing options before finalizing.",
                target_scope_id=top["scope"]["scope_id"],
                target_ad_variant_id=top["ad_variant_id"],
                recommended_action="inspect_media",
                could_change_funding=True,
            )
        return LeaderObjection(
            has_material_objection=False,
            objection_summary="No feasible leader to challenge.",
            could_change_funding=False,
        )
    if response_model is FinalNarrativeDraft:
        payload = json.loads(user_prompt)
        vsegs = payload.get("video_segments") or []
        creatives = []
        proposed = None
        if vsegs:
            seg = vsegs[0]
            creatives.append(
                CreativeActionDraft(
                    ad_variant_id=None,
                    element="video opening",
                    proposed_change="Test opening with the high-engagement action segment.",
                    reference="00:03–00:04",
                    reason="Strong engagement in segment window.",
                    source_id=seg["segment_report_id"],
                )
            )
            proposed = ProposedTestDraft(
                arms=["current opening", "edited opening"],
                varied_element="opening scene",
                held_fixed=["copy", "CTA", "audience", "placement"],
                reporting_delay_days=7,
            )
        return FinalNarrativeDraft(
            creative_recommendations=creatives,
            proposed_test=proposed,
            rationale="Funded compliant placements within active caps and secondary limits based on cutoff evidence.",
        )
    raise AssertionError(f"Unexpected schema {response_model}")


def test_labeled_fixture_end_to_end_and_resume(tmp_path: Path) -> None:
    base_cfg = load_config()
    cfg = load_config()
    # Direct runs & cache into tmp_path so repo workspace stays clean during fixture tests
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
        max_retries=2,
        concurrency=1,
        media_inspection="auto",
    )

    sample_csv = cfg.dataset_dir / "sample_marketing_requests.csv"
    reqs = [r for r in load_marketing_requests(sample_csv) if r.case_id in ("case_01", "case_02")]
    out_csv = tmp_path / "fixture_sample.csv"
    client = FixtureLLMClient(_fixture_llm_handler)

    summary = run_requests(
        cfg=cfg,
        requests=reqs,
        input_csv_path=sample_csv,
        mode="sample",
        run_id="fixture_pilot_1",
        output_csv_path=out_csv,
        llm_client=client,
        resume=False,
    )
    assert summary["completed"] == 2
    assert summary["failed"] == 0
    assert summary["total_calls"] == 8  # 4 LLM calls per case (interpret, plan, challenge, narrative)

    rows = read_and_validate_output_csv(out_csv)
    assert [r.case_id for r in rows] == ["case_01", "case_02"]
    assert rows[0].unallocated_budget_usd == 15
    assert rows[1].unallocated_budget_usd == 17

    # Resume with same run_id uses checkpoints without extra model calls
    summary_resumed = run_requests(
        cfg=cfg,
        requests=reqs,
        input_csv_path=sample_csv,
        mode="sample",
        run_id="fixture_pilot_1",
        output_csv_path=out_csv,
        llm_client=client,
        resume=True,
    )
    assert summary_resumed["completed"] == 2


def test_missing_credentials_returns_config_required(monkeypatch) -> None:
    for k in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    rc = cli_main(["--mode", "sample", "--case-id", "case_01", "--no-dotenv"])
    assert rc == 2


def test_zero_dollar_budget_guard_blocks_live_api_calls(monkeypatch, tmp_path: Path, capsys) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIza_dummy_guard_test_only")
    monkeypatch.setenv("ADVERDICT_PROVIDER", "gemini")
    monkeypatch.setenv("ADVERDICT_MAX_BUDGET_USD", "0.00")
    rc = cli_main(["--mode", "sample", "--case-id", "case_01", "--no-dotenv"])
    assert rc == 3
    err = capsys.readouterr().err
    assert "budget_guard_blocked" in err

    class _DummyLiveClient:
        provider_name = "gemini"
        model_name = "gemini-3.8-flash"

        def complete_structured(self, **kwargs):
            raise AssertionError("Live LLM client must NOT be called when max_budget_usd=0.00")

    base_cfg = load_config(load_env_file=False)
    sample_csv = base_cfg.dataset_dir / "sample_marketing_requests.csv"
    reqs = [r for r in load_marketing_requests(sample_csv) if r.case_id == "case_01"]
    with pytest.raises(BudgetGuardError):
        run_requests(
            cfg=base_cfg,
            requests=reqs,
            input_csv_path=sample_csv,
            mode="sample",
            run_id="guard_test",
            output_csv_path=tmp_path / "blocked.csv",
            llm_client=_DummyLiveClient(),
        )


def test_technical_failure_is_logged_and_never_fabricated(tmp_path: Path) -> None:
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
        concurrency=1,
        media_inspection="off",
    )

    def failing_handler(sys_p, user_p, model_cls):
        raise RuntimeError("Simulated transient API failure")

    sample_csv = cfg.dataset_dir / "sample_marketing_requests.csv"
    reqs = [r for r in load_marketing_requests(sample_csv) if r.case_id == "case_01"]
    out_csv = tmp_path / "should_not_exist.csv"
    summary = run_requests(
        cfg=cfg,
        requests=reqs,
        input_csv_path=sample_csv,
        mode="sample",
        run_id="fixture_err_1",
        output_csv_path=out_csv,
        llm_client=FixtureLLMClient(failing_handler),
    )
    assert summary["completed"] == 0
    assert summary["failed"] == 1
    assert summary["failed_case_ids"] == ["case_01"]
    assert not out_csv.exists()
    assert (tmp_path / "runs" / "sample" / "fixture_err_1" / "errors.jsonl").is_file()
