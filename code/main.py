"""AdVerdict CLI entry point.

Default full-run command after configuration:
    python code/main.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from adverdict.briefs import BriefStore
from adverdict.config import RuntimeConfig, load_config
from adverdict.csv_io import load_marketing_requests, verify_template_header
from adverdict.schemas import MarketingRequest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="adverdict",
        description="AdVerdict campaign budget allocation agent",
    )
    parser.add_argument(
        "--mode",
        choices=["sample", "scored"],
        default="scored",
        help="Input set to run: sample (37 cases) or scored (500 cases, default).",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        default=[],
        help="Filter to specific case_id(s); repeatable or comma-separated.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of selected cases to process.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Explicit run ID for checkpointing and resuming.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing run ID matching code, input, model, and prompt versions.",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Validate dataset counts, load selected request(s) + brief, and display input summary without running inference.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Override output CSV path (sample mode defaults inside code/runs/sample/, scored mode defaults to root output.csv).",
    )
    parser.add_argument("--provider", default=None, help="Override configured LLM provider (gemini|ollama|openai_compatible|anthropic).")
    parser.add_argument("--model", default=None, help="Override configured LLM model.")
    parser.add_argument("--vision-provider", default=None, help="Override multimodal vision provider (default: same as --provider).")
    parser.add_argument("--vision-model", default=None, help="Override multimodal vision model.")
    parser.add_argument("--base-url", default=None, help="Override base URL (e.g. http://localhost:11434 for Ollama).")
    parser.add_argument("--ollama-num-ctx", type=int, default=None, help="Ollama context window tokens.")
    parser.add_argument("--ollama-num-predict", type=int, default=None, help="Ollama max output tokens.")
    parser.add_argument("--ollama-think", action="store_true", help="Enable Qwen3 thinking tokens (disabled by default for speed).")
    parser.add_argument("--concurrency", type=int, default=None, help="Override worker concurrency.")
    parser.add_argument(
        "--arch",
        choices=["4call", "2call"],
        default="4call",
        help="Agent call architecture: 4call (default) or 2call (optimized half-call mode).",
    )
    parser.add_argument(
        "--rpm",
        type=float,
        default=None,
        help="Maximum requests per minute for rate pacing (e.g., 12 for free tier).",
    )
    parser.add_argument(
        "--allow-free-tier",
        action="store_true",
        help="Explicitly allow live calls when ADVERDICT_MAX_BUDGET_USD=0.00 (only when project is verified Free Tier).",
    )
    parser.add_argument(
        "--no-dotenv",
        action="store_true",
        help="Do not load code/.env (use process environment only).",
    )
    return parser.parse_args(argv)


def resolve_case_ids(raw_args: list[str]) -> list[str]:
    ids: list[str] = []
    for item in raw_args:
        for part in item.split(","):
            part = part.strip()
            if part and part not in ids:
                ids.append(part)
    return ids


def resolve_output_path(cfg: RuntimeConfig, mode: str, run_id: str, explicit_output: Path | None) -> Path:
    if explicit_output is not None:
        resolved = explicit_output.resolve()
        if resolved == (cfg.dataset_dir / "output.csv").resolve():
            raise ValueError("Refusing to overwrite read-only template dataset/output.csv")
        return resolved
    if mode == "sample":
        return cfg.runs_dir / "sample" / run_id / "output.csv"
    return cfg.repo_root / "output.csv"


def select_requests(
    requests: list[MarketingRequest],
    case_ids: list[str],
    limit: int | None,
) -> list[MarketingRequest]:
    selected = requests
    if case_ids:
        by_id = {r.case_id: r for r in requests}
        missing = [cid for cid in case_ids if cid not in by_id]
        if missing:
            raise ValueError(f"Unknown case_id(s): {missing}")
        selected = [by_id[cid] for cid in case_ids]
    if limit is not None:
        if limit < 0:
            raise ValueError("--limit must be >= 0")
        selected = selected[:limit]
    return selected


def default_run_id(mode: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short = hashlib.sha256(f"{mode}:{stamp}".encode("utf-8")).hexdigest()[:6]
    return f"{mode}_{stamp}_{short}"


def validate_dataset_counts(cfg: RuntimeConfig) -> tuple[list[MarketingRequest], list[MarketingRequest]]:
    verify_template_header(cfg.dataset_dir / "output.csv")
    sample_reqs = load_marketing_requests(cfg.dataset_dir / "sample_marketing_requests.csv")
    scored_reqs = load_marketing_requests(cfg.dataset_dir / "marketing_requests.csv")
    if len(sample_reqs) != 37:
        raise ValueError(f"Expected 37 sample requests, found {len(sample_reqs)}")
    if len(scored_reqs) != 500:
        raise ValueError(f"Expected 500 unique scored requests, found {len(scored_reqs)}")
    return sample_reqs, scored_reqs


def format_input_summary(req: MarketingRequest, brief_store: BriefStore) -> dict[str, object]:
    brief = brief_store.get(req.campaign_id)
    return {
        "case_id": req.case_id,
        "campaign_id": req.campaign_id,
        "campaign_title": brief.title,
        "brief_file": brief.source_path,
        "as_of": req.as_of.isoformat(),
        "decision_deadline": req.decision_deadline.isoformat(),
        "budget_usd": str(req.budget_usd),
        "objective": req.objective,
        "success_event": req.success_event,
        "outcome_value_usd": str(req.outcome_value_usd) if req.outcome_value_usd is not None else None,
        "incentive_cost_usd": str(req.incentive_cost_usd) if req.incentive_cost_usd is not None else None,
        "secondary_rule": f"{req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%",
        "brief_total_budget": brief.total_budget_text,
        "brief_testing_allowance": brief.testing_allowance_text,
        "question_preview": req.question[:180],
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config(
        provider=args.provider,
        model=args.model,
        vision_provider=args.vision_provider,
        vision_model=args.vision_model,
        load_env_file=not args.no_dotenv,
    )
    from dataclasses import replace

    cfg_updates: dict[str, object] = {}
    if args.concurrency is not None:
        cfg_updates["concurrency"] = max(1, args.concurrency)
    if args.base_url is not None:
        cfg_updates["base_url"] = args.base_url.strip()
    if args.ollama_num_ctx is not None:
        cfg_updates["ollama_num_ctx"] = args.ollama_num_ctx
    if args.ollama_num_predict is not None:
        cfg_updates["ollama_num_predict"] = args.ollama_num_predict
    if args.ollama_think:
        cfg_updates["ollama_think"] = True
    if cfg_updates:
        cfg = replace(cfg, **cfg_updates)  # type: ignore[arg-type]
    sample_reqs, scored_reqs = validate_dataset_counts(cfg)
    brief_store = BriefStore(cfg.dataset_dir / "campaign_briefs")

    source_reqs = sample_reqs if args.mode == "sample" else scored_reqs
    selected = select_requests(source_reqs, resolve_case_ids(args.case_id), args.limit)
    run_id = args.run_id or default_run_id(args.mode)
    out_path = resolve_output_path(cfg, args.mode, run_id, args.output)

    if args.inspect_only:
        payload = {
            "mode": args.mode,
            "run_id": run_id,
            "resume": args.resume,
            "output_path": str(out_path),
            "sample_count": len(sample_reqs),
            "scored_unique_count": len(scored_reqs),
            "selected_count": len(selected),
            "provider": cfg.provider,
            "model": cfg.model,
            "credentials_configured": cfg.has_provider_credentials(),
            "summaries": [format_input_summary(r, brief_store) for r in selected],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    if not cfg.has_provider_credentials():
        print(
            json.dumps(
                {
                    "status": "configuration_required",
                    "message": (
                        f"Missing credentials for provider={cfg.provider!r}. "
                        f"Set {cfg.credential_env_hint()} privately in your environment or code/.env. "
                        "Use --inspect-only to inspect inputs without inference, or run pytest for fixture tests."
                    ),
                    "mode": args.mode,
                    "selected_count": len(selected),
                    "output_path": str(out_path),
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2

    uses_cloud_text = cfg.provider.lower() != "ollama"
    uses_cloud_vision = cfg.vision_provider.lower() != "ollama" and cfg.media_inspection != "off" and cfg.has_vision_credentials()
    if (uses_cloud_text or uses_cloud_vision) and cfg.max_budget_usd <= 0 and not args.allow_free_tier:
        print(
            json.dumps(
                {
                    "status": "budget_guard_blocked",
                    "message": (
                        f"Zero-dollar budget guard blocked live {cfg.provider}/{cfg.vision_provider} execution because "
                        f"ADVERDICT_MAX_BUDGET_USD={cfg.max_budget_usd}. Set ADVERDICT_MAX_BUDGET_USD > 0 for paid inference "
                        "or pass --allow-free-tier if your project billing tier is confirmed Free Tier."
                    ),
                    "mode": args.mode,
                    "selected_count": len(selected),
                    "output_path": str(out_path),
                },
                indent=2,
            ),
            file=sys.stderr,
        )
        return 3

    from adverdict.llm import build_llm_client, build_vision_llm_client
    from adverdict.runner import run_requests

    input_csv = cfg.dataset_dir / ("sample_marketing_requests.csv" if args.mode == "sample" else "marketing_requests.csv")
    llm_client = build_llm_client(cfg, max_rpm=args.rpm)
    vision_llm_client = build_vision_llm_client(cfg, max_rpm=args.rpm)
    summary = run_requests(
        cfg=cfg,
        requests=selected,
        input_csv_path=input_csv,
        mode=args.mode,
        run_id=run_id,
        output_csv_path=out_path,
        llm_client=llm_client,
        vision_llm_client=vision_llm_client,
        resume=args.resume,
        allow_free_tier=args.allow_free_tier,
        arch=args.arch,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
