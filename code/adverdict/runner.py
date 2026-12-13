"""Batch/pilot execution runner with atomic checkpointing, version-matched resume, and telemetry."""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from decimal import Decimal
from pathlib import Path
from typing import Any

from .agent import AdVerdictAgent, CaseExecutionResult, PROMPT_VERSION
from .config import RuntimeConfig
from .csv_io import write_output_csv
from .llm import CallUsageRecord, LLMClient, QuotaExhaustedError
from .media import MediaInspector, MediaSpec
from .schemas import MarketingRequest, OutputRecord
from .tools import EvidenceToolbox
from pydantic import BaseModel


class _VisionNote(BaseModel):
    visible_details: str
    on_screen_text: str = ""
    spoken_audio: str = ""


class BudgetGuardError(RuntimeError):
    """Raised when live paid API calls are attempted under a zero-dollar budget guard."""


def compute_version_fingerprint(
    *,
    cfg: RuntimeConfig,
    input_path: Path,
    provider: str,
    model: str,
    arch: str = "4call",
    vision_provider: str | None = None,
    vision_model: str | None = None,
) -> str:
    """Compute a deterministic version fingerprint for safe resume checks."""
    h = hashlib.sha256()
    for py_file in sorted((cfg.code_root / "adverdict").glob("*.py")):
        h.update(py_file.name.encode("utf-8"))
        h.update(py_file.read_bytes())
    h.update(input_path.read_bytes())
    vp = vision_provider or provider
    vm = vision_model or model
    extra = f"|{vp}|{vm}" if (vp != provider or vm != model) else ""
    h.update(f"{provider}|{model}|{PROMPT_VERSION}|{arch}{extra}".encode("utf-8"))
    return h.hexdigest()[:16]


def run_requests(
    *,
    cfg: RuntimeConfig,
    requests: list[MarketingRequest],
    input_csv_path: Path,
    mode: str,
    run_id: str,
    output_csv_path: Path,
    llm_client: LLMClient,
    vision_llm_client: LLMClient | None = None,
    resume: bool = False,
    allow_free_tier: bool = False,
    arch: str = "4call",
) -> dict[str, Any]:
    """Execute requests with bounded concurrency, atomic checkpoints, and separate error tracking."""
    uses_cloud_text = llm_client.provider_name not in ("fixture", "ollama")
    active_vis_client = vision_llm_client if vision_llm_client is not None else (None if llm_client.provider_name == "ollama" else llm_client)
    uses_cloud_vision = active_vis_client is not None and active_vis_client.provider_name not in ("fixture", "ollama")
    if (uses_cloud_text or uses_cloud_vision) and cfg.max_budget_usd <= Decimal("0") and not allow_free_tier:
        raise BudgetGuardError(
            "Zero-dollar budget guard active (ADVERDICT_MAX_BUDGET_USD=0.00). "
            "Set ADVERDICT_MAX_BUDGET_USD > 0 for paid inference or pass --allow-free-tier when free tier is verified."
        )

    t_start = time.perf_counter()
    run_dir = cfg.runs_dir / mode / run_id
    cases_dir = run_dir / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "manifest.json"
    usage_log_path = run_dir / "usage.jsonl"
    errors_log_path = run_dir / "errors.jsonl"

    vis_prov_name = active_vis_client.provider_name if active_vis_client else "local_metadata_only"
    vis_model_name = active_vis_client.model_name if active_vis_client else "local_metadata_only"
    fingerprint = compute_version_fingerprint(
        cfg=cfg,
        input_path=input_csv_path,
        provider=llm_client.provider_name,
        model=llm_client.model_name,
        arch=arch,
        vision_provider=vis_prov_name if active_vis_client is not llm_client else llm_client.provider_name,
        vision_model=vis_model_name if active_vis_client is not llm_client else llm_client.model_name,
    )

    if resume and manifest_path.is_file():
        prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prev_manifest.get("fingerprint") != fingerprint:
            raise ValueError(
                f"Cannot resume run_id={run_id!r}: fingerprint mismatch "
                f"(existing={prev_manifest.get('fingerprint')}, current={fingerprint})."
            )
    else:
        manifest_path.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "mode": mode,
                    "provider": llm_client.provider_name,
                    "model": llm_client.model_name,
                    "vision_provider": vis_prov_name,
                    "vision_model": vis_model_name,
                    "prompt_version": PROMPT_VERSION,
                    "fingerprint": fingerprint,
                    "input_csv": str(input_csv_path),
                    "total_selected": len(requests),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    toolbox = EvidenceToolbox(cfg.dataset_dir)
    vision_usage_records: list[CallUsageRecord] = []
    vision_lock = threading.Lock()
    vision_quota_exhausted = threading.Event()
    vision_fn = None
    if active_vis_client is not None and active_vis_client.provider_name not in ("fixture", "ollama") and cfg.media_inspection != "off":
        def _vision_hook(artifact: Path, spec: MediaSpec, meta: dict[str, Any]) -> dict[str, Any]:
            if vision_quota_exhausted.is_set() and active_vis_client is not llm_client:
                return {
                    "__quota_gap__": (
                        f"Cloud vision ({active_vis_client.model_name}) quota exhausted; local Pillow/FFmpeg metadata "
                        "extracted, semantic visual/audio inspection unavailable (narrowed to copy, CTA, and metrics)."
                    )
                }
            media_inputs: list[Path] = []
            # If video and Gemini native multimodal, send native MP4 clip (all clips <4MB) + keyframes fallback
            orig_vid = meta.get("original_video_path")
            orig_img = meta.get("original_image_path")
            used_native_av = bool(
                "gemini" in active_vis_client.model_name.lower()
                and orig_vid
                and Path(orig_vid).is_file()
                and Path(orig_vid).stat().st_size <= 15 * 1024 * 1024
            )
            if used_native_av and orig_vid:
                media_inputs.append(Path(orig_vid))
            else:
                if orig_img and Path(orig_img).is_file() and Path(orig_img) != artifact:
                    media_inputs.append(Path(orig_img))
                media_inputs.append(artifact)
                for slide in (meta.get("carousel_paths") or [])[1:4]:
                    if Path(slide).is_file() and Path(slide) not in media_inputs:
                        media_inputs.append(Path(slide))
                for extra_f in meta.get("extracted_frames", [])[1:3]:
                    if Path(extra_f).is_file():
                        media_inputs.append(Path(extra_f))

            try:
                obs, v_usage = active_vis_client.complete_structured(
                    run_id=run_id,
                    case_id=spec.ad_id,
                    step="inspect_media_vision",
                    system_prompt=(
                        "Describe ONLY literal visible elements, timestamps, and exact on-screen text shown in the provided creative asset(s). "
                        "If unmuted video is provided, put verbatim spoken dialogue in spoken_audio (or 'No spoken dialogue detected' if music/silent). "
                        "If both original and cropped images are provided, note what appears inside vs outside the crop."
                    ),
                    user_prompt=f"Ad {spec.ad_id}, placement={spec.placement}, language={spec.language}, window={spec.window_ms}, top_fraction={spec.top_fraction}, meta={meta}",
                    response_model=_VisionNote,
                    media_paths=media_inputs,
                )
            except QuotaExhaustedError:
                if active_vis_client is not llm_client:
                    vision_quota_exhausted.set()
                    return {
                        "__quota_gap__": (
                            f"Cloud vision ({active_vis_client.model_name}) quota exhausted; local Pillow/FFmpeg metadata "
                            "extracted, semantic visual/audio inspection unavailable (narrowed to copy, CTA, and metrics)."
                        )
                    }
                raise
            with vision_lock:
                vision_usage_records.extend(v_usage)
                with usage_log_path.open("a", encoding="utf-8", newline="\n") as uf:
                    for u in v_usage:
                        uf.write(json.dumps(asdict(u), ensure_ascii=False) + "\n")
            vis_text = f"{obs.visible_details}" + (f" | On-screen text: {obs.on_screen_text}" if obs.on_screen_text else "")
            aud_text = None
            if used_native_av and meta.get("has_audio") and spec.audio_setting != "muted":
                aud_text = obs.spoken_audio.strip() or "No spoken dialogue detected in audio track."
            return {"visual_summary": vis_text, "audio_transcript": aud_text}
        vision_fn = _vision_hook

    media_inspector = MediaInspector(
        dataset_dir=cfg.dataset_dir,
        cache_dir=cfg.cache_dir / "media",
        vision_fn=vision_fn,
        model_version=vis_model_name if vision_fn else "local_metadata_only",
        video_model_version_suffix=":av2" if (vision_fn and "gemini" in vis_model_name.lower()) else "",
        reuse_cache_model_versions=(
            "gemini-3.1-flash-lite",
            "gemini-3.8-flash",
            "gemini-3.5-flash-lite",
            "gemini-2.5-flash-lite",
            "gemini-2.5-flash",
        )
        if llm_client.provider_name != "fixture"
        else (),
    )
    agent = AdVerdictAgent(
        toolbox=toolbox,
        llm=llm_client,
        media_inspector=media_inspector,
        arch=arch,
    )

    lock = threading.Lock()
    stop_event = threading.Event()
    quota_exhausted = False
    results_by_id: dict[str, OutputRecord] = {}
    failed_cases: dict[str, str] = {}
    all_usage: list[CallUsageRecord] = []

    # Load existing completed checkpoints if resuming
    pending_reqs: list[MarketingRequest] = []
    for req in requests:
        case_file = cases_dir / f"{req.case_id}.json"
        if resume and case_file.is_file():
            payload = json.loads(case_file.read_text(encoding="utf-8"))
            if payload.get("fingerprint") == fingerprint:
                results_by_id[req.case_id] = OutputRecord.model_validate(payload["record"])
                for u in payload.get("usage", []):
                    all_usage.append(CallUsageRecord(**u))
                continue
        pending_reqs.append(req)

    total_target = len(requests)
    resumed_count = len(results_by_id)
    newly_completed = 0
    progress_path = run_dir / "progress.json"

    def _emit_progress(force: bool = False) -> None:
        done_now = len(results_by_id)
        if not force and done_now % 25 != 0 and done_now != total_target:
            return
        cur_elapsed = time.perf_counter() - t_start
        rem_cases = max(0, total_target - done_now)
        rate_s = (cur_elapsed / newly_completed) if newly_completed > 0 else None
        est_rem_s = round(rate_s * rem_cases, 1) if rate_s is not None else None
        cur_calls = len(all_usage) + len(vision_usage_records)
        cur_in = sum((u.input_tokens or 0) for u in all_usage) + sum((u.input_tokens or 0) for u in vision_usage_records)
        cur_out = sum((u.output_tokens or 0) for u in all_usage) + sum((u.output_tokens or 0) for u in vision_usage_records)
        prog_payload = {
            "run_id": run_id,
            "completed": done_now,
            "resumed_from_checkpoint": resumed_count,
            "newly_completed": newly_completed,
            "total": total_target,
            "failed": len(failed_cases),
            "quota_exhausted": quota_exhausted,
            "elapsed_seconds": round(cur_elapsed, 1),
            "est_remaining_seconds": est_rem_s,
            "session_calls": cur_calls,
            "session_input_tokens": cur_in,
            "session_output_tokens": cur_out,
        }
        tmp_prog = progress_path.with_suffix(".json.tmp")
        tmp_prog.write_text(json.dumps(prog_payload, indent=2), encoding="utf-8")
        tmp_prog.replace(progress_path)
        eta_str = f"{est_rem_s / 60:.1f}m" if est_rem_s is not None else "n/a"
        print(
            f"[PROGRESS {done_now}/{total_target}] new={newly_completed} failed={len(failed_cases)} "
            f"calls={cur_calls} in={cur_in} out={cur_out} elapsed={cur_elapsed:.1f}s est_rem={eta_str}"
            + (" [QUOTA_STOP]" if quota_exhausted else ""),
            file=sys.stderr,
            flush=True,
        )

    def _process_one(req: MarketingRequest) -> tuple[str, CaseExecutionResult | None, str | None, bool]:
        if stop_event.is_set():
            return req.case_id, None, "Skipped: run paused due to quota exhaustion or budget cap.", False
        try:
            res = agent.run_case(req, run_id=run_id)
            return req.case_id, res, None, False
        except QuotaExhaustedError as qexc:
            stop_event.set()
            return req.case_id, None, f"QuotaExhaustedError: {qexc}", True
        except Exception as exc:
            return req.case_id, None, f"{exc.__class__.__name__}: {exc}", False

    with ThreadPoolExecutor(max_workers=max(1, cfg.concurrency)) as pool:
        futures = [pool.submit(_process_one, req) for req in pending_reqs]
        for fut in as_completed(futures):
            cid, res, err, is_quota = fut.result()
            with lock:
                if is_quota:
                    first_quota = not quota_exhausted
                    quota_exhausted = True
                else:
                    first_quota = False
                if err is not None or res is None:
                    failed_cases[cid] = err or "Unknown error"
                    if not err or not err.startswith("Skipped: run paused"):
                        with errors_log_path.open("a", encoding="utf-8", newline="\n") as ef:
                            ef.write(json.dumps({"case_id": cid, "error": failed_cases[cid]}) + "\n")
                    if first_quota:
                        _emit_progress(force=True)
                else:
                    case_file = cases_dir / f"{cid}.json"
                    tmp_file = case_file.with_suffix(".json.tmp")
                    usage_dicts = [asdict(u) for u in res.usage_records]
                    tmp_file.write_text(
                        json.dumps(
                            {
                                "fingerprint": fingerprint,
                                "record": res.record.model_dump(mode="json"),
                                "trace": res.trace,
                                "usage": usage_dicts,
                            },
                            ensure_ascii=False,
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    tmp_file.replace(case_file)
                    with usage_log_path.open("a", encoding="utf-8", newline="\n") as uf:
                        for ud in usage_dicts:
                            uf.write(json.dumps(ud, ensure_ascii=False) + "\n")
                    results_by_id[cid] = res.record
                    all_usage.extend(res.usage_records)
                    newly_completed += 1
                    _emit_progress(force=False)

    if pending_reqs:
        _emit_progress(force=True)

    # Write CSV only for completed rows in input order (never fabricating failed rows!)
    ordered_records = [results_by_id[r.case_id] for r in requests if r.case_id in results_by_id]
    if ordered_records and not failed_cases:
        write_output_csv(output_csv_path, ordered_records)
    elif ordered_records and failed_cases:
        partial_path = run_dir / "partial_output.csv"
        write_output_csv(partial_path, ordered_records)

    elapsed_s = round(time.perf_counter() - t_start, 3)
    if usage_log_path.is_file():
        logged_rows = [json.loads(line) for line in usage_log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        total_calls = len(logged_rows)
        total_cost = sum((Decimal(str(r.get("estimated_cost_usd") or "0")) for r in logged_rows), Decimal("0"))
        total_in = sum((int(r.get("input_tokens") or 0)) for r in logged_rows)
        total_out = sum((int(r.get("output_tokens") or 0)) for r in logged_rows)
    else:
        combined_usage = all_usage + vision_usage_records
        total_calls = len(combined_usage)
        total_cost = sum((Decimal(u.estimated_cost_usd) for u in combined_usage), Decimal("0"))
        total_in = sum((u.input_tokens or 0) for u in combined_usage)
        total_out = sum((u.output_tokens or 0) for u in combined_usage)

    summary = {
        "run_id": run_id,
        "mode": mode,
        "arch": arch,
        "provider": llm_client.provider_name,
        "model": llm_client.model_name,
        "fingerprint": fingerprint,
        "completed": len(ordered_records),
        "failed": len(failed_cases),
        "quota_exhausted": quota_exhausted,
        "failed_case_ids": sorted(failed_cases.keys()),
        "output_csv": str(output_csv_path) if not failed_cases else None,
        "run_dir": str(run_dir),
        "elapsed_seconds": elapsed_s,
        "total_calls": total_calls,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "estimated_cost_usd": f"{total_cost:.6f}",
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
