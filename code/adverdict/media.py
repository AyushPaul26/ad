"""Selective creative and media inspection with Pillow, FFmpeg, hash caching, and gap disclosure."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from PIL import Image


@dataclass(frozen=True)
class MediaSpec:
    """Served context and inspection parameters determining the cache key."""

    ad_id: str
    media_rel_path: str
    placement: str = ""
    language: str | None = None
    crop_box: tuple[int, int, int, int] | None = None  # (left, top, right, bottom)
    top_fraction: float | None = None  # e.g., 0.76 for "top 76% of height"
    window_ms: tuple[int, int] | None = None
    audio_setting: str = "unknown"  # "sound_on" | "muted" | "unknown"
    model_version: str = "local_metadata_only"


@dataclass(frozen=True)
class MediaInspectionResult:
    """Result of inspecting a creative asset without inferring content from filenames."""

    ad_id: str
    media_kind: str  # "image" | "video" | "text_only" | "missing"
    content_sha256: str | None
    cache_key: str
    cached: bool
    technical_metadata: dict[str, Any]
    extracted_artifacts: list[str]
    visual_summary: str | None
    audio_transcript: str | None
    inspection_gap: str | None
    claims: list[dict[str, Any]] = field(default_factory=list)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def build_media_cache_key(content_sha256: str, spec: MediaSpec) -> str:
    payload = {
        "content_sha256": content_sha256,
        "crop_box": list(spec.crop_box) if spec.crop_box else None,
        "top_fraction": spec.top_fraction,
        "window_ms": list(spec.window_ms) if spec.window_ms else None,
        "placement": spec.placement,
        "language": spec.language,
        "audio_setting": spec.audio_setting,
        "model_version": spec.model_version,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_placement_crop_box(
    width: int,
    height: int,
    placement: str,
) -> tuple[int, int, int, int] | None:
    """Determine if a placement imposes a distinct served crop (e.g., 9:16 stories/reels vs 4:5 feed)."""
    p = placement.lower()
    if width <= 0 or height <= 0:
        return None
    if "stories" in p or "reels" in p:
        target_ratio = 9 / 16
    elif "feed" in p:
        target_ratio = 4 / 5
    else:
        return None

    cur_ratio = width / height
    if abs(cur_ratio - target_ratio) < 0.03:
        return None
    if cur_ratio > target_ratio:
        new_w = max(1, int(round(height * target_ratio)))
        left = (width - new_w) // 2
        return (left, 0, left + new_w, height)
    new_h = max(1, int(round(width / target_ratio)))
    top = (height - new_h) // 2
    return (0, top, width, top + new_h)


class MediaInspector:
    """Inspects local creative images/videos with Pillow, FFmpeg, and optional vision/audio callbacks."""

    def __init__(
        self,
        *,
        dataset_dir: Path,
        cache_dir: Path,
        vision_fn: Callable[[Path, MediaSpec, dict[str, Any]], str | dict[str, Any]] | None = None,
        transcribe_fn: Callable[[Path, MediaSpec], str] | None = None,
        model_version: str = "local_metadata_only",
        video_model_version_suffix: str = "",
        reuse_cache_model_versions: tuple[str, ...] = (),
    ) -> None:
        self.dataset_dir = dataset_dir.resolve()
        self.cache_dir = cache_dir.resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.vision_fn = vision_fn
        self.transcribe_fn = transcribe_fn
        self.model_version = model_version
        self.video_model_version_suffix = video_model_version_suffix
        self.reuse_cache_model_versions = reuse_cache_model_versions

    def _cache_json_path(self, cache_key: str) -> Path:
        return self.cache_dir / f"{cache_key}.json"

    def inspect(self, spec: MediaSpec) -> MediaInspectionResult:
        """Inspect creative media deterministically, caching by content hash + context + model."""
        if not spec.media_rel_path:
            return MediaInspectionResult(
                ad_id=spec.ad_id,
                media_kind="text_only",
                content_sha256=None,
                cache_key=f"text_only:{spec.ad_id}",
                cached=False,
                technical_metadata={"placement": spec.placement, "language": spec.language},
                extracted_artifacts=[],
                visual_summary=None,
                audio_transcript=None,
                inspection_gap=None,
            )

        rel_paths = [p.strip() for p in spec.media_rel_path.splitlines() if p.strip()]
        resolved_paths = [(self.dataset_dir / rp).resolve() for rp in rel_paths]
        existing_paths = [p for p in resolved_paths if p.is_file()]
        if not existing_paths:
            return MediaInspectionResult(
                ad_id=spec.ad_id,
                media_kind="missing",
                content_sha256=None,
                cache_key=f"missing:{spec.ad_id}",
                cached=False,
                technical_metadata={"expected_rel_path": spec.media_rel_path},
                extracted_artifacts=[],
                visual_summary=None,
                audio_transcript=None,
                inspection_gap=f"Media file missing at {spec.media_rel_path}; recommendation narrowed to copy, CTA, and tabular metrics.",
            )

        media_path = existing_paths[0]
        extra_paths = existing_paths[1:]
        if extra_paths:
            h_combo = hashlib.sha256()
            for ep in existing_paths:
                h_combo.update(sha256_file(ep).encode("utf-8"))
            content_hash = h_combo.hexdigest()
        else:
            content_hash = sha256_file(media_path)
        suffix = media_path.suffix.lower()
        base_mv = self.model_version if spec.model_version == "local_metadata_only" else spec.model_version
        if (
            suffix in (".mp4", ".mov", ".webm", ".mkv")
            and spec.audio_setting != "muted"
            and self.video_model_version_suffix
        ):
            base_mv = f"{base_mv}{self.video_model_version_suffix}"
        effective_spec = MediaSpec(
            ad_id=spec.ad_id,
            media_rel_path=spec.media_rel_path,
            placement=spec.placement,
            language=spec.language,
            crop_box=spec.crop_box,
            top_fraction=spec.top_fraction,
            window_ms=spec.window_ms,
            audio_setting=spec.audio_setting,
            model_version=base_mv,
        )
        cache_key = build_media_cache_key(content_hash, effective_spec)
        cache_file = self._cache_json_path(cache_key)
        hit_file: Path | None = cache_file if cache_file.is_file() else None
        is_vid_unmuted = suffix in (".mp4", ".mov", ".webm", ".mkv") and spec.audio_setting != "muted"
        if hit_file is None and self.reuse_cache_model_versions:
            for alt_mv in self.reuse_cache_model_versions:
                cand_mv = f"{alt_mv}{self.video_model_version_suffix}" if (is_vid_unmuted and self.video_model_version_suffix and not alt_mv.endswith(self.video_model_version_suffix)) else alt_mv
                alt_spec = MediaSpec(
                    ad_id=spec.ad_id,
                    media_rel_path=spec.media_rel_path,
                    placement=spec.placement,
                    language=spec.language,
                    crop_box=spec.crop_box,
                    top_fraction=spec.top_fraction,
                    window_ms=spec.window_ms,
                    audio_setting=spec.audio_setting,
                    model_version=cand_mv,
                )
                alt_key = build_media_cache_key(content_hash, alt_spec)
                alt_file = self._cache_json_path(alt_key)
                if alt_file.is_file():
                    alt_data = json.loads(alt_file.read_text(encoding="utf-8"))
                    if alt_data.get("visual_summary"):
                        hit_file = alt_file
                        cache_key = alt_key
                        break
        if hit_file is not None:
            data = json.loads(hit_file.read_text(encoding="utf-8"))
            return MediaInspectionResult(
                ad_id=data["ad_id"],
                media_kind=data["media_kind"],
                content_sha256=data["content_sha256"],
                cache_key=cache_key,
                cached=True,
                technical_metadata=data["technical_metadata"],
                extracted_artifacts=data["extracted_artifacts"],
                visual_summary=data["visual_summary"],
                audio_transcript=data["audio_transcript"],
                inspection_gap=data["inspection_gap"],
                claims=data.get("claims", []),
            )

        suffix = media_path.suffix.lower()
        if suffix in (".jpg", ".jpeg", ".png", ".webp"):
            res = self._inspect_image(media_path, content_hash, cache_key, effective_spec, extra_carousel_paths=extra_paths)
        elif suffix in (".mp4", ".mov", ".webm", ".mkv"):
            res = self._inspect_video(media_path, content_hash, cache_key, effective_spec)
        else:
            res = MediaInspectionResult(
                ad_id=spec.ad_id,
                media_kind="unknown",
                content_sha256=content_hash,
                cache_key=cache_key,
                cached=False,
                technical_metadata={"suffix": suffix},
                extracted_artifacts=[],
                visual_summary=None,
                audio_transcript=None,
                inspection_gap=f"Unsupported media format {suffix}; narrowed recommendation to text and metrics.",
            )

        # Do not poison cache if vision failed only due to transient quota exhaustion
        if not (res.inspection_gap and "quota exhausted" in res.inspection_gap.lower()):
            cache_file.write_text(
                json.dumps(
                    {
                        "ad_id": res.ad_id,
                        "media_kind": res.media_kind,
                        "content_sha256": res.content_sha256,
                        "technical_metadata": res.technical_metadata,
                        "extracted_artifacts": res.extracted_artifacts,
                        "visual_summary": res.visual_summary,
                        "audio_transcript": res.audio_transcript,
                        "inspection_gap": res.inspection_gap,
                        "claims": res.claims,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        return res

    def _inspect_image(
        self,
        path: Path,
        content_hash: str,
        cache_key: str,
        spec: MediaSpec,
        extra_carousel_paths: list[Path] | None = None,
    ) -> MediaInspectionResult:
        with Image.open(path) as im:
            width, height = im.size
            mode = im.mode
            fmt = im.format
            crop_box = spec.crop_box
            if crop_box is None and spec.top_fraction is not None and 0.0 < spec.top_fraction < 1.0:
                crop_box = (0, 0, width, max(1, int(round(height * spec.top_fraction))))
            if crop_box is None:
                crop_box = compute_placement_crop_box(width, height, spec.placement)
            artifact_path = path
            extracted: list[str] = []
            if crop_box is not None:
                cropped = im.crop(crop_box)
                crop_out = self.cache_dir / f"{cache_key}_crop.png"
                cropped.save(crop_out)
                artifact_path = crop_out
                extracted.append(str(crop_out))

        carousel_all = [str(p) for p in [path, *(extra_carousel_paths or [])]]
        meta = {
            "width": width,
            "height": height,
            "mode": mode,
            "format": fmt,
            "aspect_ratio": round(width / height, 4) if height else None,
            "crop_box": list(crop_box) if crop_box else None,
            "top_fraction": spec.top_fraction,
            "original_image_path": str(path),
            "carousel_count": len(carousel_all),
            "carousel_paths": carousel_all if len(carousel_all) > 1 else None,
            "placement": spec.placement,
            "language": spec.language,
        }

        visual_summary: str | None = None
        gap: str | None = None
        if self.vision_fn is not None:
            vis_out = self.vision_fn(artifact_path, spec, meta)
            if isinstance(vis_out, dict) and vis_out.get("__quota_gap__"):
                gap = str(vis_out["__quota_gap__"])
            else:
                visual_summary = vis_out.get("visual_summary") if isinstance(vis_out, dict) else vis_out
        else:
            gap = "No multimodal vision model configured; visual semantics uninspected (filename not used to infer content)."

        return MediaInspectionResult(
            ad_id=spec.ad_id,
            media_kind="image",
            content_sha256=content_hash,
            cache_key=cache_key,
            cached=False,
            technical_metadata=meta,
            extracted_artifacts=extracted,
            visual_summary=visual_summary,
            audio_transcript=None,
            inspection_gap=gap,
        )

    def _inspect_video(
        self,
        path: Path,
        content_hash: str,
        cache_key: str,
        spec: MediaSpec,
    ) -> MediaInspectionResult:
        ffprobe_bin = shutil.which("ffprobe")
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffprobe_bin or not ffmpeg_bin:
            return MediaInspectionResult(
                ad_id=spec.ad_id,
                media_kind="video",
                content_sha256=content_hash,
                cache_key=cache_key,
                cached=False,
                technical_metadata={"error": "ffmpeg/ffprobe missing"},
                extracted_artifacts=[],
                visual_summary=None,
                audio_transcript=None,
                inspection_gap="FFmpeg/ffprobe unavailable; video streams and frames uninspected.",
            )

        probe = subprocess.run(
            [ffprobe_bin, "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(path)],
            capture_output=True,
            text=True,
            check=True,
        )
        info = json.loads(probe.stdout)
        v_stream = next((s for s in info.get("streams", []) if s.get("codec_type") == "video"), {})
        a_stream = next((s for s in info.get("streams", []) if s.get("codec_type") == "audio"), None)
        duration_s = float(info.get("format", {}).get("duration") or v_stream.get("duration") or 0.0)
        width = int(v_stream.get("width") or 0)
        height = int(v_stream.get("height") or 0)

        # Sample keyframe(s) inside requested window (or start/midpoint)
        if spec.window_ms is not None:
            start_s = spec.window_ms[0] / 1000.0
            end_s = spec.window_ms[1] / 1000.0
            sample_ts = [round((start_s + end_s) / 2.0, 3)]
        else:
            sample_ts = [0.5] if duration_s >= 1.0 else [0.0]
            if duration_s >= 4.0:
                sample_ts.append(round(min(duration_s - 0.5, 3.5), 3))

        extracted: list[str] = []
        frame_paths: list[Path] = []
        for idx, ts in enumerate(sample_ts):
            frame_out = self.cache_dir / f"{cache_key}_frame_{idx}.jpg"
            subprocess.run(
                [ffmpeg_bin, "-y", "-ss", str(ts), "-i", str(path), "-frames:v", "1", "-q:v", "2", str(frame_out)],
                capture_output=True,
                check=True,
            )
            if frame_out.is_file():
                crop_box = spec.crop_box or compute_placement_crop_box(width, height, spec.placement)
                if crop_box is not None:
                    with Image.open(frame_out) as im:
                        im.crop(crop_box).save(frame_out)
                extracted.append(str(frame_out))
                frame_paths.append(frame_out)

        meta = {
            "width": width,
            "height": height,
            "duration_s": round(duration_s, 3),
            "has_audio": a_stream is not None,
            "audio_codec": a_stream.get("codec_name") if a_stream else None,
            "sample_timestamps_s": sample_ts,
            "window_ms": list(spec.window_ms) if spec.window_ms else None,
            "original_video_path": str(path),
            "extracted_frames": [str(fp) for fp in frame_paths],
            "placement": spec.placement,
            "audio_setting": spec.audio_setting,
        }

        visual_summary: str | None = None
        vision_audio_transcript: str | None = None
        vision_quota_gap: str | None = None
        gaps: list[str] = []
        if self.vision_fn is not None and (frame_paths or path.is_file()):
            target = frame_paths[0] if frame_paths else path
            vis_out = self.vision_fn(target, spec, meta)
            if isinstance(vis_out, dict) and vis_out.get("__quota_gap__"):
                vision_quota_gap = str(vis_out["__quota_gap__"])
                gaps.append(vision_quota_gap)
            elif isinstance(vis_out, dict):
                visual_summary = vis_out.get("visual_summary")
                vision_audio_transcript = vis_out.get("audio_transcript")
            else:
                visual_summary = vis_out
        else:
            gaps.append("No multimodal vision model configured; extracted frames available, visual content uninspected.")

        audio_transcript: str | None = None
        audio_extracted: Path | None = None
        if a_stream is not None and spec.audio_setting != "muted":
            wav_out = self.cache_dir / f"{cache_key}_audio.wav"
            subprocess.run(
                [ffmpeg_bin, "-y", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", str(wav_out)],
                capture_output=True,
                check=True,
            )
            if wav_out.is_file():
                extracted.append(str(wav_out))
                audio_extracted = wav_out
                if self.transcribe_fn is not None:
                    audio_transcript = self.transcribe_fn(audio_extracted, spec)
                elif vision_audio_transcript is not None:
                    audio_transcript = vision_audio_transcript
                elif not vision_quota_gap:
                    gaps.append("Audio stream present, but no transcription model configured.")
        elif a_stream is not None and spec.audio_setting == "muted":
            gaps.append("Served muted; audio track ignored per placement/audio setting.")

        return MediaInspectionResult(
            ad_id=spec.ad_id,
            media_kind="video",
            content_sha256=content_hash,
            cache_key=cache_key,
            cached=False,
            technical_metadata=meta,
            extracted_artifacts=extracted,
            visual_summary=visual_summary,
            audio_transcript=audio_transcript,
            inspection_gap=" ".join(gaps) if gaps else None,
        )
