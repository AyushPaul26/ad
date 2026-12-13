"""Phase 4 tests: real media inspection, hash caching, gap disclosure, peer vs benchmark, and confounded A/B tests."""

from __future__ import annotations

from pathlib import Path

from adverdict.comparisons import (
    analyze_ab_test,
    build_proposed_followup_test,
    evaluate_peer_comparability,
)
from adverdict.config import load_config
from adverdict.csv_io import load_marketing_requests
from adverdict.media import MediaInspector, MediaSpec
from adverdict.parser import parse_rules_deterministic
from adverdict.tools import EvidenceToolbox


def test_real_image_and_video_inspection_and_caching(tmp_path: Path) -> None:
    cfg = load_config()
    tb = EvidenceToolbox(cfg.dataset_dir)
    ads = tb.get_ad_catalog(ad_ids=["ad_28", "ad_141"])

    vision_calls: list[str] = []

    def fake_vision(artifact: Path, spec: MediaSpec, meta: dict) -> str:
        vision_calls.append(spec.ad_id)
        return f"Inspected {artifact.name} ({meta['width']}x{meta['height']})"

    inspector = MediaInspector(
        dataset_dir=cfg.dataset_dir,
        cache_dir=tmp_path / "media_cache",
        vision_fn=fake_vision,
        model_version="test_vision_v1",
    )

    # Real JPG inspection: ad_28 is 9:16 (338x600), so instagram_stories needs no crop,
    # while facebook_feed (4:5) triggers placement crop extraction
    img_spec_stories = MediaSpec(
        ad_id="ad_28",
        media_rel_path=ads["ad_28"]["media_path"],
        placement="instagram_stories",
        language="en-US",
    )
    res_stories = inspector.inspect(img_spec_stories)
    assert res_stories.media_kind == "image"
    assert res_stories.cached is False
    assert res_stories.content_sha256 is not None
    assert res_stories.technical_metadata["crop_box"] is None

    img_spec = MediaSpec(
        ad_id="ad_28",
        media_rel_path=ads["ad_28"]["media_path"],
        placement="facebook_feed",
        language="en-US",
    )
    res_img = inspector.inspect(img_spec)
    assert res_img.media_kind == "image"
    assert res_img.cached is False
    assert res_img.technical_metadata["width"] > 0
    assert res_img.visual_summary is not None
    assert len(res_img.extracted_artifacts) == 1  # cropped file written

    # Second call with identical spec hits disk cache (no new vision call)
    res_img_cached = inspector.inspect(img_spec)
    assert res_img_cached.cached is True
    assert vision_calls == ["ad_28", "ad_28"]

    # Real MP4 inspection via ffprobe + ffmpeg frame extraction
    vid_spec = MediaSpec(
        ad_id="ad_141",
        media_rel_path=ads["ad_141"]["media_path"],
        placement="facebook_feed",
        window_ms=(1000, 4000),
        audio_setting="muted",
    )
    res_vid = inspector.inspect(vid_spec)
    assert res_vid.media_kind == "video"
    assert res_vid.technical_metadata["duration_s"] > 0
    assert len(res_vid.extracted_artifacts) >= 1
    assert "muted" in (res_vid.inspection_gap or "").lower()


def test_missing_vision_discloses_gap_and_never_uses_filename(tmp_path: Path) -> None:
    cfg = load_config()
    tb = EvidenceToolbox(cfg.dataset_dir)
    ads = tb.get_ad_catalog(ad_ids=["ad_28"])

    inspector = MediaInspector(
        dataset_dir=cfg.dataset_dir,
        cache_dir=tmp_path / "media_cache_no_llm",
        vision_fn=None,
        model_version="local_metadata_only",
    )
    res = inspector.inspect(
        MediaSpec(ad_id="ad_28", media_rel_path=ads["ad_28"]["media_path"], placement="facebook_feed")
    )
    assert res.visual_summary is None
    assert res.inspection_gap is not None
    assert "filename not used" in res.inspection_gap.lower()
    assert "bring-your-phone" not in res.inspection_gap.lower()


def test_real_confounded_ab_test_and_unpoolable_expansion() -> None:
    cfg = load_config()
    tb = EvidenceToolbox(cfg.dataset_dir)
    samples = {r.case_id: r for r in load_marketing_requests(cfg.dataset_dir / "sample_marketing_requests.csv")}

    # Real ab-test_32 in dataset: "changed in both cup composition and featured flavor"
    ab32 = tb.get_ab_tests(case_delivery_ids=["delivery_517"], as_of=samples["case_01"].as_of.replace(year=2026, month=12, day=1))
    assert len(ab32) == 1
    dummy_rules = parse_rules_deterministic(samples["case_01"], tb.get_campaign_brief("campaign_03"), {})
    analyzed = analyze_ab_test(ab32[0], dummy_rules)
    assert analyzed.is_confounded is True
    assert analyzed.claim_scope == "bundle_only"
    assert len(analyzed.varied) >= 2
    assert "bundle" in analyzed.finding.lower()

    # Synthetic unpoolable expansion test
    unpoolable_ab = {
        "comparison_id": "ab_synthetic_exp",
        "arms": [
            {
                "arm_id": "arm_01",
                "assignment_methods": ["Main control delivery."],
                "changed_element": "Control opening.",
                "held_fixed": "Both arms shared audience, placement, and spend.",
                "deliveries": [
                    {
                        "delivery_id": "d1",
                        "delivery": {"ad_id": "ad_a", "spend_usd": 50.0},
                        "scope": {"platform": "Facebook", "channel": "facebook_feed", "region": "US"},
                        "outcomes": [{"event": dummy_rules.qualifying_event, "count": 10}],
                        "secondary_reports": [{"metric": dummy_rules.secondary_metric, "numerator": 1, "denominator": 20}],
                    }
                ],
            },
            {
                "arm_id": "arm_02",
                "assignment_methods": ["automatic audience expansion replenished the edit from the general pool."],
                "changed_element": "The opening scene changed from logo to demo.",
                "held_fixed": "Both arms shared audience, placement, and spend.",
                "deliveries": [
                    {
                        "delivery_id": "d2",
                        "delivery": {"ad_id": "ad_b", "spend_usd": 50.0},
                        "scope": {"platform": "Facebook", "channel": "facebook_feed", "region": "US"},
                        "outcomes": [{"event": dummy_rules.qualifying_event, "count": 12}],
                        "secondary_reports": [{"metric": dummy_rules.secondary_metric, "numerator": 1, "denominator": 20}],
                    }
                ],
            },
        ],
    }
    analyzed_unpool = analyze_ab_test(unpoolable_ab, dummy_rules)
    assert analyzed_unpool.is_confounded is True
    assert analyzed_unpool.claim_scope == "unpoolable_deliveries"

    # Peer inspiration vs comparable benchmark
    peer_res = evaluate_peer_comparability(
        {"ad": {"ad_id": "ad_peer", "brand": "Peer"}, "scope": {"platform": "Instagram", "country": "UK"}, "secondary_reports": [{"window_days": 7}]},
        client_objective="cost_per_outcome",
        client_scopes=[{"platform": "Facebook", "country": "US"}],
        required_window_days=7,
    )
    assert peer_res["comparable_benchmark"] is False
    assert peer_res["use_as"] == "creative_inspiration_only"

    # Proposed one-change follow-up keeps test budget separate
    proposed = build_proposed_followup_test(
        arms=["control", "new opener"],
        varied_element="opening scene only",
        held_fixed=["copy", "CTA", "audience", "placement"],
        rules=dummy_rules,
        available_for_test_usd=dummy_rules.budget_usd,
        reporting_delay_days=7,
    )
    assert proposed.status == "proposed"
    assert proposed.comparison_id is None
    assert len(proposed.varied) == 1
