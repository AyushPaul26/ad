"""Phase 2 tests: cutoff enforcement, revision selection, window checks, and join isolation."""

from __future__ import annotations

import shutil
import sqlite3
from datetime import date
from pathlib import Path

from adverdict.config import load_config
from adverdict.csv_io import load_marketing_requests
from adverdict.tools import EvidenceToolbox, parse_evidence_date


def _copy_dataset(tmp_path: Path) -> Path:
    cfg = load_config()
    dest = tmp_path / "dataset"
    dest.mkdir(parents=True, exist_ok=True)
    for db in cfg.dataset_dir.glob("*.sqlite"):
        shutil.copy2(db, dest / db.name)
    shutil.copytree(cfg.dataset_dir / "campaign_briefs", dest / "campaign_briefs")
    return dest


def test_real_dataset_two_similar_cases_separate_ids() -> None:
    cfg = load_config()
    samples = {r.case_id: r for r in load_marketing_requests(cfg.dataset_dir / "sample_marketing_requests.csv")}
    toolbox = EvidenceToolbox(cfg.dataset_dir)

    b636 = toolbox.build_case_evidence_bundle(samples["case_636"])
    b637 = toolbox.build_case_evidence_bundle(samples["case_637"])

    scopes_636 = {s["scope_id"] for s in b636["scopes"]}
    scopes_637 = {s["scope_id"] for s in b637["scopes"]}
    assert scopes_636 == {"scope_327"}
    assert scopes_637 == {"scope_328"}
    assert scopes_636.isdisjoint(scopes_637)

    # Verify spend totals are not duplicated by one-to-many outcome/secondary joins
    spend_by_deliv_636 = {d["delivery_id"]: d["spend_usd"] for d in b636["deliveries"]}
    assert len(spend_by_deliv_636) == len(b636["deliveries"])
    assert sum(spend_by_deliv_636.values()) > 0


def test_later_correction_cutoff_and_effective_date(tmp_path: Path) -> None:
    ds = _copy_dataset(tmp_path)
    toolbox = EvidenceToolbox(ds)

    # Inject a later revision in outcome_reports AND a future-effective ad_limit
    with sqlite3.connect(ds / "outcome_reports.sqlite") as conn:
        conn.execute(
            "INSERT INTO outcome_reports (report_id, delivery_id, event, stage, count, reported_on, settles_on, measurement_definition) "
            "VALUES ('outcome-report_test_late', 'delivery_04', 'first_fulfilled_attributed_app_order', 'outcome', 999, '2026-06-10', NULL, NULL)"
        )
        conn.commit()

    with sqlite3.connect(ds / "ad_limits.sqlite") as conn:
        conn.execute(
            "INSERT INTO ad_limits (limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity, effective_on, reported_on, reason) "
            "VALUES ('ad-limit_test_future', 'scope_110', 'ad_12', 12.0, NULL, '2026-06-08', '2026-06-04', 'Scheduled future cap')"
        )
        conn.commit()

    # At as_of = 2026-06-05, the 2026-06-10 outcome revision must NOT be visible
    out_early = toolbox.get_outcome_reports(
        ["delivery_04"], as_of=date(2026, 6, 5), event="first_fulfilled_attributed_app_order"
    )
    assert len(out_early["delivery_04"]) == 1
    assert out_early["delivery_04"][0]["count"] != 999

    # At as_of = 2026-06-10, the later correction IS selected
    out_late = toolbox.get_outcome_reports(
        ["delivery_04"], as_of=date(2026, 6, 10), event="first_fulfilled_attributed_app_order"
    )
    assert out_late["delivery_04"][0]["report_id"] == "outcome-report_test_late"
    assert out_late["delivery_04"][0]["count"] == 999

    # At as_of = 2026-06-05, limit reported on 06-04 but effective 06-08 is scheduled_future, not active
    limits_05 = toolbox.get_ad_limits(["scope_110"], ["ad_12"], as_of=date(2026, 6, 5))
    assert limits_05[("scope_110", "ad_12")]["active"]["limit_id"] == "ad-limit_01"
    assert limits_05[("scope_110", "ad_12")]["active"]["max_spend_usd"] == 55.0
    assert len(limits_05[("scope_110", "ad_12")]["scheduled_future"]) == 1

    # At as_of = 2026-06-08, scheduled limit becomes active
    limits_08 = toolbox.get_ad_limits(["scope_110"], ["ad_12"], as_of=date(2026, 6, 8))
    assert limits_08[("scope_110", "ad_12")]["active"]["limit_id"] == "ad-limit_test_future"


def test_missing_report_wrong_scope_window_and_timezone(tmp_path: Path) -> None:
    ds = _copy_dataset(tmp_path)
    toolbox = EvidenceToolbox(ds)

    # Missing report returns empty mapping rather than synthesizing zero
    missing = toolbox.get_outcome_reports(["delivery_does_not_exist"], as_of=date(2026, 6, 5))
    assert missing == {}

    # Wrong-scope isolation: scope_110 belongs to case_01, never appears in case_02
    c2_scopes = toolbox.get_case_scopes("case_02")
    assert all(s["scope_id"] != "scope_110" for s in c2_scopes)

    # Observation window check: delivery_04 ran 2026-05-31 with 7-day window -> ends 2026-06-07
    sec = toolbox.get_secondary_reports(
        ["delivery_04"],
        as_of=date(2026, 6, 5),
        delivery_dates={"delivery_04": "2026-05-31"},
    )
    assert sec["delivery_04"][0]["observation_window_complete"] is False
    assert sec["delivery_04"][0]["window_end_date"] == "2026-06-07"

    # Timezone normalization check
    assert parse_evidence_date("2026-06-05T23:30:00-05:00", target_tz_offset_hours=0) == date(2026, 6, 6)
    assert parse_evidence_date("2026-06-05T23:30:00Z", target_tz_offset_hours=-5) == date(2026, 6, 5)
