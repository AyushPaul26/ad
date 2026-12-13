"""Read-only parameterized evidence retrieval tools with strict cutoff & revision logic."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .briefs import BriefStore
from .db import open_readonly_sqlite, verify_dataset_schemas
from .schemas import CampaignBrief, MarketingRequest


def parse_evidence_date(raw: str | date, *, target_tz_offset_hours: int = 0) -> date:
    """Parse YYYY-MM-DD or ISO-8601 datetime strings into a comparable calendar date.

    If a timestamp includes a time/timezone component (e.g., '...T23:30:00Z' or '+05:30'),
    normalize it into the requested target UTC offset before extracting its calendar date.
    """
    if isinstance(raw, date) and not isinstance(raw, datetime):
        return raw
    s = str(raw).strip()
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        return date.fromisoformat(s)
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    target_tz = timezone(timedelta(hours=target_tz_offset_hours))
    return dt.astimezone(target_tz).date()


def is_on_or_before(raw_date: str | date, cutoff: date, *, tz_offset_hours: int = 0) -> bool:
    """Return True if raw_date falls on or before cutoff in the target timezone."""
    return parse_evidence_date(raw_date, target_tz_offset_hours=tz_offset_hours) <= cutoff


def _placeholders(n: int) -> str:
    return ",".join("?" for _ in range(n))


class EvidenceToolbox:
    """Read-only parameterized tools enforcing cutoff, effective date, and join safety."""

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = dataset_dir.resolve()
        self.schemas = verify_dataset_schemas(self.dataset_dir)
        self.briefs = BriefStore(self.dataset_dir / "campaign_briefs")

    def _db(self, filename: str):
        return open_readonly_sqlite(self.dataset_dir / filename)

    def get_campaign_brief(self, campaign_id: str) -> CampaignBrief:
        """Retrieve the parsed campaign brief for campaign_id."""
        return self.briefs.get(campaign_id)

    def get_case_scopes(self, case_id: str) -> list[dict[str, Any]]:
        """Retrieve all scopes registered for case_id (both eligible and ineligible)."""
        with self._db("case_scopes.sqlite") as conn:
            rows = conn.execute(
                """
                SELECT scope_id, case_id, country, region, audience, platform, channel,
                       device, os, language, age_band, eligible, max_spend_usd
                FROM case_scopes
                WHERE case_id = ?
                ORDER BY scope_id
                """,
                (case_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_scopes_by_ids(self, scope_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Retrieve scope metadata keyed by scope_id (used for peer or cross-check lookups)."""
        if not scope_ids:
            return {}
        unique_ids = sorted(set(scope_ids))
        with self._db("case_scopes.sqlite") as conn:
            rows = conn.execute(
                f"""
                SELECT scope_id, case_id, country, region, audience, platform, channel,
                       device, os, language, age_band, eligible, max_spend_usd
                FROM case_scopes
                WHERE scope_id IN ({_placeholders(len(unique_ids))})
                """,
                unique_ids,
            ).fetchall()
        return {r["scope_id"]: dict(r) for r in rows}

    def get_deliveries(self, scope_ids: list[str], *, as_of: date | None = None) -> list[dict[str, Any]]:
        """Retrieve delivery rows for scope_ids without one-to-many join duplication."""
        if not scope_ids:
            return []
        unique_scopes = sorted(set(scope_ids))
        with self._db("delivery_report.sqlite") as conn:
            rows = conn.execute(
                f"""
                SELECT delivery_id, scope_id, delivery_date, impressions, clicks,
                       interactions, video_starts, spend_usd, ad_id
                FROM delivery_report
                WHERE scope_id IN ({_placeholders(len(unique_scopes))})
                ORDER BY scope_id, delivery_id
                """,
                unique_scopes,
            ).fetchall()
        results = []
        for r in rows:
            d = dict(r)
            if as_of is not None and not is_on_or_before(d["delivery_date"], as_of):
                continue
            results.append(d)
        return results

    def get_deliveries_by_ids(self, delivery_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Retrieve deliveries keyed by delivery_id."""
        if not delivery_ids:
            return {}
        unique_ids = sorted(set(delivery_ids))
        with self._db("delivery_report.sqlite") as conn:
            rows = conn.execute(
                f"""
                SELECT delivery_id, scope_id, delivery_date, impressions, clicks,
                       interactions, video_starts, spend_usd, ad_id
                FROM delivery_report
                WHERE delivery_id IN ({_placeholders(len(unique_ids))})
                """,
                unique_ids,
            ).fetchall()
        return {r["delivery_id"]: dict(r) for r in rows}

    def get_ad_catalog(
        self,
        *,
        ad_ids: list[str] | None = None,
        campaign_id: str | None = None,
        ad_source: str | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Retrieve ad catalog entries filtered by ad_ids, campaign_id, and/or ad_source."""
        clauses: list[str] = []
        params: list[Any] = []
        if ad_ids is not None:
            unique_ads = sorted(set(ad_ids))
            if not unique_ads:
                return {}
            clauses.append(f"ad_id IN ({_placeholders(len(unique_ads))})")
            params.extend(unique_ads)
        if campaign_id is not None:
            clauses.append("campaign_id = ?")
            params.append(campaign_id)
        if ad_source is not None:
            clauses.append("ad_source = ?")
            params.append(ad_source)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._db("ads.sqlite") as conn:
            rows = conn.execute(
                f"""
                SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand
                FROM ads
                {where}
                ORDER BY ad_id
                """,
                params,
            ).fetchall()
        return {r["ad_id"]: dict(r) for r in rows}

    def get_outcome_reports(
        self,
        delivery_ids: list[str],
        *,
        as_of: date,
        event: str | None = None,
        tz_offset_hours: int = 0,
    ) -> dict[str, list[dict[str, Any]]]:
        """Retrieve cutoff-filtered outcome reports, selecting the latest revision per (delivery_id, event).

        Publication cutoff (reported_on <= as_of) is applied BEFORE selecting the latest revision.
        """
        if not delivery_ids:
            return {}
        unique_ids = sorted(set(delivery_ids))
        clauses = [f"delivery_id IN ({_placeholders(len(unique_ids))})"]
        params: list[Any] = list(unique_ids)
        if event is not None:
            clauses.append("event = ?")
            params.append(event)

        with self._db("outcome_reports.sqlite") as conn:
            rows = conn.execute(
                f"""
                SELECT report_id, delivery_id, event, stage, count, reported_on, settles_on, measurement_definition
                FROM outcome_reports
                WHERE {' AND '.join(clauses)}
                ORDER BY delivery_id, event, reported_on ASC, report_id ASC
                """,
                params,
            ).fetchall()

        latest_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        revisions_count: dict[tuple[str, str], int] = {}
        for r in rows:
            d = dict(r)
            if not is_on_or_before(d["reported_on"], as_of, tz_offset_hours=tz_offset_hours):
                continue
            key = (d["delivery_id"], d["event"])
            revisions_count[key] = revisions_count.get(key, 0) + 1
            # Strictly ordered ascending by (reported_on, report_id), so later visible revision supersedes earlier one
            latest_by_key[key] = d

        grouped: dict[str, list[dict[str, Any]]] = {}
        for key, rec in sorted(latest_by_key.items()):
            rec["visible_revisions"] = revisions_count[key]
            grouped.setdefault(rec["delivery_id"], []).append(rec)
        return grouped

    def get_secondary_reports(
        self,
        delivery_ids: list[str],
        *,
        as_of: date,
        metric: str | None = None,
        delivery_dates: dict[str, str] | None = None,
        tz_offset_hours: int = 0,
    ) -> dict[str, list[dict[str, Any]]]:
        """Retrieve cutoff-filtered secondary reports with observation-window check.

        Publication cutoff (reported_on <= as_of) is applied BEFORE selecting the latest revision.
        """
        if not delivery_ids:
            return {}
        unique_ids = sorted(set(delivery_ids))
        clauses = [f"delivery_id IN ({_placeholders(len(unique_ids))})"]
        params: list[Any] = list(unique_ids)
        if metric is not None:
            clauses.append("metric = ?")
            params.append(metric)

        with self._db("secondary_reports.sqlite") as conn:
            rows = conn.execute(
                f"""
                SELECT report_id, delivery_id, metric, numerator, denominator, window_days, reported_on, settles_on
                FROM secondary_reports
                WHERE {' AND '.join(clauses)}
                ORDER BY delivery_id, metric, reported_on ASC, report_id ASC
                """,
                params,
            ).fetchall()

        latest_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        revisions_count: dict[tuple[str, str], int] = {}
        for r in rows:
            d = dict(r)
            if not is_on_or_before(d["reported_on"], as_of, tz_offset_hours=tz_offset_hours):
                continue
            key = (d["delivery_id"], d["metric"])
            revisions_count[key] = revisions_count.get(key, 0) + 1
            latest_by_key[key] = d

        grouped: dict[str, list[dict[str, Any]]] = {}
        for key, rec in sorted(latest_by_key.items()):
            rec["visible_revisions"] = revisions_count[key]
            window_complete: bool | None = None
            window_end_date: str | None = None
            if delivery_dates and rec["delivery_id"] in delivery_dates:
                deliv_date = parse_evidence_date(delivery_dates[rec["delivery_id"]], target_tz_offset_hours=tz_offset_hours)
                end_date = deliv_date + timedelta(days=int(rec["window_days"]))
                window_end_date = end_date.isoformat()
                window_complete = end_date <= as_of
            rec["window_end_date"] = window_end_date
            rec["observation_window_complete"] = window_complete
            grouped.setdefault(rec["delivery_id"], []).append(rec)
        return grouped

    def get_ad_limits(
        self,
        scope_ids: list[str],
        ad_ids: list[str],
        *,
        as_of: date,
        tz_offset_hours: int = 0,
    ) -> dict[tuple[str, str], dict[str, Any]]:
        """Retrieve active and upcoming ad_limits for (scope_id, ad_id) visible at as_of.

        Separately checks publication cutoff (reported_on <= as_of) and effective date (effective_on <= as_of).
        """
        if not scope_ids or not ad_ids:
            return {}
        u_scopes = sorted(set(scope_ids))
        u_ads = sorted(set(ad_ids))
        with self._db("ad_limits.sqlite") as conn:
            rows = conn.execute(
                f"""
                SELECT limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity,
                       effective_on, reported_on, reason
                FROM ad_limits
                WHERE scope_id IN ({_placeholders(len(u_scopes))})
                  AND ad_id IN ({_placeholders(len(u_ads))})
                ORDER BY effective_on ASC, reported_on ASC, limit_id ASC
                """,
                u_scopes + u_ads,
            ).fetchall()

        out: dict[tuple[str, str], dict[str, Any]] = {}
        for r in rows:
            d = dict(r)
            if not is_on_or_before(d["reported_on"], as_of, tz_offset_hours=tz_offset_hours):
                continue
            key = (d["scope_id"], d["ad_id"])
            bucket = out.setdefault(key, {"active": None, "scheduled_future": []})
            if is_on_or_before(d["effective_on"], as_of, tz_offset_hours=tz_offset_hours):
                bucket["active"] = d
            else:
                bucket["scheduled_future"].append(d)
        return out

    def get_video_segment_metrics(
        self,
        delivery_ids: list[str],
        *,
        as_of: date,
        tz_offset_hours: int = 0,
    ) -> dict[str, list[dict[str, Any]]]:
        """Retrieve cutoff-filtered video segment metrics per delivery_id."""
        if not delivery_ids:
            return {}
        unique_ids = sorted(set(delivery_ids))
        with self._db("video_segment_metrics.sqlite") as conn:
            rows = conn.execute(
                f"""
                SELECT segment_report_id, delivery_id, segment_start_ms, segment_end_ms,
                       playbacks_at_start, playbacks_at_end, cta_clicks, reported_on
                FROM video_segment_metrics
                WHERE delivery_id IN ({_placeholders(len(unique_ids))})
                ORDER BY delivery_id, segment_start_ms ASC, segment_report_id ASC
                """,
                unique_ids,
            ).fetchall()

        grouped: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            d = dict(r)
            if not is_on_or_before(d["reported_on"], as_of, tz_offset_hours=tz_offset_hours):
                continue
            grouped.setdefault(d["delivery_id"], []).append(d)
        return grouped

    def get_ab_tests(
        self,
        *,
        case_delivery_ids: list[str],
        as_of: date,
        tz_offset_hours: int = 0,
    ) -> list[dict[str, Any]]:
        """Retrieve completed A/B comparisons linked to case_delivery_ids and visible at as_of."""
        if not case_delivery_ids:
            return []
        u_dids = sorted(set(case_delivery_ids))
        with self._db("ab_tests.sqlite") as conn:
            cmp_rows = conn.execute(
                f"""
                SELECT DISTINCT comparison_id
                FROM ab_tests
                WHERE delivery_id IN ({_placeholders(len(u_dids))})
                ORDER BY comparison_id
                """,
                u_dids,
            ).fetchall()
            cmp_ids = [r["comparison_id"] for r in cmp_rows]
            if not cmp_ids:
                return []
            all_arm_rows = conn.execute(
                f"""
                SELECT comparison_id, arm_id, delivery_id, assignment_method,
                       changed_element, held_fixed, reported_on
                FROM ab_tests
                WHERE comparison_id IN ({_placeholders(len(cmp_ids))})
                ORDER BY comparison_id, arm_id, delivery_id
                """,
                cmp_ids,
            ).fetchall()

        visible_by_cmp: dict[str, list[dict[str, Any]]] = {}
        all_arm_dids: set[str] = set()
        for r in all_arm_rows:
            d = dict(r)
            if not is_on_or_before(d["reported_on"], as_of, tz_offset_hours=tz_offset_hours):
                continue
            visible_by_cmp.setdefault(d["comparison_id"], []).append(d)
            all_arm_dids.add(d["delivery_id"])

        deliv_map = self.get_deliveries_by_ids(sorted(all_arm_dids))
        ad_ids = [d["ad_id"] for d in deliv_map.values()]
        ads_map = self.get_ad_catalog(ad_ids=ad_ids)
        scope_map = self.get_scopes_by_ids([d["scope_id"] for d in deliv_map.values()])
        deliv_dates = {did: d["delivery_date"] for did, d in deliv_map.items()}
        outcomes_map = self.get_outcome_reports(sorted(all_arm_dids), as_of=as_of, tz_offset_hours=tz_offset_hours)
        sec_map = self.get_secondary_reports(
            sorted(all_arm_dids),
            as_of=as_of,
            delivery_dates=deliv_dates,
            tz_offset_hours=tz_offset_hours,
        )

        tests: list[dict[str, Any]] = []
        for cmp_id, arm_rows in sorted(visible_by_cmp.items()):
            arms: dict[str, dict[str, Any]] = {}
            for row in arm_rows:
                arm_id = row["arm_id"]
                did = row["delivery_id"]
                deliv = deliv_map.get(did)
                ad = ads_map.get(deliv["ad_id"]) if deliv else None
                scope = scope_map.get(deliv["scope_id"]) if deliv else None
                arm_entry = arms.setdefault(
                    arm_id,
                    {
                        "arm_id": arm_id,
                        "assignment_methods": [],
                        "changed_element": row["changed_element"],
                        "held_fixed": row["held_fixed"],
                        "reported_on": row["reported_on"],
                        "deliveries": [],
                    },
                )
                arm_entry["assignment_methods"].append(row["assignment_method"])
                arm_entry["deliveries"].append(
                    {
                        "delivery_id": did,
                        "delivery": deliv,
                        "ad": ad,
                        "scope": scope,
                        "outcomes": outcomes_map.get(did, []),
                        "secondary_reports": sec_map.get(did, []),
                    }
                )
            tests.append(
                {
                    "comparison_id": cmp_id,
                    "arms": [arms[k] for k in sorted(arms)],
                }
            )
        return tests

    def get_peer_benchmarks(
        self,
        campaign_id: str,
        *,
        as_of: date,
        tz_offset_hours: int = 0,
    ) -> list[dict[str, Any]]:
        """Retrieve peer ads and their cutoff-filtered deliveries/metrics for a campaign."""
        peer_ads = self.get_ad_catalog(campaign_id=campaign_id, ad_source="peer")
        if not peer_ads:
            return []
        peer_ad_ids = sorted(peer_ads.keys())
        with self._db("delivery_report.sqlite") as conn:
            rows = conn.execute(
                f"""
                SELECT delivery_id, scope_id, delivery_date, impressions, clicks,
                       interactions, video_starts, spend_usd, ad_id
                FROM delivery_report
                WHERE ad_id IN ({_placeholders(len(peer_ad_ids))})
                ORDER BY ad_id, delivery_id
                """,
                peer_ad_ids,
            ).fetchall()
        deliveries = [dict(r) for r in rows if is_on_or_before(r["delivery_date"], as_of, tz_offset_hours=tz_offset_hours)]
        dids = [d["delivery_id"] for d in deliveries]
        scope_map = self.get_scopes_by_ids([d["scope_id"] for d in deliveries])
        deliv_dates = {d["delivery_id"]: d["delivery_date"] for d in deliveries}
        outcomes = self.get_outcome_reports(dids, as_of=as_of, tz_offset_hours=tz_offset_hours)
        secondary = self.get_secondary_reports(dids, as_of=as_of, delivery_dates=deliv_dates, tz_offset_hours=tz_offset_hours)
        vsegs = self.get_video_segment_metrics(dids, as_of=as_of, tz_offset_hours=tz_offset_hours)

        benchmarks: list[dict[str, Any]] = []
        for d in deliveries:
            did = d["delivery_id"]
            benchmarks.append(
                {
                    "is_peer": True,
                    "ad": peer_ads[d["ad_id"]],
                    "scope": scope_map.get(d["scope_id"]),
                    "delivery": d,
                    "outcomes": outcomes.get(did, []),
                    "secondary_reports": secondary.get(did, []),
                    "video_segments": vsegs.get(did, []),
                }
            )
        return benchmarks

    def build_case_evidence_bundle(
        self,
        req: MarketingRequest,
        *,
        tz_offset_hours: int = 0,
    ) -> dict[str, Any]:
        """Assemble complete, non-duplicated, cutoff-filtered case evidence bundle."""
        brief = self.get_campaign_brief(req.campaign_id)
        scopes = self.get_case_scopes(req.case_id)
        scope_ids = [s["scope_id"] for s in scopes]
        deliveries = self.get_deliveries(scope_ids, as_of=req.as_of)
        delivery_ids = [d["delivery_id"] for d in deliveries]
        delivery_dates = {d["delivery_id"]: d["delivery_date"] for d in deliveries}
        ad_ids = sorted({d["ad_id"] for d in deliveries})
        ads = self.get_ad_catalog(ad_ids=ad_ids)
        outcomes = self.get_outcome_reports(delivery_ids, as_of=req.as_of, tz_offset_hours=tz_offset_hours)
        secondary = self.get_secondary_reports(
            delivery_ids,
            as_of=req.as_of,
            delivery_dates=delivery_dates,
            tz_offset_hours=tz_offset_hours,
        )
        limits = self.get_ad_limits(scope_ids, ad_ids, as_of=req.as_of, tz_offset_hours=tz_offset_hours)
        vsegs = self.get_video_segment_metrics(delivery_ids, as_of=req.as_of, tz_offset_hours=tz_offset_hours)
        ab_tests = self.get_ab_tests(case_delivery_ids=delivery_ids, as_of=req.as_of, tz_offset_hours=tz_offset_hours)
        peers = self.get_peer_benchmarks(req.campaign_id, as_of=req.as_of, tz_offset_hours=tz_offset_hours)

        return {
            "case_id": req.case_id,
            "as_of": req.as_of.isoformat(),
            "brief": brief.model_dump(),
            "scopes": scopes,
            "deliveries": deliveries,
            "ads": ads,
            "outcomes_by_delivery": outcomes,
            "secondary_by_delivery": secondary,
            "limits_by_scope_ad": {f"{s}:{a}": v for (s, a), v in limits.items()},
            "video_segments_by_delivery": vsegs,
            "ab_tests": ab_tests,
            "peer_benchmarks": peers,
        }
