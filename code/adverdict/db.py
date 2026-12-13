"""Read-only SQLite connection and dynamic schema discovery helpers."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator


EXPECTED_TABLES: dict[str, tuple[str, set[str]]] = {
    "ab_tests.sqlite": (
        "ab_tests",
        {"comparison_id", "arm_id", "delivery_id", "assignment_method", "changed_element", "held_fixed", "reported_on"},
    ),
    "ad_limits.sqlite": (
        "ad_limits",
        {"limit_id", "scope_id", "ad_id", "max_spend_usd", "remaining_capacity", "effective_on", "reported_on", "reason"},
    ),
    "ads.sqlite": (
        "ads",
        {"ad_id", "campaign_id", "ad_copy", "cta", "media_path", "ad_source", "brand"},
    ),
    "case_scopes.sqlite": (
        "case_scopes",
        {"scope_id", "case_id", "country", "region", "audience", "platform", "channel", "device", "os", "language", "age_band", "eligible", "max_spend_usd"},
    ),
    "delivery_report.sqlite": (
        "delivery_report",
        {"delivery_id", "scope_id", "delivery_date", "impressions", "clicks", "interactions", "video_starts", "spend_usd", "ad_id"},
    ),
    "outcome_reports.sqlite": (
        "outcome_reports",
        {"report_id", "delivery_id", "event", "stage", "count", "reported_on", "settles_on", "measurement_definition"},
    ),
    "secondary_reports.sqlite": (
        "secondary_reports",
        {"report_id", "delivery_id", "metric", "numerator", "denominator", "window_days", "reported_on", "settles_on"},
    ),
    "video_segment_metrics.sqlite": (
        "video_segment_metrics",
        {"segment_report_id", "delivery_id", "segment_start_ms", "segment_end_ms", "playbacks_at_start", "playbacks_at_end", "cta_clicks", "reported_on"},
    ),
}


@contextmanager
def open_readonly_sqlite(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Open an SQLite database strictly in read-only mode using URI parameters."""
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")
    uri = f"{db_path.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def discover_schema(db_path: Path) -> dict[str, list[str]]:
    """Inspect real tables and column names from an SQLite database via PRAGMA."""
    with open_readonly_sqlite(db_path) as conn:
        tables = [
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
            ).fetchall()
        ]
        schema: dict[str, list[str]] = {}
        for table in tables:
            cols = [
                row["name"]
                for row in conn.execute(f'PRAGMA table_info("{table}")').fetchall()
            ]
            schema[table] = cols
        return schema


def verify_dataset_schemas(dataset_dir: Path) -> dict[str, dict[str, list[str]]]:
    """Discover and validate all required dataset SQLite schemas before querying."""
    discovered: dict[str, dict[str, list[str]]] = {}
    for filename, (expected_table, required_cols) in EXPECTED_TABLES.items():
        db_path = dataset_dir / filename
        schema = discover_schema(db_path)
        if expected_table not in schema:
            raise ValueError(f"Expected table {expected_table!r} missing in {db_path}")
        actual_cols = set(schema[expected_table])
        missing = required_cols - actual_cols
        if missing:
            raise ValueError(f"Missing columns {sorted(missing)} in {db_path}:{expected_table}")
        discovered[filename] = schema
    return discovered
