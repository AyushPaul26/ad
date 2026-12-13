"""Strict UTF-8 LF CSV and JSON serialization/validation matching dataset/output.csv."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .schemas import MarketingRequest, OutputRecord, ensure_finite_number


OUTPUT_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

JSON_COLUMNS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]


def _reject_non_finite_constant(token: str) -> Any:
    raise ValueError(f"Non-standard / non-finite JSON token rejected: {token!r}")


def strict_json_loads(text: str) -> Any:
    """Parse JSON while strictly rejecting NaN, Infinity, and -Infinity."""
    return json.loads(text, parse_constant=_reject_non_finite_constant)


def strict_json_dumps(obj: Any) -> str:
    """Serialize JSON compactly on one line, UTF-8 friendly, rejecting NaN/Inf."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def verify_template_header(template_csv: Path) -> list[str]:
    """Verify dataset/output.csv header matches the exact expected column order."""
    with template_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
    if header != OUTPUT_HEADER:
        raise ValueError(f"Header mismatch in {template_csv}: got {header!r}, expected {OUTPUT_HEADER!r}")
    return header


def load_marketing_requests(csv_path: Path) -> list[MarketingRequest]:
    """Load and validate marketing requests CSV, enforcing unique case_ids."""
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        requests: list[MarketingRequest] = []
        seen_ids: set[str] = set()
        for row in reader:
            req = MarketingRequest.model_validate(row)
            if req.case_id in seen_ids:
                raise ValueError(f"Duplicate case_id in {csv_path}: {req.case_id}")
            seen_ids.add(req.case_id)
            requests.append(req)
    return requests


def format_csv_number(val: int | float) -> str:
    """Format an integer or finite float cleanly without trailing .0 for whole integers."""
    num = ensure_finite_number(val, allow_none=False)
    assert num is not None
    if isinstance(num, int):
        return str(num)
    if num.is_integer():
        return str(int(num))
    return repr(num)


def serialize_output_record(rec: OutputRecord) -> dict[str, str]:
    """Convert a validated OutputRecord into exact single-line CSV field strings."""
    data = rec.model_dump(mode="json", exclude_none=True)
    # Preserve explicit null fields expected by contract where relevant:
    # - PrimaryMetric.value = None (pending/unavailable)
    # - SecondaryMetric.value / meets_limit = None (pending/unavailable)
    # - CreativeRecommendationItem.ad_variant_id = None (new idea)
    # - ComparisonItem.comparison_id = None (proposed test)
    alloc_dicts = [item.model_dump(mode="json") for item in rec.allocations_json]
    dm_dicts = []
    for item in rec.decision_metrics_json:
        d = item.model_dump(mode="json", exclude_none=True)
        d["primary"] = item.primary.model_dump(mode="json")
        sec = item.secondary.model_dump(mode="json", exclude_none=True)
        sec["value"] = item.secondary.value
        sec["meets_limit"] = item.secondary.meets_limit
        d["secondary"] = sec
        dm_dicts.append(d)

    cr_dicts = []
    for item in rec.creative_recommendations_json:
        d = item.model_dump(mode="json", exclude_none=True)
        d["ad_variant_id"] = item.ad_variant_id
        cr_dicts.append(d)

    cmp_dicts = []
    for item in rec.comparisons_json:
        d = item.model_dump(mode="json", exclude_none=True)
        d["comparison_id"] = item.comparison_id
        cmp_dicts.append(d)

    ev_dicts = [item.model_dump(mode="json") for item in rec.evidence_refs_json]

    # Ensure single-line rationale (collapse accidental newlines cleanly)
    rationale = " ".join(data["rationale"].splitlines()).strip()

    return {
        "case_id": rec.case_id,
        "allocations_json": strict_json_dumps(alloc_dicts),
        "unallocated_budget_usd": format_csv_number(rec.unallocated_budget_usd),
        "decision_metrics_json": strict_json_dumps(dm_dicts),
        "creative_recommendations_json": strict_json_dumps(cr_dicts),
        "comparisons_json": strict_json_dumps(cmp_dicts),
        "evidence_refs_json": strict_json_dumps(ev_dicts),
        "rationale": rationale,
    }


def write_output_csv(path: Path, records: list[OutputRecord]) -> None:
    """Write OutputRecord list to UTF-8 CSV with LF endings and exact header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=OUTPUT_HEADER,
            lineterminator="\n",
            quoting=csv.QUOTE_MINIMAL,
        )
        writer.writeheader()
        for rec in records:
            writer.writerow(serialize_output_record(rec))
    tmp_path.replace(path)


def read_and_validate_output_csv(path: Path, *, require_lf: bool = True) -> list[OutputRecord]:
    """Read an output CSV strictly, verifying LF line endings (when required), header, JSON arrays, and schema."""
    raw = path.read_bytes()
    if require_lf and b"\r\n" in raw:
        raise ValueError(f"CRLF line endings detected in {path}; LF is required")
    text = raw.decode("utf-8")
    lines = text.splitlines()
    if not lines:
        raise ValueError(f"Empty CSV file: {path}")

    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != OUTPUT_HEADER:
            raise ValueError(f"Invalid header in {path}: {header!r}")
        rows = list(reader)

    records: list[OutputRecord] = []
    seen_ids: set[str] = set()
    for idx, row in enumerate(rows, start=1):
        if len(row) != len(OUTPUT_HEADER):
            raise ValueError(f"Row {idx} column count {len(row)} != {len(OUTPUT_HEADER)}")
        row_dict: dict[str, Any] = dict(zip(OUTPUT_HEADER, row))
        for col in JSON_COLUMNS:
            raw_json = row_dict[col]
            if "\n" in raw_json or "\r" in raw_json:
                raise ValueError(f"Row {idx} {col} is not compact single-line JSON")
            parsed = strict_json_loads(raw_json)
            if not isinstance(parsed, list):
                raise ValueError(f"Row {idx} {col} must decode to a JSON array")
            row_dict[col] = parsed
        row_dict["unallocated_budget_usd"] = strict_json_loads(row_dict["unallocated_budget_usd"])
        rec = OutputRecord.model_validate(row_dict)
        if rec.case_id in seen_ids:
            raise ValueError(f"Duplicate case_id in {path}: {rec.case_id}")
        seen_ids.add(rec.case_id)
        records.append(rec)
    return records
