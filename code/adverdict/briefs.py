"""Campaign brief loader and parser for dataset/campaign_briefs/*.md."""

from __future__ import annotations

import re
from pathlib import Path

from .schemas import CampaignBrief


_CAMPAIGN_ID_RE = re.compile(r"\*\*Campaign ID\*\*\s*`([^`]+)`")
_BULLET_FIELD_RE = re.compile(r"^\s*-\s*\*\*([^*]+)\*\*\s*(.+?)\s*$")


class BriefStore:
    """Indexes campaign brief markdown files by campaign_id."""

    def __init__(self, briefs_dir: Path) -> None:
        self._briefs_dir = briefs_dir
        self._by_id: dict[str, CampaignBrief] = {}
        self._load_all()

    def _load_all(self) -> None:
        if not self._briefs_dir.is_dir():
            raise FileNotFoundError(f"Campaign briefs directory not found: {self._briefs_dir}")
        for md_path in sorted(self._briefs_dir.glob("*.md")):
            text = md_path.read_text(encoding="utf-8")
            match = _CAMPAIGN_ID_RE.search(text)
            if not match:
                raise ValueError(f"Missing Campaign ID in brief: {md_path}")
            campaign_id = match.group(1).strip()
            brief = _parse_brief_markdown(campaign_id, md_path, text)
            if campaign_id in self._by_id:
                raise ValueError(f"Duplicate Campaign ID {campaign_id} in {md_path}")
            self._by_id[campaign_id] = brief

    def get(self, campaign_id: str) -> CampaignBrief:
        if campaign_id not in self._by_id:
            raise KeyError(f"Campaign brief not found for campaign_id={campaign_id!r}")
        return self._by_id[campaign_id]

    def all_ids(self) -> list[str]:
        return sorted(self._by_id.keys())


def _parse_brief_markdown(campaign_id: str, path: Path, text: str) -> CampaignBrief:
    lines = text.splitlines()
    title = ""
    fields: dict[str, str] = {}
    about_lines: list[str] = []
    in_about = False

    for line in lines:
        if line.startswith("# ") and not title:
            title = line[2:].strip()
            continue
        if line.startswith("## "):
            heading = line[3:].strip().lower()
            in_about = "about" in heading
            continue
        m = _BULLET_FIELD_RE.match(line)
        if m:
            key = m.group(1).strip().lower()
            val = m.group(2).strip()
            fields[key] = val
            in_about = False
            continue
        if in_about and line.strip():
            about_lines.append(line.strip())

    return CampaignBrief(
        campaign_id=campaign_id,
        title=title or path.stem,
        source_path=path.name,
        summary=" ".join(about_lines),
        primary_metric_text=fields.get("primary metric"),
        qualifying_outcome_text=fields.get("qualifying outcome"),
        total_budget_text=fields.get("total budget"),
        testing_allowance_text=fields.get("testing allowance"),
        decision_deadline_text=fields.get("decision deadline"),
        raw_markdown=text,
    )
