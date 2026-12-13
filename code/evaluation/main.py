"""Independent evaluator CLI for AdVerdict (`python code/evaluation/main.py`)."""

from __future__ import annotations

from decimal import Decimal
import argparse
import json
import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from adverdict.config import load_config
from adverdict.csv_io import load_marketing_requests, read_and_validate_output_csv
from adverdict.evaluator import evaluate_run


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Independent AdVerdict run evaluator")
    parser.add_argument("--mode", choices=["sample", "scored"], default="scored")
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=None, help="Directory containing cases/<case_id>.json traces")
    parser.add_argument("--case-id", action="append", default=[], help="Evaluate only specific case_id(s)")
    parser.add_argument("--only-present", action="store_true", help="Evaluate only case_ids present in output CSV (for pilot subsets)")
    parser.add_argument("--write-report", type=Path, default=None, help="Write markdown verdict report")
    parser.add_argument("--write-usage-report", type=Path, default=None, help="Write markdown token/cost usage report from run-dir")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_config()
    req_path = cfg.dataset_dir / ("sample_marketing_requests.csv" if args.mode == "sample" else "marketing_requests.csv")
    requests = load_marketing_requests(req_path)
    out_csv = args.output_csv or (cfg.repo_root / "output.csv")
    is_ref_sample = out_csv.resolve() == (cfg.dataset_dir / "sample_output.csv").resolve()
    records = read_and_validate_output_csv(out_csv, require_lf=not is_ref_sample)
    if args.case_id:
        wanted = {part.strip() for item in args.case_id for part in item.split(",") if part.strip()}
        requests = [r for r in requests if r.case_id in wanted]
    elif args.only_present:
        present = {r.case_id for r in records}
        requests = [r for r in requests if r.case_id in present]

    traces_by_case: dict[str, dict] = {}
    if args.run_dir and (args.run_dir / "cases").is_dir():
        for p in (args.run_dir / "cases").glob("*.json"):
            data = json.loads(p.read_text(encoding="utf-8"))
            if "trace" in data:
                traces_by_case[data["trace"]["case_id"]] = data["trace"]

    sample_refs = None
    if args.mode == "sample":
        sample_refs = {
            r.case_id: r
            for r in read_and_validate_output_csv(cfg.dataset_dir / "sample_output.csv", require_lf=False)
        }

    res = evaluate_run(
        dataset_dir=cfg.dataset_dir,
        requests=requests,
        records=records,
        traces_by_case=traces_by_case,
        sample_references=sample_refs,
    )

    if args.write_report:
        lines = [
            "# Independent Evaluation Report",
            "",
            f"- Total cases: {res['total']}",
            f"- PASS: {res['counts']['PASS']}",
            f"- REVIEW: {res['counts']['REVIEW']}",
            f"- FAIL: {res['counts']['FAIL']}",
            f"- Error categories: {json.dumps(res['error_categories'])}",
            "",
            "## Case Verdicts",
            "",
        ]
        for v in res["verdicts"]:
            reasons = "; ".join(f"[{f.category}/{f.severity}] {f.message}" for f in v.findings) or "All independent checks passed."
            steps = ",".join(v.relevant_steps) if v.relevant_steps else "csv_only"
            lines.append(f"- **{v.case_id}**: `{v.verdict}` | steps: `{steps}` | {reasons}")
        args.write_report.parent.mkdir(parents=True, exist_ok=True)
        args.write_report.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    if args.write_usage_report and args.run_dir:
        usage_path = args.run_dir / "usage.jsonl"
        by_model: dict[tuple[str, str], dict] = {}
        total_calls = 0
        total_in = 0
        total_out = 0
        total_think = 0
        total_cost = Decimal("0")
        pricing_notes: set[str] = set()
        if usage_path.is_file():
            for line in usage_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                u = json.loads(line)
                key = (u.get("provider", "unknown"), u.get("model", "unknown"))
                b = by_model.setdefault(key, {"calls": 0, "in": 0, "out": 0, "think": 0, "cost": Decimal("0")})
                b["calls"] += 1
                b["in"] += int(u.get("input_tokens") or 0)
                b["out"] += int(u.get("output_tokens") or 0)
                b["think"] += int(u.get("thinking_tokens") or 0)
                b["cost"] += Decimal(str(u.get("estimated_cost_usd") or "0"))
                total_calls += 1
                total_in += int(u.get("input_tokens") or 0)
                total_out += int(u.get("output_tokens") or 0)
                total_think += int(u.get("thinking_tokens") or 0)
                total_cost += Decimal(str(u.get("estimated_cost_usd") or "0"))
                if u.get("pricing_basis"):
                    pricing_notes.add(u["pricing_basis"])
        n_req = max(1, len(records))
        tot_tok = total_in + total_out + total_think
        ulines = [
            "# Token Usage and Cost Report",
            "",
            f"- Requests in run: {len(records)}",
            f"- Total model calls (including retries): {total_calls}",
            f"- Input tokens: {total_in}",
            f"- Output tokens: {total_out}",
            f"- Thinking tokens: {total_think}",
            f"- Total tokens: {tot_tok} (avg {tot_tok / n_req:.1f} per request)",
            f"- Estimated total cost (USD): ${total_cost:.6f} (avg ${total_cost / Decimal(n_req):.6f} per request)",
            f"- Pricing basis: {'; '.join(sorted(pricing_notes)) if pricing_notes else 'N/A'}",
            "",
            "## Per-Model Breakdown",
            "",
        ]
        for (prov, mdl), b in sorted(by_model.items()):
            mtot = b["in"] + b["out"] + b["think"]
            ulines.append(f"- `{prov}` / `{mdl}`: calls={b['calls']}, in={b['in']}, out={b['out']}, think={b['think']}, total={mtot}, est_cost=${b['cost']:.6f}")
        args.write_usage_report.parent.mkdir(parents=True, exist_ok=True)
        args.write_usage_report.write_text("\n".join(ulines) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps({"total": res["total"], "counts": res["counts"], "error_categories": res["error_categories"]}, indent=2))
    return 0 if res["counts"]["FAIL"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
