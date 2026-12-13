# AdVerdict · Solution Guide (`code/`)

AdVerdict is a Python CLI campaign budget analyst and independent evaluator built for HackerRank Orchestrate December 2026 (*Are the Campaigns Working?*).

## Architecture

- **Read-only cutoff-aware retrieval** (`adverdict/db.py`, `adverdict/tools.py`, `adverdict/briefs.py`): Opens all supplied SQLite databases strictly in read-only URI mode (`?mode=ro`), discovers schemas dynamically via `PRAGMA table_info`, joins `campaign_id -> brief`, `case_id -> case_scopes -> delivery_report -> ads`, and applies `reported_on <= as_of` *before* selecting the latest report revision. Effective dates (`ad_limits.effective_on`), observation windows (`delivery_date + window_days`), and timezones are evaluated separately, and one-to-many joins are isolated so spend and impression totals are never duplicated.
- **Structured request parsing, exact `Decimal` metrics, and constrained solver** (`adverdict/parser.py`, `adverdict/metrics.py`, `adverdict/solver.py`): Interprets requests and briefs via structured model output validated against explicit CSV fields, computes `cost_per_outcome`, `max_confirmed_outcomes`, and `net_value` in exact `Decimal` (aggregating compatible numerators/denominators across deliveries before dividing and preserving `confirmed`/`pending`/`unavailable`/`partial_window`/`projected` statuses), and solves feasible allocations across caps, discrete indivisible blocks, and per-placement or combined portfolio rules.
- **Selective media & A/B comparison analysis** (`adverdict/media.py`, `adverdict/comparisons.py`): Inspects image/video assets selectively with Pillow (placement crop awareness) and FFmpeg/ffprobe (stream probing, frame/audio extraction), cached on disk by content SHA-256 + crop + window + audio setting + model version. Explicitly discloses visual/audio gaps when multimodal inspection is disabled or unavailable without inferring content from filenames. Detects multi-variable confounding and unpoolable audience expansion in completed A/B comparisons, separates peer inspiration from comparable benchmarks, and keeps proposed test costs separate from current rollout allocations.
- **Bounded model-driven loop & challenge-the-winner** (`adverdict/llm.py`, `adverdict/agent.py`, `adverdict/runner.py`): Runs structured interpretation, tool selection, deterministic solve, an evidence-based leader objection check, up to one bounded targeted retrieval/recompute, and strict citation validation before rendering. Persists per-case traces and per-attempt token/cost telemetry atomically with version-fingerprinted resume.
- **Independent evaluator** (`adverdict/evaluator.py`, `evaluation/main.py`): Reopens raw read-only SQLite tables and briefs directly (without trusting solver flags) to audit citations, cutoff compliance, metric arithmetic, eligibility, caps, budget conservation, objective optimality, causal/creative support, and proposed test feasibility.

## Setup

From the repository root:

```powershell
python -m venv code/.venv
code\.venv\Scripts\python.exe -m pip install -r code\requirements.txt
```

Configure credentials privately in your shell or `code/.env` (using `code/.env.example` as a template):

- `ADVERDICT_PROVIDER` (`gemini`, `openai_compatible`, or `anthropic`)
- `ADVERDICT_MODEL` (e.g., `gemini-3.8-flash`)
- Corresponding API key (`GEMINI_API_KEY`, `OPENAI_API_KEY`, or `ANTHROPIC_API_KEY`)

## Commands

Run unit & integration tests (offline/fixture suite):

```powershell
code\.venv\Scripts\python.exe -m pytest -c code\pyproject.toml code\tests
```

Inspect input summary without inference:

```powershell
code\.venv\Scripts\python.exe code\main.py --mode sample --case-id case_01 --inspect-only
```

Run a sample pilot (with `ADVERDICT_MAX_BUDGET_USD > 0`, or pass `--allow-free-tier` on verified Free Tier projects):

```powershell
code\.venv\Scripts\python.exe code\main.py --mode sample --limit 5 --model gemini-3.1-flash-lite
```

Run independent evaluator on a pilot subset:

```powershell
python code/evaluation/main.py --mode sample --only-present --output-csv code/runs/sample/<run_id>/output.csv --run-dir code/runs/sample/<run_id>
```

## Hybrid Local + Cloud Execution (Ollama + Gemini)

AdVerdict supports zero-cost local text reasoning via **Ollama** (`qwen3:4b` quantized `Q4_K_M` on `http://127.0.0.1:11434`, GPU-offloaded with bounded `num_ctx=6144`, `think=false`, `temperature=0.0`, `repeat_penalty=1.05`; `http://localhost:11434` is normalized automatically to avoid Windows IPv6 fallback latency and bypass local proxy env vars) paired with selective multimodal vision/audio via Gemini Free Tier and cross-model media cache reuse (`code/cache/media/`):

```powershell
# Install Ollama (Windows official CLI/installer v0.40.22+) and pull qwen3:4b outside the repo
ollama pull qwen3:4b
code\.venv\Scripts\python.exe code\main.py --mode scored --provider ollama --model qwen3:4b --vision-provider gemini --vision-model gemini-3.5-flash-lite --arch 2call --concurrency 1 --rpm 12 --allow-free-tier --run-id scored_hybrid_qwen3_gemini --resume
```

- When cloud vision quota is exhausted, uncached media falls back honestly to local Pillow/FFmpeg structural metadata and records an explicit inspection gap without fabricating visual/audio content.
- **Verified Hybrid 500-Case Run Summary (`scored_merged_final`):** Completed all `500/500` scored cases at **`$0.00` (₹0) actual expenditure** (`172` retained `gemini-3.1-flash-lite` + `83` `gemini-3.5-flash-lite` Free Tier + `245` local `ollama/qwen3:4b`), achieving **`462 PASS` / `38 REVIEW` (deterministic rule-conflict guards) / `0 FAIL`** (`37/37 PASS` on sample verification). See `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md` for full telemetry.

Full scored reproduction command (generates `output.csv` at repository root):

```powershell
code\.venv\Scripts\python.exe code\main.py --mode scored --arch 2call --model gemini-3.1-flash-lite --concurrency 2 --rpm 14 --resume
```

Run independent evaluator & usage report generator:

```powershell
code\.venv\Scripts\python.exe code\evaluation\main.py --mode scored --output-csv output.csv --run-dir code/runs/scored/<run_id> --write-report code/evaluation/evaluation.md --write-usage-report code/evaluation/usage_report.md
```

## Model Costs & Reproducibility

- **Architecture & Cost**: In `--arch 2call` mode with `gemini-3.1-flash-lite` (`$0.25/1M` input tokens, `$1.50/1M` output tokens; or Free Tier via `--allow-free-tier` within RPM/RPD quotas), measured 37-sample live consumption averaged `3.65` API calls, `12,610` input tokens, and `1,151` output tokens per request (`~$0.0049/case` paid equivalent, or `~$1.75-$2.44` total across 500 scored requests; `₹0` on Free Tier). Media inspections (`image` crops, carousels, and `.mp4` frames/audio) are content-hashed and cached under `code/cache/media/`.
- **Nondeterminism**: All metric arithmetic, cutoff filtering, A/B confounding detection, budget conservation, and constrained optimization run in deterministic `Decimal` Python code (`parser.py`, `metrics.py`, `comparisons.py`, `solver.py`), so allocations and decision metrics are reproducible whenever interpreted constraints match CSV/brief fields. Natural-language wording in `rationale`, `creative_recommendations_json`, and `proposed_test` descriptions may vary slightly across live LLM calls, and Free-Tier multi-day execution relies on atomic checkpointing (`cases/<case_id>.json`) and `--resume` with code/input version fingerprinting.
