# Token Usage and Cost Report

- Requests in run: 500
- Total model calls (including retries): 1227
- Input tokens: 2175323
- Output tokens: 368388
- Thinking tokens: 0
- Total tokens: 2543711 (avg 5087.4 per request)
- Estimated total cost (USD): $0.847934 (avg $0.001696 per request)
- Pricing basis: Gemini API standard rate (2026-12-13); Batch API 50% off; Local Ollama quantized (Q4_K_M) inference on localhost:11434 (2026-12-13)

## Per-Model Breakdown

- `gemini` / `gemini-3.1-flash-lite`: calls=498, in=1007558, out=182140, think=0, total=1189698, est_cost=$0.525105
- `gemini` / `gemini-3.5-flash-lite`: calls=236, in=485286, out=70898, think=0, total=556184, est_cost=$0.322829
- `ollama` / `qwen3:4b`: calls=493, in=682479, out=115350, think=0, total=797829, est_cost=$0.000000

## Actual Spend & Cross-Run Source Ledger

- **Actual Billed Expenditure:** **$0.00 USD (₹0)** — cloud inference ran strictly on Google AI Studio Free Tier (`ADVERDICT_MAX_BUDGET_USD=0.00`, `--allow-free-tier`), and local text reasoning ran via Ollama `qwen3:4b` (Q4_K_M) on RTX 3050 A Laptop GPU.
- **Merged Provenance (500 Scored Requests):** `172` retained `gemini-3.1-flash-lite` (`scored_gemini_flash_lite_2call`) + `83` `gemini-3.5-flash-lite` (`scored_gemini35_part`) + `244` `ollama/qwen3:4b` (`scored_hybrid_qwen3_part`) + `1` `ollama/qwen3:4b` (`scored_regen_fixes` for `case_436`).
- **Cumulative Execution Total Across All 4 Source Runs (incl. Part-1 `case_138` & `case_436` retry):** `1,229` calls (`2,178,938` input tokens, `369,131` output tokens; `$0.849952` hypothetical standard paid equivalent for Gemini API calls, `$0.000000` actual billed).
  - `scored_gemini_flash_lite_2call`: `500` calls, `1,011,173` in, `182,883` out, `$0.527123` hypothetical (`$0.00` actual)
  - `scored_gemini35_part`: `236` calls, `485,286` in, `70,898` out, `$0.322829` hypothetical (`$0.00` actual)
  - `scored_hybrid_qwen3_part`: `491` calls, `680,106` in, `114,825` out, `$0.000000` local
  - `scored_regen_fixes`: `2` calls, `2,373` in, `525` out, `$0.000000` local

## Architecture, Validation, Known Limitations & Reproduction

- **Two-Call Hybrid Agent (`--arch 2call`):** Preserves model-driven rule interpretation + selective retrieval planning (`interpret_and_plan`), deterministic SQLite evidence retrieval (`EvidenceToolbox`), Decimal financial/LP solver (`solve_budget_allocation`), multimodal inspection + cross-model cache reuse (`MediaInspector`), and winner objection + grounded narrative synthesis (`challenge_and_synthesize`).
- **Validation Results:** `500/500` scored evaluation via `code/evaluation/main.py` = `462 PASS`, `38 REVIEW` (all `38` are safe deterministic rule-guard overrides: `36` CSV-authoritative `minimize` overrides on `cost_per_outcome`, `2` continuous-allocation overrides in `case_158` & `case_182`), **`0 FAIL`**. Full sample set: `37/37 PASS` (post-fix verified offline + live).
- **Known Limitations:** `38` cases logged benign rule-interpretation conflicts (`REVIEW`) automatically neutralized by deterministic CSV/schema guards; muted video ads inspect visual frames via FFmpeg + vision while skipping audio tracks (`case_391`, `case_456`); local `qwen3:4b` text reasoning relies on cached/Gemini vision observations (`MediaInspector` never fabricates visual descriptions when uncached without cloud quota).
- **Local Model Setup & Reproduction:** Install Ollama (`v0.40.22+`), run `ollama pull qwen3:4b`, ensure `http://127.0.0.1:11434` is serving, copy `code/.env.example` to `code/.env`, and run `python code/main.py --mode scored --provider ollama --model qwen3:4b --vision-provider gemini --vision-model gemini-3.5-flash-lite --arch 2call --allow-free-tier --resume`.

