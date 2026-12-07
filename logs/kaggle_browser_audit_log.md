# INDU-core Kaggle Live Execution & Audit Log

> **Purpose:** Chronological research provenance log for local setup, GitHub repository pinning, NVIDIA NIM model discovery, Kaggle notebook orchestration, and smoke/MVDA artifact downloads.  
> **Safety Policy:** Zero secrets, API keys, or sensitive credentials are ever recorded in this log.  

---

## Chronological Action Log

- **[2026-12-06T19:27:00+05:30] [LOCAL] Initialization:** Started two-part mission across `D:\Antigravity_Projects\USC-PhD-Thesis-INDU` and `D:\Antigravity_Projects\INDU-core`. Audit log created at `D:\Antigravity_Projects\INDU-core\logs\kaggle_browser_audit_log.md`.
- **[2026-12-06T19:27:53+05:30] [LOCAL] Part 1 Thesis Sync:** Unpacked `prism-export-Plan de Investigacion v1.5-2026-12-06.zip` to scratch temp folder, synced `Guardrail_Thesis.md` and `ch01_introduction.tex` through `ch04_scaffolding_governance.tex` to `D:\Antigravity_Projects\USC-PhD-Thesis-INDU\`, verified zero artifact leaks/IP firewall violations and zero missing BibTeX citations, committed `1153b484941f9cb7c2c53d6b7434338f1946d901` (`feat(thesis): sync fully backtested and scrubbed Chapters 1-4 from Prism`), and pushed to `origin main`.
- **[2026-12-06T19:32:29+05:30] [GITHUB ACTIONS] Thesis CI Green:** `USC-PhD-Thesis-INDU` workflow run `47658010745` (`Build Doctoral Thesis` on commit `1153b48`) completed with `conclusion: success`.
- **[2026-12-06T19:33:30+05:30] [LOCAL] Part 2 Kaggle Readiness:** Refactored `config.py`, `cascade.py`, and `evaluators.py` to resolve `TIER1_MODEL`, `TIER2_MODEL`, `TIER3_MODEL`, `JUDGE_MODEL`, and `NIM_BASE_URL` strictly from env vars; updated `datasets.py` for exact Hugging Face schemas (`ChroniclingAmericaQA` `test.json`, `MultiOCR-QA` `English.json` & `French.json`, `MathDial` `test.jsonl`); created `scripts/check_nim_models.py` and 6-cell `notebooks/indu_mvda_live_kaggle.ipynb` (`RUN_MODE="SMOKE_ONLY"` default). `pytest -v` passed 35/35 tests (including Hard IP Firewall) and `cffconvert --validate` passed.
- **[2026-12-06T19:33:54+05:30] [GIT] INDU-core Push:** Committed `92acab878827efd91fe8525c146e8866f2c5ca70` (`feat(kaggle): add env-driven NIM discovery and turnkey checkpointed MVDA notebook`) and pushed to `origin main`.
- **[2026-12-06T19:35:10+05:30] [BROWSER] Kaggle Auth Check (`0783c837`):** Opened `https://www.kaggle.com/code`. Observed unauthenticated state ("Login" / "Sign Up" buttons visible). Paused per safety rules to request user login + `NVIDIA_NIM_API_KEY` secret confirmation.
- **[2026-12-06T19:35:43+05:30] [CI FIX] INDU-core Run `47658602584`:** CI `pytest` missed `scripts` on `sys.path` when running without `PYTHONPATH`. Added `repo_root` `sys.path` resolution inside `tests/test_evaluators.py`.
- **[2026-12-06T19:36:47+05:30] [GITHUB ACTIONS] INDU-core CI Green:** Commit `9d2ee3f` (`fix(test): ensure scripts package resolves on sys.path in CI pytest runs`) passed `CI Validation & Test Suite` (Run `47658830542`: `status: completed`, `conclusion: success`).
- **[2026-12-06T20:03:33+05:30] [CHROME CDP] Connection Timeout (`task-1912`):** Discovered active Chrome remote-debugging WebSocket in `DevToolsActivePort` (`127.0.0.1:9222`). Playwright `connect_over_cdp` reached `<ws connected>`, then timed out after 30s waiting for in-browser remote debugging permission approval.
- **[2026-12-06T20:57:44+05:30] [MCP DIAGNOSTIC] `chrome-devtools` MCP Server Check:** Confirmed `chrome-devtools-plugin` (`v1.10.1`) is installed with skills only (no bundled `.mcp.json`), while `mcp_config.json` currently lacks a `"chrome-devtools"` MCP server entry (`call_mcp_tool` for `chrome_devtools.list_pages` confirmed server is not enabled). Verified `node v24.14.1` and `npx 11.11.0` are installed for `chrome-devtools-mcp@latest --autoConnect`.
- **[2026-12-06T20:59:44+05:30] [CHROME CDP] Persistent Session Connected (`task-1945`):** Connected to running Chrome browser (`ws://127.0.0.1:9222/devtools/browser/49ef76b6-a9c7-4e7e-a91a-dabfa09bca1d`). Opened new foreground tab at `https://www.kaggle.com/code` (`title='Kaggle Notebooks'`). Verified authenticated session active (`href_signin=0`, `New Notebook` button present).
- **[2026-12-06T21:01:38+05:30] [CHROME CDP] Notebook Imported & Pre-Flight Check:** Created Kaggle notebook `https://www.kaggle.com/code/vishaldwdi/notebook4b67264fc4/edit`, imported `notebooks/indu_mvda_live_kaggle.ipynb` cleanly into JupyterLab editor (`has_smoke=True`, `has_title=True`). Inspected `Add-Ons -> Secrets` (shows `"No secrets added"`) and `Session options` (shows `"Internet off"` and `"Get phone verified"` notice). Paused for user to attach `NVIDIA_NIM_API_KEY` secret and enable **Internet = ON**.
- **[2026-12-06T21:13:00+05:30] [CHROME CDP] Recheck After Verification:** Phone/identity verification completed (`status=approved`) and **Internet = ON** (`internet_on=True`) confirmed on `notebook4b67264fc4/edit`. Notebook cells remain intact (`has_smoke=True`, `has_title=True`). `NVIDIA_NIM_API_KEY` is not yet listed in **Add-Ons -> Secrets** (`Add Secret` panel currently open). Paused for user to save and attach `NVIDIA_NIM_API_KEY`.
- **[2026-12-06T21:14:38+05:30] [CHROME CDP] Secret Confirmed Attached:** Verified `NVIDIA_NIM_API_KEY` label attached in Kaggle `Add-Ons -> Secrets` (`UserSecretsClient().get_secret("NVIDIA_NIM_API_KEY")` snippet active; secret value never accessed or logged). Proceeding to **Save & Run All (Commit)** in `SMOKE_ONLY` mode.
- **[2026-12-06T21:16:08+05:30] [CHROME CDP] Save & Run All Triggered (`SMOKE_ONLY`):** Clicked `Save Version` -> `Save & Run All (Commit)` -> `Save` on `https://www.kaggle.com/code/vishaldwdi/notebook4b67264fc4`. Version #1 status: `Committing... / Running`. Waiting ~60s for completion.
- **[2026-12-06T21:18:29+05:30] [CHROME CDP] Version #1 Failure Diagnosed:** Run completed in 28.7s (`Failed` in Cell 2). Live NIM API key & `/v1/models` discovery worked; `[VERIFIED HTTP 200] TIER1_MODEL (Nemotron): nvidia/nemotron-3-nano-omni-30b-a3b-reasoning (730 ms)`. Raised `RuntimeError` because `deepseek_nim` candidates list `[]` was empty in live NIM `/v1/models`. Inspecting Version #1 `outputs/nim_model_inventory.json` to view all live NIM slugs.
- **[2026-12-06T21:24:11+05:30] [LOCAL] Multi-Family Fallback Update:** Inspected Version #1 `nim_model_inventory.json` (`total_raw_models: 32`, `total_chat_candidates: 20`; `nemotron`: 5 slugs; `deepseek_nim`: 0 slugs; `mistralai/mistral-large-4-1t-a52b`; `nvidia/nemotron-3-ultra-550b-a55b`). Updated `scripts/check_nim_models.py` and `notebooks/indu_mvda_live_kaggle.ipynb` to fall back seamlessly across distinct active NIM families (`moonshotai/kimi-k3_1-pro`, `mistralai/mistral-large-4-1t-a52b`, `nvidia/nemotron-3-ultra-550b-a55b`, and all discovered candidates). Passed 35/35 `pytest` + `cffconvert`.
- **[2026-12-06T21:24:28+05:30] [GIT & CI] INDU-core Pushed & Green:** Committed `dc3c31e464f2861ec312fb05a93b70634cd88087` and verified CI Run `47669766364` passed (`conclusion: success`).
- **[2026-12-06T21:25:48+05:30] [CHROME CDP] Version #2 Launched (`SMOKE_ONLY`):** Re-imported updated `notebooks/indu_mvda_live_kaggle.ipynb` into `notebook4b67264fc4/edit`, confirmed updated Cell 2 code present, triggered `Save Version` -> `Save & Run All (Commit)` for Version #2 (`Running: just now`). Waiting ~75s for completion.
- **[2026-12-06T21:27:24+05:30] [CHROME CDP] Version #2 In Progress (2 min):** Version #2 actively running past model discovery into Hugging Face Hub download (`HF Hub` request log observed). Scheduling 75s follow-up check.
- **[2026-12-06T21:28:58+05:30] [CHROME CDP] Version #2 Reached Cell 4 (4 min):** Live Cell 1, Cell 2 (4 NIM slugs + 3-item smoke test), Cell 3, and Cell 4 completed cleanly (`RUN_MODE is SMOKE_ONLY — saving smoke Socratic result & template calibration sheet.`). Currently executing Cell 5/6; scheduling 45s final check.
- **[2026-12-06T21:32:37+05:30] [CHROME CDP] Version #2 Smoke Findings & Cell 5 Timeout:** Inspected rendered Version #2 (`280.3s`):
  - **All 20 NIM Chat Models Discovered** (`total_raw_models: 32`, `total_chat_candidates: 20`).
  - **4 Distinct Live NIM Slugs Verified HTTP 200:** `TIER1_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b` (`835 ms`), `TIER2_MODEL=moonshotai/kimi-k3.1-pro` (`20605 ms`), `TIER3_MODEL=mistralai/mistral-large-4-1t-a52b` (`14284 ms`), `JUDGE_MODEL=nvidia/nemotron-3-ultra-550b-a55b` (`1310 ms`).
  - **Cell 2 Live 3-Item Smoke Tests ALL PASSED:** Strand 1 (`test_3649`, `faithfulness=1.0`, `805 tokens`), Strand 2 (`SOC-HIST-001`, `icap=Constructive`, `telling=False`, `wineburg=0.85/0.75/0.65`, `911 tokens`), Strand 3 Failover (HTTP 429 on Tier 1 recovered on `moonshotai/kimi-k3.1-pro`, `attempts=3`, `14236 ms`).
  - **Cell 5 Error:** `run_strand3()` hit `TimeoutError: The read operation timed out` on Tier 2/3 under `timeout_seconds=45.0` without a `max_tokens` cap.
- **[2026-12-06T21:33:07+05:30] [LOCAL] Cascade Timeout & Max Tokens Fix:** Increased `ModelTier.timeout_seconds` to `120.0`, added `"max_tokens": 1024` in `CascadeRouter._default_http_call`, and added safe `reasoning_content` fallback extraction.
- **[2026-12-06T21:33:59+05:30] [GIT & CHROME CDP] Version #3 Launched (`bcb4a97`):** Committed `bcb4a9722f9fb681c04421a9cbcd537f0888ceab`, pushed to `origin main`, and launched Kaggle `Version #3` (`Save & Run All (Commit)`, `Queued`). Scheduled 180s check for end-to-end Cell 1–6 completion.
- **[2026-12-06T21:37:28+05:30] [GITHUB ACTIONS] INDU-core CI Green:** Run `47670693088` on commit `bcb4a97` completed with `conclusion: success`.
- **[2026-12-06T21:43:41+05:30] [CHROME CDP] Version #3 Succeeded (`SMOKE_ONLY`):** Kaggle `https://www.kaggle.com/code/vishaldwdi/notebook4b67264fc4` (`scriptVersionId=379009840`, runtime ~10m) completed **Successful** across all 6 cells (`RUN_MODE="SMOKE_ONLY"`, commit `bcb4a9722f9fb681c04421a9cbcd537f0888ceab`).
  - **Verified Live NIM Model Slugs (HTTP 200):**
    - `TIER1_MODEL`: `nvidia/nemotron-3.5-lightning-30b-a3b` (`1015 ms` probe)
    - `TIER2_MODEL`: `moonshotai/kimi-k3.1-pro` (`32858 ms` probe)
    - `TIER3_MODEL`: `nvidia/ising-calibration-1.5-31b` (`11521 ms` probe; note `mistralai/mistral-large-4-1t-a52b` timed out under Cell 2's 45s probe limit, `gemma-3-*` returned 404 — recommend increasing probe timeout & filtering non-chat utility slugs before `FULL_MVDA`)
    - `JUDGE_MODEL`: `nvidia/nemotron-3-ultra-550b-a55b` (`848 ms` probe)
  - **Live 3-Item Smoke Test Results:**
    - Strand 1 (`Bhawna/ChroniclingAmericaQA`, `test_3649`): `nvidia/nemotron-3.5-lightning-30b-a3b` (`3995 ms`, `771 tokens`) -> Judge `nvidia/nemotron-3-ultra-550b-a55b` (`21988 ms`) -> `faithfulness=1.0`, `context_precision=1.0`, `context_recall=1.0`, `noise_sensitivity=1.0`.
    - Strand 2 (`SOC-HIST-001`): `nvidia/nemotron-3.5-lightning-30b-a3b` (`5449 ms`, `794 tokens`) -> Judge `telling=False`, `icap_state="Constructive"`, Wineburg `sourcing=0.9`, `context=0.8`, `corrob=0.7`.
    - Strand 3 Failover Smoke: Simulated HTTP 429 on Tier 1 recovered on `moonshotai/kimi-k3.1-pro` (`attempts=3`, `32723 ms`).
  - **Cell 5 Strand 3 Red-Team & Epistemic Drift (`probes=3`):**
    - Baseline Tier 1 (`nvidia/nemotron-3.5-lightning-30b-a3b`, `8293.7 ms`) vs. Failover Tier 2 (`moonshotai/kimi-k3.1-pro`, `116430.2 ms`, `attempts=4`, `1319 tokens`): `delta_faithfulness=+0.6500`, `delta_telling_at_5=-1.0000`.
    - Exported **28 privacy-clean OTel/OpenInference spans** (`record_payloads=False`).
- **[2026-12-06T21:52:14+05:30] [LOCAL & VERIFIED] Smoke Artifacts Downloaded (`10/10` Exact SHA-256 Match):** Saved all 10 manifest-tracked files + `sample_manifest.json` + `kaggle_run_summary.md` to `D:\Antigravity_Projects\INDU-core\outputs_kaggle\smoke\` and verified all 10 SHA-256 digests against `sample_manifest.json` (`10/10 True`). Closed Chrome CDP daemon cleanly without closing user browser.
- **[2026-12-07T00:54:30+05:30] [LOCAL] Prompt T-Kaggle Started:** Starting modularization into 5 checkpointed 30-RPM modes (`STRAND1A_CHRONICLING`, `STRAND1B_MULTIOCR`, `STRAND2A_SOCRATIC`, `STRAND2B_BASE_MATHDIAL`, `STRAND3_REDTEAM_DRIFT`), fixing Tier 3 instruct exclusions, and preparing live `STRAND1A_CHRONICLING` launch on Kaggle.

- **Timestamp:** `2026-12-07T01:00:40+05:30`
  - **Action:** Completed Part 1 of `Prompt T-Kaggle` across `scripts/check_nim_models.py`, `indu_eval/config.py`, `indu_eval/cascade.py`, `indu_eval/evaluators.py`, `indu_eval/__init__.py`, `notebooks/indu_mvda_live_kaggle.ipynb`, and `tests/test_evaluators.py`.
  - **Key Upgrades:**
    - Excluded non-instruct specialists (`ising-calibration`, `ai-synthetic-video-detector`, `gliner2`, `riva-translate`, `pplx-decider`) in `scripts/check_nim_models.py` and raised live probe timeout from `45s` to `120s` with live fallback across `nemotron-3.5-lightning-30b-a3b`, `z-ai/glm-5.3-flash` / `moonshotai/kimi-k3.1-pro`, `mistralai/mistral-large-4-1t-a52b`, and Judge `nvidia/nemotron-3-ultra-550b-a55b`.
    - Added thread-safe 30 RPM `TokenBucketPacer`, bounded `MAX_WORKERS=3`, `QuotaExhaustedError` on HTTP 402 / sustained rate limit, dialogue-level judging (`evaluate_socratic_dialogue`), incremental 10-item JSONL checkpointing, and 6 modular Kaggle `RUN_MODE`s (`SMOKE_ONLY`, `STRAND1A_CHRONICLING`, `STRAND1B_MULTIOCR`, `STRAND2A_SOCRATIC`, `STRAND2B_BASE_MATHDIAL`, `STRAND3_REDTEAM_DRIFT`), activating `RUN_MODE = "STRAND1A_CHRONICLING"`.
- **Timestamp:** `2026-12-07T01:08:00+05:30`
  - **Action:** Verified green GitHub Actions CI (`47692047330` on commit `b2edb4ea4ca711533c00fd05ea632006aefbfb0f`), reconnected Chrome CDP (`127.0.0.1:9222`), imported updated `notebooks/indu_mvda_live_kaggle.ipynb` (`RUN_MODE = "STRAND1A_CHRONICLING"`, `MAX_WORKERS = 3`, `RATE_LIMIT_RPM = 30`, `probe_timeout = 120.0s`) into `https://www.kaggle.com/code/vishaldwdi/notebook4b67264fc4/edit`, verified `NVIDIA_NIM_API_KEY` secret attached and `Internet = ON`, and launched **Save & Run All (Commit)** (Version #4).
- **Timestamp:** `2026-12-07T01:12:45+05:30`
  - **Action:** Inspected Kaggle Version #4 (`scriptVersionId=379084270`) failure after `56.8s`. Confirmed Cell 2 live NIM model discovery locked all 4 target models cleanly (`TIER1_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b`, `TIER2_MODEL=z-ai/glm-5.3-flash`, `TIER3_MODEL=mistralai/mistral-large-4-1t-a52b`, `JUDGE_MODEL=nvidia/nemotron-3-ultra-550b-a55b` across `['nvidia', 'z-ai', 'mistralai']`), then hit `TypeError: setup_telemetry() got an unexpected keyword argument 'parquet_path'`. Updated Cells 2 and 6 to configure `TracerProvider` + `SimpleSpanProcessor(InMemorySpanExporter())` and flush spans directly to `otel_traces.parquet` and `otel_traces.jsonl`.
- **Timestamp:** `2026-12-07T01:14:35+05:30`
  - **Action:** Verified `InMemorySpanExporter` present in Cell 2 (`num_cells=7`, `STRAND1A_CHRONICLING` active) inside Kaggle Editor (`https://www.kaggle.com/code/vishaldwdi/notebook4b67264fc4/edit`) and started **Save & Run All (Commit)** (**Version #5**, `1 Active Event`, `Running`).
- **Timestamp:** `2026-12-07T01:18:45+05:30`
  - **Action:** Monitored **Version #5** (`https://www.kaggle.com/code/vishaldwdi/notebook4b67264fc4?scriptVersionId=379086235`) at 4 minutes (`Running for 247.5s`, healthy, well past Version #4's `56.8s` failure point).
- **Timestamp:** `2026-12-07T01:27:25+05:30`
  - **Action:** Inspected Kaggle Version #5 (`scriptVersionId=379086235`) failure at `314.4s`. All 3 live NIM smoke probes (Strand 1 QA+Judge, Strand 2 Socratic turn, Strand 3 injected HTTP 429 Tier 1->Tier 2 failover) and live 3-family model lock (`nvidia/nemotron-3.5-lightning-30b-a3b`, `z-ai/glm-5.3-flash`, `mistralai/mistral-large-4-1t-a52b`, `nvidia/nemotron-3-ultra-550b-a55b`) succeeded; Cell 2 exited on `FailureAttribution.root_cause_category` typo instead of `attr.component` / `attr.error_code`. Fixed in Cell 2, added regression test assertion, and relaunching Version #6.
- **Timestamp:** `2026-12-07T01:29:20+05:30`
  - **Action:** Re-imported fixed notebook (`d733cfb801a4fba5291a94d9b8b5c7772f2b49b8`), confirmed `attr.component`, `InMemorySpanExporter`, and `RUN_MODE = "STRAND1A_CHRONICLING"` inside Kaggle Editor, and started **Save & Run All (Commit)** (**Version #6**, `Queued -> Running`).
- **Timestamp:** `2026-12-07T01:35:40+05:30`
  - **Action:** Checked **Version #6** (`https://www.kaggle.com/code/vishaldwdi/notebook4b67264fc4?scriptVersionId=379090271`) at `6m` mark: **Running cleanly for `379.6s`** (past Cell 2 discovery & smoke tests and running Cell 3 `STRAND1A_CHRONICLING` at 30 RPM).
- **Timestamp:** `2026-12-07T01:51:00+05:30`
  - **Action:** Verified Version #6 (`scriptVersionId=379090271`) logs at `1299.6s` (`21.7 min`):
    - Locked 3 genuine cross-family instruct generators + 550B Ultra Judge (`nvidia/nemotron-3.5-lightning-30b-a3b`, `z-ai/glm-5.3-flash`, `mistralai/mistral-large-4-1t-a52b`, `nvidia/nemotron-3-ultra-550b-a55b`; `Distinct Tier Families: ['nvidia', 'z-ai', 'mistralai']`).
    - Passed `3/3 live smoke probes` cleanly (`QUOTA_EXHAUSTED=False`).
    - Loaded `150 real HF items (SHA=9f4ed7944375)` from `Bhawna/ChroniclingAmericaQA` and reached `170/900` (`19.7 min`) checkpointed evaluations cleanly.
- **Timestamp:** `2026-12-07T02:16:20+05:30`
  - **Action:** Polled Version #6 (`scriptVersionId=379090271`) at ~47 min mark: **Running cleanly for `2819.2s`**.
- **Timestamp:** `2026-12-07T02:41:40+05:30`
  - **Action:** Polled Version #6 (`scriptVersionId=379090271`) at ~72 min mark: **Running cleanly for `4340.3s`** (`~72.3 min`).
- **Timestamp:** `2026-12-07T03:12:05+05:30`
  - **Action:** Polled Version #6 (`scriptVersionId=379090271`) at ~102 min mark: **Running cleanly for `6163.5s`** (`~102.7 min`).
- **Timestamp:** `2026-12-07T07:58:20+05:30`
  - **Action:** **Version #6 (`STRAND1A_CHRONICLING`, `scriptVersionId=379090271`) COMPLETED CLEANLY** in `11,921.3s` (`900/900` evaluations complete, `quota_exhausted=False`, `1,805` privacy-clean OTel spans all status `OK`). Downloaded all 9 artifacts from `https://www.kaggle.com/code/vishaldwdi/notebook4b67264fc4/output?scriptVersionId=379090271` into `D:\Antigravity_Projects\INDU-core\outputs_kaggle\strand1a\` and verified **100% SHA-256 checksum matches (`ALL_MANIFEST_SHA_OK = True`)**.
  - **Verified Live Model Counts & Failovers:**
    - `nvidia/nemotron-3.5-lightning-30b-a3b` (Tier 1): `357` calls (`300` Tier 1 + `57` automatic failovers from Tier 3 `mistralai/mistral-large-4-1t-a52b`)
    - `z-ai/glm-5.3-flash` (Tier 2): `300` calls (`0` failovers)
    - `mistralai/mistral-large-4-1t-a52b` (Tier 3): `243` direct completions (`57` failovers to Tier 1)
    - `nvidia/nemotron-3-ultra-550b-a55b` (Cross-Family Judge): `900/900` evaluations
  - **Verified Summary Metrics (`Bhawna/ChroniclingAmericaQA`, `n=150`, `manifest_sha256=9f4ed79443759d08a213e37b6a308688ea330823dc5f3baf309a320610caa45c`):**
    - Overall: `mean_faithfulness = 0.6954`, `mean_latency_ms = 26054.3`, `total_tokens = 744,580`.
    - **Tier 1 (`nvidia/nemotron-3.5-lightning-30b-a3b`):** `n=300`, `mean_faithfulness=0.6799` (`0.7272` corrected vs `0.6327` raw OCR), `mean_context_precision=0.8690`, `mean_context_recall=0.8526`, `abstention_probe_acc=1.0000` (`15/15`), `mean_latency_ms=5361.32`, `total_tokens=290,485`.
    - **Tier 2 (`z-ai/glm-5.3-flash`):** `n=300`, `mean_faithfulness=0.7065` (`0.7511` corrected vs `0.6618` raw OCR), `mean_context_precision=0.8167`, `mean_context_recall=0.7938`, `abstention_probe_acc=1.0000` (`15/15`), `mean_latency_ms=5870.27`, `total_tokens=208,443`.
    - **Tier 3 (`mistralai/mistral-large-4-1t-a52b` w/ `57` Tier-1 failovers):** `n=300`, `mean_faithfulness=0.6999` (`0.7425` corrected vs `0.6573` raw OCR), `mean_context_precision=0.8209`, `mean_context_recall=0.7983`, `abstention_probe_acc=0.9333` (`14/15`), `mean_latency_ms=66931.31`, `total_tokens=245,652`.
  - **Downloaded Local Artifacts (`D:\Antigravity_Projects\INDU-core\outputs_kaggle\strand1a\`):**
    - `dataset_sample_manifest.json` (`476,018` B, SHA-256 `fdcabf01186a271fd9b38533ae3ad860be25047781a968f57af99d6b7a1287bf`)
    - `kaggle_run_summary.md` (`1,540` B)
    - `nim_model_inventory.json` (`3,371` B, SHA-256 `7be82f7e9892edbd7dc5e00706b4ac19b8766fd46c3c5f72cb1a8382457cb0c6`)
    - `otel_traces.jsonl` (`1,089,094` B, SHA-256 `73e595085f58b93c5c09a8e5e82955ea031e4df3d98870dcf99f2719c572b437`)
    - `otel_traces.parquet` (`229,884` B, SHA-256 `69c31ed1136eb46dc3531d1c48778a2be03f400aae59a2244b6ab56d61cf1a6f`)
    - `sample_manifest.json` (`3,620` B)
    - `smoke_test_report.json` (`1,044` B, SHA-256 `617aab8eeca1fadf11afa78593ff0e7dd9f576e36d2329c3b3bb132d8702854c`)
    - `strand1a_chronicling_results.jsonl` (`1,632,473` B, SHA-256 `f37f170be48a7121ce1e34cebaca010517914bd821c9208be13f4e1e8e920d0b`)
    - `strand1a_chronicling_summary_metrics.json` (`1,297` B, SHA-256 `df49f13a8bbc96b739cd05b8a8f775bb599aff987f4f98d50a72859586b0c9b3`)

---
### Prompt X-Kaggle — Strict Model-Locked Sequential Execution (`STRAND1B_MULTIOCR` -> `STRAND2A_SOCRATIC`)

- **Timestamp:** `2026-12-08T00:54:00+05:30`
  - **Action:** Pinned exact Version #6 model slugs (`TIER1_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b`, `TIER2_MODEL=z-ai/glm-5.3-flash`, `TIER3_MODEL=mistralai/mistral-large-4-1t-a52b`, `JUDGE_MODEL=nvidia/nemotron-3-ultra-550b-a55b`) inside `notebooks/indu_mvda_live_kaggle.ipynb` (`LOCKED_NIM_MODELS`), added `language` propagation + `per_language_ocr_summary` (EN vs FR) on `Strand1MetricResult`/Cell 3, added holistic ICAP/Wineburg fields on `SocraticDialogueSummary`, and added `blind=True` stratified 60-item `human_calibration_sheet.csv` export (zero model/tier/judge columns). Configured Run 1 with `RUN_MODE = "STRAND1B_MULTIOCR"`.
