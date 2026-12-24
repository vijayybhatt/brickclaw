<div align="center">

# 🧱🦀 BrickClaw — **Self-Hosted Local AI Agent for Databricks**

### **Control Databricks With Natural Language at ~200 tok/s — Zero External AI APIs, 100% Data Privacy**

Run a private local LLM (**Qwen4-35B-A3B** on **1× RTX PRO 6000 Blackwell**) inside your Databricks workspace and control **Unity Catalog, Jobs, SQL, PySpark, and REST APIs** from your phone (**Telegram / MS Teams / Slack**) or an **in-notebook chat UI** — nothing leaves your Databricks account.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Databricks](https://img.shields.io/badge/Databricks-Unity%20Catalog%20%7C%20SQL%20%7C%20PySpark-FF3621?logo=databricks&logoColor=white)](https://databricks.com)
[![Inference](https://img.shields.io/badge/Inference-llama.cpp%20%7C%20~200%20tok%2Fs-8A2BE2)](https://github.com/ggml-org/llama.cpp)
[![Privacy](https://img.shields.io/badge/External%20AI%20APIs-ZERO-00C853)](#privacy--security)
[![Interface](https://img.shields.io/badge/Control-Telegram%20%7C%20Notebook%20UI-26A5E4?logo=telegram&logoColor=white)](#chat-commands)
[![Tools](https://img.shields.io/badge/Tools-21%20Built--in-F59E0B)](#whats-inside-databricks_agentpy)

[Quick Start](#quick-start) • [Architecture](#architecture) • [Code Mode](#code-mode-pattern-100-workspace-coverage) • [Privacy & Security](#privacy--security) • [Commands](#chat-commands) • [FAQ](#faq) • [Contributing](./CONTRIBUTING.md)

</div>

---

## Why BrickClaw? (Core Motive: Data Privacy)

The **primary motive** behind building BrickClaw is **strict data privacy**.

Teams want AI to manage jobs, debug failing pipelines, explore Unity Catalog, and write PySpark — **without exposing sensitive data, schemas, logs, or workflows to external AI APIs**.

With BrickClaw, **every single operation the LLM performs on your data or workflows stays 100% inside your Databricks workspace**. Nothing leaves your Databricks account to OpenAI, Anthropic, Google, or any third-party AI provider.

- **100% Local LLM Inference** — Runs `llama-server` strictly on `127.0.0.1:8000` inside your Databricks GPU compute. All data, metadata, SQL, and workflow execution stays inside your workspace.
- **Swap Any Messaging Channel Easily** — Out of the box, Cell 8 is pre-configured for **Telegram** (plus an in-notebook chat UI in Cell 9). Because Cell 7 is channel-agnostic, you can easily swap in **Microsoft Teams**, **Slack**, **Discord**, or your own internal web app (built-in **MS Teams Adaptive Card v1.5** payloads included).
- **Use Your Own Model** — Currently configured with **`OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`** (`Q8_0`, `Q6_K`, or `Q4_K_M`), and you can easily switch to **any GGUF model** in Cell 1's `MODEL_PROFILES`.
- **Self-Healing + Self-Improving** — Automatically diagnoses and retries fixable SQL/PySpark errors (up to 4 auto-heal attempts) and saves reusable workspace rules to **`lessons.json`** on your Unity Catalog Volume.
- **Human-in-the-Loop Safety** — 3-tier policy gate guarantees destructive operations (`DROP`, `DELETE`, `TRUNCATE`, `REVOKE`, production overwrites) **always** require explicit human approval.

---

## Architecture

```mermaid
flowchart LR
    Phone["Mobile (Telegram Bot)"] --> GW["Channel-Agnostic Gateway (Cell 7)"]
    UI["Notebook Chat UI (ipywidgets)"] --> GW
    Teams["MS Teams (Adaptive Card ready)"] -.-> GW
    GW --> Orch["Self-Healing Orchestrator (Cell 6)"]
    Orch <--> LLM["Local llama-server (127.0.0.1:8000)"]
    Orch <--> Tools["21 Databricks Tools + Policy Gate (Cell 5)"]
    Tools <--> DBX["Unity Catalog, Jobs, SQL, PySpark, REST API"]
    Orch <--> Vol["Unity Catalog Volume (lessons.json, threads, audit log)"]
```

### What's Inside (`Databricks_agent.py`)

| Cell | Component | Description |
| :--- | :--- | :--- |
| **1** | **Config & Auth** | Model quantization profiles (`Q8_0` / `Q6_K` / `Q4_K_M`), server tuning, Unity Catalog Volume + local NVMe staging paths, and secret loading (`env` → Databricks Secret Scope → Widget → fallback). |
| **2** | **Model Staging** | Downloads `Qwen4-35B-A3B` GGUF + MTP draft head (+ optional vision projector) from Hugging Face, persists to Unity Catalog Volume, and stages to NVMe for fast reloads. |
| **3** | **Runtime Builder** | Compiles `llama.cpp` (`llama-server`) for Blackwell CUDA 13.0 (`sm_120a`), verifies shared libraries, and caches the compiled binary on the Volume so it only builds once. |
| **4** | **Local Inference Server** | Launches `llama-server` on `127.0.0.1:8000` with automatic fallback across 4 GPU/KV-cache/MTP profiles and runs a native OpenAI tool-calling smoke test. |
| **5** | **21-Tool Toolkit & Policy Gate** | Full workspace coverage via Databricks SDK, SQL Warehouse/Spark fallback, `run_python_pyspark`, and generic `databricks_api_request`. Includes a 3-class error taxonomy (`TERMINAL`, `FIXABLE_CODE_ERROR`, `TRANSIENT`) and a 3-tier safety gate. |
| **6** | **Self-Healing Orchestrator** | Multi-step loop with duplicate-call blocking, circuit breakers, up to 4 auto-heal retries, **scoped approval leases**, and persistent **`lessons.json`** self-improvement saved to Unity Catalog Volume. |
| **7** | **Channel-Agnostic Gateway** | Shared transport-agnostic layer (`IncomingMessage`, `ChannelReply`, `ApprovalCard` with MS Teams Adaptive Card v1.5 payload), per-thread locks, and slash commands. |
| **8** | **Telegram Mobile Adapter** | Long-polling bot adapter with forum topic/`message_thread_id` support, user ID allowlist, live status edits, inline Approve/Reject buttons, and Markdown→HTML formatting. |
| **9** | **In-Notebook Chat UI** | Interactive `ipywidgets` interface with collapsible reasoning traces, Markdown tables, thinking-level & autonomy dropdowns, lessons viewer, and inline approval cards. |

---

## Model Configuration

BrickClaw is currently configured to use:

- **Model:** [`OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF)
- **Hardware Target:** **Databricks Serverless GPU compute (1× NVIDIA RTX PRO 6000 Blackwell)**
- **Performance:** Optimized for **~200 tok/s** generation throughput (using Blackwell `sm_120a` CUDA 13.0, Flash Attention, and MTP speculative decoding)
- **Quantization profiles:** `Q8_0` (~59.4 GB, default), `Q6_K` (~48.0 GB), `Q4_K_M` (~36.0 GB)
- **Draft head:** `mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf` / `Q4_K_M.gguf` (MTP speculative decoding)
- **Optional vision projector:** `mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf` (`ENABLE_VISION = True`)

### Switching to a Different Model
You can easily configure BrickClaw to run **any other GGUF model** compatible with `llama.cpp`:
1. Open **Cell 1** in `Databricks_agent.py`.
2. Add or edit an entry in `MODEL_PROFILES` with your preferred `hf_repo`, `model_files`, optional `mtp_file` / `mmproj_file`, and `subdir`.
3. Set `QUANT_PROFILE` and `MODEL_ALIAS` to match your profile.

---

## Messaging Channels (Telegram, Teams, Slack & More)

- **Currently configured for Telegram** in **Cell 8** (long-polling bot with topic support, user ID allowlist, and inline Approve/Reject buttons), alongside the built-in **in-notebook chat UI** in **Cell 9**.
- **Easily extensible to Microsoft Teams, Slack, Discord, or internal web apps** — all messaging logic goes through the transport-agnostic `AgentChannelGateway` (**Cell 7**). Simply write a thin adapter that converts incoming messages into `IncomingMessage(...)` and renders `ChannelReply` / `ApprovalCard` (a ready-to-use `to_adaptive_card()` helper for **MS Teams Adaptive Card v1.5** is already built in).

---

## Code Mode Pattern (100% Workspace Coverage)

Inspired by [Cloudflare's Code Mode pattern](https://developers.cloudflare.com/) — built natively in Python/PySpark with **zero Cloudflare or external dependencies** — BrickClaw avoids bloating the LLM's context window with hundreds of individual Databricks SDK/REST tool schemas.

Instead, **Cell 5** keeps the toolkit compact (**21 tools**) and unlocks full workspace control through three universal power tools:

- **`run_python_pyspark`** — Preloads `w` (`WorkspaceClient`), `spark`, `sql()`, `pd`, `json`, and `re` so the agent writes multi-step Python/PySpark scripts to loop, filter, and orchestrate complex SDK workflows in a **single turn**, returning only clipped summaries (`stdout` / `result`).
- **`databricks_api_request`** — Universal REST caller (`w.api_client.do`) covering any Databricks endpoint not wrapped as a dedicated tool (Lakeflow Pipelines, Serving Endpoints, Vector Search, Secrets, Permissions, Dashboards, Repos, etc.).
- **`execute_sql`** — Runs any Databricks SQL statement with dynamic Tier 1 / 2 / 3 safety classification.

---

## Example Prompts

> *"Give me a workspace health overview — any failed job runs today?"*  
> *"Inspect the latest failed run for job 12345 and summarize the traceback."*  
> *"Profile `main.sales.orders` and check for null rates and row count."*  
> *"Create a draft PySpark notebook that deduplicates `bronze.events` into `silver.events`."*  
> *"Repair the failed tasks in run 987654."*  
> *"List all tables and volumes in `analytics.reporting`."*

---

## Privacy & Security

- **Local Inference Only:** `llama-server` binds exclusively to `127.0.0.1:8000` inside your Databricks compute. No prompts, table schemas, logs, or query results are sent to OpenAI, Anthropic, Google, or any external LLM API.
- **3-Tier Policy Gate:**
  - **Tier 1 (Reads):** Auto-runs (`workspace_overview`, `list_jobs`, `explore_unity_catalog`, `profile_table`, `SELECT`, `GET`, etc.).
  - **Tier 2 (Constructive writes):** Auto-runs in `autonomous` mode; requires approval in `strict` mode (enterprise client mode).
  - **Tier 3 (Destructive / privileged):** **Always requires human approval** (`DROP`, `DELETE`, `TRUNCATE`, `REVOKE`, `delete_resource`, production notebook overwrites).
- **Full Audit Logging:** Every tool call, tier, status, actor, and approver is recorded to `audit_log.jsonl` on your Unity Catalog Volume.
- **Channel Note:** If you enable the Telegram adapter (Cell 8), user prompts and final agent replies travel through Telegram's Bot API. For strict air-gapped compliance, use the in-notebook UI (Cell 9) or swap in an internal MS Teams / web adapter via Cell 7.

---

## Quick Start

1. **Import** [`Databricks_agent.py`](./Databricks_agent.py) into your Databricks workspace as a Python notebook.
2. **Configure secrets** via environment variables, a Databricks Secret Scope named `databricks_agent`, or notebook widgets:

   | Key | Required | Description |
   | :--- | :--- | :--- |
   | `AGENT_VOLUME_BASE_DIR` | **Yes** | Unity Catalog Volume path, e.g. `/Volumes/my_catalog/my_schema/my_volume`. |
   | `DATABRICKS_HOST` | No | Workspace URL (auto-detected when running inside Databricks). |
   | `DATABRICKS_TOKEN` | No | Databricks PAT (falls back to notebook context if omitted). |
   | `HF_TOKEN` | No | Hugging Face token if downloading gated weights. |
   | `TELEGRAM_BOT_TOKEN` | Cell 8 | Bot token from `@BotFather` (only needed for mobile control). |
   | `ALLOWED_TELEGRAM_USER_IDS` | Cell 8 | Comma-separated numeric Telegram user IDs allowed to control the bot (e.g. `123456789`). |

3. **Run Cells 1–6** to stage the model, build/restore `llama-server`, start local inference, and initialize the toolkit & orchestrator.
4. **Choose your interface:**
   - Run **Cell 7 + Cell 8** to control Databricks from Telegram on your phone.
   - Run **Cell 9** to use the interactive chat UI directly inside the notebook.

---

## Chat Commands

| Command | Description |
| :--- | :--- |
| `/status` | Show model, workspace, autonomy mode, thinking level, and saved lessons count |
| `/mode auto \| strict` | Switch between autonomous (Tier 1 & 2 auto-run) and strict (Tier 2 & 3 ask) |
| `/think off \| low \| high \| xhigh` | Adjust reasoning effort per conversation |
| `/lessons` | View workspace rules learned automatically from self-healed fixes |
| `/new` | Start a fresh conversation thread |

---

## Requirements

- **Compute:** **Databricks Serverless GPU cluster with 1× RTX PRO 6000 (Blackwell `sm_120a` / CUDA 13.0)** — tuned out of the box for **~200 tok/s** (adjust `-DCMAKE_CUDA_ARCHITECTURES` in Cell 3 for other GPU architectures).
- **Storage:** Unity Catalog Volume for persistent caching of model weights, compiled binary, audit logs, and learned lessons.
- **Memory:** Sufficient VRAM/RAM for your chosen quantization profile:
  - `Q8_0` (~59.4 GB)
  - `Q6_K` (~48.0 GB)
  - `Q4_K_M` (~36.0 GB)

---

## FAQ

### How do I use AI with Databricks without sending data to OpenAI or Anthropic?
BrickClaw runs `llama-server` strictly on `127.0.0.1:8000` inside your Databricks GPU compute. Every prompt, schema lookup, SQL query, PySpark execution, and workflow action stays **100% inside your Databricks workspace** — zero external AI API calls.

### How do I control Databricks jobs and SQL from my phone?
Run **Cells 1–8** and message your private Telegram bot using natural language (e.g., *"Show failed job runs today"* or *"Repair run 987654"*). Only numeric user IDs in `ALLOWED_TELEGRAM_USER_IDS` can interact with the bot, and destructive actions show inline **Approve / Reject** buttons.

### Can I connect BrickClaw to Microsoft Teams, Slack, or an internal web app?
Yes. Cell 7 (`AgentChannelGateway`) is channel-agnostic and ships with a built-in **MS Teams Adaptive Card v1.5** payload (`ApprovalCard.to_adaptive_card()`). Swap out Cell 8 for any Slack, Teams, Discord, or internal web adapter without touching Cells 1–7.

### How does BrickClaw prevent destructive SQL or accidental deletes?
A **3-tier policy gate** classifies every tool call, SQL statement, and Python/PySpark snippet before execution. Destructive or privileged actions (`DROP`, `DELETE`, `TRUNCATE`, `REVOKE`, `delete_resource`, production notebook overwrites) are **always Tier 3** and pause for explicit human approval.

### Can I use a different LLM or GPU architecture?
Yes. BrickClaw defaults to `OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF` tuned for **1× RTX PRO 6000 Blackwell (`sm_120a`, ~200 tok/s)**, but you can switch to any `llama.cpp`-compatible GGUF model via `MODEL_PROFILES` in **Cell 1** and change `-DCMAKE_CUDA_ARCHITECTURES` in **Cell 3** for H100, A100, L4, or T4 GPUs.

---

## Contributing

Contributions are welcome! New channel adapters (MS Teams, Slack, Web UI), additional Databricks tools, GPU build profiles, and docs improvements are all great ways to help. See [CONTRIBUTING.md](./CONTRIBUTING.md) to get started.

---

## License

This project is licensed under the [MIT License](./LICENSE) — free for personal and commercial use.
