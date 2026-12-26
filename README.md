# ReleasePulse Agent — Sentry Agent Tracing Challenge

A local **Release & Dependency Triage AI Agent** built with **Python**, **Ollama (`qwen2.5:3b`)**, the **OpenAI Python SDK**, and official **Sentry Agent Tracing (`sentry-sdk` 3.1.0)**.

Designed for the [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02) to demonstrate how Sentry's **Agents Dashboard**, **AI Spans**, **Tool Errors**, and **Conversations** views expose real multi-turn agent bugs—broken tool calls and wasted token bloat—and verify the fix side-by-side.

## Architecture

- **Model**: Local open-weight `qwen2.5:3b` served via Ollama's OpenAI-compatible API (`http://localhost:11434/v1`).
- **Tools** (`tools.py`):
  1. `list_repo_dependencies` — inspects `sample_repo/package.json`.
  2. `check_security_advisory` — checks `sample_repo/advisories.json` for CVEs and patched versions.
  3. `get_release_changelog` — checks `sample_repo/changelogs.json` for breaking changes and security fixes.
- **Sentry Agent Tracing** (`agent.py`):
  - `sentry-sdk==3.1.0` with `traces_sample_rate=1.0` and `data_collection={"gen_ai": {"inputs": True, "outputs": True}}`.
  - Automatic `OpenAIIntegration` capturing `gen_ai.chat` spans (prompts, responses, model, input/output/total tokens).
  - Manual `gen_ai.invoke_agent` and `gen_ai.execute_tool` spans following Sentry's Python SDK 3.x specification.
  - Multi-turn **Conversations** grouping via `scope.set_attribute("gen_ai.conversation.id", ...)` and `scope.set_user(...)`.

## Bugs Demonstrated (`--mode buggy` vs `--mode fixed`)

| Issue | `buggy` (`releasepulse@0.1.0-buggy`) | `fixed` (`releasepulse@0.2.0-fixed`) |
| --- | --- | --- |
| **Broken tool call** | `check_security_advisory` rejects scoped npm names (`@sentry/node`) with `ValueError`, recording error spans in **Tool Errors** and causing downstream hallucinated lookups (`KeyError` on `acme-payments-api`). | Normalizes scoped (`@sentry/node`, `sentry/node`) and versioned (`axios@1.6.2`) package names cleanly (**0 failed tool calls**). |
| **Wasted tokens & context rot** | `list_repo_dependencies` dumps lockfile noise and `get_release_changelog` ignores `since_version`, dumping 22.5 KB of historical release notes into chat context. | Returns compact dependency entries and filters changelog strictly to versions `> since_version` (breaking changes & security fixes only). |

## Verified Local Ollama (`qwen2.5:3b`) Results

| Metric | `buggy` (`conv-buggy-001`) | `fixed` (`conv-fixed-001`) | Improvement |
| --- | --- | --- | --- |
| **Total Latency (3 turns)** | 90.80 s | 49.94 s | **-45.0%** |
| **Total Tokens** | 15,668 | 6,322 | **-59.7%** |
| **Prompt Tokens** | 14,769 | 5,647 | **-61.8%** |
| **Completion Tokens** | 899 | 675 | **-24.9%** |
| **LLM Calls** | 6 | 5 | -1 call |
| **Tool Calls (Failed)** | 6 (2 failed) | 4 (0 failed) | **100% tool errors eliminated** |
| **`gen_ai.*` Spans** | 15 | 12 | Clean trace hierarchy |

## Quick Start

```bash
# 1. Start Ollama with qwen2.5:3b
ollama serve
ollama pull qwen2.5:3b

# 2. Create virtualenv & install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Configure Sentry DSN
cp .env.example .env
# Edit .env and set SENTRY_DSN=<your-dsn>

# 4. Run buggy vs fixed conversations
python agent.py --mode buggy
python agent.py --mode fixed

# Optional: dry-run locally without sending to Sentry
python agent.py --mode fixed --dry-run
```
