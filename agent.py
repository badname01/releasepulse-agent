"""ReleasePulse Agent — Local Release & Dependency Triage AI Agent
instrumented with official Sentry Agent Tracing (sentry-sdk 3.x) + local Ollama.

Usage:
    python agent.py --mode buggy
    python agent.py --mode fixed

Reads SENTRY_DSN from .env or environment to send real traces to Sentry.io.
Pass --dry-run to inspect emitted gen_ai.* spans locally without sending.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI
import sentry_sdk

from tools import TOOL_DESCRIPTIONS, TOOLS_SCHEMA, dispatch_tool

SYSTEM_PROMPT = (
    "You are ReleasePulse, a concise release & dependency triage assistant for the "
    "acme-payments-api repository. Always use the provided tools to inspect dependencies, "
    "check security advisories, and read release changelogs before answering. "
    "Keep final responses factual, structured, and concise."
)

CONVERSATION_TURNS: list[str] = [
    "List our repository dependencies and check security advisories for @sentry/node and axios.",
    "Fetch the release changelog for @sentry/node since version 8.20.0 so we know what breaking changes to expect before upgrading.",
    "Based on the advisories and changelog we just inspected, give me a concise 3-bullet upgrade readiness plan for today's release.",
]

RELEASE_MAP: dict[str, str] = {
    "buggy": "releasepulse@0.1.0-buggy",
    "fixed": "releasepulse@0.2.0-fixed",
}

DEFAULT_CONV_ID_MAP: dict[str, str] = {
    "buggy": "conv-buggy-001",
    "fixed": "conv-fixed-001",
}


def _init_sentry(mode: str, dry_run: bool, captured_spans: list[dict[str, Any]]) -> bool:
    """Initialize sentry-sdk 3.x with official Agent Tracing configuration."""
    env_dsn = os.getenv("SENTRY_DSN", "").strip()
    is_live = bool(env_dsn) and not dry_run
    dsn = env_dsn if is_live else "https://public@dryrun.ingest.sentry.io/1"

    def before_send_span(span: dict[str, Any], hint: dict[str, Any]) -> dict[str, Any] | None:
        attrs = span.get("attributes") or span.get("data") or {}
        op = span.get("op") or attrs.get("sentry.op") or ""
        if str(op).startswith("gen_ai."):
            captured_spans.append(
                {
                    "trace_id": span.get("trace_id"),
                    "span_id": span.get("span_id"),
                    "name": span.get("description") or span.get("name"),
                    "op": op,
                    "status": span.get("status"),
                    "gen_ai_attributes": {
                        k: (v if isinstance(v, (int, float, bool)) else str(v)[:140])
                        for k, v in attrs.items()
                        if k.startswith("gen_ai.")
                        or k in ("sentry.op", "error.type", "sentry.status.message")
                    },
                }
            )
        return span if is_live else None

    sentry_sdk.init(
        dsn=dsn,
        traces_sample_rate=1.0,
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
        environment=mode,
        release=RELEASE_MAP[mode],
        before_send_span=before_send_span,
    )
    return is_live


def run_conversation(
    mode: str,
    model: str,
    base_url: str,
    conversation_id: str,
    dry_run: bool = False,
) -> dict[str, Any]:
    captured_spans: list[dict[str, Any]] = []
    is_live = _init_sentry(mode=mode, dry_run=dry_run, captured_spans=captured_spans)
    agent_name = f"ReleasePulse Agent ({mode})"
    client = OpenAI(base_url=base_url, api_key=os.getenv("OLLAMA_API_KEY", "ollama"))

    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    turns_report: list[dict[str, Any]] = []
    trace_ids: list[str] = []

    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0
    total_llm_calls = 0
    total_tool_calls = 0
    failed_tool_calls = 0
    total_tool_output_chars = 0

    run_start = time.perf_counter()

    with sentry_sdk.new_scope() as scope:
        scope.set_attribute("gen_ai.conversation.id", conversation_id)
        scope.set_attribute("gen_ai.agent.name", agent_name)
        scope.set_user({"id": "dev-akitoyuzuru", "username": "AkitoYuzuru"})

        for turn_idx, user_prompt in enumerate(CONVERSATION_TURNS, start=1):
            turn_start = time.perf_counter()
            messages.append({"role": "user", "content": user_prompt})

            turn_prompt_tokens = 0
            turn_completion_tokens = 0
            turn_llm_calls = 0
            turn_tool_calls: list[dict[str, Any]] = []
            final_answer = ""
            turn_trace_id = ""

            # Start each turn as a fresh root trace linked by gen_ai.conversation.id
            with sentry_sdk.start_span(
                name=f"invoke_agent {agent_name}",
                attributes={
                    "sentry.op": "gen_ai.invoke_agent",
                    "gen_ai.operation.name": "invoke_agent",
                    "gen_ai.agent.name": agent_name,
                    "gen_ai.pipeline.name": "release-triage",
                    "gen_ai.conversation.id": conversation_id,
                    "gen_ai.system_instructions": SYSTEM_PROMPT,
                    "gen_ai.tool.definitions": json.dumps(
                        [
                            {
                                "name": t["function"]["name"],
                                "description": t["function"]["description"],
                            }
                            for t in TOOLS_SCHEMA
                        ]
                    ),
                    "gen_ai.input.messages": json.dumps(
                        [{"role": "user", "parts": [{"type": "text", "content": user_prompt}]}]
                    ),
                },
            ) as agent_span:
                turn_trace_id = getattr(agent_span, "trace_id", "") or ""
                if turn_trace_id and turn_trace_id not in trace_ids:
                    trace_ids.append(turn_trace_id)

                for _step in range(5):
                    # OpenAIIntegration automatically wraps this call in a gen_ai.chat span
                    resp = client.chat.completions.create(
                        model=model,
                        messages=messages,
                        tools=TOOLS_SCHEMA,
                        temperature=0,
                    )
                    turn_llm_calls += 1
                    total_llm_calls += 1

                    if resp.usage:
                        pt = resp.usage.prompt_tokens or 0
                        ct = resp.usage.completion_tokens or 0
                        tt = resp.usage.total_tokens or (pt + ct)
                        turn_prompt_tokens += pt
                        turn_completion_tokens += ct
                        total_prompt_tokens += pt
                        total_completion_tokens += ct
                        total_tokens += tt

                    msg = resp.choices[0].message
                    if msg.tool_calls:
                        messages.append(
                            {
                                "role": "assistant",
                                "content": msg.content or "",
                                "tool_calls": [
                                    {
                                        "id": tc.id,
                                        "type": "function",
                                        "function": {
                                            "name": tc.function.name,
                                            "arguments": tc.function.arguments,
                                        },
                                    }
                                    for tc in msg.tool_calls
                                ],
                            }
                        )

                        for tc in msg.tool_calls:
                            tool_name = tc.function.name
                            raw_args = tc.function.arguments or "{}"
                            try:
                                parsed_args = json.loads(raw_args)
                            except json.JSONDecodeError:
                                parsed_args = {}

                            total_tool_calls += 1
                            tool_start = time.perf_counter()
                            tool_ok = True
                            error_msg = None

                            with sentry_sdk.start_span(
                                name=f"execute_tool {tool_name}",
                                attributes={
                                    "sentry.op": "gen_ai.execute_tool",
                                    "gen_ai.operation.name": "execute_tool",
                                    "gen_ai.agent.name": agent_name,
                                    "gen_ai.pipeline.name": "release-triage",
                                    "gen_ai.conversation.id": conversation_id,
                                    "gen_ai.tool.name": tool_name,
                                    "gen_ai.tool.description": TOOL_DESCRIPTIONS.get(tool_name, ""),
                                    "gen_ai.tool.call.arguments": raw_args,
                                },
                            ) as tool_span:
                                try:
                                    tool_result = dispatch_tool(tool_name, parsed_args, mode=mode)
                                    result_str = json.dumps(tool_result)
                                    tool_span.set_attribute(
                                        "gen_ai.tool.call.result", result_str[:4000]
                                    )
                                except Exception as exc:
                                    tool_ok = False
                                    failed_tool_calls += 1
                                    error_msg = f"{type(exc).__name__}: {exc}"
                                    tool_span.status = "error"
                                    tool_span.set_attribute("error.type", type(exc).__name__)
                                    tool_span.set_attribute("sentry.status.message", str(exc))
                                    if is_live:
                                        sentry_sdk.capture_exception(exc)
                                    result_str = json.dumps(
                                        {"error": type(exc).__name__, "message": str(exc)}
                                    )

                            tool_elapsed = round(time.perf_counter() - tool_start, 4)
                            total_tool_output_chars += len(result_str)
                            turn_tool_calls.append(
                                {
                                    "tool": tool_name,
                                    "arguments": parsed_args,
                                    "ok": tool_ok,
                                    "error": error_msg,
                                    "output_chars": len(result_str),
                                    "latency_s": tool_elapsed,
                                }
                            )
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc.id,
                                    "content": result_str,
                                }
                            )
                    else:
                        final_answer = (msg.content or "").strip()
                        messages.append({"role": "assistant", "content": final_answer})
                        agent_span.set_attribute(
                            "gen_ai.output.messages",
                            json.dumps(
                                [
                                    {
                                        "role": "assistant",
                                        "parts": [{"type": "text", "content": final_answer}],
                                    }
                                ]
                            ),
                        )
                        break

            turn_elapsed = round(time.perf_counter() - turn_start, 2)
            turns_report.append(
                {
                    "turn": turn_idx,
                    "trace_id": turn_trace_id,
                    "user_prompt": user_prompt,
                    "latency_s": turn_elapsed,
                    "llm_calls": turn_llm_calls,
                    "prompt_tokens": turn_prompt_tokens,
                    "completion_tokens": turn_completion_tokens,
                    "total_tokens": turn_prompt_tokens + turn_completion_tokens,
                    "tool_calls": turn_tool_calls,
                    "assistant_response": final_answer,
                }
            )

    total_elapsed = round(time.perf_counter() - run_start, 2)
    sentry_sdk.flush(timeout=15)

    # Also collect any trace_ids observed on captured spans
    for sp in captured_spans:
        tid = sp.get("trace_id")
        if tid and tid not in trace_ids:
            trace_ids.append(tid)

    return {
        "mode": mode,
        "agent_name": agent_name,
        "release": RELEASE_MAP[mode],
        "environment": mode,
        "model": model,
        "sentry_sdk_version": sentry_sdk.VERSION,
        "sentry_live": is_live,
        "conversation_id": conversation_id,
        "trace_ids": trace_ids,
        "metrics": {
            "turns": len(CONVERSATION_TURNS),
            "total_latency_s": total_elapsed,
            "llm_calls": total_llm_calls,
            "tool_calls": total_tool_calls,
            "failed_tool_calls": failed_tool_calls,
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "total_tokens": total_tokens,
            "tool_output_chars": total_tool_output_chars,
        },
        "turns": turns_report,
        "sentry_gen_ai_spans": captured_spans,
    }


def main() -> None:
    load_dotenv(Path(__file__).parent / ".env")

    parser = argparse.ArgumentParser(description="Run ReleasePulse Agent with Sentry Agent Tracing")
    parser.add_argument("--mode", choices=["buggy", "fixed"], required=True)
    parser.add_argument("--model", default=os.getenv("OLLAMA_MODEL", "qwen2.5:3b"))
    parser.add_argument("--base-url", default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"))
    parser.add_argument("--conversation-id", default="")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Capture spans locally without sending to Sentry",
    )
    args = parser.parse_args()

    conv_id = args.conversation_id or DEFAULT_CONV_ID_MAP[args.mode]
    print(f"\n=== Running ReleasePulse Agent [mode={args.mode}] conv_id={conv_id} ===")
    result = run_conversation(
        mode=args.mode,
        model=args.model,
        base_url=args.base_url,
        conversation_id=conv_id,
        dry_run=args.dry_run,
    )
    out_path = Path(__file__).parent / f"results_{args.mode}.json"
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    met = result["metrics"]
    print(
        f"[{args.mode}] live={result['sentry_live']} | release={result['release']} | "
        f"latency={met['total_latency_s']}s | tokens={met['total_tokens']} "
        f"(prompt={met['prompt_tokens']}, comp={met['completion_tokens']}) | "
        f"llm_calls={met['llm_calls']} | tool_calls={met['tool_calls']} "
        f"(failed={met['failed_tool_calls']}) | gen_ai_spans={len(result['sentry_gen_ai_spans'])}"
    )
    print(f"trace_ids={result['trace_ids']}")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
