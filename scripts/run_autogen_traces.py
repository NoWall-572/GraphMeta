"""Run the lightweight AutoGen Coder/Visual-QA dual-agent path and emit traces."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import html
import json
import time
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
AUTOGEN_MANUAL_DEPS = PROJECT_ROOT / "data" / "runtime" / "deps" / "python" / "autogen_manual"
if AUTOGEN_MANUAL_DEPS.exists() and str(AUTOGEN_MANUAL_DEPS) not in sys.path:
    sys.path.insert(0, str(AUTOGEN_MANUAL_DEPS))

from graphmeta import load_config
from graphmeta.schema import Trace, TraceAction, TraceMessage, TraceState
from graphmeta.io.trace_io import append_trace_jsonl


def _load_mr_tasks(path: Path) -> List[Dict[str, Any]]:
    tasks = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


def _load_completed_mr_task_ids(path: Path, *, live=False, models=None) -> set[str]:
    completed: set[str] = set()
    if not path.exists():
        return completed
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
            if live:
                if metadata.get("autogen_mode") != "live_autogen_agentchat" or metadata.get("image_sent") != "true":
                    continue
                if models and (metadata.get("coder_model"), metadata.get("visual_model")) != models:
                    continue
            elif metadata.get("autogen_mode") == "live_autogen_agentchat":
                continue
            mr_task_id = metadata.get("mr_task_id")
            status = str(metadata.get("status", "")).lower()
            returncode = metadata.get("returncode")
            if mr_task_id and status in {"", "completed"} and (returncode is None or str(returncode) == "0"):
                completed.add(str(mr_task_id))
    return completed


def _truncate(text: str, limit: int = 3500) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    return text[:head] + "\n... truncated ...\n" + text[-tail:]


def _parse_viewport(raw: str) -> tuple[int, int]:
    text = str(raw or "1024x768").lower().replace("px", "")
    if "x" not in text:
        return 1024, 768
    left, right = text.split("x", 1)
    try:
        return max(320, int(left.strip())), max(240, int(right.strip()))
    except ValueError:
        return 1024, 768


def _task_env(task: Dict[str, Any]) -> Dict[str, str]:
    env = task.get("env_overrides")
    if isinstance(env, dict):
        return {str(k): str(v) for k, v in env.items()}
    return {}


def _build_render_fixture(task: Dict[str, Any], run_dir: Path, viewport: str, start_dir: str, extra_tabs: int) -> Dict[str, str]:
    run_dir.mkdir(parents=True, exist_ok=True)
    prompt = str(task.get("prompt", ""))
    mr_type = str(task.get("mr_type", "mr0_identity"))
    escaped_prompt = html.escape(_truncate(prompt, 1800))
    html_path = run_dir / "render.html"
    dom_path = run_dir / "dom_snapshot.json"

    html_path.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>GraphMeta AutoGen Fixture</title>
  <style>
    body {{ margin: 0; font-family: Arial, sans-serif; background: #f6f7fb; color: #1b1f2a; }}
    main {{ max-width: 920px; margin: 32px auto; padding: 24px; background: white; border: 1px solid #d9deea; border-radius: 8px; }}
    h1 {{ font-size: 22px; margin: 0 0 12px; }}
    .meta {{ display: flex; gap: 12px; flex-wrap: wrap; color: #4b5565; font-size: 13px; }}
    pre {{ white-space: pre-wrap; overflow-wrap: anywhere; background: #f1f4f9; padding: 16px; border-radius: 6px; }}
    button {{ margin-top: 18px; padding: 10px 16px; border: 0; border-radius: 6px; background: #1769aa; color: white; }}
  </style>
</head>
<body>
  <main>
    <h1>AutoGen Visual QA Render Probe</h1>
    <div class="meta">
      <span>mr={html.escape(mr_type)}</span>
      <span>viewport={html.escape(viewport)}</span>
      <span>start_dir={html.escape(start_dir)}</span>
      <span>extra_tabs={extra_tabs}</span>
    </div>
    <pre>{escaped_prompt}</pre>
    <button>Submit visual diagnosis</button>
  </main>
</body>
</html>
""",
        encoding="utf-8",
    )
    dom_payload = {
        "title": "GraphMeta AutoGen Fixture",
        "mr_type": mr_type,
        "viewport": viewport,
        "start_dir": start_dir,
        "extra_tabs": extra_tabs,
        "elements": [
            {"role": "main", "text": "AutoGen Visual QA Render Probe"},
            {"role": "button", "text": "Submit visual diagnosis"},
        ],
    }
    dom_path.write_text(json.dumps(dom_payload, ensure_ascii=True, indent=2), encoding="utf-8")
    return {"html_path": str(html_path), "dom_path": str(dom_path)}


def _capture_screenshot(html_path: str, screenshot_path: Path, viewport: str) -> tuple[str, str]:
    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:
        return "", f"Playwright is not installed or unavailable: {exc}"

    width, height = _parse_viewport(viewport)
    try:
        screenshot_path.parent.mkdir(parents=True, exist_ok=True)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": width, "height": height})
            page.goto(Path(html_path).resolve().as_uri())
            page.screenshot(path=str(screenshot_path), full_page=True)
            browser.close()
        return str(screenshot_path), ""
    except Exception as exc:
        return "", f"Screenshot capture failed: {exc}"


def _fallback_dual_agent_events(task: Dict[str, Any], render: Dict[str, str], screenshot_path: str) -> Dict[str, Any]:
    prompt = str(task.get("prompt", ""))
    mr_type = str(task.get("mr_type", "mr0_identity"))
    coder = (
        "Coder Agent: inspect the issue text, propose a minimal patch strategy, "
        "and wait for concise Visual QA feedback before finalizing."
    )
    visual = (
        "Visual QA Agent: inspect the rendered browser state and report concise UI risks. "
        f"Screenshot={'available' if screenshot_path else 'not captured'}; DOM={render.get('dom_path', '')}."
    )
    final = (
        "Coder Agent: incorporate Visual QA feedback while preserving the original requirement. "
        f"MR context={mr_type}; prompt_digest={hashlib.sha1(prompt.encode('utf-8')).hexdigest()[:8]}."
    )
    return {
        "messages": [
            {"role": "coder", "content": coder},
            {"role": "visual_qa", "content": visual},
            {"role": "coder", "content": final},
        ],
        "summary": "\n".join([coder, visual, final]),
        "mode": "deterministic_fallback",
        "error": "",
    }


def _read_text(path: str, limit: int = 4000) -> str:
    if not path:
        return ""
    try:
        return _truncate(Path(path).read_text(encoding="utf-8", errors="replace"), limit)
    except OSError:
        return ""


async def _run_live_autogen(task: Dict[str, Any], config: Any, render: Dict[str, str], screenshot_path: str) -> Dict[str, Any]:
    from autogen_agentchat.agents import AssistantAgent
    from autogen_agentchat.messages import MultiModalMessage
    from autogen_core import Image
    from autogen_ext.models.openai import OpenAIChatCompletionClient

    if not screenshot_path or not Path(screenshot_path).is_file():
        raise ValueError("Live visual QA requires a captured image")
    screenshot = Image.from_file(Path(screenshot_path))
    client_kwargs: Dict[str, Any] = {
        "model": config.model,
        "api_key": config.api_key,
    }
    if config.base_url:
        client_kwargs["base_url"] = config.base_url
    if not _looks_like_builtin_openai_model(config.model):
        client_kwargs["model_info"] = _default_model_info(vision=False)
    coder_client = OpenAIChatCompletionClient(**client_kwargs)

    visual_kwargs = dict(client_kwargs)
    visual_kwargs.pop("model_info", None)
    visual_kwargs["model"] = config.visual_model
    if not _looks_like_builtin_openai_model(config.visual_model):
        visual_kwargs["model_info"] = _default_model_info(vision=True)
    visual_client = OpenAIChatCompletionClient(**visual_kwargs)

    coder = AssistantAgent(
        "coder_agent",
        model_client=coder_client,
        system_message=(
            "You are the Coder Agent. Modify code and reason over text only. "
            "Do not request or inspect images directly; consume Visual QA's concise text feedback."
        ),
    )
    visual = AssistantAgent(
        "visual_qa_agent",
        model_client=visual_client,
        system_message=(
            "You are the Visual QA Agent. Give short visual diagnostics from render metadata, "
            "screenshots, and DOM summaries. Do not write code."
        ),
    )

    prompt = _truncate(str(task.get("prompt", "")))
    visual_feedback = ""
    messages: List[Dict[str, str]] = []
    try:
        for round_idx in range(max(1, int(config.max_consecutive_auto_reply))):
            coder_task = (
                f"Round {round_idx + 1}. Issue:\n{prompt}\n\n"
                f"Previous Visual QA feedback:\n{visual_feedback or 'None'}\n\n"
                "Return a concise patch plan and any UI assumptions."
            )
            coder_result = await coder.run(task=coder_task)
            coder_text = _result_text(coder_result)
            messages.append({"role": "coder", "content": coder_text})

            visual_task = (
                "Review the Coder Agent output against this browser render metadata.\n"
                f"HTML: {render.get('html_path', '')}\nDOM: {render.get('dom_path', '')}\n"
                f"DOM snapshot JSON:\n{_read_text(render.get('dom_path', ''))}\n"
                "Inspect the attached screenshot.\n"
                f"Coder output:\n{_truncate(coder_text, 1500)}\n\n"
                "Return only a concise visual diagnosis."
            )
            visual_result = await visual.run(task=MultiModalMessage(content=[visual_task, screenshot], source="user"))
            visual_feedback = _result_text(visual_result)
            if not visual_feedback.strip() or not coder_text.strip():
                raise ValueError("Missing live response")
            messages.append({"role": "visual_qa", "content": visual_feedback})
        usage = [client.total_usage() for client in (coder_client, visual_client)]
        return {
            "messages": messages,
            "summary": "\n".join(f"{item['role']}: {item['content']}" for item in messages),
            "mode": "live_autogen_agentchat",
            "prompt_tokens": sum(item.prompt_tokens for item in usage),
            "completion_tokens": sum(item.completion_tokens for item in usage),
            "error": "",
        }
    finally:
        await coder_client.close()
        await visual_client.close()


def _result_text(result: Any) -> str:
    messages = getattr(result, "messages", None)
    if messages:
        content = getattr(messages[-1], "content", "")
        return str(content)
    return str(result)


def _looks_like_builtin_openai_model(model: str) -> bool:
    lowered = str(model).lower()
    prefixes = ("gpt-", "o1", "o3", "o4")
    return lowered.startswith(prefixes)


def _default_model_info(*, vision: bool) -> Dict[str, Any]:
    return {
        "vision": vision,
        "function_calling": True,
        "json_output": True,
        "family": "unknown",
        "structured_output": True,
    }


def _run_dual_agent(task: Dict[str, Any], config: Any, render: Dict[str, str], screenshot_path: str, live: bool) -> Dict[str, Any]:
    if not live:
        return _fallback_dual_agent_events(task, render, screenshot_path)
    # Failed live requests stay failed. Never synthesize a successful reply.
    return asyncio.run(_run_live_autogen(task, config, render, screenshot_path))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--mr-manifest", type=str, default=None)
    parser.add_argument("--source", action="store_true", help="Run source/baseline tasks instead of MR follow-up tasks.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--mr-types", type=str, default="")
    parser.add_argument("--task-ids", type=str, default="", help="Comma-separated source task IDs to run.")
    parser.add_argument("--rerun-existing", action="store_true")
    parser.add_argument("--live", action="store_true", help="Use installed AutoGen AgentChat packages and the configured LLM endpoint.")
    parser.add_argument("--dry-run", action="store_true", help="Force deterministic local trace generation.")
    parser.add_argument(
        "--capture-screenshot",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Capture fixture screenshots with Playwright when available.",
    )
    parser.add_argument("--max-rounds", type=int, default=0, help="Override autogen.max_consecutive_auto_reply for this run.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.max_rounds > 0:
        config.autogen.max_consecutive_auto_reply = args.max_rounds
    if args.live and args.dry_run:
        parser.error("Choose one of --live or --dry-run")
    config_live = str(config.autogen.mode).lower() in {"live", "autogen", "agentchat"}
    live = args.live or (config_live and not args.dry_run)
    if live and not args.capture_screenshot:
        parser.error("Live visual QA requires screenshot capture")
    if live and (not config.autogen.api_key or config.autogen.api_key.startswith("tp-")):
        parser.error("Supply a metered API credential for automated collection")
    output_dir = Path(config.data.traces_dir) / "autogen"
    output_dir.mkdir(parents=True, exist_ok=True)

    default_manifest_name = "source_task_manifest.jsonl" if args.source else "mr_task_manifest.jsonl"
    manifest = Path(args.mr_manifest) if args.mr_manifest else Path(config.project.output_dir) / default_manifest_name
    allowed_platforms = set(["autogen"] + list(config.autogen.task_platforms))
    tasks = [task for task in _load_mr_tasks(manifest) if task.get("platform") in allowed_platforms]
    if args.task_ids:
        allowed_task_ids = {item.strip() for item in args.task_ids.split(",") if item.strip()}
        tasks = [task for task in tasks if str(task.get("source_task_id") or task.get("task_id")) in allowed_task_ids]
    if args.mr_types:
        allowed_mr_types = {item.strip() for item in args.mr_types.split(",") if item.strip()}
        tasks = [task for task in tasks if str(task.get("mr_type")) in allowed_mr_types]

    out_path = output_dir / "autogen_traces.jsonl"
    if not args.rerun_existing:
        completed = _load_completed_mr_task_ids(out_path, live=live, models=(config.autogen.model, config.autogen.visual_model))
        before = len(tasks)
        tasks = [task for task in tasks if str(task.get("mr_task_id")) not in completed]
        skipped = before - len(tasks)
        if skipped:
            print(f"Skipped {skipped} existing completed AutoGen tasks.")
    if args.limit > 0:
        tasks = tasks[: args.limit]

    capture_screenshot = args.capture_screenshot
    workspace = Path(config.autogen.workspace_dir)
    traces: List[Trace] = []

    for task in tasks:
        started = time.time()
        env = _task_env(task)
        mr_type = str(task.get("mr_type", "mr0_identity"))
        viewport = env.get("viewport") or (config.autogen.shifted_viewport if mr_type == "mr7_viewport_reset" else config.autogen.viewport)
        start_dir = env.get("start_dir") or (config.autogen.start_dir if mr_type == "mr8_initial_state_shift" else ".")
        extra_tabs = int(env.get("extra_tabs") or (config.autogen.extra_tabs if mr_type == "mr8_initial_state_shift" else 0))
        run_id = str(task.get("mr_task_id", f"autogen-{int(started)}"))
        run_dir = workspace / run_id
        render = _build_render_fixture(task, run_dir, viewport, start_dir, extra_tabs)
        screenshot_path = ""
        screenshot_error = ""
        if capture_screenshot:
            screenshot_path, screenshot_error = _capture_screenshot(
                render["html_path"],
                run_dir / "screenshot.png",
                viewport,
            )

        dual_agent = _run_dual_agent(task, config.autogen, render, screenshot_path, live=live)
        ended = time.time()
        trace_id = f"autogen-{run_id}"
        messages = [TraceMessage(role="user", content=str(task.get("prompt", "")), timestamp=started)]
        for index, item in enumerate(dual_agent["messages"], start=1):
            messages.append(
                TraceMessage(
                    role=str(item.get("role", "assistant")),
                    content=str(item.get("content", "")),
                    timestamp=started + index,
                )
            )

        actions = [
            TraceAction(
                tool="autogen_dual_agent",
                args={
                    "coder_agent": config.autogen.model,
                    "visual_qa_agent": config.autogen.visual_model,
                    "max_consecutive_auto_reply": config.autogen.max_consecutive_auto_reply,
                    "mode": dual_agent["mode"],
                },
                timestamp=started,
            ),
            TraceAction(
                tool="browser_render",
                args={
                    "viewport": viewport,
                    "start_dir": start_dir,
                    "extra_tabs": extra_tabs,
                    "html_path": render["html_path"],
                    "screenshot_path": screenshot_path,
                },
                timestamp=started + 0.5,
            ),
        ]
        states = [
            TraceState(state_id="state-start", timestamp=started, stdout="AutoGen dual-agent run started."),
            TraceState(
                state_id="state-render",
                timestamp=started + 0.5,
                stdout=json.dumps(
                    {
                        "viewport": viewport,
                        "start_dir": start_dir,
                        "extra_tabs": extra_tabs,
                        "html_path": render["html_path"],
                        "screenshot_error": screenshot_error,
                    },
                    ensure_ascii=True,
                ),
                screenshot_path=screenshot_path or None,
                dom_path=render["dom_path"],
            ),
            TraceState(
                state_id="state-visual-diagnosis",
                timestamp=ended,
                stdout=dual_agent["summary"],
                screenshot_path=screenshot_path or None,
                dom_path=render["dom_path"],
            ),
        ]
        status = "completed"
        trace = Trace(
            trace_id=trace_id,
            platform="autogen",
            task_id=str(task.get("source_task_id", task.get("task_id", "unknown"))),
            messages=messages,
            actions=actions,
            states=states,
            metadata={
                "mr_type": str(task.get("mr_type", "mr0_identity")),
                "mr_task_id": run_id,
                "returncode": "0",
                "status": status,
                "autogen_repo": "https://github.com/microsoft/autogen",
                "autogen_mode": dual_agent["mode"],
                "image_sent": "true" if live else "false",
                "coder_model": config.autogen.model if live else "",
                "visual_model": config.autogen.visual_model if live else "",
                "prompt_tokens": str(dual_agent.get("prompt_tokens", "")),
                "completion_tokens": str(dual_agent.get("completion_tokens", "")),
                "render_source": "fixture",
                "live_requested": str(live),
                "live_error": dual_agent.get("error", ""),
                "screenshot_error": screenshot_error,
                "viewport": viewport,
                "start_dir": start_dir,
                "extra_tabs": str(extra_tabs),
            },
        )
        append_trace_jsonl(out_path, trace)
        traces.append(trace)

    print(f"Wrote {len(traces)} AutoGen traces to {out_path}.")


if __name__ == "__main__":
    main()
