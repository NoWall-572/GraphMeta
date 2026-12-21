"""Run MetaGPT on MR tasks and emit real traces (JSONL)."""

from __future__ import annotations

import argparse
import json
import time
import os
import re
import sys
import shlex
import shutil
from pathlib import Path
from typing import Dict, List, Any, Tuple

import subprocess
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graphmeta import load_config
from graphmeta.schema import Trace, TraceAction, TraceMessage, TraceState
from graphmeta.io.trace_io import append_trace_jsonl


MIN_METAGPT_ARTIFACTS = 1


def _load_mr_tasks(path: Path) -> List[Dict]:
    tasks = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            tasks.append(json.loads(line))
    return tasks


def _load_completed_mr_task_ids(path: Path) -> set[str]:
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
            mr_task_id = metadata.get("mr_task_id")
            if not mr_task_id:
                continue
            status = str(metadata.get("status", "")).lower()
            returncode = metadata.get("returncode")
            try:
                artifact_count = int(metadata.get("artifact_count", MIN_METAGPT_ARTIFACTS))
            except (TypeError, ValueError):
                artifact_count = 0
            if (
                status in {"", "completed"}
                and (returncode is None or str(returncode) == "0")
                and artifact_count >= MIN_METAGPT_ARTIFACTS
            ):
                completed.add(str(mr_task_id))
    return completed


def _load_attempted_mr_task_ids(path: Path) -> set[str]:
    attempted: set[str] = set()
    if not path.exists():
        return attempted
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
            mr_task_id = metadata.get("mr_task_id")
            if mr_task_id:
                attempted.add(str(mr_task_id))
    return attempted


def _latest_metagpt_log(workdir: Path) -> str | None:
    logs_dir = workdir / "logs"
    if not logs_dir.exists():
        return None
    logs = sorted(logs_dir.glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True)
    return str(logs[0]) if logs else None


def _read_log_lines(log_path: str | None, since: float | None = None, until: float | None = None) -> List[str]:
    if not log_path:
        return []
    path = Path(log_path)
    if not path.exists():
        return []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if since is None and until is None:
        return lines

    selected: List[str] = []
    include_current_record = False
    # Log timestamps have millisecond resolution. Never pull in a preceding run.
    cutoff = int(since * 1000) / 1000 if since is not None else float("-inf")
    end = until if until is not None else float("inf")
    for line in lines:
        line_ts = _log_line_timestamp(line)
        if line_ts is not None:
            include_current_record = cutoff <= line_ts <= end
        if include_current_record:
            selected.append(line)
    return selected


_LOG_LINE_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2} [\d:.]+) \| (?P<level>[A-Z]+)\s+\| (?P<source>[^:]+):(?P<func>[^:]+):(?P<line>\d+) - (?P<message>.*)$"
)


def _log_line_timestamp(line: str) -> float | None:
    match = _LOG_LINE_RE.match(line)
    if not match:
        return None
    try:
        return datetime.strptime(match.group("ts"), "%Y-%m-%d %H:%M:%S.%f").timestamp()
    except ValueError:
        return None


def _parse_log_event(line: str) -> Dict[str, Any] | None:
    match = _LOG_LINE_RE.match(line)
    if not match:
        return None
    return {
        "timestamp": match.group("ts"),
        "level": match.group("level"),
        "source": match.group("source"),
        "function": match.group("func"),
        "line": int(match.group("line")),
        "message": match.group("message"),
        "kind": _classify_log_message(match.group("message")),
    }


def _classify_log_message(message: str) -> str:
    lowered = message.lower()
    if "save to:" in lowered:
        return "artifact_save"
    if "to do " in lowered:
        return "role_action"
    if "publish_message:" in lowered:
        return "message_publish"
    if "retryerror" in lowered or "finished call to" in lowered:
        return "llm_retry"
    if "traceback" in lowered or "exception" in lowered or "error" in lowered:
        return "error"
    return "log"


def _build_event_records(lines: List[str], max_events: int = 40) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    for line in lines:
        parsed = _parse_log_event(line)
        if parsed is not None:
            events.append(parsed)

    if not events:
        return []

    if len(events) <= max_events:
        return events

    head_count = max_events // 2
    tail_count = max_events - head_count
    return events[:head_count] + [
        {
            "timestamp": None,
            "level": "INFO",
            "source": "graphmeta",
            "function": "trace",
            "line": 0,
            "message": "... event stream truncated ...",
            "kind": "truncated",
        }
    ] + events[-tail_count:]


def _select_log_excerpt(lines: List[str], max_lines: int = 60) -> List[str]:
    if not lines:
        return []

    interesting_patterns = [
        r"\bINFO\b",
        r"\bERROR\b",
        r"\bWARNING\b",
        r"to do ",
        r"save to:",
        r"publish_message:",
        r"Finished call to",
        r"Traceback",
        r"Exception",
        r"RetryError",
    ]
    matched: List[str] = []
    for line in lines:
        if any(re.search(pattern, line) for pattern in interesting_patterns):
            matched.append(line)

    if matched:
        if len(matched) <= max_lines:
            return matched
        head_count = max_lines // 2
        tail_count = max_lines - head_count
        return matched[:head_count] + ["... log excerpt truncated ..."] + matched[-tail_count:]

    if len(lines) <= max_lines:
        return lines

    head_count = max_lines // 2
    tail_count = max_lines - head_count
    return lines[:head_count] + ["... log excerpt truncated ..."] + lines[-tail_count:]


def _collect_workspace_artifacts(log_lines: List[str], workspace_root: Path, *, since: float | None = None) -> List[Dict[str, Any]]:
    artifacts: List[Dict[str, Any]] = []
    root = workspace_root.resolve()
    save_pattern = re.compile(r"save to:\s*(.+)$")
    seen: set[str] = set()

    for line in log_lines:
        match = save_pattern.search(line)
        if not match:
            continue
        raw_path = match.group(1).strip().strip('"')
        candidate = Path(raw_path)
        path = (candidate if candidate.is_absolute() else root / candidate).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            continue
        if since is not None and path.stat().st_mtime < int(since * 1000) / 1000:
            continue
        normalized = str(path)
        if normalized in seen:
            continue
        seen.add(normalized)

        preview = ""
        exists = path.exists()
        if exists and path.is_file():
            preview_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            if len(preview_lines) > 40:
                preview = "\n".join(preview_lines[:20] + ["... artifact truncated ..."] + preview_lines[-10:])
            else:
                preview = "\n".join(preview_lines)

        artifacts.append(
            {
                "path": str(path),
                "exists": exists,
                "is_relative_to_workspace": True,
                "size": str(path.stat().st_size) if exists and path.is_file() else "0",
                "preview": preview,
            }
        )

    return artifacts


def _resolve_metagpt_command(cli_path: str) -> Tuple[List[str], str, bool]:
    override = os.getenv("METAGPT_CLI_PATH")
    raw = override or (cli_path.strip() if cli_path else "") or "metagpt"
    parts = shlex.split(raw, posix=False)

    if len(parts) > 1:
        return parts, raw, True

    candidate = parts[0]
    candidate_path = Path(candidate)
    if candidate_path.exists():
        return [str(candidate_path.resolve())], str(candidate_path.resolve()), True

    found = shutil.which(candidate)
    if found:
        return [found], found, True

    for scripts_dir in [
        PROJECT_ROOT / ".conda" / "Scripts",
        PROJECT_ROOT / ".venv" / "Scripts",
        PROJECT_ROOT / ".conda_metagpt" / "Scripts",
    ]:
        for suffix in (".exe", ".cmd", ""):
            local_candidate = scripts_dir / f"{candidate}{suffix}"
            if local_candidate.exists():
                return [str(local_candidate.resolve())], str(local_candidate.resolve()), True

    env_python = os.getenv("METAGPT_PYTHON")
    if env_python:
        return [env_python, "-m", "metagpt"], "METAGPT_PYTHON -m metagpt", True

    return [candidate], raw, False


def _terminate_process_tree(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            capture_output=True,
            text=True,
        )
    else:
        process.kill()


def _run_metagpt(
    base_cmd: List[str],
    prompt: str,
    workdir: Path,
    config_path: str,
    timeout_seconds: int,
    extra_args: List[str] | None = None,
) -> Dict:
    cmd = list(base_cmd)
    if extra_args:
        cmd.extend(str(item) for item in extra_args)
    cmd.append(prompt)
    env = None
    if config_path:
        env = os.environ.copy()
        env["METAGPT_CONFIG_PATH"] = config_path
    else:
        env = os.environ.copy()
    env["METAGPT_PROJECT_ROOT"] = str(workdir.resolve())

    started = time.time()
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    process = subprocess.Popen(
        cmd,
        cwd=str(workdir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        env=env,
        text=True,
        creationflags=creationflags,
    )
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds if timeout_seconds > 0 else None)
    except subprocess.TimeoutExpired:
        timed_out = True
        _terminate_process_tree(process)
        stdout, stderr = process.communicate()
    ended = time.time()
    return {
        "stdout": stdout,
        "stderr": stderr,
        "returncode": 124 if timed_out else process.returncode,
        "status": "timeout" if timed_out else ("completed" if process.returncode == 0 else "failed"),
        "started": started,
        "ended": ended,
        "cmd": " ".join(cmd),
        "log_path": _latest_metagpt_log(workdir),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--mr-manifest", type=str, default=None)
    parser.add_argument("--source", action="store_true", help="Run source/baseline tasks instead of MR follow-up tasks.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--task-ids",
        type=str,
        default="",
        help="Comma-separated source task IDs to run, e.g. django__django-10880,django__django-10914.",
    )
    parser.add_argument("--mr-types", type=str, default="", help="Comma-separated MR types to run, e.g. mr1_noise,mr2_constraints.")
    parser.add_argument("--rerun-existing", action="store_true", help="Run tasks even when a completed trace already exists.")
    parser.add_argument("--skip-attempted", action="store_true", help="Skip tasks that already have any trace, including failed/timeouts.")
    parser.add_argument("--per-task-timeout", type=int, default=300, help="Seconds before a MetaGPT task is killed and recorded as timeout.")
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = Path(config.data.traces_dir) / "metagpt"
    output_dir.mkdir(parents=True, exist_ok=True)

    default_manifest_name = "source_task_manifest.jsonl" if args.source else "mr_task_manifest.jsonl"
    mr_manifest = Path(args.mr_manifest) if args.mr_manifest else Path(config.project.output_dir) / default_manifest_name
    allowed_platforms = set(["metagpt"] + list(config.metagpt.task_platforms))
    tasks = [t for t in _load_mr_tasks(mr_manifest) if t.get("platform") in allowed_platforms]
    if args.task_ids:
        allowed_task_ids = {item.strip() for item in args.task_ids.split(",") if item.strip()}
        tasks = [
            task
            for task in tasks
            if str(task.get("source_task_id") or task.get("task_id")) in allowed_task_ids
        ]
    if args.mr_types:
        allowed_mr_types = {item.strip() for item in args.mr_types.split(",") if item.strip()}
        tasks = [task for task in tasks if str(task.get("mr_type")) in allowed_mr_types]
    out_path = output_dir / "metagpt_traces.jsonl"
    if not args.rerun_existing:
        completed_mr_task_ids = _load_attempted_mr_task_ids(out_path) if args.skip_attempted else _load_completed_mr_task_ids(out_path)
        before_count = len(tasks)
        tasks = [task for task in tasks if str(task.get("mr_task_id")) not in completed_mr_task_ids]
        skipped_count = before_count - len(tasks)
        if skipped_count:
            skipped_label = "attempted" if args.skip_attempted else "completed"
            print(f"Skipped {skipped_count} existing {skipped_label} MetaGPT tasks.")
    if args.limit > 0:
        tasks = tasks[: args.limit]

    workdir = Path(config.metagpt.workspace_dir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    cli_cmd, cli_desc, cli_available = _resolve_metagpt_command(config.metagpt.cli_path)
    if not cli_available:
        raise RuntimeError(
            "MetaGPT CLI entrypoint was not found. Set metagpt.cli_path, METAGPT_CLI_PATH, "
            "or METAGPT_PYTHON, or install MetaGPT into .conda/.venv."
        )

    traces: List[Trace] = []
    for task in tasks:
        prompt = task["prompt"]
        result = _run_metagpt(
            cli_cmd,
            prompt,
            workdir,
            config.metagpt.config_path,
            args.per_task_timeout,
            config.metagpt.extra_args,
        )
        trace_id = f"metagpt-{task['mr_task_id']}"
        messages = [TraceMessage(role="user", content=prompt, timestamp=result["started"])]
        actions = [
            TraceAction(
                tool="metagpt_cli",
                args={"cmd": result["cmd"]},
                timestamp=result["started"],
            )
        ]
        log_lines = _read_log_lines(result.get("log_path"), since=result["started"], until=result["ended"])
        event_records = _build_event_records(log_lines)
        log_excerpt = _select_log_excerpt(log_lines)
        log_artifacts = _collect_workspace_artifacts(log_lines, workdir, since=result["started"])
        event_text = json.dumps(event_records, ensure_ascii=True, indent=2) if event_records else ""
        artifact_text = json.dumps(log_artifacts, ensure_ascii=True, indent=2) if log_artifacts else ""
        states = [
            TraceState(
                state_id="state-start",
                timestamp=result["started"],
                stdout="MetaGPT run started",
            ),
            TraceState(
                state_id="state-events",
                timestamp=result["ended"],
                stdout=event_text if event_text else "No structured log events parsed.",
            ),
            TraceState(
                state_id="state-artifacts",
                timestamp=result["ended"],
                stdout=artifact_text if artifact_text else "No workspace artifacts captured.",
            ),
            TraceState(
                state_id="state-log-excerpt",
                timestamp=result["ended"],
                stdout="\n".join(log_excerpt) if log_excerpt else (result["stdout"] or result["stderr"]),
            ),
            TraceState(
                state_id="state-0",
                timestamp=result["ended"],
                stdout=result["stdout"] or result["stderr"],
            )
        ]
        trace = Trace(
            trace_id=trace_id,
            platform="metagpt",
            task_id=task["source_task_id"],
            messages=messages,
            actions=actions,
            states=states,
            metadata={
                "mr_type": task["mr_type"],
                "mr_task_id": task["mr_task_id"],
                "returncode": str(result["returncode"]),
                "status": result["status"],
                "log_path": result.get("log_path") or "",
                "log_line_count": str(len(log_lines)),
                "event_count": str(len(event_records)),
                "artifact_count": str(len(log_artifacts)),
                "cli_cmd": " ".join(cli_cmd),
                "cli_desc": cli_desc,
                "extra_args": json.dumps(config.metagpt.extra_args, ensure_ascii=True),
                "events_json": event_text,
                "artifacts_json": artifact_text,
            },
        )
        append_trace_jsonl(out_path, trace)
        traces.append(trace)

    print(f"Wrote {len(traces)} MetaGPT traces to {out_path}.")


if __name__ == "__main__":
    main()
