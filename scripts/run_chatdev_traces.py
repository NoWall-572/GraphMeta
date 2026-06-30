"""Run ChatDev on MR tasks and emit real traces (JSONL)."""

from __future__ import annotations

import argparse
import json
import os
import time
import sys
import shlex
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import subprocess

# Ensure graphmeta can be imported from src/ when the package is not installed.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graphmeta import load_config
from graphmeta.schema import Trace, TraceAction, TraceMessage, TraceState
from graphmeta.io.chatdev_warehouse import find_chatdev_warehouse_since, trace_from_chatdev_warehouse
from graphmeta.io.trace_io import append_trace_jsonl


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
            if status in {"", "completed"} and (returncode is None or str(returncode) == "0"):
                completed.add(str(mr_task_id))
    return completed


def _run_chatdev_cli(
    base_cmd: List[str],
    prompt: str,
    workdir: Path,
    config_path: str,
    extra_args: List[str],
) -> Dict:
    cmd = list(base_cmd)
    cmd.extend(extra_args)
    cmd.append(prompt)

    env = None
    if config_path:
        env = os.environ.copy()
        env["CHATDEV_CONFIG_PATH"] = config_path

    started = time.time()
    result = subprocess.run(
        cmd,
        cwd=str(workdir),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    ended = time.time()
    return {
        "stdout": result.stdout,
        "stderr": result.stderr,
        "returncode": result.returncode,
        "started": started,
        "ended": ended,
        "cmd": " ".join(cmd),
    }


def _run_chatdev_sdk(
    prompt: str,
    yaml_file: str,
    variables: Dict,
    attachments: List[str],
) -> Dict:
    # Try multiple SDK entrypoints for compatibility across installs
    run_workflow = None
    sdk_impl = None
    try:
        from runtime.sdk import run_workflow as _rw
        run_workflow = _rw
        sdk_impl = "runtime.sdk"
    except Exception:
        try:
            from chatdev.sdk import run_workflow as _rw
            run_workflow = _rw
            sdk_impl = "chatdev.sdk"
        except Exception:
            try:
                # Some installs expose a top-level run_workflow
                from chatdev import run_workflow as _rw
                run_workflow = _rw
                sdk_impl = "chatdev.run_workflow"
            except Exception:
                raise RuntimeError("ChatDev SDK not available. Install ChatDev and its runtime.")

    started = time.time()
    result = run_workflow(
        yaml_file=yaml_file,
        task_prompt=prompt,
        attachments=attachments,
        variables=variables,
    )
    ended = time.time()
    output_text = ""
    if getattr(result, "final_message", None) is not None:
        output_text = result.final_message.text_content()

    return {
        "stdout": output_text,
        "stderr": "",
        "returncode": 0,
        "started": started,
        "ended": ended,
        "cmd": "sdk",
        "sdk_impl": sdk_impl,
    }


def _sdk_available() -> tuple[bool, str | None]:
    """Return (available, impl_name) if any supported SDK entrypoint exists."""
    try:
        from runtime.sdk import run_workflow  # noqa: F401
        return True, "runtime.sdk"
    except Exception:
        pass
    try:
        from chatdev.sdk import run_workflow  # type: ignore
        return True, "chatdev.sdk"
    except Exception:
        pass
    try:
        from chatdev import run_workflow  # type: ignore
        return True, "chatdev.run_workflow"
    except Exception:
        return False, None


def _resolve_cli_command(cli_path: str, repo_path: Path | None) -> Tuple[List[str], str, bool]:
    override = os.getenv("CHATDEV_CLI_PATH")
    raw = override or (cli_path.strip() if cli_path else "")
    if not raw:
        raw = "chatdev"

    parts = shlex.split(raw, posix=False)
    if len(parts) > 1:
        return parts, raw, True

    candidate = parts[0]
    if Path(candidate).exists():
        return [str(Path(candidate))], candidate, True

    found = shutil.which(candidate)
    if found:
        return [found], candidate, True

    env_python = os.getenv("CHATDEV_PYTHON")
    if env_python:
        return [env_python, "-m", "chatdev"], "CHATDEV_PYTHON -m chatdev", True

    env_use_uv = os.getenv("CHATDEV_USE_UV") == "1"
    if env_use_uv and shutil.which("uv"):
        return ["uv", "run", "chatdev"], "uv run chatdev", True

    if repo_path and (repo_path / "runtime").exists():
        return [sys.executable, "-m", "chatdev"], f"{sys.executable} -m chatdev", True

    return [candidate], candidate, False


def _detect_chatdev_mode(mode: str, yaml_file: str) -> str:
    if mode in {"cli", "sdk"}:
        return mode

    yaml_path = Path(yaml_file)
    sdk_ok, _ = _sdk_available()
    if sdk_ok and yaml_path.exists():
        return "sdk"

    return "cli"


def _candidate_warehouse_roots(raw_root: str, workdir: Path) -> List[Path]:
    root = Path(raw_root or "data/runs/chatdev_warehouse")
    if root.is_absolute():
        return [root]

    candidates: List[Path] = []
    for base in (Path.cwd(), PROJECT_ROOT, workdir):
        candidate = (base / root).resolve()
        if candidate not in candidates:
            candidates.append(candidate)
    legacy_root = (PROJECT_ROOT / "WareHouse").resolve()
    if legacy_root not in candidates:
        candidates.append(legacy_root)
    return candidates


def _find_warehouse_run(raw_root: str, workdir: Path, started_at: float, prefix: str) -> Path | None:
    for root in _candidate_warehouse_roots(raw_root, workdir):
        found = find_chatdev_warehouse_since(root, started_at, prefix=prefix)
        if found is not None:
            return found
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--mr-manifest", type=str, default=None)
    parser.add_argument("--source", action="store_true", help="Run source/baseline tasks instead of MR follow-up tasks.")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--mr-types", type=str, default="", help="Comma-separated MR types to run, e.g. mr1_noise,mr2_constraints.")
    parser.add_argument("--warehouse-root", type=str, default="data/runs/chatdev_warehouse")
    parser.add_argument("--warehouse-prefix", type=str, default="sdk_ChatDev")
    parser.add_argument("--no-warehouse-import", action="store_true")
    parser.add_argument("--max-warehouse-text-chars", type=int, default=12000)
    parser.add_argument("--max-warehouse-state-chars", type=int, default=6000)
    parser.add_argument("--rerun-existing", action="store_true", help="Run tasks even when a completed trace already exists.")
    args = parser.parse_args()

    config = load_config(args.config)
    if config.chatdev.repo_path:
        repo_path = Path(config.chatdev.repo_path).resolve()
        if str(repo_path) not in sys.path:
            sys.path.insert(0, str(repo_path))
    else:
        repo_path = None
    output_dir = Path(config.data.traces_dir) / "chatdev"
    output_dir.mkdir(parents=True, exist_ok=True)

    default_manifest_name = "source_task_manifest.jsonl" if args.source else "mr_task_manifest.jsonl"
    mr_manifest = Path(args.mr_manifest) if args.mr_manifest else Path(config.project.output_dir) / default_manifest_name
    allowed_platforms = set(["chatdev"] + list(config.chatdev.task_platforms))
    tasks = [t for t in _load_mr_tasks(mr_manifest) if t.get("platform") in allowed_platforms]
    if args.mr_types:
        allowed_mr_types = {item.strip() for item in args.mr_types.split(",") if item.strip()}
        tasks = [task for task in tasks if str(task.get("mr_type")) in allowed_mr_types]
    out_path = output_dir / "chatdev_traces.jsonl"
    if not args.rerun_existing:
        completed_mr_task_ids = _load_completed_mr_task_ids(out_path)
        before_count = len(tasks)
        tasks = [task for task in tasks if str(task.get("mr_task_id")) not in completed_mr_task_ids]
        skipped_count = before_count - len(tasks)
        if skipped_count:
            print(f"Skipped {skipped_count} existing completed ChatDev tasks.")
    if args.limit > 0:
        tasks = tasks[: args.limit]

    workdir = Path(config.chatdev.workspace_dir)
    workdir.mkdir(parents=True, exist_ok=True)

    cli_cmd, cli_desc, cli_available = _resolve_cli_command(config.chatdev.cli_path, repo_path)
    sdk_available, sdk_impl = _sdk_available()
    if not sdk_available and not cli_available:
        raise RuntimeError(
            "ChatDev SDK is unavailable and no CLI entrypoint was found. "
            "Set chatdev.cli_path, or CHATDEV_CLI_PATH, or CHATDEV_PYTHON, or enable uv via CHATDEV_USE_UV=1."
        )

    traces: List[Trace] = []
    warehouse_trace_count = 0
    for task in tasks:
        prompt = task["prompt"]
        mode = _detect_chatdev_mode(config.chatdev.mode, config.chatdev.yaml_file)
        variables = dict(config.chatdev.variables)
        if config.chatdev.skip_tests:
            variables.setdefault("TEST_PHASE_MAX_ITERS", 0)
            variables.setdefault("TEST_MOD_MAX_ITERS", 0)

        trace_id = f"chatdev-{task['mr_task_id']}"
        started_ts = time.time()
        start_messages = [TraceMessage(role="user", content=prompt, timestamp=started_ts)]
        start_actions = [
            TraceAction(
                tool="chatdev_sdk" if mode == "sdk" else "chatdev_cli",
                args={"cmd": "sdk" if mode == "sdk" else "cli"},
                timestamp=started_ts,
            )
        ]

        started_trace = Trace(
            trace_id=trace_id,
            platform="chatdev",
            task_id=task["source_task_id"],
            messages=start_messages,
            actions=start_actions,
            states=[TraceState(state_id="state-start", timestamp=started_ts, stdout="started")],
            metadata={
                "mr_type": task["mr_type"],
                "mr_task_id": task["mr_task_id"],
                "status": "started",
                "chatdev_mode": mode,
                "sdk_available": str(sdk_available),
                "sdk_impl": sdk_impl,
                "cli_available": str(cli_available),
                "cli_cmd": " ".join(cli_cmd),
                "cli_desc": cli_desc,
            },
        )
        append_trace_jsonl(out_path, started_trace)

        fallback_used = False
        try:
            if mode == "sdk":
                try:
                    result = _run_chatdev_sdk(
                        prompt,
                        config.chatdev.yaml_file,
                        variables,
                        list(config.chatdev.attachments),
                    )
                except Exception as sdk_exc:
                    import traceback
                    sdk_tb = traceback.format_exc()
                    fallback_used = True
                    try:
                        result = _run_chatdev_cli(
                            cli_cmd,
                            prompt,
                            workdir,
                            config.chatdev.config_path,
                            list(config.chatdev.extra_args),
                        )
                        result["stderr"] = (result.get("stderr") or "") + f"\nSDK fallback error: {sdk_exc}\n{sdk_tb}"
                    except Exception as cli_exc:
                        cli_tb = traceback.format_exc()
                        result = {
                            "stdout": "",
                            "stderr": f"CLI invocation failed: {cli_exc}\n{cli_tb}",
                            "returncode": 1,
                            "started": time.time(),
                            "ended": time.time(),
                            "cmd": "cli",
                        }
            else:
                result = _run_chatdev_cli(
                    cli_cmd,
                    prompt,
                    workdir,
                    config.chatdev.config_path,
                    list(config.chatdev.extra_args),
                )
            status = "completed" if str(result.get("returncode", "1")) == "0" else "failed"
            error_text = None if status == "completed" else result.get("stderr")
        except Exception as exc:
            import traceback
            tb = traceback.format_exc()
            result = {
                "stdout": "",
                "stderr": f"Unhandled error: {exc}\n{tb}",
                "returncode": 1,
                "started": time.time(),
                "ended": time.time(),
                "cmd": "sdk" if mode == "sdk" else "cli",
            }
            status = "failed"
            error_text = str(exc)

        warehouse_dir = None
        warehouse_trace = None
        warehouse_import_error = None
        if not args.no_warehouse_import:
            warehouse_dir = _find_warehouse_run(args.warehouse_root, workdir, started_ts, args.warehouse_prefix)
            if warehouse_dir is not None:
                try:
                    warehouse_trace = trace_from_chatdev_warehouse(
                        warehouse_dir,
                        task_id=task["source_task_id"],
                        mr_type=task["mr_type"],
                        mr_task_id=task["mr_task_id"],
                        trace_id=f"{trace_id}-warehouse",
                        max_text_chars=args.max_warehouse_text_chars,
                        max_state_chars=args.max_warehouse_state_chars,
                    )
                    detected_status = str(warehouse_trace.metadata.get("status", "completed"))
                    detected_returncode = str(warehouse_trace.metadata.get("returncode", "0"))
                    final_status = "failed" if status != "completed" or detected_returncode != "0" else detected_status
                    final_returncode = "0" if final_status == "completed" else "1"
                    warehouse_trace.metadata.update(
                        {
                            "status": final_status,
                            "returncode": final_returncode,
                            "runner_status": status,
                            "runner_returncode": str(result["returncode"]),
                            "chatdev_mode": mode,
                            "sdk_available": str(sdk_available),
                            "sdk_impl": sdk_impl,
                            "cli_available": str(cli_available),
                            "cli_cmd": " ".join(cli_cmd),
                            "cli_desc": cli_desc,
                            "fallback_used": str(fallback_used),
                            "auto_imported_warehouse": "true",
                        }
                    )
                except Exception as warehouse_exc:
                    warehouse_import_error = str(warehouse_exc)

        messages = [TraceMessage(role="user", content=prompt, timestamp=result["started"])]
        actions = [
            TraceAction(
                tool="chatdev_sdk" if mode == "sdk" else "chatdev_cli",
                args={"cmd": result["cmd"]},
                timestamp=result["started"],
            )
        ]
        states = [
            TraceState(
                state_id="state-0",
                timestamp=result["ended"],
                stdout=result["stdout"] or result["stderr"],
            )
        ]
        trace = Trace(
            trace_id=trace_id,
            platform="chatdev",
            task_id=task["source_task_id"],
            messages=messages,
            actions=actions,
            states=states,
            metadata={
                "mr_type": task["mr_type"],
                "mr_task_id": task["mr_task_id"],
                "returncode": str(result["returncode"]),
                "chatdev_mode": mode,
                "status": status,
                "error": error_text,
                "sdk_available": str(sdk_available),
                "sdk_impl": sdk_impl,
                "cli_available": str(cli_available),
                "cli_cmd": " ".join(cli_cmd),
                "cli_desc": cli_desc,
                "fallback_used": str(fallback_used),
                "warehouse_dir": str(warehouse_dir) if warehouse_dir is not None else "",
                "warehouse_import_error": warehouse_import_error,
            },
        )
        append_trace_jsonl(out_path, trace)
        traces.append(trace)
        if warehouse_trace is not None:
            append_trace_jsonl(out_path, warehouse_trace)
            warehouse_trace_count += 1

    print(f"Wrote {len(traces)} ChatDev traces to {out_path}.")
    if not args.no_warehouse_import:
        print(f"Imported {warehouse_trace_count} ChatDev Warehouse traces.")


if __name__ == "__main__":
    main()
