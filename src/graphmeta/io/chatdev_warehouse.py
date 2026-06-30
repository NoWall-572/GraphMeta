"""Import ChatDev SDK Warehouse artifacts into GraphMeta traces."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import yaml

from ..schema import Trace, TraceAction, TraceMessage, TraceState


def _to_timestamp(value: Any, fallback: float) -> float:
    if value is None:
        return fallback
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if not text:
        return fallback
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return fallback


def _truncate(value: Any, max_chars: int) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=True, default=str)
    if len(text) <= max_chars:
        return text
    return text[: max_chars // 2] + "\n... truncated ...\n" + text[-max_chars // 2 :]


def _json_summary(value: Any, max_chars: int) -> str:
    return _truncate(json.dumps(value, ensure_ascii=True, default=str, indent=2), max_chars)


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8", errors="replace"))


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8", errors="replace")) or {}


def _first_string(mapping: Dict[str, Any], keys: Iterable[str], default: str) -> str:
    for key in keys:
        value = mapping.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return default


def find_latest_chatdev_warehouse(warehouse_root: str | Path, prefix: str = "sdk_ChatDev") -> Optional[Path]:
    """Return the newest ChatDev SDK Warehouse run directory."""
    root = Path(warehouse_root)
    if not root.exists():
        return None
    candidates = [
        path
        for path in root.iterdir()
        if path.is_dir() and path.name.startswith(prefix) and (path / "execution_logs.json").exists()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def find_chatdev_warehouse_since(
    warehouse_root: str | Path,
    started_at: float,
    prefix: str = "sdk_ChatDev",
    tolerance_seconds: float = 5.0,
) -> Optional[Path]:
    """Return the newest Warehouse run directory modified after this run started."""
    root = Path(warehouse_root)
    if not root.exists():
        return None
    threshold = float(started_at) - tolerance_seconds
    candidates: List[Path] = []
    for path in root.iterdir():
        if not path.is_dir() or not path.name.startswith(prefix):
            continue
        if not (path / "execution_logs.json").exists():
            continue
        try:
            if path.stat().st_mtime >= threshold:
                candidates.append(path)
        except OSError:
            continue
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _messages_from_node_outputs(
    node_outputs: Dict[str, Any],
    start_ts: float,
    max_text_chars: int,
) -> List[TraceMessage]:
    messages: List[TraceMessage] = []
    offset = 0
    for node_key, node_payload in node_outputs.items():
        if not isinstance(node_payload, dict):
            continue
        node_id = str(node_payload.get("node_id") or node_key)
        for result in node_payload.get("results") or []:
            if not isinstance(result, dict):
                continue
            payload = result.get("payload") or {}
            if not isinstance(payload, dict):
                continue
            content = payload.get("content")
            if content is None or str(content).strip() == "":
                continue
            meta = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
            role = str(meta.get("source") or payload.get("role") or node_id)
            messages.append(
                TraceMessage(
                    role=role,
                    content=_truncate(content, max_text_chars),
                    timestamp=start_ts + offset * 1e-3,
                )
            )
            offset += 1
    return messages


def trace_from_chatdev_warehouse(
    run_dir: str | Path,
    *,
    task_id: str,
    mr_type: str = "mr0_identity",
    mr_task_id: str | None = None,
    trace_id: str | None = None,
    max_text_chars: int = 12000,
    max_state_chars: int = 6000,
) -> Trace:
    """Build a GraphMeta Trace from one ChatDev SDK Warehouse run."""
    run_path = Path(run_dir)
    execution = _load_json(run_path / "execution_logs.json")
    node_outputs = _load_yaml(run_path / "node_outputs.yaml")
    summary = _load_yaml(run_path / "workflow_summary.yaml")

    workflow_id = str(execution.get("workflow_id") or summary.get("project") or run_path.name)
    logs = execution.get("logs") if isinstance(execution.get("logs"), list) else []
    start_ts = _to_timestamp(execution.get("start_time"), run_path.stat().st_mtime)

    messages = _messages_from_node_outputs(node_outputs, start_ts, max_text_chars)
    actions: List[TraceAction] = []
    states: List[TraceState] = []

    status = "unknown"
    error_count = 0
    exception_count = 0
    for idx, event in enumerate(logs):
        if not isinstance(event, dict):
            continue
        event_type = str(event.get("event_type") or "LOG")
        details = event.get("details") if isinstance(event.get("details"), dict) else {}
        node_id = str(event.get("node_id") or "")
        timestamp = _to_timestamp(event.get("timestamp"), start_ts + idx * 1e-3)
        message = str(event.get("message") or "")

        if event_type == "WORKFLOW_END":
            status = "completed"
        level = str(event.get("level") or "").upper()
        if level == "ERROR":
            error_count += 1
        if details.get("exception"):
            exception_count += 1

        if event_type in {"TOOL_CALL", "MODEL_CALL", "EDGE_PROCESS"}:
            tool = _first_string(
                details,
                ("tool", "tool_name", "function", "name", "model", "provider"),
                event_type.lower(),
            )
            actions.append(
                TraceAction(
                    tool=tool,
                    args={
                        "event_type": event_type,
                        "node_id": node_id,
                        "message": message,
                        "details": details,
                    },
                    timestamp=timestamp,
                )
            )

        if event_type in {"WORKFLOW_START", "WORKFLOW_END", "NODE_START", "NODE_END"}:
            states.append(
                TraceState(
                    state_id=f"{idx}-{event_type.lower()}-{node_id or workflow_id}",
                    timestamp=timestamp,
                    stdout=_json_summary(
                        {
                            "event_type": event_type,
                            "level": event.get("level"),
                            "node_id": node_id,
                            "message": message,
                            "details": details,
                        },
                        max_state_chars,
                    ),
                )
            )

    if status == "unknown":
        status = "completed" if any(str(e.get("event_type")) == "WORKFLOW_END" for e in logs if isinstance(e, dict)) else "incomplete"
    if error_count or exception_count:
        status = "failed"

    metadata = {
        "mr_type": mr_type,
        "mr_task_id": mr_task_id or trace_id or workflow_id,
        "status": status,
        "returncode": "0" if status == "completed" else "1",
        "warehouse_dir": str(run_path),
        "workflow_id": workflow_id,
        "log_count": str(len(logs)),
        "error_count": str(error_count),
        "exception_count": str(exception_count),
        "message_count": str(len(messages)),
        "action_count": str(len(actions)),
        "state_count": str(len(states)),
        "node_count": str((summary.get("metadata") or {}).get("node_count", "")),
        "edge_count": str((summary.get("metadata") or {}).get("edge_count", "")),
    }

    return Trace(
        trace_id=trace_id or f"chatdev-{workflow_id}",
        platform="chatdev",
        task_id=task_id,
        messages=messages,
        actions=actions,
        states=states,
        metadata=metadata,
    )
