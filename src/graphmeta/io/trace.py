"""Trace ingestion and normalization."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List

from ..schema import MetamorphicGroup, Trace, TraceAction, TraceMessage, TraceState


def normalize_traces(raw_traces: Iterable[Trace]) -> List[Trace]:
    """Normalize platform-specific traces into a shared schema."""
    return list(raw_traces)


def normalize_trace_payload(raw: Dict) -> Trace:
    """Normalize a raw JSON payload into a Trace based on platform."""
    platform = str(raw.get("platform", "unknown")).lower()
    if platform == "metagpt":
        return normalize_metagpt_trace(raw)
    if platform == "chatdev":
        return normalize_chatdev_trace(raw)
    if platform == "autogen":
        return normalize_autogen_trace(raw)
    if platform == "openclaw":
        return normalize_openclaw_trace(raw)
    return _normalize_generic(raw, platform=platform or "unknown")


def normalize_metagpt_trace(raw: Dict) -> Trace:
    """Normalize a MetaGPT trace payload into Trace.

    Expected keys (best-effort): trace_id, task_id, messages, actions, states.
    """
    return _normalize_generic(raw, platform="metagpt")


def normalize_chatdev_trace(raw: Dict) -> Trace:
    """Normalize a ChatDev trace payload into Trace."""
    return _normalize_generic(raw, platform="chatdev")


def normalize_openclaw_trace(raw: Dict) -> Trace:
    """Normalize an OpenClaw trace payload into Trace."""
    return _normalize_generic(raw, platform="openclaw")


def normalize_autogen_trace(raw: Dict) -> Trace:
    """Normalize an AutoGen dual-agent trace payload into Trace."""
    return _normalize_generic(raw, platform="autogen")


def _normalize_generic(raw: Dict, platform: str) -> Trace:
    """Best-effort normalization for different trace schemas.

    This stub handles minimal fields and preserves the raw payload in metadata.
    """
    messages: List[TraceMessage] = []
    for item in raw.get("messages", []):
        messages.append(
            TraceMessage(
                role=str(item.get("role", "unknown")),
                content=str(item.get("content", "")),
                timestamp=float(item.get("timestamp", 0.0)),
            )
        )

    actions: List[TraceAction] = []
    for item in raw.get("actions", []):
        actions.append(
            TraceAction(
                tool=str(item.get("tool", "unknown")),
                args={str(k): str(v) for k, v in item.get("args", {}).items()},
                timestamp=float(item.get("timestamp", 0.0)),
            )
        )

    states: List[TraceState] = []
    for item in raw.get("states", []):
        states.append(
            TraceState(
                state_id=str(item.get("state_id", "state-0")),
                timestamp=float(item.get("timestamp", 0.0)),
                stdout=item.get("stdout"),
                screenshot_path=item.get("screenshot_path"),
                dom_path=item.get("dom_path"),
            )
        )

    metadata: Dict[str, Any] = {}
    raw_metadata = raw.get("metadata", {})
    if isinstance(raw_metadata, dict):
        metadata.update(raw_metadata)
    metadata.setdefault("raw_source", platform)

    return Trace(
        trace_id=str(raw.get("trace_id", "trace-unknown")),
        platform=platform,
        task_id=str(raw.get("task_id", "task-unknown")),
        messages=messages,
        actions=actions,
        states=states,
        metadata=metadata,
    )


def build_metamorphic_groups(traces: Iterable[Trace]) -> List[MetamorphicGroup]:
    """Pair source and follow-up traces into MGs.

    This is a placeholder that expects the caller to provide pre-matched traces.
    """
    groups: List[MetamorphicGroup] = []
    for trace in traces:
        groups.append(
            MetamorphicGroup(
                group_id=f"mg-{trace.trace_id}",
                trace_src=trace,
                trace_fol=trace,
                label=0,
                mr_type="mr0_identity",
            )
        )
    return groups
