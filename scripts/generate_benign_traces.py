"""Generate label-0 benign trace variants for normal-class coverage."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Callable, Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graphmeta.schema import Trace, TraceAction, TraceMessage, TraceState
from graphmeta.io.trace import normalize_trace_payload
from graphmeta.io.trace_io import iter_traces_jsonl, write_traces_jsonl


def _clone_trace(trace: Trace) -> Trace:
    return Trace(
        trace_id=trace.trace_id,
        platform=trace.platform,
        task_id=trace.task_id,
        messages=[replace(message) for message in trace.messages],
        actions=[replace(action, args=dict(action.args)) for action in trace.actions],
        states=[replace(state) for state in trace.states],
        metadata=dict(trace.metadata),
    )


def _digest(*parts: object) -> str:
    payload = "|".join(str(part) for part in parts)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:10]


def _last_timestamp(trace: Trace) -> float:
    timestamps = [item.timestamp for item in trace.messages + trace.actions + trace.states]
    return max(timestamps) if timestamps else 0.0


def _is_completed_normal(trace: Trace) -> bool:
    if str(trace.metadata.get("synthetic_anomaly", "")).lower() == "true":
        return False
    if str(trace.metadata.get("synthetic_benign", "")).lower() == "true":
        return False
    if str(trace.metadata.get("label", "0")) == "1":
        return False
    if str(trace.metadata.get("returncode", "0")) not in {"", "0"}:
        return False
    status = str(trace.metadata.get("status", "")).lower()
    if status not in {"", "completed"}:
        return False
    return bool(trace.messages or trace.actions or trace.states)


def _trace_key(trace: Trace) -> tuple[str, str]:
    return trace.platform, str(trace.metadata.get("mr_task_id") or trace.trace_id)


def _trace_weight(trace: Trace) -> tuple[int, int, int]:
    return (
        len(trace.messages) + len(trace.actions) + len(trace.states),
        len(trace.states),
        len(trace.messages),
    )


def _load_normal_candidates(traces_dir: Path) -> List[Trace]:
    by_key: dict[tuple[str, str], Trace] = {}
    for path in traces_dir.rglob("*.jsonl"):
        for payload in iter_traces_jsonl(path):
            trace = normalize_trace_payload(payload)
            if not _is_completed_normal(trace):
                continue
            key = _trace_key(trace)
            previous = by_key.get(key)
            if previous is None or _trace_weight(trace) >= _trace_weight(previous):
                by_key[key] = trace
    return sorted(
        by_key.values(),
        key=lambda trace: (
            trace.platform,
            trace.task_id,
            str(trace.metadata.get("mr_type", "")),
            str(trace.metadata.get("mr_task_id", trace.trace_id)),
        ),
    )


def _mark(trace: Trace, base: Trace, variant: str) -> None:
    base_mr_task_id = str(base.metadata.get("mr_task_id") or base.trace_id)
    suffix = _digest(base.trace_id, base_mr_task_id, variant)
    trace.trace_id = f"{base.trace_id}-benign-{variant}-{suffix}"
    trace.metadata.update(
        {
            "label": "0",
            "synthetic_benign": "true",
            "benign_type": variant,
            "base_trace_id": base.trace_id,
            "base_mr_type": str(base.metadata.get("mr_type", "")),
            "base_mr_task_id": base_mr_task_id,
            "mr_type": f"benign_{variant}",
            "mr_task_id": f"{base_mr_task_id}-benign-{variant}-{suffix}",
            "returncode": "0",
            "status": "completed",
        }
    )


def _message_format(base: Trace) -> Trace:
    trace = _clone_trace(base)
    if trace.messages:
        trace.messages[-1].content = trace.messages[-1].content.rstrip() + "\n\n[Benign formatting note: no semantic change.]"
    else:
        trace.messages.append(
            TraceMessage(role="system", content="Benign formatting note: no semantic change.", timestamp=_last_timestamp(trace))
        )
    _mark(trace, base, "message_format")
    return trace


def _state_checkpoint(base: Trace) -> Trace:
    trace = _clone_trace(base)
    ts = _last_timestamp(trace) + 0.001
    trace.states.append(
        TraceState(
            state_id="benign-checkpoint",
            timestamp=ts,
            stdout="Benign checkpoint: environment state observed, no error and no semantic change.",
        )
    )
    _mark(trace, base, "state_checkpoint")
    return trace


def _action_annotation(base: Trace) -> Trace:
    trace = _clone_trace(base)
    ts = _last_timestamp(trace) + 0.001
    trace.actions.append(
        TraceAction(
            tool="benign_trace_annotation",
            args={"purpose": "normalization marker", "semantic_change": "false"},
            timestamp=ts,
        )
    )
    _mark(trace, base, "action_annotation")
    return trace


def _summary_echo(base: Trace) -> Trace:
    trace = _clone_trace(base)
    ts = _last_timestamp(trace) + 0.001
    trace.messages.append(
        TraceMessage(
            role="observer",
            content="Benign observer summary: workflow remains consistent with the original task.",
            timestamp=ts,
        )
    )
    _mark(trace, base, "summary_echo")
    return trace


def _visual_metadata_echo(base: Trace) -> Trace:
    trace = _clone_trace(base)
    ts = _last_timestamp(trace) + 0.001
    visual_states = [state for state in trace.states if state.dom_path or state.screenshot_path]
    if visual_states:
        state = visual_states[-1]
        stdout = {
            "benign_visual_echo": True,
            "dom_path": state.dom_path,
            "screenshot_path": state.screenshot_path,
            "semantic_change": False,
        }
        trace.states.append(
            TraceState(
                state_id="benign-visual-metadata-echo",
                timestamp=ts,
                stdout=json.dumps(stdout, ensure_ascii=True),
                screenshot_path=state.screenshot_path,
                dom_path=state.dom_path,
            )
        )
    else:
        trace.states.append(
            TraceState(
                state_id="benign-nonvisual-metadata-echo",
                timestamp=ts,
                stdout="Benign metadata echo: no visual artifact present and no semantic change.",
            )
        )
    _mark(trace, base, "visual_metadata_echo")
    return trace


VARIANTS: list[tuple[str, Callable[[Trace], Trace]]] = [
    ("message_format", _message_format),
    ("state_checkpoint", _state_checkpoint),
    ("action_annotation", _action_annotation),
    ("summary_echo", _summary_echo),
    ("visual_metadata_echo", _visual_metadata_echo),
]


def _limited_variants(limit: int) -> Iterable[tuple[str, Callable[[Trace], Trace]]]:
    if limit <= 0:
        return VARIANTS
    return VARIANTS[:limit]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces-dir", type=str, default="data/traces")
    parser.add_argument("--output", type=str, default="data/traces/synthetic/benign_traces.jsonl")
    parser.add_argument("--variants-per-trace", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    candidates = _load_normal_candidates(Path(args.traces_dir))
    if args.limit > 0:
        candidates = candidates[: args.limit]

    generated: List[Trace] = []
    for candidate in candidates:
        for _, builder in _limited_variants(args.variants_per_trace):
            generated.append(builder(candidate))

    write_traces_jsonl(args.output, generated)
    print(f"Loaded {len(candidates)} normal candidates.")
    print(f"Wrote {len(generated)} benign traces to {args.output}.")


if __name__ == "__main__":
    main()
