"""Utilities to build graph pairs from JSONL traces."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from ..encoders.multimodal import MultimodalNodeEncoder
from ..graph.build import build_graph
from ..schema import Trace
from .trace import normalize_trace_payload
from .trace_io import iter_traces_jsonl


MIN_METAGPT_ARTIFACTS = 1


def _repo_name_from_task_id(task_id: str) -> str:
    return task_id.split("__", 1)[0] if "__" in task_id else task_id


def _platform_name(trace: Trace) -> str:
    platform = trace.platform.lower().strip()
    if platform in {"metagpt", "chatdev", "autogen", "openclaw", "verified", "multimodal"}:
        return platform
    return "unknown"


def _graph_target_paths(graph_root: Path, trace: Trace, mr_task_id: str) -> List[Path]:
    repo_name = _repo_name_from_task_id(trace.task_id)
    platform_name = _platform_name(trace)
    return [
        graph_root / platform_name / f"{mr_task_id}.pt",
        graph_root / "by_repo" / repo_name / platform_name / f"{mr_task_id}.pt",
    ]


def _clean_existing_graphs(graph_root: Path) -> None:
    root = graph_root.resolve()
    if not root.exists():
        return
    for path in root.rglob("*.pt"):
        resolved = path.resolve()
        if root not in resolved.parents:
            continue
        relative_parts = path.relative_to(root).parts
        if "raw" in set(relative_parts):
            continue
        if len(relative_parts) >= 2 and relative_parts[0] == "by_repo" and len(relative_parts) < 4:
            continue
        try:
            path.unlink()
        except PermissionError:
            continue


def _empty_trace(task_id: str, platform: str, trace_id: str) -> Trace:
    return Trace(trace_id=trace_id, platform=platform, task_id=task_id)


def _trace_record_key(trace: Trace) -> str:
    return str(trace.metadata.get("mr_task_id") or trace.trace_id)


def _metadata_int(trace: Trace, key: str, default: int = 0) -> int:
    try:
        return int(trace.metadata.get(key, default))
    except (TypeError, ValueError):
        return default


def _is_metagpt_low_artifact_success(trace: Trace) -> bool:
    if _platform_name(trace) != "metagpt":
        return False
    status = str(trace.metadata.get("status", "")).lower()
    returncode = str(trace.metadata.get("returncode", "0"))
    if status not in {"", "completed"} or returncode != "0":
        return False
    return _metadata_int(trace, "artifact_count", MIN_METAGPT_ARTIFACTS) < MIN_METAGPT_ARTIFACTS


def _is_completed_success(trace: Trace) -> bool:
    status = str(trace.metadata.get("status", "")).lower()
    returncode = str(trace.metadata.get("returncode", "0"))
    return status in {"", "completed"} and returncode == "0"


def _trace_weight(trace: Trace) -> Tuple[int, int, int, int, int]:
    status = str(trace.metadata.get("status", "")).lower()
    if status == "started":
        usable = 0
    elif _is_completed_success(trace) and not _is_metagpt_low_artifact_success(trace):
        usable = 3
    elif _is_completed_success(trace):
        usable = 2
    else:
        usable = 1
    return (
        usable,
        _metadata_int(trace, "artifact_count", 0),
        len(trace.messages) + len(trace.actions) + len(trace.states),
        len(trace.actions),
        len(trace.states),
    )


def _dedupe_traces(traces: List[Trace]) -> List[Trace]:
    """Keep the richest completed trace for each run key."""
    by_key: Dict[str, Trace] = {}
    for trace in traces:
        key = _trace_record_key(trace)
        previous = by_key.get(key)
        if previous is None or _trace_weight(trace) >= _trace_weight(previous):
            by_key[key] = trace
    return list(by_key.values())


def _select_source_trace(traces: List[Trace]) -> Trace | None:
    sources = [
        trace
        for trace in traces
        if str(trace.metadata.get("mr_type", "")) in {"mr0_identity", "source", "baseline"}
        and str(trace.metadata.get("label", "0")) != "1"
        and _is_completed_success(trace)
        and not _is_metagpt_low_artifact_success(trace)
    ]
    if not sources:
        return None
    return max(sources, key=_trace_weight)


def _infer_label(trace: Trace) -> int:
    """Heuristic label inference from trace metadata and outputs.

    Returns 1 for anomaly, 0 for normal.
    """
    meta_label = trace.metadata.get("label")
    if meta_label is not None:
        try:
            return int(meta_label)
        except ValueError:
            pass

    returncode = trace.metadata.get("returncode")
    if returncode is not None and str(returncode) != "0":
        return 1
    if _is_metagpt_low_artifact_success(trace):
        return 1
    if returncode is not None and str(returncode) == "0":
        return 0

    status = str(trace.metadata.get("status", "")).lower()
    if status in {"failed", "error", "incomplete"}:
        return 1

    combined = "\n".join(
        [state.stdout or "" for state in trace.states if state.stdout is not None]
    ).lower()
    failure_markers = [
        "traceback",
        "assertionerror",
        "test failed",
        "failed tests",
        "exception",
    ]
    if any(marker in combined for marker in failure_markers):
        return 1

    return 0


def build_graph_pairs_from_traces(
    traces_root: str | Path,
    graphs_root: str | Path,
    *,
    include_source_missing: bool = False,
    clean_existing: bool = True,
    node_encoder: MultimodalNodeEncoder | None = None,
) -> int:
    """Load JSONL traces and serialize graph pairs.

    Returns the number of graph pairs written.
    """
    trace_root_path = Path(traces_root)
    graph_root_path = Path(graphs_root)
    graph_root_path.mkdir(parents=True, exist_ok=True)
    if clean_existing:
        _clean_existing_graphs(graph_root_path)

    trace_payloads: List[Dict] = []
    for path in trace_root_path.rglob("*.jsonl"):
        trace_payloads.extend(list(iter_traces_jsonl(path)))

    traces = [normalize_trace_payload(payload) for payload in trace_payloads]
    by_task: Dict[Tuple[str, str], List[Trace]] = {}
    for trace in traces:
        status = str(trace.metadata.get("status", "")).lower()
        if status == "started":
            continue
        by_task.setdefault((_platform_name(trace), trace.task_id), []).append(trace)

    count = 0
    graph_cache = {}
    manifest_records = []
    encoder = node_encoder

    def graph_for(trace: Trace):
        key = trace.trace_id
        graph = graph_cache.get(key)
        if graph is None:
            graph = build_graph(trace, node_encoder=encoder)
            graph_cache[key] = graph
        return graph

    for (platform_name, task_id), raw_task_traces in by_task.items():
        task_traces = _dedupe_traces(raw_task_traces)
        source = _select_source_trace(task_traces)
        if source is None:
            if not include_source_missing:
                continue
            source = _empty_trace(task_id, task_traces[0].platform, f"src-{platform_name}-{task_id}")

        for trace in task_traces:
            mr_type = trace.metadata.get("mr_type", "mr0_identity")
            mr_task_id = trace.metadata.get("mr_task_id", trace.trace_id)
            label = _infer_label(trace)
            payload = {
                "src": graph_for(source),
                "fol": graph_for(trace),
                "label": label,
                "mr_type": mr_type,
                "task_id": task_id,
                "platform": platform_name,
                "source_trace_id": source.trace_id,
                "followup_trace_id": trace.trace_id,
                "source_missing": source.trace_id.startswith("src-"),
                "synthetic_anomaly": str(trace.metadata.get("synthetic_anomaly", "")).lower() == "true",
                "synthetic_benign": str(trace.metadata.get("synthetic_benign", "")).lower() == "true",
                "anomaly_type": trace.metadata.get("anomaly_type"),
                "anomaly_family": trace.metadata.get("anomaly_family"),
                "base_trace_id": trace.metadata.get("base_trace_id"),
                "base_mr_type": trace.metadata.get("base_mr_type"),
            }
            for out_path in _graph_target_paths(graph_root_path, trace, mr_task_id):
                out_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(payload, out_path)
                if "by_repo" in out_path.relative_to(graph_root_path).parts:
                    manifest_records.append(
                        {
                            "path": out_path.relative_to(graph_root_path).as_posix(),
                            "task_id": task_id,
                            "platform": platform_name,
                            "mr_type": mr_type,
                            "label": label,
                            "source_missing": source.trace_id.startswith("src-"),
                            "source_trace_id": source.trace_id,
                            "followup_trace_id": trace.trace_id,
                            "synthetic_anomaly": str(trace.metadata.get("synthetic_anomaly", "")).lower() == "true",
                            "synthetic_benign": str(trace.metadata.get("synthetic_benign", "")).lower() == "true",
                            "anomaly_type": trace.metadata.get("anomaly_type"),
                            "anomaly_family": trace.metadata.get("anomaly_family"),
                            "base_trace_id": trace.metadata.get("base_trace_id"),
                            "base_mr_type": trace.metadata.get("base_mr_type"),
                        }
                    )
            count += 1

    manifest_path = graph_root_path / "graph_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for record in manifest_records:
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")

    return count
