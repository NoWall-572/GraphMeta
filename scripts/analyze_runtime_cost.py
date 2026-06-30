"""Estimate GraphMeta runtime/cost profile from collected traces and reports."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graphmeta.io.graph_dataset import load_graph_pairs  # noqa: E402


SOURCE_MR_TYPES = {"mr0_identity", "source", "baseline"}


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _timestamps(trace: Dict[str, Any]) -> List[float]:
    values: List[float] = []
    for key in ["messages", "actions", "states"]:
        for item in trace.get(key, []) or []:
            timestamp = _safe_float(item.get("timestamp"), float("nan"))
            if not math.isnan(timestamp):
                values.append(timestamp)
    return values


def _trace_span(trace: Dict[str, Any]) -> float:
    values = _timestamps(trace)
    if len(values) < 2:
        return 0.0
    return max(values) - min(values)


def _summary(values: Iterable[float]) -> Dict[str, float | int]:
    vals = sorted(float(value) for value in values if not math.isnan(float(value)))
    if not vals:
        return {"count": 0, "mean": float("nan"), "median": float("nan"), "p90": float("nan"), "max": float("nan")}
    p90_index = min(len(vals) - 1, int(math.ceil(len(vals) * 0.9)) - 1)
    return {
        "count": len(vals),
        "mean": float(mean(vals)),
        "median": float(median(vals)),
        "p90": float(vals[p90_index]),
        "max": float(vals[-1]),
    }


def _read_json(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _iter_traces(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _collect_trace_cost(trace_paths: List[Path]) -> Dict[str, Any]:
    grouped: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(int)
    for path in trace_paths:
        if not path.exists():
            continue
        for trace in _iter_traces(path):
            metadata = trace.get("metadata", {}) or {}
            if str(metadata.get("synthetic_anomaly", "")).lower() == "true":
                continue
            if str(metadata.get("synthetic_benign", "")).lower() == "true":
                continue
            platform = str(trace.get("platform") or "unknown")
            mr_type = str(metadata.get("mr_type") or "unknown")
            phase = "source" if mr_type in SOURCE_MR_TYPES else "followup"
            key = f"{platform}:{phase}"
            counts[key] += 1
            grouped[key]["trace_span_seconds"].append(_trace_span(trace))
            grouped[key]["message_count"].append(float(len(trace.get("messages", []) or [])))
            grouped[key]["action_count"].append(float(len(trace.get("actions", []) or [])))
            grouped[key]["state_count"].append(float(len(trace.get("states", []) or [])))
            grouped[key]["event_count"].append(_safe_float(metadata.get("event_count"), 0.0))
            grouped[key]["log_line_count"].append(_safe_float(metadata.get("log_line_count"), 0.0))
            grouped[key]["artifact_count"].append(_safe_float(metadata.get("artifact_count"), 0.0))
    return {
        key: {
            "traces": counts[key],
            **{metric: _summary(values) for metric, values in metrics.items()},
        }
        for key, metrics in sorted(grouped.items())
    }


def _measure_graph_load(graphs_dir: str) -> Dict[str, Any]:
    started = time.perf_counter()
    records = load_graph_pairs(graphs_dir)
    elapsed = time.perf_counter() - started
    return {
        "graph_pairs": len(records),
        "load_seconds": elapsed,
        "load_ms_per_pair": (elapsed * 1000.0 / len(records)) if records else float("nan"),
    }


def _write_markdown(report: Dict[str, Any], output_md: Path) -> None:
    def fmt(value: Any) -> str:
        if value is None:
            return "n/a"
        if isinstance(value, float):
            if math.isnan(value):
                return "n/a"
            return f"{value:.2f}"
        return str(value)

    lines = ["# GraphMeta Runtime and Cost Profile", ""]
    lines.append("Trace span is estimated from normalized event timestamps in collected traces. It is an empirical proxy for live run duration, not provider billing.")
    lines.append("")
    lines.append("## Trace Collection Cost")
    lines.append("")
    lines.append("| Platform/Phase | Traces | Span Mean(s) | Span Median(s) | Span P90(s) | Actions Mean | States Mean | Log Lines Mean | Artifacts Mean |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key, row in report["trace_cost"].items():
        lines.append(
            f"| `{key}` | {row['traces']} | {fmt(row['trace_span_seconds']['mean'])} | "
            f"{fmt(row['trace_span_seconds']['median'])} | {fmt(row['trace_span_seconds']['p90'])} | "
            f"{fmt(row['action_count']['mean'])} | {fmt(row['state_count']['mean'])} | "
            f"{fmt(row['log_line_count']['mean'])} | {fmt(row['artifact_count']['mean'])} |"
        )
    lines.append("")
    lines.append("## Offline Analysis Cost")
    lines.append("")
    graph = report.get("graph_load", {})
    icse_runtime = report.get("icse_runtime", {})
    lines.append("| Item | Value |")
    lines.append("| --- | ---: |")
    lines.append(f"| Serialized graph pairs loaded | {graph.get('graph_pairs', 'n/a')} |")
    lines.append(f"| Graph load time (s) | {fmt(graph.get('load_seconds'))} |")
    lines.append(f"| Graph load time (ms/pair) | {fmt(graph.get('load_ms_per_pair'))} |")
    lines.append(f"| SSDE inference time (s, current report) | {fmt(icse_runtime.get('ssde_inference_seconds'))} |")
    lines.append(f"| SSDE inference pairs | {icse_runtime.get('ssde_pairs_scored', 'n/a')} |")
    lines.append("")
    lines.append("Writing guidance: present this as a cost profile for process-level triage. Do not claim GraphMeta replaces final tests or exact patch oracles.")
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graphs-dir", type=str, default="data/graphs")
    parser.add_argument("--trace-jsonl", action="append", default=None)
    parser.add_argument("--icse-json", type=str, default="data/output/experiments/icse_improvement_report.json")
    parser.add_argument("--output-json", type=str, default="data/output/experiments/runtime_cost_report.json")
    parser.add_argument("--output-md", type=str, default="data/output/experiments/runtime_cost_report.md")
    args = parser.parse_args()

    trace_paths = [Path(item) for item in (args.trace_jsonl or [
        "data/traces/metagpt/metagpt_traces.jsonl",
        "data/traces/chatdev/chatdev_traces.jsonl",
        "data/traces/autogen/autogen_traces.jsonl",
    ])]
    icse = _read_json(args.icse_json)
    report = {
        "trace_paths": [str(path) for path in trace_paths],
        "trace_cost": _collect_trace_cost(trace_paths),
        "graph_load": _measure_graph_load(args.graphs_dir),
        "icse_runtime": icse.get("runtime", {}),
    }
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")
    _write_markdown(report, Path(args.output_md))
    print(f"Wrote runtime cost JSON to {output_json}.")
    print(f"Wrote runtime cost Markdown to {args.output_md}.")


if __name__ == "__main__":
    main()
