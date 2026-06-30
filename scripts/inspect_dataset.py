"""Inspect GraphMeta traces and serialized graph pairs."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graphmeta.io.graph_dataset import load_graph_pairs
from graphmeta.io.trace import normalize_trace_payload
from graphmeta.io.trace_io import iter_traces_jsonl


def _inspect_traces(traces_dir: Path) -> None:
    traces = []
    for path in traces_dir.rglob("*.jsonl"):
        for payload in iter_traces_jsonl(path):
            traces.append(normalize_trace_payload(payload))

    print(f"traces={len(traces)}")
    if not traces:
        return

    print("trace_platforms=" + str(dict(Counter(trace.platform for trace in traces))))
    print("trace_mrs=" + str(dict(Counter(str(trace.metadata.get("mr_type", "unknown")) for trace in traces))))
    print("trace_status=" + str(dict(Counter(str(trace.metadata.get("status", "")) for trace in traces))))
    anomaly_counts = Counter(
        str(trace.metadata.get("anomaly_type", ""))
        for trace in traces
        if str(trace.metadata.get("synthetic_anomaly", "")).lower() == "true"
    )
    if anomaly_counts:
        print("synthetic_anomalies=" + str(dict(anomaly_counts)))

    source_count = sum(
        1
        for trace in traces
        if str(trace.metadata.get("mr_type", "")) in {"mr0_identity", "source", "baseline"}
    )
    print(f"source_traces={source_count}")

    richest = sorted(
        traces,
        key=lambda trace: len(trace.messages) + len(trace.actions) + len(trace.states),
        reverse=True,
    )[:5]
    print("richest_traces:")
    for trace in richest:
        print(
            f"  {trace.platform} {trace.trace_id} mr={trace.metadata.get('mr_type')} "
            f"messages={len(trace.messages)} actions={len(trace.actions)} states={len(trace.states)}"
        )


def _inspect_graphs(graphs_dir: Path) -> None:
    records = load_graph_pairs(graphs_dir)
    print(f"graph_pairs={len(records)}")
    if not records:
        return

    print("graph_platforms=" + str(dict(Counter(record.platform or "unknown" for record in records))))
    print("graph_mrs=" + str(dict(Counter(record.mr_type for record in records))))
    label_counts = Counter(record.label for record in records)
    source_missing_counts = Counter(record.source_missing for record in records)
    print("graph_labels=" + str(dict(label_counts)))
    print("graph_source_missing=" + str(dict(source_missing_counts)))
    print("graph_samples:")
    for record in records[:10]:
        print(
            f"  platform={record.platform} task={record.task_id} mr={record.mr_type} "
            f"label={record.label} source_missing={record.source_missing} "
            f"src_nodes={record.src.num_nodes} fol_nodes={record.fol.num_nodes}"
        )

    warnings = []
    if len(records) < 10:
        warnings.append("very few graph pairs; train/eval metrics are not meaningful yet")
    if len(label_counts) < 2:
        warnings.append("only one label class is present; anomaly metrics need both normal and abnormal pairs")
    elif max(label_counts.values()) / len(records) > 0.85:
        warnings.append("labels are highly imbalanced; prefer AUC/AP/balanced accuracy over raw F1")
    if source_missing_counts.get(True, 0):
        warnings.append("some graph pairs still use placeholder source graphs; run/import matching source traces")
    if warnings:
        print("warnings:")
        for warning in warnings:
            print(f"  - {warning}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces-dir", type=str, default="data/traces")
    parser.add_argument("--graphs-dir", type=str, default="data/graphs")
    args = parser.parse_args()

    _inspect_traces(Path(args.traces_dir))
    _inspect_graphs(Path(args.graphs_dir))


if __name__ == "__main__":
    main()
