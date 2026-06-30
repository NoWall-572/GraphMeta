"""Generate a compact benchmark report from serialized graph pairs."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graphmeta.io.graph_dataset import GraphPairRecord, load_graph_pairs


def _counter(values: Iterable[object]) -> Dict[str, int]:
    return dict(Counter(str(value) for value in values if value is not None))


def _node_stats(records: List[GraphPairRecord]) -> Dict[str, float]:
    src_nodes = [int(record.src.num_nodes) for record in records]
    fol_nodes = [int(record.fol.num_nodes) for record in records]
    feature_dims = sorted({int(record.src.num_node_features) for record in records})
    text_dims = sorted(
        {
            int(getattr(record.src, "text_x").shape[-1])
            for record in records
            if getattr(record.src, "text_x", None) is not None
        }
    )
    vision_dims = sorted(
        {
            int(getattr(record.src, "vision_x").shape[-1])
            for record in records
            if getattr(record.src, "vision_x", None) is not None
        }
    )
    visual_nodes = []
    for record in records:
        for graph in (record.src, record.fol):
            visual_mask = getattr(graph, "visual_mask", None)
            if visual_mask is not None:
                visual_nodes.append(float(visual_mask.sum().item()))
    return {
        "src_nodes_min": min(src_nodes) if src_nodes else 0,
        "src_nodes_mean": mean(src_nodes) if src_nodes else 0.0,
        "src_nodes_max": max(src_nodes) if src_nodes else 0,
        "fol_nodes_min": min(fol_nodes) if fol_nodes else 0,
        "fol_nodes_mean": mean(fol_nodes) if fol_nodes else 0.0,
        "fol_nodes_max": max(fol_nodes) if fol_nodes else 0,
        "node_feature_dims": feature_dims,
        "text_embedding_dims": text_dims,
        "vision_embedding_dims": vision_dims,
        "visual_nodes_mean": mean(visual_nodes) if visual_nodes else 0.0,
        "visual_nodes_max": max(visual_nodes) if visual_nodes else 0.0,
    }


def _report(records: List[GraphPairRecord]) -> Dict:
    task_ids = sorted({str(record.task_id) for record in records if record.task_id is not None})
    return {
        "graph_pairs": len(records),
        "tasks": len(task_ids),
        "task_ids": task_ids,
        "platforms": _counter(record.platform for record in records),
        "labels": _counter(record.label for record in records),
        "mr_types": _counter(record.mr_type for record in records),
        "anomaly_types": _counter(record.anomaly_type for record in records if record.anomaly_type),
        "anomaly_families": _counter(record.anomaly_family for record in records if record.anomaly_family),
        "source_missing": _counter(record.source_missing for record in records),
        "synthetic_anomaly": _counter(record.synthetic_anomaly for record in records),
        "node_stats": _node_stats(records),
        "pairs_per_task": _counter(record.task_id for record in records),
        "pairs_per_platform_task": _counter(f"{record.platform}:{record.task_id}" for record in records),
    }


def _markdown(report: Dict) -> str:
    lines = [
        "# GraphMeta Benchmark Report",
        "",
        f"- Graph pairs: {report['graph_pairs']}",
        f"- Task IDs: {report['tasks']}",
        f"- Platforms: {report['platforms']}",
        f"- Labels: {report['labels']}",
        f"- Source missing: {report['source_missing']}",
        f"- Node feature dims: {report['node_stats']['node_feature_dims']}",
        f"- Text embedding dims: {report['node_stats'].get('text_embedding_dims', [])}",
        f"- Vision embedding dims: {report['node_stats'].get('vision_embedding_dims', [])}",
        "",
        "## MR Types",
        "",
    ]
    for key, value in sorted(report["mr_types"].items()):
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Anomaly Types", ""])
    for key, value in sorted(report["anomaly_types"].items()):
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Anomaly Families", ""])
    for key, value in sorted(report["anomaly_families"].items()):
        lines.append(f"- {key}: {value}")
    lines.extend(["", "## Node Stats", ""])
    for key, value in report["node_stats"].items():
        lines.append(f"- {key}: {value}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graphs-dir", type=str, default="data/graphs")
    parser.add_argument("--output-json", type=str, default="data/output/benchmark_report.json")
    parser.add_argument("--output-md", type=str, default="data/output/benchmark_report.md")
    args = parser.parse_args()

    records = load_graph_pairs(args.graphs_dir)
    if not records:
        raise RuntimeError(f"No graph pairs found in {args.graphs_dir}.")

    report = _report(records)
    json_path = Path(args.output_json)
    md_path = Path(args.output_md)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")
    md_path.write_text(_markdown(report), encoding="utf-8")

    print(f"Wrote JSON report to {json_path}.")
    print(f"Wrote Markdown report to {md_path}.")
    print(f"graph_pairs={report['graph_pairs']} tasks={report['tasks']} labels={report['labels']}")


if __name__ == "__main__":
    main()
