"""Summarize MR/anomaly coverage for benchmark reporting."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graphmeta.io.graph_dataset import GraphPairRecord, load_graph_pairs


def _normal_mr(record: GraphPairRecord) -> str:
    return str(record.base_mr_type or record.mr_type or "unknown")


def _sorted_keys(mapping: Dict[str, object]) -> List[str]:
    return sorted(mapping.keys(), key=lambda item: (not item.startswith("mr"), item))


def _matrix(records: List[GraphPairRecord], column_attr: str) -> Dict[str, Dict[str, int]]:
    rows: Dict[str, Counter] = defaultdict(Counter)
    for record in records:
        if record.label != 1:
            continue
        row = _normal_mr(record)
        column = getattr(record, column_attr) or "unknown"
        rows[row][str(column)] += 1
    return {row: dict(counts) for row, counts in sorted(rows.items())}


def _normal_counts(records: List[GraphPairRecord]) -> Dict[str, int]:
    counts = Counter()
    for record in records:
        if record.label == 0 and not str(record.mr_type).startswith("benign_"):
            counts[str(record.mr_type)] += 1
    return dict(sorted(counts.items()))


def _write_markdown(report: Dict[str, object], output: Path) -> None:
    lines = ["# GraphMeta MR-Anomaly Coverage", ""]
    lines.append(f"- Graph pairs: {report['graph_pairs']}")
    lines.append(f"- Normal real MR pairs: {report['normal_real_mr_pairs']}")
    lines.append(f"- Synthetic anomaly pairs: {report['synthetic_anomaly_pairs']}")
    lines.append("")

    lines.append("## Normal MR Counts")
    for mr_type, count in report["normal_counts"].items():
        lines.append(f"- `{mr_type}`: {count}")
    lines.append("")

    for title, matrix_key in [
        ("Anomaly Family by Base MR", "family_by_mr"),
        ("Anomaly Type by Base MR", "type_by_mr"),
    ]:
        matrix = report[matrix_key]
        columns = sorted({column for counts in matrix.values() for column in counts})
        lines.append(f"## {title}")
        if not columns:
            lines.append("No anomaly records found.")
            lines.append("")
            continue
        lines.append("| Base MR | " + " | ".join(columns) + " | Total |")
        lines.append("| --- | " + " | ".join("---:" for _ in columns) + " | ---: |")
        for row in _sorted_keys(matrix):
            counts = matrix[row]
            values = [int(counts.get(column, 0)) for column in columns]
            lines.append(f"| `{row}` | " + " | ".join(str(value) for value in values) + f" | {sum(values)} |")
        lines.append("")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graphs-dir", type=str, default="data/graphs")
    parser.add_argument("--output-json", type=str, default="data/output/experiments/mr_anomaly_coverage.json")
    parser.add_argument("--output-md", type=str, default="data/output/experiments/mr_anomaly_coverage.md")
    args = parser.parse_args()

    records = load_graph_pairs(args.graphs_dir)
    synthetic_anomalies = [
        record
        for record in records
        if record.label == 1 and (record.synthetic_anomaly or str(record.mr_type).startswith("anomaly_"))
    ]
    normal_counts = _normal_counts(records)
    report = {
        "graphs_dir": args.graphs_dir,
        "graph_pairs": len(records),
        "normal_real_mr_pairs": sum(normal_counts.values()),
        "synthetic_anomaly_pairs": len(synthetic_anomalies),
        "normal_counts": normal_counts,
        "family_by_mr": _matrix(synthetic_anomalies, "anomaly_family"),
        "type_by_mr": _matrix(synthetic_anomalies, "anomaly_type"),
    }

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")
    _write_markdown(report, Path(args.output_md))
    print(f"Wrote JSON report to {output_json}.")
    print(f"Wrote Markdown report to {args.output_md}.")
    print(f"synthetic_anomaly_pairs={len(synthetic_anomalies)} normal_real_mr_pairs={sum(normal_counts.values())}")


if __name__ == "__main__":
    main()
