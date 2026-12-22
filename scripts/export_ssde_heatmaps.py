"""Export SSDE temporal attention heatmaps for qualitative analysis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List

import torch
from torch_geometric.data import Batch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graphmeta.io.graph_dataset import GraphPairRecord, load_graph_pairs
from graphmeta.models.ssde import SSDE


def _split_indices(records: List[GraphPairRecord], split_file: str | Path, split: str) -> List[int]:
    payload = json.loads(Path(split_file).read_text(encoding="utf-8"))
    task_ids = set(str(item) for item in payload.get("splits", {}).get(split, {}).get("task_ids", []))
    return [idx for idx, record in enumerate(records) if str(record.task_id) in task_ids]


def _batch_tuple(batch: Batch):
    return (
        batch.x,
        batch.edge_index,
        batch.batch,
        getattr(batch, "edge_attr", None),
        getattr(batch, "node_type", None),
        getattr(batch, "node_time", None),
        getattr(batch, "text_x", None),
        getattr(batch, "vision_x", None),
        getattr(batch, "visual_mask", None),
    )


def _top_nodes(attention: list[float], times: list[float], limit: int = 8) -> list[dict[str, float | int]]:
    items = sorted(enumerate(attention), key=lambda item: item[1], reverse=True)[:limit]
    return [
        {
            "node_index": int(index),
            "attention": float(weight),
            "time": float(times[index]) if index < len(times) else 0.0,
        }
        for index, weight in items
    ]


def _write_markdown(rows: list[dict], output: Path) -> None:
    lines = ["# SSDE Temporal Heatmaps", ""]
    lines.append("| Rank | Task | MR | Label | Score | Top Source Nodes | Top Follow-up Nodes | Pair Scalars |")
    lines.append("| ---: | --- | --- | ---: | ---: | --- | --- | --- |")
    for rank, row in enumerate(rows, start=1):
        src_top = ", ".join(f"{item['node_index']}@{item['time']:.2f}:{item['attention']:.3f}" for item in row["top_src"])
        fol_top = ", ".join(f"{item['node_index']}@{item['time']:.2f}:{item['attention']:.3f}" for item in row["top_fol"])
        scalars = ", ".join(f"{value:.3f}" for value in row.get("pair_scalars", []))
        lines.append(
            f"| {rank} | `{row['task_id']}` | `{row['mr_type']}` | {row['label']} | "
            f"{row['score']:.4f} | {src_top} | {fol_top} | {scalars} |"
        )
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graphs-dir", type=str, default="data/graphs")
    parser.add_argument("--split-file", type=str, default="data/output/splits/default_split.json")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--output-json", type=str, default="data/output/experiments/ssde_temporal_heatmaps.json")
    parser.add_argument("--output-md", type=str, default="data/output/experiments/ssde_temporal_heatmaps.md")
    args = parser.parse_args()

    records = load_graph_pairs(args.graphs_dir)
    indices = _split_indices(records, args.split_file, args.split)[: max(0, args.limit)]
    if not indices:
        raise RuntimeError("No records selected for heatmap export.")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_config = checkpoint["config"]
    model = SSDE(**model_config)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    rows = []
    with torch.no_grad():
        for idx in indices:
            record = records[idx]
            src_batch = Batch.from_data_list([record.src])
            fol_batch = Batch.from_data_list([record.fol])
            heatmap = model.temporal_heatmap(_batch_tuple(src_batch), _batch_tuple(fol_batch))[0]
            rows.append(
                {
                    "task_id": record.task_id,
                    "platform": record.platform,
                    "mr_type": record.mr_type,
                    "label": int(record.label),
                    "score": float(heatmap["score"]),
                    "top_src": _top_nodes(heatmap.get("src_attention", []), heatmap.get("src_time", [])),
                    "top_fol": _top_nodes(heatmap.get("fol_attention", []), heatmap.get("fol_time", [])),
                    "pair_scalars": heatmap.get("pair_features", []),
                    "local_features": heatmap.get("local_features", []),
                    "source_trace_id": record.source_trace_id,
                    "followup_trace_id": record.followup_trace_id,
                }
            )

    json_path = Path(args.output_json)
    md_path = Path(args.output_md)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps({"checkpoint": args.checkpoint, "split": args.split, "rows": rows}, ensure_ascii=True, indent=2), encoding="utf-8")
    _write_markdown(rows, md_path)
    print(f"Wrote SSDE heatmaps to {json_path} and {md_path}.")


if __name__ == "__main__":
    main()
