"""Graph pair dataset utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch_geometric.data import Data


@dataclass
class GraphPairRecord:
    src: Data
    fol: Data
    label: int
    mr_type: str
    task_id: Optional[str] = None
    platform: Optional[str] = None
    source_missing: bool = False
    path: Optional[str] = None
    source_trace_id: Optional[str] = None
    followup_trace_id: Optional[str] = None
    synthetic_anomaly: bool = False
    synthetic_benign: bool = False
    anomaly_type: Optional[str] = None
    anomaly_family: Optional[str] = None
    base_trace_id: Optional[str] = None
    base_mr_type: Optional[str] = None


def load_graph_pairs(graphs_dir: str | Path) -> List[GraphPairRecord]:
    """Load serialized graph pairs from a directory.

    Expected file format: torch.save({"src": Data, "fol": Data, "label": int,
    "mr_type": str, "task_id": str}, path).
    """
    root = Path(graphs_dir)
    records: List[GraphPairRecord] = []
    manifest_path = root / "graph_manifest.jsonl"
    if manifest_path.exists():
        path_records = []
        with manifest_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                path = root / str(record["path"])
                if path.exists():
                    path_records.append((path, record))
    else:
        search_root = root / "by_repo" if (root / "by_repo").exists() else root
        path_records = [(path, {}) for path in sorted(search_root.rglob("*.pt"))]

    for path, manifest_record in sorted(path_records, key=lambda item: str(item[0])):
        if "raw" in set(path.relative_to(root).parts):
            continue
        if len(path.relative_to(root).parts) >= 2 and path.relative_to(root).parts[0] == "by_repo":
            if len(path.relative_to(root).parts) < 4:
                continue
        payload: Dict = torch.load(path, map_location="cpu", weights_only=False)
        records.append(
            GraphPairRecord(
                src=payload["src"],
                fol=payload["fol"],
                label=int(payload.get("label", 0)),
                mr_type=str(payload.get("mr_type", "mr0_identity")),
                task_id=payload.get("task_id"),
                platform=payload.get("platform"),
                source_missing=bool(payload.get("source_missing", False)),
                path=str(path.relative_to(root).as_posix()),
                source_trace_id=payload.get("source_trace_id") or manifest_record.get("source_trace_id"),
                followup_trace_id=payload.get("followup_trace_id") or manifest_record.get("followup_trace_id"),
                synthetic_anomaly=bool(payload.get("synthetic_anomaly", manifest_record.get("synthetic_anomaly", False))),
                synthetic_benign=bool(payload.get("synthetic_benign", manifest_record.get("synthetic_benign", False))),
                anomaly_type=payload.get("anomaly_type") or manifest_record.get("anomaly_type"),
                anomaly_family=payload.get("anomaly_family") or manifest_record.get("anomaly_family"),
                base_trace_id=payload.get("base_trace_id") or manifest_record.get("base_trace_id"),
                base_mr_type=payload.get("base_mr_type") or manifest_record.get("base_mr_type"),
            )
        )
    return records
