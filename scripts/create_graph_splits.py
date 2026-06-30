"""Create reproducible task-disjoint splits for graph-pair experiments."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graphmeta.io.graph_dataset import GraphPairRecord, load_graph_pairs


def _split_counts(n_total: int, train_ratio: float, val_ratio: float) -> Tuple[int, int]:
    if n_total >= 3:
        n_train = max(int(n_total * train_ratio), 1)
        n_val = max(int(n_total * val_ratio), 1)
        if n_train + n_val >= n_total:
            n_train = max(n_total - 2, 1)
            n_val = 1
        return n_train, n_val
    if n_total == 2:
        return 1, 1
    return 1, 0


def _records_for_tasks(records: List[GraphPairRecord], task_ids: set[str]) -> List[GraphPairRecord]:
    return [record for record in records if str(record.task_id) in task_ids]


def _summarize(records: List[GraphPairRecord]) -> Dict:
    return {
        "pairs": len(records),
        "tasks": len({record.task_id for record in records}),
        "platforms": dict(Counter(str(record.platform) for record in records)),
        "labels": dict(Counter(str(record.label) for record in records)),
        "mrs": dict(Counter(str(record.mr_type) for record in records)),
        "anomaly_types": dict(Counter(str(record.anomaly_type) for record in records if record.anomaly_type)),
        "anomaly_families": dict(Counter(str(record.anomaly_family) for record in records if record.anomaly_family)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graphs-dir", type=str, default="data/graphs")
    parser.add_argument("--output", type=str, default="data/output/splits/default_split.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    args = parser.parse_args()

    records = load_graph_pairs(args.graphs_dir)
    if not records:
        raise RuntimeError(f"No graph pairs found in {args.graphs_dir}.")

    rng = np.random.default_rng(args.seed)
    task_ids = sorted({str(record.task_id) for record in records if record.task_id is not None})
    rng.shuffle(task_ids)
    n_train, n_val = _split_counts(len(task_ids), args.train_ratio, args.val_ratio)
    train_tasks = set(task_ids[:n_train])
    val_tasks = set(task_ids[n_train : n_train + n_val])
    test_tasks = set(task_ids[n_train + n_val :])

    split_payload = {
        "seed": args.seed,
        "split_unit": "task_id",
        "ratios": {
            "train": args.train_ratio,
            "val": args.val_ratio,
            "test": max(0.0, 1.0 - args.train_ratio - args.val_ratio),
        },
        "splits": {
            "train": {
                "task_ids": sorted(train_tasks),
                "summary": _summarize(_records_for_tasks(records, train_tasks)),
            },
            "val": {
                "task_ids": sorted(val_tasks),
                "summary": _summarize(_records_for_tasks(records, val_tasks)),
            },
            "test": {
                "task_ids": sorted(test_tasks),
                "summary": _summarize(_records_for_tasks(records, test_tasks)),
            },
        },
        "overall": _summarize(records),
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(split_payload, ensure_ascii=True, indent=2), encoding="utf-8")

    print(f"Wrote task-disjoint split to {output_path}.")
    for split_name in ("train", "val", "test"):
        summary = split_payload["splits"][split_name]["summary"]
        print(f"{split_name}: tasks={summary['tasks']} pairs={summary['pairs']} labels={summary['labels']}")


if __name__ == "__main__":
    main()
