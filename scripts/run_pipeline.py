"""Pipeline entrypoint for GraphMeta prototype."""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import sys
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graphmeta import load_config
from graphmeta.io.datasets import iter_tasks
from graphmeta.mr import generate_mr_tasks, generate_source_task
from graphmeta.graph.build import build_graph_pair
from graphmeta.schema import Trace
from graphmeta.io.trace_pairs import build_graph_pairs_from_traces


def _mr_allowlist(platform: str) -> set[str]:
    platform_key = platform.lower()
    if platform_key in {"metagpt", "chatdev"}:
        return {
            "mr1_noise",
            "mr2_constraints",
            "mr3_observer",
            "mr4_role_alias",
            "mr5_paraphrase",
            "mr6_style_transfer",
        }
    return {
        "mr1_noise",
        "mr2_constraints",
        "mr3_observer",
        "mr4_role_alias",
        "mr5_paraphrase",
        "mr6_style_transfer",
        "mr7_viewport_reset",
        "mr8_initial_state_shift",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = Path(config.project.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir = Path(config.data.graphs_dir)
    graphs_dir.mkdir(parents=True, exist_ok=True)
    raw_graphs_dir = graphs_dir / "raw"
    raw_graphs_dir.mkdir(parents=True, exist_ok=True)

    tasks = list(
        iter_tasks(
            config.data.max_tasks_per_platform,
            cache_dir=config.data.cache_dir,
            verified_limit=config.data.max_verified_tasks,
            multimodal_limit=config.data.max_multimodal_tasks,
        )
    )

    source_tasks = [generate_source_task(task) for task in tasks]
    mr_enabled = config.mr.get("enabled", [])
    mr_tasks = []
    for task in tasks:
        allowed = _mr_allowlist(task.platform)
        enabled = [mr for mr in mr_enabled if mr in allowed]
        mr_tasks.extend(generate_mr_tasks(task, enabled))

    manifest_path = output_dir / "task_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for task in tasks:
            handle.write(json.dumps(task.__dict__, ensure_ascii=True) + "\n")

    mr_manifest_path = output_dir / "mr_task_manifest.jsonl"
    with mr_manifest_path.open("w", encoding="utf-8") as handle:
        for task in mr_tasks:
            handle.write(json.dumps(task.__dict__, ensure_ascii=True) + "\n")

    source_manifest_path = output_dir / "source_task_manifest.jsonl"
    with source_manifest_path.open("w", encoding="utf-8") as handle:
        for task in source_tasks:
            handle.write(json.dumps(task.__dict__, ensure_ascii=True) + "\n")

    trace_root = Path(config.data.traces_dir)
    has_traces = any(trace_root.rglob("*.jsonl"))
    if has_traces:
        count = build_graph_pairs_from_traces(trace_root, graphs_dir)
    else:
        def _empty_trace(task_id: str, platform: str, trace_id: str) -> Trace:
            return Trace(trace_id=trace_id, platform=platform, task_id=task_id)

        count = 0
        for task in mr_tasks:
            src_trace = _empty_trace(task.source_task_id, task.platform, f"src-{task.source_task_id}")
            fol_trace = _empty_trace(task.source_task_id, task.platform, f"fol-{task.mr_task_id}")
            pair = build_graph_pair(src_trace, fol_trace, label=0, mr_type=task.mr_type)
            payload = {
                "src": pair.src,
                "fol": pair.fol,
                "label": pair.label,
                "mr_type": pair.mr_type,
                "task_id": task.source_task_id,
            }
            out_path = raw_graphs_dir / f"{task.mr_task_id}.pt"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, out_path)
            count += 1

    print(f"Loaded {len(tasks)} tasks for prototype.")
    print(f"Generated {len(mr_tasks)} MR tasks.")
    print(f"Wrote task manifest to {manifest_path}.")
    print(f"Wrote source task manifest to {source_manifest_path}.")
    print(f"Wrote MR task manifest to {mr_manifest_path}.")
    target_dir = graphs_dir if has_traces else raw_graphs_dir
    print(f"Serialized {count} graph pairs to {target_dir}.")


if __name__ == "__main__":
    main()
