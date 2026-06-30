"""Find tasks with completed MR traces but no usable source/mr0 trace."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


SOURCE_MR_TYPES = {"mr0_identity", "source", "baseline"}
MIN_METAGPT_ARTIFACTS = 1


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _is_completed(trace: dict[str, Any]) -> bool:
    metadata = trace.get("metadata") if isinstance(trace.get("metadata"), dict) else {}
    status = str(metadata.get("status", "")).lower()
    returncode = str(metadata.get("returncode", "0"))
    if status not in {"", "completed"} or returncode != "0":
        return False
    try:
        artifact_count = int(metadata.get("artifact_count", MIN_METAGPT_ARTIFACTS))
    except (TypeError, ValueError):
        artifact_count = 0
    return artifact_count >= MIN_METAGPT_ARTIFACTS


def _mr_type(trace: dict[str, Any]) -> str:
    metadata = trace.get("metadata") if isinstance(trace.get("metadata"), dict) else {}
    return str(metadata.get("mr_type", ""))


def _source_task_id(trace: dict[str, Any]) -> str:
    metadata = trace.get("metadata") if isinstance(trace.get("metadata"), dict) else {}
    return str(metadata.get("source_task_id") or trace.get("task_id") or "")


def _attempt_status(trace: dict[str, Any]) -> dict[str, str]:
    metadata = trace.get("metadata") if isinstance(trace.get("metadata"), dict) else {}
    return {
        "trace_id": str(trace.get("trace_id", "")),
        "mr_type": _mr_type(trace),
        "status": str(metadata.get("status", "")),
        "returncode": str(metadata.get("returncode", "")),
    }


def _load_source_manifest(path: Path) -> dict[str, dict[str, Any]]:
    manifest: dict[str, dict[str, Any]] = {}
    for row in _load_jsonl(path):
        task_id = str(row.get("source_task_id") or row.get("task_id") or "")
        if task_id:
            manifest[task_id] = row
    return manifest


def find_candidates(
    traces: list[dict[str, Any]],
    source_manifest: dict[str, dict[str, Any]],
    min_completed_mrs: int,
) -> list[dict[str, Any]]:
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for trace in traces:
        task_id = _source_task_id(trace)
        if task_id:
            by_task[task_id].append(trace)

    candidates: list[dict[str, Any]] = []
    for task_id, task_traces in by_task.items():
        source_traces = [trace for trace in task_traces if _mr_type(trace) in SOURCE_MR_TYPES]
        source_ok = any(_is_completed(trace) for trace in source_traces)
        completed_mrs = [
            trace
            for trace in task_traces
            if _mr_type(trace) not in SOURCE_MR_TYPES and _is_completed(trace)
        ]
        if source_ok or len(completed_mrs) < min_completed_mrs:
            continue

        completed_mr_types = sorted({_mr_type(trace) for trace in completed_mrs})
        manifest_row = source_manifest.get(task_id, {})
        candidates.append(
            {
                "task_id": task_id,
                "platform": str(manifest_row.get("platform", "")),
                "source_mr_task_id": str(manifest_row.get("mr_task_id", "")),
                "completed_mr_count": len(completed_mrs),
                "completed_mr_types": completed_mr_types,
                "source_attempt_count": len(source_traces),
                "source_attempts": [_attempt_status(trace) for trace in source_traces],
            }
        )

    candidates.sort(
        key=lambda item: (
            int(item["completed_mr_count"]),
            len(item["completed_mr_types"]),
            item["task_id"],
        ),
        reverse=True,
    )
    return candidates


def _write_markdown(path: Path, candidates: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Unpaired Source Candidates",
        "",
        "Tasks where at least one MR trace completed but no completed source/mr0 trace is available.",
        "",
        "| Rank | Task ID | Completed MRs | MR Types | Source Attempts |",
        "| ---: | --- | ---: | --- | --- |",
    ]
    for rank, item in enumerate(candidates, start=1):
        attempts = "; ".join(
            f"{attempt['mr_type']}:{attempt['status'] or 'legacy'}:{attempt['returncode'] or 'NA'}"
            for attempt in item["source_attempts"]
        )
        lines.append(
            f"| {rank} | `{item['task_id']}` | {item['completed_mr_count']} | "
            f"`{', '.join(item['completed_mr_types'])}` | `{attempts}` |"
        )
    if not candidates:
        lines.append("| - | - | 0 | - | - |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-jsonl", type=str, default="data/traces/metagpt/metagpt_traces.jsonl")
    parser.add_argument("--source-manifest", type=str, default="data/output/source_task_manifest.jsonl")
    parser.add_argument("--output-json", type=str, default="data/output/experiments/unpaired_source_candidates.json")
    parser.add_argument("--output-md", type=str, default="data/output/experiments/unpaired_source_candidates.md")
    parser.add_argument("--min-completed-mrs", type=int, default=1)
    parser.add_argument("--top", type=int, default=0)
    args = parser.parse_args()

    traces = _load_jsonl(Path(args.trace_jsonl))
    source_manifest = _load_source_manifest(Path(args.source_manifest))
    candidates = find_candidates(traces, source_manifest, args.min_completed_mrs)
    if args.top > 0:
        candidates = candidates[: args.top]

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(candidates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_markdown(Path(args.output_md), candidates)

    task_ids = ",".join(item["task_id"] for item in candidates)
    print(f"candidates={len(candidates)}")
    if task_ids:
        print(f"task_ids={task_ids}")
        print(
            "rerun_command="
            f"python scripts/run_metagpt_traces.py --config configs/default.yaml --source "
            f"--task-ids {task_ids} --rerun-existing --per-task-timeout 420"
        )
    print(f"Wrote JSON report to {output_json}.")
    print(f"Wrote Markdown report to {args.output_md}.")


if __name__ == "__main__":
    main()
