"""Plan the next MetaGPT source/mr0 expansion batch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SOURCE_MR_TYPES = {"mr0_identity", "source", "baseline"}
MIN_METAGPT_ARTIFACTS = 1


def _load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    path = Path(path)
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _split_csv(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}


def _task_id(row: dict[str, Any]) -> str:
    return str(row.get("source_task_id") or row.get("task_id") or "")


def _mr_task_id(row: dict[str, Any]) -> str:
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    return str(row.get("mr_task_id") or metadata.get("mr_task_id") or row.get("trace_id") or "")


def _mr_type(row: dict[str, Any]) -> str:
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    return str(row.get("mr_type") or metadata.get("mr_type") or "")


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


def _trace_source_index(trace_jsonl: str | Path) -> dict[str, Any]:
    attempted_task_ids: set[str] = set()
    attempted_mr_task_ids: set[str] = set()
    completed_task_ids: set[str] = set()
    for trace in _load_jsonl(trace_jsonl):
        if _mr_type(trace) not in SOURCE_MR_TYPES:
            continue
        task_id = _task_id(trace)
        mr_task_id = _mr_task_id(trace)
        if task_id:
            attempted_task_ids.add(task_id)
        if mr_task_id:
            attempted_mr_task_ids.add(mr_task_id)
        if task_id and _is_completed(trace):
            completed_task_ids.add(task_id)
    return {
        "attempted_task_ids": attempted_task_ids,
        "attempted_mr_task_ids": attempted_mr_task_ids,
        "completed_task_ids": completed_task_ids,
    }


def plan_source_batch(
    trace_jsonl: str | Path,
    source_manifest: str | Path,
    platforms: set[str],
    limit: int,
    skip_attempted: bool,
) -> dict[str, Any]:
    trace_index = _trace_source_index(trace_jsonl)
    candidates: list[dict[str, Any]] = []
    for index, row in enumerate(_load_jsonl(source_manifest)):
        task_id = _task_id(row)
        mr_task_id = str(row.get("mr_task_id", ""))
        platform = str(row.get("platform", ""))
        if platforms and platform not in platforms:
            continue
        if skip_attempted and (task_id in trace_index["attempted_task_ids"] or mr_task_id in trace_index["attempted_mr_task_ids"]):
            continue
        if not skip_attempted and task_id in trace_index["completed_task_ids"]:
            continue
        prompt = str(row.get("prompt", ""))
        candidates.append(
            {
                "task_id": task_id,
                "mr_task_id": mr_task_id,
                "platform": platform,
                "manifest_index": index,
                "prompt_chars": len(prompt),
                "prompt_preview": prompt[:160].replace("\n", " "),
            }
        )

    candidates.sort(key=lambda item: (int(item["prompt_chars"]), int(item["manifest_index"]), str(item["task_id"])))
    planned = candidates[:limit] if limit > 0 else candidates
    return {
        "trace_jsonl": str(trace_jsonl),
        "source_manifest": str(source_manifest),
        "platforms": sorted(platforms),
        "skip_attempted": skip_attempted,
        "available_candidates": len(candidates),
        "planned_task_count": len(planned),
        "planned_runs": planned,
    }


def _write_markdown(path: str | Path, plan: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# MetaGPT Source Batch Plan",
        "",
        f"- Planned tasks: `{plan.get('planned_task_count', 0)}`",
        f"- Available candidates: `{plan.get('available_candidates', 0)}`",
        f"- Platforms: `{', '.join(plan.get('platforms', []))}`",
        f"- Skip attempted: `{plan.get('skip_attempted')}`",
        "",
        "| Rank | Task ID | Platform | Prompt Chars | Preview |",
        "| ---: | --- | --- | ---: | --- |",
    ]
    for rank, item in enumerate(plan.get("planned_runs", []), start=1):
        lines.append(
            f"| {rank} | `{item['task_id']}` | `{item['platform']}` | "
            f"{item['prompt_chars']} | {item['prompt_preview']} |"
        )
    if not plan.get("planned_runs"):
        lines.append("| - | - | - | 0 | - |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-jsonl", type=str, default="data/traces/metagpt/metagpt_traces.jsonl")
    parser.add_argument("--source-manifest", type=str, default="data/output/source_task_manifest.jsonl")
    parser.add_argument("--platforms", type=str, default="verified")
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--skip-attempted", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-json", type=str, default="data/output/experiments/metagpt_source_batch_plan.json")
    parser.add_argument("--output-md", type=str, default="data/output/experiments/metagpt_source_batch_plan.md")
    args = parser.parse_args()

    plan = plan_source_batch(
        trace_jsonl=args.trace_jsonl,
        source_manifest=args.source_manifest,
        platforms=_split_csv(args.platforms),
        limit=args.limit,
        skip_attempted=args.skip_attempted,
    )
    _write_json(args.output_json, plan)
    _write_markdown(args.output_md, plan)
    print(f"planned_task_count={plan['planned_task_count']}")
    if plan["planned_runs"]:
        print("task_ids=" + ",".join(item["task_id"] for item in plan["planned_runs"]))
    print(f"Wrote JSON plan to {args.output_json}.")
    print(f"Wrote Markdown plan to {args.output_md}.")


if __name__ == "__main__":
    main()
