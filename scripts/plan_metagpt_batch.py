"""Plan the next high-yield MetaGPT MR expansion batch."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


SOURCE_MR_TYPES = {"mr0_identity", "source", "baseline"}
MIN_METAGPT_ARTIFACTS = 1
DEFAULT_MR_TYPES = [
    "mr1_noise",
    "mr2_constraints",
    "mr3_observer",
    "mr4_role_alias",
    "mr5_paraphrase",
    "mr6_style_transfer",
]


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


def _read_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _status_ok(trace: dict[str, Any]) -> bool:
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


def _mr_task_id(trace: dict[str, Any]) -> str:
    metadata = trace.get("metadata") if isinstance(trace.get("metadata"), dict) else {}
    return str(metadata.get("mr_task_id") or trace.get("trace_id") or "")


def _task_id(row: dict[str, Any]) -> str:
    return str(row.get("source_task_id") or row.get("task_id") or "")


def _load_trace_index(trace_jsonl: str | Path) -> dict[str, Any]:
    attempted_mr_task_ids: set[str] = set()
    completed_mr_task_ids: set[str] = set()
    source_ok_task_ids: set[str] = set()
    completed_mr_by_type: Counter[str] = Counter()
    attempted_by_task: Counter[str] = Counter()
    completed_by_task: Counter[str] = Counter()

    for trace in _load_jsonl(trace_jsonl):
        task_id = _task_id(trace)
        mr_type = _mr_type(trace)
        mr_task_id = _mr_task_id(trace)
        if mr_task_id:
            attempted_mr_task_ids.add(mr_task_id)
        attempted_by_task[task_id] += 1
        if _status_ok(trace):
            if mr_task_id:
                completed_mr_task_ids.add(mr_task_id)
            completed_by_task[task_id] += 1
            if mr_type in SOURCE_MR_TYPES:
                source_ok_task_ids.add(task_id)
            else:
                completed_mr_by_type[mr_type] += 1

    return {
        "attempted_mr_task_ids": attempted_mr_task_ids,
        "completed_mr_task_ids": completed_mr_task_ids,
        "source_ok_task_ids": source_ok_task_ids,
        "completed_mr_by_type": completed_mr_by_type,
        "attempted_by_task": attempted_by_task,
        "completed_by_task": completed_by_task,
    }


def _normal_counts(coverage_json: str | Path) -> dict[str, int]:
    coverage = _read_json(coverage_json)
    counts = coverage.get("normal_counts")
    if isinstance(counts, dict):
        return {str(key): int(value) for key, value in counts.items()}
    return {}


def _source_order(source_manifest: str | Path, source_ok_task_ids: set[str]) -> dict[str, int]:
    order: dict[str, int] = {}
    for idx, row in enumerate(_load_jsonl(source_manifest)):
        task_id = _task_id(row)
        if task_id in source_ok_task_ids and task_id not in order:
            order[task_id] = idx
    return order


def _candidate_rows(
    mr_manifest: str | Path,
    allowed_mr_types: set[str],
    source_ok_task_ids: set[str],
    attempted_mr_task_ids: set[str],
    completed_mr_task_ids: set[str],
    skip_attempted: bool,
    require_source_ok: bool,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for row in _load_jsonl(mr_manifest):
        task_id = _task_id(row)
        mr_type = str(row.get("mr_type", ""))
        mr_task_id = str(row.get("mr_task_id", ""))
        if mr_type not in allowed_mr_types:
            continue
        if require_source_ok and task_id not in source_ok_task_ids:
            continue
        if skip_attempted and mr_task_id in attempted_mr_task_ids:
            continue
        if not skip_attempted and mr_task_id in completed_mr_task_ids:
            continue
        candidates.append(row)
    return candidates


def plan_metagpt_batch(
    trace_jsonl: str | Path,
    source_manifest: str | Path,
    mr_manifest: str | Path,
    coverage_json: str | Path,
    mr_types: list[str],
    per_mr_limit: int,
    total_limit: int,
    skip_attempted: bool,
    require_source_ok: bool,
) -> dict[str, Any]:
    trace_index = _load_trace_index(trace_jsonl)
    normal_counts = _normal_counts(coverage_json)
    source_order = _source_order(source_manifest, trace_index["source_ok_task_ids"])
    allowed_mr_types = set(mr_types)
    candidates = _candidate_rows(
        mr_manifest,
        allowed_mr_types,
        trace_index["source_ok_task_ids"],
        trace_index["attempted_mr_task_ids"],
        trace_index["completed_mr_task_ids"],
        skip_attempted,
        require_source_ok,
    )
    candidates_by_mr: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in candidates:
        candidates_by_mr[str(row.get("mr_type", ""))].append(row)

    for rows in candidates_by_mr.values():
        rows.sort(
            key=lambda row: (
                trace_index["attempted_by_task"][_task_id(row)],
                source_order.get(_task_id(row), 10**9),
                _task_id(row),
            )
        )

    planned_runs: list[dict[str, Any]] = []
    selected_total = 0
    mr_priority = sorted(
        mr_types,
        key=lambda mr_type: (
            normal_counts.get(mr_type, trace_index["completed_mr_by_type"].get(mr_type, 0)),
            mr_types.index(mr_type),
        ),
    )
    for mr_type in mr_priority:
        if total_limit > 0 and selected_total >= total_limit:
            break
        available = candidates_by_mr.get(mr_type, [])
        if not available:
            continue
        budget = per_mr_limit if per_mr_limit > 0 else len(available)
        if total_limit > 0:
            budget = min(budget, total_limit - selected_total)
        selected = available[:budget]
        if not selected:
            continue
        planned_runs.append(
            {
                "mr_type": mr_type,
                "task_ids": [_task_id(row) for row in selected],
                "mr_task_ids": [str(row.get("mr_task_id", "")) for row in selected],
                "current_normal_count": normal_counts.get(
                    mr_type,
                    trace_index["completed_mr_by_type"].get(mr_type, 0),
                ),
                "available_candidates": len(available),
            }
        )
        selected_total += len(selected)

    return {
        "trace_jsonl": str(trace_jsonl),
        "source_manifest": str(source_manifest),
        "mr_manifest": str(mr_manifest),
        "coverage_json": str(coverage_json),
        "mr_types": mr_types,
        "skip_attempted": skip_attempted,
        "require_source_ok": require_source_ok,
        "source_ok_task_count": len(trace_index["source_ok_task_ids"]),
        "normal_counts": normal_counts,
        "mr_priority": mr_priority,
        "planned_runs": planned_runs,
        "planned_task_count": selected_total,
    }


def _write_markdown(path: str | Path, plan: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# MetaGPT Batch Plan",
        "",
        f"- Planned tasks: `{plan.get('planned_task_count', 0)}`",
        f"- Source-ok task count: `{plan.get('source_ok_task_count', 0)}`",
        f"- Skip attempted: `{plan.get('skip_attempted')}`",
        f"- Require source OK: `{plan.get('require_source_ok')}`",
        f"- MR priority: `{', '.join(plan.get('mr_priority', []))}`",
        "",
        "| Rank | MR Type | Selected Tasks | Current Normal Count | Available Candidates |",
        "| ---: | --- | --- | ---: | ---: |",
    ]
    for rank, run in enumerate(plan.get("planned_runs", []), start=1):
        lines.append(
            f"| {rank} | `{run['mr_type']}` | `{', '.join(run['task_ids'])}` | "
            f"{run['current_normal_count']} | {run['available_candidates']} |"
        )
    if not plan.get("planned_runs"):
        lines.append("| - | - | - | 0 | 0 |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-jsonl", type=str, default="data/traces/metagpt/metagpt_traces.jsonl")
    parser.add_argument("--source-manifest", type=str, default="data/output/source_task_manifest.jsonl")
    parser.add_argument("--mr-manifest", type=str, default="data/output/mr_task_manifest.jsonl")
    parser.add_argument("--coverage-json", type=str, default="data/output/experiments/mr_anomaly_coverage.json")
    parser.add_argument("--mr-types", type=str, default=",".join(DEFAULT_MR_TYPES))
    parser.add_argument("--per-mr-limit", type=int, default=1)
    parser.add_argument("--total-limit", type=int, default=0)
    parser.add_argument("--skip-attempted", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--require-source-ok", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-json", type=str, default="data/output/experiments/metagpt_batch_plan.json")
    parser.add_argument("--output-md", type=str, default="data/output/experiments/metagpt_batch_plan.md")
    args = parser.parse_args()

    plan = plan_metagpt_batch(
        trace_jsonl=args.trace_jsonl,
        source_manifest=args.source_manifest,
        mr_manifest=args.mr_manifest,
        coverage_json=args.coverage_json,
        mr_types=_split_csv(args.mr_types),
        per_mr_limit=args.per_mr_limit,
        total_limit=args.total_limit,
        skip_attempted=args.skip_attempted,
        require_source_ok=args.require_source_ok,
    )
    _write_json(args.output_json, plan)
    _write_markdown(args.output_md, plan)
    print(f"planned_task_count={plan['planned_task_count']}")
    for run in plan["planned_runs"]:
        print(
            f"{run['mr_type']}: task_ids={','.join(run['task_ids'])} "
            f"current_normal_count={run['current_normal_count']} available={run['available_candidates']}"
        )
    print(f"Wrote JSON plan to {args.output_json}.")
    print(f"Wrote Markdown plan to {args.output_md}.")


if __name__ == "__main__":
    main()
