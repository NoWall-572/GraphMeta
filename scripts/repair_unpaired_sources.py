"""Rerun high-yield source/mr0 traces that unlock completed MR pairs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from find_unpaired_sources import _load_jsonl, _load_source_manifest, _write_markdown, find_candidates


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _scan(
    trace_jsonl: Path,
    source_manifest: Path,
    min_completed_mrs: int,
    top: int,
) -> list[dict[str, Any]]:
    traces = _load_jsonl(trace_jsonl)
    manifest = _load_source_manifest(source_manifest)
    candidates = find_candidates(traces, manifest, min_completed_mrs)
    if top > 0:
        candidates = candidates[:top]
    return candidates


def _run_source_rerun(config: str, task_id: str, per_task_timeout: int) -> int:
    cmd = [
        sys.executable,
        "-B",
        "scripts/run_metagpt_traces.py",
        "--config",
        config,
        "--source",
        "--task-ids",
        task_id,
        "--rerun-existing",
        "--per-task-timeout",
        str(per_task_timeout),
    ]
    print("running=" + " ".join(cmd), flush=True)
    completed = subprocess.run(cmd, cwd=PROJECT_ROOT, check=False)
    return int(completed.returncode)


def _refresh_outputs(config: str) -> None:
    commands = [
        [
            sys.executable,
            "-B",
            "scripts/build_graph_pairs.py",
            "--config",
            config,
        ],
        [
            sys.executable,
            "-B",
            "scripts/report_benchmark.py",
            "--graphs-dir",
            "data/graphs",
            "--output-json",
            "data/output/benchmark_report.json",
            "--output-md",
            "data/output/benchmark_report.md",
        ],
        [
            sys.executable,
            "-B",
            "scripts/create_graph_splits.py",
            "--graphs-dir",
            "data/graphs",
            "--output",
            "data/output/splits/default_split.json",
            "--seed",
            "42",
        ],
        [
            sys.executable,
            "-B",
            "scripts/analyze_mr_coverage.py",
            "--graphs-dir",
            "data/graphs",
            "--output-md",
            "data/output/experiments/mr_anomaly_coverage.md",
            "--output-json",
            "data/output/experiments/mr_anomaly_coverage.json",
        ],
    ]
    for cmd in commands:
        print("refreshing=" + " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--trace-jsonl", type=str, default="data/traces/metagpt/metagpt_traces.jsonl")
    parser.add_argument("--source-manifest", type=str, default="data/output/source_task_manifest.jsonl")
    parser.add_argument("--output-json", type=str, default="data/output/experiments/unpaired_source_candidates.json")
    parser.add_argument("--output-md", type=str, default="data/output/experiments/unpaired_source_candidates.md")
    parser.add_argument("--repair-log-json", type=str, default="data/output/experiments/unpaired_source_repair_log.json")
    parser.add_argument("--min-completed-mrs", type=int, default=1)
    parser.add_argument("--top", type=int, default=5)
    parser.add_argument("--per-task-timeout", type=int, default=420)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--refresh", action="store_true", help="Refresh graph/report/split/MR coverage after reruns.")
    args = parser.parse_args()

    trace_jsonl = Path(args.trace_jsonl)
    source_manifest = Path(args.source_manifest)
    output_json = Path(args.output_json)
    output_md = Path(args.output_md)

    candidates = _scan(trace_jsonl, source_manifest, args.min_completed_mrs, args.top)
    _write_json(output_json, candidates)
    _write_markdown(output_md, candidates)

    print(f"initial_candidates={len(candidates)}")
    for rank, item in enumerate(candidates, start=1):
        print(
            f"{rank}. task_id={item['task_id']} completed_mr_count={item['completed_mr_count']} "
            f"mr_types={','.join(item['completed_mr_types'])}"
        )

    if args.dry_run or not candidates:
        if args.dry_run and candidates:
            task_ids = ",".join(item["task_id"] for item in candidates)
            print(
                "dry_run_command="
                f"python scripts/run_metagpt_traces.py --config {args.config} --source "
                f"--task-ids {task_ids} --rerun-existing --per-task-timeout {args.per_task_timeout}"
            )
        if args.refresh and not args.dry_run:
            _refresh_outputs(args.config)
        print(f"Wrote JSON report to {output_json}.")
        print(f"Wrote Markdown report to {output_md}.")
        return

    results: list[dict[str, Any]] = []
    for item in candidates:
        task_id = str(item["task_id"])
        returncode = _run_source_rerun(args.config, task_id, args.per_task_timeout)
        results.append(
            {
                "task_id": task_id,
                "completed_mr_count": item["completed_mr_count"],
                "completed_mr_types": item["completed_mr_types"],
                "returncode": returncode,
            }
        )

    remaining = _scan(trace_jsonl, source_manifest, args.min_completed_mrs, args.top)
    repair_log = {
        "initial_candidates": candidates,
        "rerun_results": results,
        "remaining_candidates": remaining,
    }
    _write_json(Path(args.repair_log_json), repair_log)
    _write_json(output_json, remaining)
    _write_markdown(output_md, remaining)

    print(f"rerun_results={results}")
    print(f"remaining_candidates={len(remaining)}")
    if args.refresh:
        _refresh_outputs(args.config)
    print(f"Wrote repair log to {args.repair_log_json}.")
    print(f"Wrote JSON report to {output_json}.")
    print(f"Wrote Markdown report to {output_md}.")


if __name__ == "__main__":
    main()
