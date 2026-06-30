"""Run one GraphMeta benchmark maintenance cycle.

The cycle is intentionally conservative by default: it repairs unpaired source
traces, refreshes graph/report/split/coverage outputs, evaluates lightweight
baselines, and rewrites paper tables. MetaGPT expansion and GNN training are
opt-in because they spend API budget and/or more runtime.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from plan_metagpt_batch import DEFAULT_MR_TYPES, _write_markdown as _write_plan_markdown, plan_metagpt_batch
from plan_metagpt_source_batch import _write_markdown as _write_source_plan_markdown, plan_source_batch


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _read_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _format_cmd(cmd: list[str]) -> str:
    return " ".join(cmd)


def _run(cmd: list[str], dry_run: bool) -> dict[str, Any]:
    started = time.time()
    record: dict[str, Any] = {
        "cmd": cmd,
        "cmd_text": _format_cmd(cmd),
        "started_at": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
        "dry_run": dry_run,
    }
    print(("dry_run=" if dry_run else "running=") + record["cmd_text"], flush=True)
    if dry_run:
        record.update({"returncode": 0, "duration_sec": 0.0})
        return record

    completed = subprocess.run(cmd, cwd=PROJECT_ROOT, check=False)
    ended = time.time()
    record.update(
        {
            "returncode": int(completed.returncode),
            "duration_sec": round(ended - started, 3),
        }
    )
    if completed.returncode != 0:
        raise RuntimeError(f"Command failed with returncode={completed.returncode}: {record['cmd_text']}")
    return record


def _python_cmd(*parts: str) -> list[str]:
    return [sys.executable, "-B", *parts]


def _split_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _metric(metrics: dict[str, Any], key: str) -> float | None:
    value = metrics.get(key)
    if value is None:
        return None
    try:
        return round(float(value), 4)
    except (TypeError, ValueError):
        return None


def _baseline_summary(path: str | Path) -> dict[str, Any]:
    report = _read_json(path)
    summary: dict[str, Any] = {}
    for scenario in report.get("scenarios", []):
        name = scenario.get("scenario")
        graphmeta = scenario.get("methods", {}).get("graphmeta_tabular", {}).get("test", {})
        if name and graphmeta:
            summary[name] = {
                "balanced_accuracy": _metric(graphmeta, "balanced_accuracy"),
                "roc_auc": _metric(graphmeta, "roc_auc"),
                "specificity": _metric(graphmeta, "specificity"),
            }
    return summary


def _gnn_summary(path: str | Path) -> dict[str, Any]:
    report = _read_json(path)
    metrics = report.get("test", {})
    if not metrics:
        return {}
    return {
        "balanced_accuracy": _metric(metrics, "balanced_accuracy"),
        "roc_auc": _metric(metrics, "roc_auc"),
        "specificity": _metric(metrics, "specificity"),
        "f1": _metric(metrics, "f1"),
    }


def _write_markdown(path: str | Path, report: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    benchmark = report.get("benchmark_after", {})
    coverage = report.get("coverage_after", {})
    lines = [
        "# GraphMeta Benchmark Cycle Report",
        "",
        f"- Started: `{report.get('started_at')}`",
        f"- Ended: `{report.get('ended_at')}`",
        f"- Dry run: `{report.get('dry_run')}`",
        f"- Commands: `{len(report.get('commands', []))}`",
        "",
    ]
    metagpt_plan = report.get("metagpt_plan") or {}
    source_plan = report.get("metagpt_source_plan") or {}
    if source_plan:
        lines.extend(
            [
                "## MetaGPT Source Plan",
                "",
                f"- Planned tasks: `{source_plan.get('planned_task_count', 0)}`",
                f"- Available candidates: `{source_plan.get('available_candidates', 0)}`",
                "",
            ]
        )
        for run in source_plan.get("planned_runs", []):
            lines.append(f"- `{run.get('task_id')}` ({run.get('prompt_chars')} chars)")
        lines.append("")
    if metagpt_plan:
        lines.extend(
            [
                "## MetaGPT Plan",
                "",
                f"- Planned tasks: `{metagpt_plan.get('planned_task_count', 0)}`",
                f"- MR priority: `{', '.join(metagpt_plan.get('mr_priority', []))}`",
                "",
            ]
        )
        for run in metagpt_plan.get("planned_runs", []):
            lines.append(
                f"- `{run.get('mr_type')}`: `{', '.join(run.get('task_ids', []))}` "
                f"(current={run.get('current_normal_count')}, available={run.get('available_candidates')})"
            )
        lines.append("")
    lines.extend(
        [
            "## Benchmark",
            "",
            f"- Graph pairs: `{benchmark.get('graph_pairs', 'n/a')}`",
            f"- Task IDs: `{len(benchmark.get('task_ids', [])) if benchmark else 'n/a'}`",
            f"- Platforms: `{benchmark.get('platforms', {})}`",
            f"- Labels: `{benchmark.get('labels', {})}`",
            f"- Normal real MR pairs: `{coverage.get('normal_real_mr_pairs', 'n/a')}`",
            "",
            "## Metrics",
            "",
            f"- Tabular baselines: `{report.get('baseline_summary', {})}`",
            f"- GNN with benign: `{report.get('gnn_with_benign', {})}`",
            f"- GNN without benign: `{report.get('gnn_without_benign', {})}`",
            "",
            "## Commands",
            "",
            "| Step | Return Code | Duration | Command |",
            "| ---: | ---: | ---: | --- |",
        ]
    )
    for idx, command in enumerate(report.get("commands", []), start=1):
        lines.append(
            f"| {idx} | {command.get('returncode')} | {command.get('duration_sec')} | "
            f"`{command.get('cmd_text')}` |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _append_metagpt_expansion(args: argparse.Namespace, commands: list[list[str]]) -> dict[str, Any]:
    if args.auto_metagpt:
        plan = plan_metagpt_batch(
            trace_jsonl=args.metagpt_trace_jsonl,
            source_manifest=args.source_manifest,
            mr_manifest=args.mr_manifest,
            coverage_json=args.coverage_json,
            mr_types=_split_csv(args.auto_mr_types),
            per_mr_limit=args.auto_per_mr_limit,
            total_limit=args.auto_total_limit,
            skip_attempted=args.skip_attempted,
            require_source_ok=args.require_source_ok,
        )
        _write_json(args.metagpt_plan_json, plan)
        _write_plan_markdown(args.metagpt_plan_md, plan)
        for run in plan.get("planned_runs", []):
            task_ids = ",".join(run.get("task_ids", []))
            if not task_ids:
                continue
            cmd = _python_cmd(
                "scripts/run_metagpt_traces.py",
                "--config",
                args.config,
                "--mr-types",
                str(run.get("mr_type", "")),
                "--task-ids",
                task_ids,
                "--per-task-timeout",
                str(args.metagpt_timeout),
            )
            if args.skip_attempted:
                cmd.append("--skip-attempted")
            commands.append(cmd)
        return plan

    mr_types = _split_csv(args.metagpt_mr_types)
    if not mr_types or args.metagpt_limit <= 0:
        return {}
    for mr_type in mr_types:
        cmd = _python_cmd(
            "scripts/run_metagpt_traces.py",
            "--config",
            args.config,
            "--mr-types",
            mr_type,
            "--limit",
            str(args.metagpt_limit),
            "--per-task-timeout",
            str(args.metagpt_timeout),
        )
        if args.skip_attempted:
            cmd.append("--skip-attempted")
        commands.append(cmd)
    return {}


def _append_metagpt_source_expansion(args: argparse.Namespace, commands: list[list[str]]) -> dict[str, Any]:
    if not args.auto_source:
        return {}
    plan = plan_source_batch(
        trace_jsonl=args.metagpt_trace_jsonl,
        source_manifest=args.source_manifest,
        platforms=set(_split_csv(args.source_platforms)),
        limit=args.source_limit,
        skip_attempted=args.skip_attempted,
    )
    _write_json(args.metagpt_source_plan_json, plan)
    _write_source_plan_markdown(args.metagpt_source_plan_md, plan)
    task_ids = ",".join(item["task_id"] for item in plan.get("planned_runs", []))
    if task_ids:
        cmd = _python_cmd(
            "scripts/run_metagpt_traces.py",
            "--config",
            args.config,
            "--source",
            "--task-ids",
            task_ids,
            "--per-task-timeout",
            str(args.source_timeout),
        )
        if args.skip_attempted:
            cmd.append("--skip-attempted")
        commands.append(cmd)
    return plan


def _append_refresh(commands: list[list[str]], args: argparse.Namespace) -> None:
    commands.extend(
        [
            _python_cmd("scripts/build_graph_pairs.py", "--config", args.config),
            _python_cmd(
                "scripts/report_benchmark.py",
                "--graphs-dir",
                args.graphs_dir,
                "--output-json",
                args.benchmark_json,
                "--output-md",
                args.benchmark_md,
            ),
            _python_cmd(
                "scripts/create_graph_splits.py",
                "--graphs-dir",
                args.graphs_dir,
                "--output",
                args.split_file,
                "--seed",
                str(args.seed),
            ),
            _python_cmd(
                "scripts/analyze_mr_coverage.py",
                "--graphs-dir",
                args.graphs_dir,
                "--output-md",
                args.coverage_md,
                "--output-json",
                args.coverage_json,
            ),
        ]
    )


def _append_train_and_tables(commands: list[list[str]], args: argparse.Namespace) -> None:
    if not args.skip_baselines:
        commands.append(
            _python_cmd(
                "scripts/evaluate_baselines.py",
                "--graphs-dir",
                args.graphs_dir,
                "--split-file",
                args.split_file,
                "--output-json",
                args.baseline_json,
                "--output-md",
                args.baseline_md,
            )
        )
        commands.append(
            _python_cmd(
                "scripts/evaluate_literature_baselines.py",
                "--graphs-dir",
                args.graphs_dir,
                "--split-file",
                args.split_file,
                "--output-json",
                args.literature_baseline_json,
                "--output-md",
                args.literature_baseline_md,
            )
        )

    if args.train:
        commands.append(
            _python_cmd(
                "scripts/train_eval.py",
                "--config",
                args.config,
                "--split-file",
                args.split_file,
                "--loss",
                "bce",
                "--epochs",
                str(args.with_benign_epochs),
                "--output-json",
                args.gnn_with_benign_json,
            )
        )
        commands.append(
            _python_cmd(
                "scripts/train_eval.py",
                "--config",
                args.config,
                "--split-file",
                args.split_file,
                "--loss",
                "bce",
                "--exclude-synthetic-benign",
                "--epochs",
                str(args.no_benign_epochs),
                "--output-json",
                args.gnn_without_benign_json,
            )
        )

    if not args.skip_paper_tables:
        commands.append(_python_cmd("scripts/write_paper_experiment_tables.py", "--output", args.paper_tables_md))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--metagpt-mr-types", type=str, default="")
    parser.add_argument("--metagpt-limit", type=int, default=0, help="Number of MetaGPT tasks to run per MR type.")
    parser.add_argument("--metagpt-timeout", type=int, default=240)
    parser.add_argument("--auto-metagpt", action="store_true", help="Plan the next MetaGPT batch from current coverage and traces.")
    parser.add_argument("--auto-mr-types", type=str, default=",".join(DEFAULT_MR_TYPES))
    parser.add_argument("--auto-per-mr-limit", type=int, default=1)
    parser.add_argument("--auto-total-limit", type=int, default=4)
    parser.add_argument("--auto-source", action="store_true", help="Plan and run new source/mr0 traces before MR expansion.")
    parser.add_argument("--source-limit", type=int, default=2)
    parser.add_argument("--source-timeout", type=int, default=420)
    parser.add_argument("--source-platforms", type=str, default="verified")
    parser.add_argument("--skip-attempted", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--require-source-ok", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--repair-top", type=int, default=5)
    parser.add_argument("--repair-timeout", type=int, default=420)
    parser.add_argument("--skip-repair", action="store_true")
    parser.add_argument("--skip-refresh", action="store_true")
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--skip-paper-tables", action="store_true")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--with-benign-epochs", type=int, default=8)
    parser.add_argument("--no-benign-epochs", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--graphs-dir", type=str, default="data/graphs")
    parser.add_argument("--split-file", type=str, default="data/output/splits/default_split.json")
    parser.add_argument("--metagpt-trace-jsonl", type=str, default="data/traces/metagpt/metagpt_traces.jsonl")
    parser.add_argument("--source-manifest", type=str, default="data/output/source_task_manifest.jsonl")
    parser.add_argument("--mr-manifest", type=str, default="data/output/mr_task_manifest.jsonl")
    parser.add_argument("--benchmark-json", type=str, default="data/output/benchmark_report.json")
    parser.add_argument("--benchmark-md", type=str, default="data/output/benchmark_report.md")
    parser.add_argument("--coverage-json", type=str, default="data/output/experiments/mr_anomaly_coverage.json")
    parser.add_argument("--coverage-md", type=str, default="data/output/experiments/mr_anomaly_coverage.md")
    parser.add_argument("--baseline-json", type=str, default="data/output/experiments/baseline_ablation_report.json")
    parser.add_argument("--baseline-md", type=str, default="data/output/experiments/baseline_ablation_report.md")
    parser.add_argument("--literature-baseline-json", type=str, default="data/output/experiments/literature_baseline_report.json")
    parser.add_argument("--literature-baseline-md", type=str, default="data/output/experiments/literature_baseline_report.md")
    parser.add_argument("--gnn-with-benign-json", type=str, default="data/output/experiments/gnn_with_benign_report.json")
    parser.add_argument("--gnn-without-benign-json", type=str, default="data/output/experiments/gnn_without_benign_report.json")
    parser.add_argument("--paper-tables-md", type=str, default="data/output/experiments/paper_experiment_tables.md")
    parser.add_argument("--metagpt-plan-json", type=str, default="data/output/experiments/metagpt_batch_plan.json")
    parser.add_argument("--metagpt-plan-md", type=str, default="data/output/experiments/metagpt_batch_plan.md")
    parser.add_argument("--metagpt-source-plan-json", type=str, default="data/output/experiments/metagpt_source_batch_plan.json")
    parser.add_argument("--metagpt-source-plan-md", type=str, default="data/output/experiments/metagpt_source_batch_plan.md")
    parser.add_argument("--cycle-json", type=str, default="data/output/experiments/benchmark_cycle_report.json")
    parser.add_argument("--cycle-md", type=str, default="data/output/experiments/benchmark_cycle_report.md")
    args = parser.parse_args()

    started = time.time()
    commands: list[list[str]] = []
    metagpt_source_plan = _append_metagpt_source_expansion(args, commands)
    metagpt_plan = _append_metagpt_expansion(args, commands)

    if not args.skip_repair:
        repair_cmd = _python_cmd(
            "scripts/repair_unpaired_sources.py",
            "--config",
            args.config,
            "--top",
            str(args.repair_top),
            "--per-task-timeout",
            str(args.repair_timeout),
        )
        commands.append(repair_cmd)

    if not args.skip_refresh:
        _append_refresh(commands, args)

    _append_train_and_tables(commands, args)

    records = []
    for cmd in commands:
        records.append(_run(cmd, args.dry_run))

    ended = time.time()
    report = {
        "started_at": datetime.fromtimestamp(started).isoformat(timespec="seconds"),
        "ended_at": datetime.fromtimestamp(ended).isoformat(timespec="seconds"),
        "duration_sec": round(ended - started, 3),
        "dry_run": bool(args.dry_run),
        "metagpt_mr_types": _split_csv(args.metagpt_mr_types),
        "metagpt_limit": args.metagpt_limit,
        "metagpt_source_plan": metagpt_source_plan,
        "metagpt_plan": metagpt_plan,
        "commands": records,
        "benchmark_after": _read_json(args.benchmark_json),
        "coverage_after": _read_json(args.coverage_json),
        "baseline_summary": _baseline_summary(args.baseline_json),
        "gnn_with_benign": _gnn_summary(args.gnn_with_benign_json),
        "gnn_without_benign": _gnn_summary(args.gnn_without_benign_json),
    }
    _write_json(args.cycle_json, report)
    _write_markdown(args.cycle_md, report)
    print(f"Wrote cycle JSON report to {args.cycle_json}.")
    print(f"Wrote cycle Markdown report to {args.cycle_md}.")


if __name__ == "__main__":
    main()
