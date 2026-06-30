"""Summarize GraphMeta paper-readiness status from generated artifacts."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REQUIRED_NORMAL_MRS = [
    "mr0_identity",
    "mr1_noise",
    "mr2_constraints",
    "mr3_observer",
    "mr4_role_alias",
    "mr5_paraphrase",
    "mr6_style_transfer",
    "mr7_viewport_reset",
    "mr8_initial_state_shift",
]
MODEL_DISPLAY_NAMES = {
    "mimo-v2.5-pro": "MIMO-V2.5-Pro",
    "google/gemini-3.5-flash": "Gemini-3.5-Flash",
    "deepseek/deepseek-v4-pro:free": "DeepSeek-V4-Pro",
    "qwen/qwen3.6-plus:free": "Qwen3.6-Plus",
    "z-ai/glm-5.1:free": "GLM-5.1",
}


def _read_json(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _metric(value: Any, percent: bool = False) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value * 100:.2f}" if percent else f"{value:.4f}"
    return str(value)


def _display_model_name(model: Any) -> str:
    raw = str(model or "")
    if raw in MODEL_DISPLAY_NAMES:
        return MODEL_DISPLAY_NAMES[raw]
    return raw.split("/")[-1].removesuffix(":free") or raw


def _task_summary(task_manifest: Path, benchmark: dict[str, Any], exclusion_path: Path) -> dict[str, Any]:
    manifest_rows = _read_jsonl(task_manifest)
    manifest_ids = {str(row.get("task_id", "")) for row in manifest_rows if row.get("task_id")}
    benchmark_ids = {str(item) for item in benchmark.get("task_ids", [])}
    exclusion_payload = _read_json(exclusion_path)
    exclusions = exclusion_payload.get("exclusions", []) if isinstance(exclusion_payload, dict) else []
    excluded_ids = {
        str(item.get("task_id", ""))
        for item in exclusions
        if isinstance(item, dict) and item.get("task_id")
    }
    missing_ids = sorted(manifest_ids - benchmark_ids)
    unresolved_missing_ids = sorted(set(missing_ids) - excluded_ids)
    platform_counts = Counter(str(row.get("platform", "unknown")) for row in manifest_rows)
    covered_by_platform = Counter(
        str(row.get("platform", "unknown"))
        for row in manifest_rows
        if str(row.get("task_id", "")) in benchmark_ids
    )
    return {
        "manifest_tasks": len(manifest_ids),
        "graph_tasks": len(benchmark_ids),
        "missing_tasks": len(missing_ids),
        "missing_task_ids": missing_ids,
        "documented_exclusions": len(excluded_ids),
        "excluded_task_ids": sorted(excluded_ids),
        "unresolved_missing_tasks": len(unresolved_missing_ids),
        "unresolved_missing_task_ids": unresolved_missing_ids,
        "exclusions": exclusions,
        "manifest_platforms": dict(platform_counts),
        "covered_platforms": dict(covered_by_platform),
    }


def _autogen_screenshot_audit(trace_path: Path) -> dict[str, Any]:
    traces = _read_jsonl(trace_path)
    total = 0
    with_path = 0
    existing = 0
    broken: list[dict[str, str]] = []
    for trace in traces:
        if str(trace.get("platform", "")).lower() != "autogen":
            continue
        total += 1
        screenshot_paths: list[str] = []
        for state in trace.get("states", []) or []:
            if isinstance(state, dict) and state.get("screenshot_path"):
                screenshot_paths.append(str(state["screenshot_path"]))
        if screenshot_paths:
            with_path += 1
        if any(Path(path).exists() for path in screenshot_paths):
            existing += 1
        elif screenshot_paths:
            broken.append(
                {
                    "trace_id": str(trace.get("trace_id", "")),
                    "screenshot_path": screenshot_paths[-1],
                }
            )
    return {
        "autogen_traces": total,
        "with_screenshot_path": with_path,
        "with_existing_screenshot": existing,
        "broken_screenshot_paths": broken[:20],
    }


def _main_metrics(report: dict[str, Any]) -> dict[str, Any]:
    test = report.get("test", {})
    return {
        "balanced_accuracy": test.get("balanced_accuracy"),
        "f1": test.get("f1"),
        "roc_auc": test.get("roc_auc"),
        "average_precision": test.get("average_precision"),
        "specificity": test.get("specificity"),
        "tp": test.get("tp"),
        "tn": test.get("tn"),
        "fp": test.get("fp"),
        "fn": test.get("fn"),
    }


def _scenario(report: dict[str, Any], name: str) -> dict[str, Any]:
    for scenario in report.get("scenarios", []):
        if scenario.get("scenario") == name:
            return scenario
    return {}


def _baseline_highlights(report: dict[str, Any]) -> dict[str, Any]:
    highlights: dict[str, Any] = {}
    for scenario_name in ["with_benign", "without_benign"]:
        scenario = _scenario(report, scenario_name)
        rows = scenario.get("methods", {})
        highlights[scenario_name] = {
            method: {
                "balanced_accuracy": payload.get("test", {}).get("balanced_accuracy"),
                "f1": payload.get("test", {}).get("f1"),
                "roc_auc": payload.get("test", {}).get("roc_auc"),
            }
            for method, payload in rows.items()
            if method
            in {
                "structure_only",
                "sequence_text_only",
                "graphmeta_tabular",
                "ablation_no_state_nodes",
                "ablation_no_semantic_hash",
                "ablation_no_temporal_features",
            }
        }
    return highlights


def _whowhen_summary(report: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for dataset, payload in report.get("datasets", {}).items():
        summary[str(dataset)] = {
            "total": payload.get("total"),
            "agent_accuracy": payload.get("agent_accuracy"),
            "step_accuracy": payload.get("step_accuracy"),
            "source": payload.get("source"),
        }
    return summary


def _reviewer_diagnostics(icse: dict[str, Any], runtime: dict[str, Any]) -> dict[str, Any]:
    real_subset = (
        icse.get("real_abnormal_evaluation", {})
        .get("subsets", {})
        .get("standard_test_real_only", {})
    )
    real_ssde = real_subset.get("methods", {}).get("graphmeta_ssde", {})
    bootstrap_ssde = icse.get("bootstrap_ci", {}).get("graphmeta_ssde", {})
    visual_ssde = (
        icse.get("subset_diagnostics", {})
        .get("visual_state_subsets_test", {})
        .get("visual_nodes_gt0", {})
        .get("visual_nodes_gt0", {})
        .get("methods", {})
        .get("graphmeta_ssde", {})
    )
    graph_load = runtime.get("graph_load", {})
    icse_runtime = runtime.get("icse_runtime", {})
    return {
        "real_abnormal_support": real_subset.get("support"),
        "real_abnormal_labels": real_subset.get("labels"),
        "real_abnormal_ssde": {
            "balanced_accuracy": real_ssde.get("balanced_accuracy"),
            "recall": real_ssde.get("recall"),
            "f1": real_ssde.get("f1"),
        },
        "visual_nodes_gt0_ssde": {
            "support": visual_ssde.get("support"),
            "balanced_accuracy": visual_ssde.get("balanced_accuracy"),
            "f1": visual_ssde.get("f1"),
        },
        "bootstrap_ssde": {
            "balanced_accuracy_mean": bootstrap_ssde.get("balanced_accuracy", {}).get("mean"),
            "balanced_accuracy_ci95_low": bootstrap_ssde.get("balanced_accuracy", {}).get("ci95_low"),
            "balanced_accuracy_ci95_high": bootstrap_ssde.get("balanced_accuracy", {}).get("ci95_high"),
            "f1_mean": bootstrap_ssde.get("f1", {}).get("mean"),
        },
        "runtime": {
            "graph_pairs_loaded": graph_load.get("graph_pairs"),
            "graph_load_seconds": graph_load.get("load_seconds"),
            "graph_load_ms_per_pair": graph_load.get("load_ms_per_pair"),
            "ssde_inference_seconds": icse_runtime.get("ssde_inference_seconds"),
            "ssde_pairs_scored": icse_runtime.get("ssde_pairs_scored"),
        },
    }


def _gpt_judge_summary(report: dict[str, Any]) -> dict[str, Any]:
    judge = report.get("judge", {})
    successful = report.get("judge_successful_metrics", {})
    all_metrics = report.get("judge_all_metrics", {})
    same_requested = report.get("graphmeta_baselines", {}).get("same_requested_subset", {})
    return {
        "model": judge.get("model"),
        "display_model": _display_model_name(judge.get("model")),
        "requested": judge.get("requested"),
        "successful": judge.get("successful"),
        "errors": judge.get("errors"),
        "judge_successful_balanced_accuracy": successful.get("balanced_accuracy"),
        "judge_all_balanced_accuracy": all_metrics.get("balanced_accuracy"),
        "sequence_same40_balanced_accuracy": same_requested.get("sequence_text_only", {}).get("balanced_accuracy"),
        "tabular_same40_balanced_accuracy": same_requested.get("graphmeta_tabular", {}).get("balanced_accuracy"),
        "ssde_same40_balanced_accuracy": same_requested.get("graphmeta_ssde", {}).get("balanced_accuracy"),
        "ssde_same40_recall": same_requested.get("graphmeta_ssde", {}).get("recall"),
        "ssde_same40_specificity": same_requested.get("graphmeta_ssde", {}).get("specificity"),
    }


def _literature_baseline_summary(report: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for scenario in report.get("scenarios", []):
        scenario_name = str(scenario.get("scenario", "unknown"))
        summary[scenario_name] = {
            method: {
                "balanced_accuracy": payload.get("test", {}).get("balanced_accuracy"),
                "f1": payload.get("test", {}).get("f1"),
                "roc_auc": payload.get("test", {}).get("roc_auc"),
                "venue": report.get("method_notes", {}).get(method, {}).get("venue"),
            }
            for method, payload in scenario.get("methods", {}).items()
        }
    return summary


def _multi_llm_judge_summary(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for row in report.get("rows", []):
        successful = row.get("successful_only", {})
        all_metrics = row.get("errors_as_negative", {})
        rows.append(
            {
                "provider": row.get("provider"),
                "model": row.get("model"),
                "display_model": row.get("display_model") or _display_model_name(row.get("model")),
                "requested": row.get("requested"),
                "successful": row.get("successful"),
                "errors": row.get("errors"),
                "successful_balanced_accuracy": successful.get("balanced_accuracy"),
                "successful_f1": successful.get("f1"),
                "errors_negative_balanced_accuracy": all_metrics.get("balanced_accuracy"),
                "errors_negative_f1": all_metrics.get("f1"),
            }
        )
    return rows


def _multi_llm_ensemble_summary(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for row in report.get("ensembles", []):
        metrics = row.get("metrics", {})
        rows.append(
            {
                "method": row.get("method"),
                "display_method": row.get("display_method"),
                "balanced_accuracy": metrics.get("balanced_accuracy"),
                "f1": metrics.get("f1"),
                "roc_auc": metrics.get("roc_auc"),
                "recall": metrics.get("recall"),
                "specificity": metrics.get("specificity"),
            }
        )
    return rows


def _remaining_gaps(
    task_summary: dict[str, Any],
    benchmark: dict[str, Any],
    ssde_ablation: dict[str, Any],
    heatmaps: dict[str, Any],
    screenshot_audit: dict[str, Any],
) -> list[dict[str, str]]:
    gaps: list[dict[str, str]] = []
    if task_summary["unresolved_missing_tasks"]:
        gaps.append(
            {
                "severity": "medium",
                "item": "Manifest source coverage",
                "status": f"{task_summary['unresolved_missing_tasks']} manifest task(s) have no graph pairs and no documented exclusion",
                "action": "Retry or explicitly document them as unusable API/runtime failures.",
            }
        )
    if not ssde_ablation.get("rows"):
        gaps.append(
            {
                "severity": "high",
                "item": "SSDE module ablation",
                "status": "No complete module ablation table found",
                "action": "Run scripts/evaluate_ssde_ablations.py and refresh paper tables.",
            }
        )
    if not heatmaps.get("rows"):
        gaps.append(
            {
                "severity": "medium",
                "item": "Explainability heatmaps",
                "status": "No current SSDE heatmap export found",
                "action": "Run scripts/export_ssde_heatmaps.py from the latest checkpoint.",
            }
        )
    if screenshot_audit["autogen_traces"] and screenshot_audit["with_existing_screenshot"] < screenshot_audit["with_screenshot_path"]:
        gaps.append(
            {
                "severity": "medium",
                "item": "AutoGen screenshot files",
                "status": "Some traces reference missing screenshots",
                "action": "Rerun affected AutoGen traces with screenshot capture enabled.",
            }
        )
    normal_counts = benchmark.get("mr_types", {})
    low_mrs = [
        mr
        for mr in REQUIRED_NORMAL_MRS
        if int(normal_counts.get(mr, 0)) < 50
    ]
    if low_mrs:
        gaps.append(
            {
                "severity": "low",
                "item": "MR coverage balance",
                "status": ", ".join(low_mrs),
                "action": "Add a small batch for any MR below 50 normal pairs.",
            }
        )
    return gaps


def _write_markdown(report: dict[str, Any], output: Path) -> None:
    benchmark = report["benchmark"]
    tasks = report["task_coverage"]
    gnn = report["gnn"]
    screenshots = report["autogen_screenshots"]
    reviewer = report["reviewer_diagnostics"]
    gpt_judge = report["gpt_judge"]
    multi_llm = report.get("multi_llm_judges", [])
    literature = report.get("literature_baselines", {})
    gaps = report["remaining_gaps"]

    lines = ["# GraphMeta Project Readiness", ""]
    lines.append(f"- Generated at: `{report['generated_at']}`")
    lines.append(f"- Overall status: **{report['overall_status']}**")
    lines.append("")

    lines.append("## Dataset")
    lines.append("")
    lines.append("| Item | Value |")
    lines.append("| --- | ---: |")
    lines.append(f"| Manifest tasks | {tasks['manifest_tasks']} |")
    lines.append(f"| Graph-ready tasks | {tasks['graph_tasks']} |")
    lines.append(f"| Missing manifest tasks | {tasks['missing_tasks']} |")
    lines.append(f"| Documented exclusions | {tasks['documented_exclusions']} |")
    lines.append(f"| Unresolved missing tasks | {tasks['unresolved_missing_tasks']} |")
    lines.append(f"| Graph pairs | {benchmark.get('graph_pairs', 'n/a')} |")
    lines.append(f"| Labels | `{benchmark.get('labels', {})}` |")
    lines.append(f"| Platforms | `{benchmark.get('platforms', {})}` |")
    lines.append(f"| Text dims | `{benchmark.get('node_stats', {}).get('text_embedding_dims', [])}` |")
    lines.append(f"| Vision dims | `{benchmark.get('node_stats', {}).get('vision_embedding_dims', [])}` |")
    lines.append(f"| Mean visual nodes | `{benchmark.get('node_stats', {}).get('visual_nodes_mean', 'n/a')}` |")
    lines.append("")

    if tasks["unresolved_missing_task_ids"]:
        lines.append("Unresolved missing graph-ready task IDs:")
        lines.append("")
        for task_id in tasks["unresolved_missing_task_ids"]:
            lines.append(f"- `{task_id}`")
        lines.append("")

    if tasks["exclusions"]:
        lines.append("Documented manifest exclusions:")
        lines.append("")
        for item in tasks["exclusions"]:
            lines.append(
                f"- `{item.get('task_id')}`: {item.get('reason', 'excluded')}"
            )
        lines.append("")

    lines.append("## Normal MR Coverage")
    lines.append("")
    lines.append("| MR | Pairs |")
    lines.append("| --- | ---: |")
    for mr in REQUIRED_NORMAL_MRS:
        lines.append(f"| `{mr}` | {benchmark.get('mr_types', {}).get(mr, 0)} |")
    lines.append("")

    lines.append("## Main SSDE Results")
    lines.append("")
    lines.append("| Scenario | BalAcc | F1 | AUC | AP | Specificity | Confusion |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for scenario, metrics in gnn.items():
        lines.append(
            f"| `{scenario}` | {_metric(metrics.get('balanced_accuracy'))} | {_metric(metrics.get('f1'))} | "
            f"{_metric(metrics.get('roc_auc'))} | {_metric(metrics.get('average_precision'))} | "
            f"{_metric(metrics.get('specificity'))} | "
            f"tp={metrics.get('tp')}, tn={metrics.get('tn')}, fp={metrics.get('fp')}, fn={metrics.get('fn')} |"
        )
    lines.append("")

    lines.append("## AutoGen Vision Audit")
    lines.append("")
    lines.append(f"- AutoGen traces: {screenshots['autogen_traces']}")
    lines.append(f"- Screenshot paths: {screenshots['with_screenshot_path']}")
    lines.append(f"- Existing screenshots: {screenshots['with_existing_screenshot']}")
    lines.append("")

    lines.append("## Reviewer Diagnostics")
    lines.append("")
    real = reviewer.get("real_abnormal_ssde", {})
    bootstrap = reviewer.get("bootstrap_ssde", {})
    runtime = reviewer.get("runtime", {})
    visual = reviewer.get("visual_nodes_gt0_ssde", {})
    lines.append("| Item | Value |")
    lines.append("| --- | ---: |")
    lines.append(f"| Real-only support | {reviewer.get('real_abnormal_support')} |")
    lines.append(f"| Real-only labels | `{reviewer.get('real_abnormal_labels')}` |")
    lines.append(f"| Real-only SSDE BalAcc | {_metric(real.get('balanced_accuracy'))} |")
    lines.append(f"| Real-only SSDE recall | {_metric(real.get('recall'))} |")
    lines.append(f"| Visual-nodes SSDE support | {visual.get('support')} |")
    lines.append(f"| Visual-nodes SSDE BalAcc | {_metric(visual.get('balanced_accuracy'))} |")
    lines.append(
        f"| Bootstrap SSDE BalAcc mean | {_metric(bootstrap.get('balanced_accuracy_mean'))} |"
    )
    lines.append(
        f"| Bootstrap SSDE BalAcc 95% CI | [{_metric(bootstrap.get('balanced_accuracy_ci95_low'))}, {_metric(bootstrap.get('balanced_accuracy_ci95_high'))}] |"
    )
    lines.append(f"| Graph load time | {_metric(runtime.get('graph_load_seconds'))} s |")
    lines.append(f"| SSDE inference time | {_metric(runtime.get('ssde_inference_seconds'))} s |")
    lines.append("")

    if gpt_judge:
        lines.append("## GPT-as-a-Judge Baseline")
        lines.append("")
        lines.append("| Item | Value |")
        lines.append("| --- | ---: |")
        lines.append(f"| Model | `{gpt_judge.get('display_model') or _display_model_name(gpt_judge.get('model'))}` |")
        lines.append(f"| Requested real-only samples | {gpt_judge.get('requested')} |")
        lines.append(f"| Successful responses | {gpt_judge.get('successful')} |")
        lines.append(f"| API/connection errors | {gpt_judge.get('errors')} |")
        lines.append(f"| Judge BalAcc, successful only | {_metric(gpt_judge.get('judge_successful_balanced_accuracy'))} |")
        lines.append(f"| Judge BalAcc, errors negative | {_metric(gpt_judge.get('judge_all_balanced_accuracy'))} |")
        lines.append(f"| Sequence same-40 BalAcc | {_metric(gpt_judge.get('sequence_same40_balanced_accuracy'))} |")
        lines.append(f"| Tabular same-40 BalAcc | {_metric(gpt_judge.get('tabular_same40_balanced_accuracy'))} |")
        lines.append(f"| SSDE same-40 BalAcc | {_metric(gpt_judge.get('ssde_same40_balanced_accuracy'))} |")
        lines.append(f"| SSDE same-40 recall | {_metric(gpt_judge.get('ssde_same40_recall'))} |")
        lines.append(f"| SSDE same-40 specificity | {_metric(gpt_judge.get('ssde_same40_specificity'))} |")
        lines.append("")

    if gpt_judge or multi_llm:
        lines.append("## LLM Judge Baselines")
        lines.append("")
        lines.append("| Model | Requested | Successful | Errors | BalAcc | Errors-Neg BalAcc |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        multi_llm_display_models = {
            str(row.get("display_model") or _display_model_name(row.get("model")))
            for row in multi_llm
        }
        if gpt_judge:
            display_model = gpt_judge.get("display_model") or _display_model_name(gpt_judge.get("model"))
            if display_model not in multi_llm_display_models:
                lines.append(
                    f"| `{display_model}` | "
                    f"{gpt_judge.get('requested')} | {gpt_judge.get('successful')} | {gpt_judge.get('errors')} | "
                    f"{_metric(gpt_judge.get('judge_successful_balanced_accuracy'))} | "
                    f"{_metric(gpt_judge.get('judge_all_balanced_accuracy'))} |"
                )
        for row in multi_llm:
            lines.append(
                f"| `{row.get('display_model') or _display_model_name(row.get('model'))}` | {row.get('requested')} | "
                f"{row.get('successful')} | {row.get('errors')} | "
                f"{_metric(row.get('successful_balanced_accuracy'))} | "
                f"{_metric(row.get('errors_negative_balanced_accuracy'))} |"
            )
        lines.append("")

    if report.get("multi_llm_ensembles"):
        lines.append("## LLM Judge Ensemble Variants")
        lines.append("")
        lines.append("| Ensemble | BalAcc | F1 | AUC | Recall | Specificity |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for row in report.get("multi_llm_ensembles", []):
            lines.append(
                f"| `{row.get('display_method')}` | {_metric(row.get('balanced_accuracy'))} | "
                f"{_metric(row.get('f1'))} | {_metric(row.get('roc_auc'))} | "
                f"{_metric(row.get('recall'))} | {_metric(row.get('specificity'))} |"
            )
        lines.append("")

    if literature:
        lines.append("## Literature-Adapted Baselines")
        lines.append("")
        lines.append("| Scenario | Method | Venue | BalAcc | F1 | AUC |")
        lines.append("| --- | --- | --- | ---: | ---: | ---: |")
        for scenario_name, methods in literature.items():
            for method, metrics in methods.items():
                lines.append(
                    f"| `{scenario_name}` | `{method}` | {metrics.get('venue')} | "
                    f"{_metric(metrics.get('balanced_accuracy'))} | {_metric(metrics.get('f1'))} | "
                    f"{_metric(metrics.get('roc_auc'))} |"
                )
        lines.append("")

    lines.append("## Who&When Generalization")
    lines.append("")
    lines.append("| Dataset | Source | Agent Acc. | Step Acc. | Total |")
    lines.append("| --- | --- | ---: | ---: | ---: |")
    for dataset, result in report["whowhen"].items():
        lines.append(
            f"| `{dataset}` | `{result.get('source')}` | "
            f"{_metric(result.get('agent_accuracy'), True)} | {_metric(result.get('step_accuracy'), True)} | "
            f"{result.get('total')} |"
        )
    lines.append("")

    lines.append("## Remaining Gaps")
    lines.append("")
    if gaps:
        lines.append("| Severity | Item | Status | Action |")
        lines.append("| --- | --- | --- | --- |")
        for gap in gaps:
            lines.append(
                f"| `{gap['severity']}` | {gap['item']} | {gap['status']} | {gap['action']} |"
            )
    else:
        lines.append("No blocking experiment gaps detected from current artifacts.")
    lines.append("")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")


def build_report(args: argparse.Namespace) -> dict[str, Any]:
    benchmark = _read_json(args.benchmark_json)
    baseline = _read_json(args.baseline_json)
    with_benign = _read_json(args.gnn_with_benign_json)
    without_benign = _read_json(args.gnn_without_benign_json)
    whowhen = _read_json(args.whowhen_hybrid_json)
    ssde_ablation = _read_json(args.ssde_ablation_json)
    heatmaps = _read_json(args.heatmap_json)
    icse_improvement = _read_json(args.icse_improvement_json)
    runtime_cost = _read_json(args.runtime_cost_json)
    gpt_judge = _read_json(args.gpt_judge_summary_json)
    multi_llm_judges = _read_json(args.multi_llm_judge_json)
    literature_baselines = _read_json(args.literature_baseline_json)

    task_summary = _task_summary(Path(args.task_manifest), benchmark, Path(args.manifest_exclusions_json))
    screenshot_audit = _autogen_screenshot_audit(Path(args.autogen_trace_jsonl))
    gaps = _remaining_gaps(task_summary, benchmark, ssde_ablation, heatmaps, screenshot_audit)
    overall_status = "paper-ready except listed gaps" if gaps else "paper-ready"

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "overall_status": overall_status,
        "task_coverage": task_summary,
        "benchmark": benchmark,
        "baseline_highlights": _baseline_highlights(baseline),
        "gnn": {
            "with_benign": _main_metrics(with_benign),
            "without_benign": _main_metrics(without_benign),
        },
        "whowhen": _whowhen_summary(whowhen),
        "autogen_screenshots": screenshot_audit,
        "reviewer_diagnostics": _reviewer_diagnostics(icse_improvement, runtime_cost),
        "gpt_judge": _gpt_judge_summary(gpt_judge),
        "multi_llm_judges": _multi_llm_judge_summary(multi_llm_judges),
        "multi_llm_ensembles": _multi_llm_ensemble_summary(multi_llm_judges),
        "literature_baselines": _literature_baseline_summary(literature_baselines),
        "ssde_ablation_rows": len(ssde_ablation.get("rows", [])),
        "heatmap_rows": len(heatmaps.get("rows", [])),
        "remaining_gaps": gaps,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-manifest", type=str, default="data/output/task_manifest.jsonl")
    parser.add_argument("--benchmark-json", type=str, default="data/output/benchmark_report.json")
    parser.add_argument("--baseline-json", type=str, default="data/output/experiments/baseline_ablation_report.json")
    parser.add_argument("--gnn-with-benign-json", type=str, default="data/output/experiments/gnn_with_benign_report.json")
    parser.add_argument("--gnn-without-benign-json", type=str, default="data/output/experiments/gnn_without_benign_report.json")
    parser.add_argument("--whowhen-hybrid-json", type=str, default="data/output/experiments/whowhen_hybrid_report.json")
    parser.add_argument("--ssde-ablation-json", type=str, default="data/output/experiments/ssde_ablation_report.json")
    parser.add_argument("--heatmap-json", type=str, default="data/output/experiments/ssde_temporal_heatmaps.json")
    parser.add_argument("--icse-improvement-json", type=str, default="data/output/experiments/icse_improvement_report.json")
    parser.add_argument("--runtime-cost-json", type=str, default="data/output/experiments/runtime_cost_report.json")
    parser.add_argument("--gpt-judge-summary-json", type=str, default="data/output/experiments/gpt_judge_baseline_summary.json")
    parser.add_argument("--multi-llm-judge-json", type=str, default="data/output/experiments/llm_judge_model_comparison.json")
    parser.add_argument("--literature-baseline-json", type=str, default="data/output/experiments/literature_baseline_report.json")
    parser.add_argument("--autogen-trace-jsonl", type=str, default="data/traces/autogen/autogen_traces.jsonl")
    parser.add_argument("--manifest-exclusions-json", type=str, default="data/output/experiments/manifest_exclusions.json")
    parser.add_argument("--output-json", type=str, default="data/output/experiments/project_readiness_report.json")
    parser.add_argument("--output-md", type=str, default="data/output/experiments/project_readiness_report.md")
    args = parser.parse_args()

    report = build_report(args)
    json_path = Path(args.output_json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")
    _write_markdown(report, Path(args.output_md))
    print(f"Wrote project readiness JSON to {json_path}.")
    print(f"Wrote project readiness Markdown to {args.output_md}.")
    print(f"overall_status={report['overall_status']}")
    print(f"remaining_gaps={len(report['remaining_gaps'])}")


if __name__ == "__main__":
    main()
