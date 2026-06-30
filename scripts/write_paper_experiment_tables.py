"""Write paper-ready experiment tables from GraphMeta reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List


BASELINE_METHODS = ["majority_prior", "structure_only", "sequence_text_only", "graphmeta_tabular"]
ABLATION_METHODS = [
    "graphmeta_tabular",
    "ablation_no_state_nodes",
    "ablation_no_semantic_hash",
    "ablation_no_temporal_features",
]
MODEL_DISPLAY_NAMES = {
    "mimo-v2.5-pro": "MIMO-V2.5-Pro",
    "google/gemini-3.5-flash": "Gemini-3.5-Flash",
    "deepseek/deepseek-v4-pro:free": "DeepSeek-V4-Pro",
    "qwen/qwen3.6-plus:free": "Qwen3.6-Plus",
    "z-ai/glm-5.1:free": "GLM-5.1",
}


def _read_json(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _metric(value: Any, percent: bool = False) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if percent:
            return f"{value * 100:.2f}"
        return f"{value:.4f}"
    return str(value)


def _display_model_name(model: Any) -> str:
    raw = str(model or "")
    if raw in MODEL_DISPLAY_NAMES:
        return MODEL_DISPLAY_NAMES[raw]
    return raw.split("/")[-1].removesuffix(":free") or raw


def _scenario(report: Dict[str, Any], name: str) -> Dict[str, Any]:
    for scenario in report.get("scenarios", []):
        if scenario.get("scenario") == name:
            return scenario
    return {}


def _method_rows(scenario: Dict[str, Any], methods: Iterable[str]) -> List[str]:
    rows = []
    method_payload = scenario.get("methods", {})
    for method in methods:
        if method not in method_payload:
            continue
        metrics = method_payload[method]["test"]
        rows.append(
            f"| `{method}` | {_metric(metrics.get('balanced_accuracy'))} | {_metric(metrics.get('f1'))} | "
            f"{_metric(metrics.get('roc_auc'))} | {_metric(metrics.get('average_precision'))} | "
            f"{_metric(metrics.get('specificity'))} | "
            f"tp={metrics.get('tp')}, tn={metrics.get('tn')}, fp={metrics.get('fp')}, fn={metrics.get('fn')} |"
        )
    return rows


def _coverage_rows(report: Dict[str, Any], key: str, limit: int = 30) -> List[str]:
    payload = report.get(key, {})
    rows = []
    for name, count in sorted(payload.items(), key=lambda item: (-int(item[1]), str(item[0])))[:limit]:
        rows.append(f"| `{name}` | {count} |")
    return rows


def _write_tables(args: argparse.Namespace) -> None:
    benchmark = _read_json(args.benchmark_json)
    baselines = _read_json(args.baseline_json)
    coverage = _read_json(args.coverage_json)
    gnn_with_benign = _read_json(args.gnn_with_benign_json)
    gnn_without_benign = _read_json(args.gnn_without_benign_json)
    whowhen_graphmeta = _read_json(args.whowhen_graphmeta_json)
    whowhen_head = _read_json(args.whowhen_head_json)
    whowhen_hybrid = _read_json(args.whowhen_hybrid_json)
    ssde_ablation = _read_json(args.ssde_ablation_json)
    icse_improvement = _read_json(args.icse_improvement_json)
    runtime_cost = _read_json(args.runtime_cost_json)
    gpt_judge = _read_json(args.gpt_judge_summary_json)
    multi_llm_judges = _read_json(args.multi_llm_judge_json)
    literature_baselines = _read_json(args.literature_baseline_json)

    lines = ["# GraphMeta Paper Experiment Tables", ""]
    lines.append("## Benchmark Scale")
    lines.append("")
    lines.append("| Item | Value |")
    lines.append("| --- | ---: |")
    lines.append(f"| Graph pairs | {benchmark.get('graph_pairs', 'n/a')} |")
    lines.append(f"| Task IDs | {benchmark.get('tasks', len(benchmark.get('task_ids', [])))} |")
    lines.append(f"| Node feature dims | `{benchmark.get('node_stats', {}).get('node_feature_dims', 'n/a')}` |")
    lines.append(f"| Text embedding dims | `{benchmark.get('node_stats', {}).get('text_embedding_dims', 'n/a')}` |")
    lines.append(f"| Vision embedding dims | `{benchmark.get('node_stats', {}).get('vision_embedding_dims', 'n/a')}` |")
    lines.append(f"| Mean visual-state nodes | `{benchmark.get('node_stats', {}).get('visual_nodes_mean', 'n/a')}` |")
    lines.append(f"| Platforms | `{benchmark.get('platforms', {})}` |")
    lines.append(f"| Labels | `{benchmark.get('labels', {})}` |")
    lines.append("")

    for scenario_name in ["with_benign", "without_benign"]:
        scenario = _scenario(baselines, scenario_name)
        if not scenario:
            continue
        lines.append(f"## Main Baselines ({scenario_name})")
        lines.append("")
        split = scenario.get("split", {})
        for split_name in ["train", "val", "test"]:
            summary = split.get(split_name, {})
            lines.append(
                f"- {split_name}: pairs={summary.get('pairs')}, tasks={summary.get('tasks')}, "
                f"labels={summary.get('labels')}, platforms={summary.get('platforms')}"
            )
        lines.append("")
        lines.append("| Method | BalAcc | F1 | AUC | AP | Specificity | Confusion |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
        lines.extend(_method_rows(scenario, BASELINE_METHODS))
        gnn_report = gnn_with_benign if scenario_name == "with_benign" else gnn_without_benign
        if gnn_report:
            metrics = gnn_report.get("test", {})
            model_name = gnn_report.get("model", {}).get("name") or "graphmeta_gnn"
            display_name = "graphmeta_ssde" if str(model_name).startswith("ssde_") else "graphmeta_gnn"
            lines.append(
                f"| `{display_name}` | {_metric(metrics.get('balanced_accuracy'))} | {_metric(metrics.get('f1'))} | "
                f"{_metric(metrics.get('roc_auc'))} | {_metric(metrics.get('average_precision'))} | "
                f"{_metric(metrics.get('specificity'))} | "
                f"tp={metrics.get('tp')}, tn={metrics.get('tn')}, fp={metrics.get('fp')}, fn={metrics.get('fn')} |"
            )
        lines.append("")

        lines.append(f"## GraphMeta Feature Ablation ({scenario_name})")
        lines.append("")
        lines.append("| Method | BalAcc | F1 | AUC | AP | Specificity | Confusion |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | --- |")
        lines.extend(_method_rows(scenario, ABLATION_METHODS))
        lines.append("")

    if ssde_ablation.get("rows"):
        lines.append("## SSDE Module Ablation")
        lines.append("")
        lines.append("| Scenario | Ablation | BalAcc | F1 | AUC | AP | Specificity | Confusion |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
        for row in ssde_ablation.get("rows", []):
            metrics = row.get("test", {})
            lines.append(
                f"| `{row.get('scenario')}` | `{row.get('ablation')}` | "
                f"{_metric(metrics.get('balanced_accuracy'))} | {_metric(metrics.get('f1'))} | "
                f"{_metric(metrics.get('roc_auc'))} | {_metric(metrics.get('average_precision'))} | "
                f"{_metric(metrics.get('specificity'))} | "
                f"tp={metrics.get('tp')}, tn={metrics.get('tn')}, fp={metrics.get('fp')}, fn={metrics.get('fn')} |"
            )
        lines.append("")

    if literature_baselines:
        lines.append("## Literature-Adapted Baselines")
        lines.append("")
        lines.append(
            "These methods adapt recent top-venue anomaly-detection ideas to paired MAS trace graphs; "
            "they are not official full reproductions of the original papers."
        )
        lines.append("")
        notes = literature_baselines.get("method_notes", {})
        if notes:
            lines.append("| Method | Venue | Source Paper | Adaptation |")
            lines.append("| --- | --- | --- | --- |")
            for method, note in notes.items():
                lines.append(
                    f"| `{method}` | {note.get('venue')} | {note.get('paper')} | "
                    f"{note.get('adaptation')} |"
                )
            lines.append("")
        for scenario in literature_baselines.get("scenarios", []):
            scenario_name = scenario.get("scenario")
            lines.append(f"### Literature Baselines ({scenario_name})")
            lines.append("")
            lines.append("| Method | Feature Dim | BalAcc | F1 | AUC | AP | Specificity | Confusion |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
            for method, payload in scenario.get("methods", {}).items():
                metrics = payload.get("test", {})
                lines.append(
                    f"| `{method}` | {payload.get('feature_dim')} | "
                    f"{_metric(metrics.get('balanced_accuracy'))} | {_metric(metrics.get('f1'))} | "
                    f"{_metric(metrics.get('roc_auc'))} | {_metric(metrics.get('average_precision'))} | "
                    f"{_metric(metrics.get('specificity'))} | "
                    f"tp={metrics.get('tp')}, tn={metrics.get('tn')}, fp={metrics.get('fp')}, fn={metrics.get('fn')} |"
                )
            lines.append("")

    if icse_improvement:
        real_eval = icse_improvement.get("real_abnormal_evaluation", {})
        standard_real = real_eval.get("subsets", {}).get("standard_test_real_only", {})
        if standard_real:
            lines.append("## Real Runtime/Failure Anomaly Evaluation")
            lines.append("")
            lines.append(
                f"- Support: pairs={standard_real.get('support')}, labels={standard_real.get('labels')}; "
                f"full corpus counts={real_eval.get('counts')}"
            )
            lines.append("")
            lines.append("| Method | BalAcc | Precision | Recall | F1 | AUC | AP | Confusion |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
            for method in ["majority_prior", "structure_only", "sequence_text_only", "graphmeta_tabular", "graphmeta_ssde"]:
                metrics = standard_real.get("methods", {}).get(method)
                if not metrics:
                    continue
                lines.append(
                    f"| `{method}` | {_metric(metrics.get('balanced_accuracy'))} | {_metric(metrics.get('precision'))} | "
                    f"{_metric(metrics.get('recall'))} | {_metric(metrics.get('f1'))} | "
                    f"{_metric(metrics.get('roc_auc'))} | {_metric(metrics.get('average_precision'))} | "
                    f"tp={metrics.get('tp')}, tn={metrics.get('tn')}, fp={metrics.get('fp')}, fn={metrics.get('fn')} |"
                )
            lines.append("")

        shortcut = icse_improvement.get("synthetic_shortcut", {})
        if shortcut:
            lines.append("## Synthetic Shortcut Robustness")
            lines.append("")
            lines.append("| Scenario | Method | Full BalAcc | No-marker BalAcc | Delta | Full Real-Abn Recall | No-marker Real-Abn Recall |")
            lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
            for scenario_name, scenario in shortcut.items():
                for method in ["graphmeta_tabular", "graphmeta_ssde"]:
                    payload = scenario.get(method, {})
                    full_metrics = payload.get("full_features", {}) if isinstance(payload.get("full_features"), dict) else {}
                    no_metrics = payload.get("no_anomaly_markers", {}) if isinstance(payload.get("no_anomaly_markers"), dict) else {}
                    full_bal = full_metrics.get("balanced_accuracy")
                    no_bal = no_metrics.get("balanced_accuracy")
                    delta = no_bal - full_bal if isinstance(full_bal, float) and isinstance(no_bal, float) else None
                    lines.append(
                        f"| `{scenario_name}` | `{method}` | {_metric(full_bal)} | {_metric(no_bal)} | {_metric(delta)} | "
                        f"{_metric(payload.get('real_abnormal_recall_full'))} | {_metric(payload.get('real_abnormal_recall_no_markers'))} |"
                    )
            lines.append("")

        lofo = icse_improvement.get("leave_one_family_out", {})
        if lofo:
            lines.append("## Leave-One-Family-Out Synthetic Generalization")
            lines.append("")
            lines.append("| Held-out Family | Positives | Structure Recall | Sequence Recall | Tabular Recall |")
            lines.append("| --- | ---: | ---: | ---: | ---: |")
            for family, row in lofo.items():
                methods = row.get("methods", {})
                lines.append(
                    f"| `{family}` | {row.get('heldout_positives')} | "
                    f"{_metric(methods.get('structure_only', {}).get('recall'))} | "
                    f"{_metric(methods.get('sequence_text_only', {}).get('recall'))} | "
                    f"{_metric(methods.get('graphmeta_tabular', {}).get('recall'))} |"
                )
            lines.append("")

        complexity = icse_improvement.get("complexity_analysis", {}).get("by_length_bucket", {})
        if complexity:
            lines.append("## SSDE Necessity by Trace Complexity")
            lines.append("")
            lines.append("| Bucket | Support | Sequence BalAcc | Tabular BalAcc | SSDE BalAcc |")
            lines.append("| --- | ---: | ---: | ---: | ---: |")
            for bucket, row in complexity.items():
                methods = row.get("methods", {})
                lines.append(
                    f"| `{bucket}` | {row.get('support')} | "
                    f"{_metric(methods.get('sequence_text_only', {}).get('balanced_accuracy'))} | "
                    f"{_metric(methods.get('graphmeta_tabular', {}).get('balanced_accuracy'))} | "
                    f"{_metric(methods.get('graphmeta_ssde', {}).get('balanced_accuracy'))} |"
                )
            lines.append("")

        subset_diagnostics = icse_improvement.get("subset_diagnostics", {})
        visual_subsets = subset_diagnostics.get("visual_state_subsets_test", {})
        if visual_subsets:
            lines.append("## Visual and State Subset Diagnostics")
            lines.append("")
            lines.append("| Subset | Method | Support | Labels | BalAcc | F1 | Recall | Specificity | Positive Rate |")
            lines.append("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
            for subset_group, payload in visual_subsets.items():
                subset_rows = (
                    [(subset_group, payload)]
                    if isinstance(payload, dict) and "methods" in payload
                    else list(payload.items())
                    if isinstance(payload, dict)
                    else []
                )
                for subset_name, row in subset_rows:
                    if not isinstance(row, dict):
                        continue
                    for method, metrics in row.get("methods", {}).items():
                        lines.append(
                            f"| `{subset_name}` | `{method}` | {row.get('support')} | `{row.get('labels')}` | "
                            f"{_metric(metrics.get('balanced_accuracy'))} | {_metric(metrics.get('f1'))} | "
                            f"{_metric(metrics.get('recall'))} | {_metric(metrics.get('specificity'))} | "
                            f"{_metric(metrics.get('positive_rate'))} |"
                        )
            lines.append("")

        platform_posthoc = subset_diagnostics.get("platform_posthoc_all", {})
        if platform_posthoc:
            lines.append("## Platform Posthoc Diagnostics")
            lines.append("")
            lines.append("| Platform | Method | Support | Labels | BalAcc | Recall | Specificity | Positive Rate |")
            lines.append("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |")
            for platform, row in platform_posthoc.items():
                for method, metrics in row.get("methods", {}).items():
                    lines.append(
                        f"| `{platform}` | `{method}` | {row.get('support')} | `{row.get('labels')}` | "
                        f"{_metric(metrics.get('balanced_accuracy'))} | {_metric(metrics.get('recall'))} | "
                        f"{_metric(metrics.get('specificity'))} | {_metric(metrics.get('positive_rate'))} |"
                    )
            lines.append("")

        repo_holdout = icse_improvement.get("repo_holdout_baseline", {})
        if repo_holdout:
            lines.append("## Leave-One-Repository Baseline Generalization")
            lines.append("")
            lines.append("| Held-out Repo | Method | Support | Labels | BalAcc | F1 | Recall | Specificity |")
            lines.append("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |")
            for repo, row in repo_holdout.items():
                for method in ["structure_only", "sequence_text_only", "graphmeta_tabular"]:
                    metrics = row.get("methods", {}).get(method, {})
                    if not metrics:
                        continue
                    lines.append(
                        f"| `{repo}` | `{method}` | {row.get('support')} | `{row.get('labels')}` | "
                        f"{_metric(metrics.get('balanced_accuracy'))} | {_metric(metrics.get('f1'))} | "
                        f"{_metric(metrics.get('recall'))} | {_metric(metrics.get('specificity'))} |"
                    )
            lines.append("")

        bootstrap = icse_improvement.get("bootstrap_ci", {})
        if bootstrap:
            lines.append("## Bootstrap Stability on Task-Disjoint Test")
            lines.append("")
            lines.append("| Method | BalAcc Mean | BalAcc 95% CI | F1 Mean | AUC Mean | AP Mean |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
            for method, row in bootstrap.items():
                bal = row.get("balanced_accuracy", {})
                f1 = row.get("f1", {})
                auc = row.get("roc_auc", {})
                ap = row.get("average_precision", {})
                ci = f"[{_metric(bal.get('ci95_low'))}, {_metric(bal.get('ci95_high'))}]"
                lines.append(
                    f"| `{method}` | {_metric(bal.get('mean'))} | {ci} | "
                    f"{_metric(f1.get('mean'))} | {_metric(auc.get('mean'))} | {_metric(ap.get('mean'))} |"
                )
            lines.append("")

        localization = icse_improvement.get("localization", {}).get("overall", {})
        if localization:
            lines.append("## GraphMeta-Bench Silver Localization")
            lines.append("")
            lines.append("| Method | Support | Top-1 | Top-3 | Top-5 | MRR |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
            for method, row in localization.items():
                lines.append(
                    f"| `{method}` | {row.get('support')} | {_metric(row.get('top1'))} | "
                    f"{_metric(row.get('top3'))} | {_metric(row.get('top5'))} | {_metric(row.get('mrr'))} |"
                )
            lines.append("")

    if runtime_cost:
        trace_cost = runtime_cost.get("trace_cost", {})
        if trace_cost:
            lines.append("## Runtime and Cost Profile")
            lines.append("")
            lines.append("| Platform/Phase | Traces | Span Mean(s) | Span Median(s) | Span P90(s) | Actions Mean | States Mean | Log Lines Mean | Artifacts Mean |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for phase, row in trace_cost.items():
                span = row.get("trace_span_seconds", {})
                actions = row.get("action_count", {})
                states = row.get("state_count", {})
                logs = row.get("log_line_count", {})
                artifacts = row.get("artifact_count", {})
                lines.append(
                    f"| `{phase}` | {row.get('traces')} | {_metric(span.get('mean'))} | "
                    f"{_metric(span.get('median'))} | {_metric(span.get('p90'))} | "
                    f"{_metric(actions.get('mean'))} | {_metric(states.get('mean'))} | "
                    f"{_metric(logs.get('mean'))} | {_metric(artifacts.get('mean'))} |"
                )
            graph_load = runtime_cost.get("graph_load", {})
            icse_runtime = runtime_cost.get("icse_runtime", {})
            lines.append("")
            lines.append("| Offline Item | Value |")
            lines.append("| --- | ---: |")
            lines.append(f"| Serialized graph pairs loaded | {graph_load.get('graph_pairs', 'n/a')} |")
            lines.append(f"| Graph load time (s) | {_metric(graph_load.get('load_seconds'))} |")
            lines.append(f"| Graph load time (ms/pair) | {_metric(graph_load.get('load_ms_per_pair'))} |")
            lines.append(f"| SSDE inference time (s) | {_metric(icse_runtime.get('ssde_inference_seconds'))} |")
            lines.append(f"| SSDE inference pairs | {icse_runtime.get('ssde_pairs_scored', 'n/a')} |")
            lines.append("")

    if gpt_judge:
        lines.append("## GPT-as-a-Judge Real-Trace Baseline")
        lines.append("")
        judge_meta = gpt_judge.get("judge", {})
        lines.append(
            f"- Live model: `{_display_model_name(judge_meta.get('model'))}`; requested={judge_meta.get('requested')}, "
            f"successful={judge_meta.get('successful')}, errors={judge_meta.get('errors')}; "
            f"subset=`{judge_meta.get('subset')}`, split=`{judge_meta.get('split')}`."
        )
        lines.append("")
        lines.append("| Method / Evaluation | Support | BalAcc | F1 | AUC | AP | Precision | Recall | Specificity | Confusion |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        judge_rows = [
            ("gpt_judge_successful_only", gpt_judge.get("judge_successful_metrics", {})),
            ("gpt_judge_errors_as_negative", gpt_judge.get("judge_all_metrics", {})),
        ]
        requested_baselines = gpt_judge.get("graphmeta_baselines", {}).get("same_requested_subset", {})
        for method in ["majority_prior", "structure_only", "sequence_text_only", "graphmeta_tabular", "graphmeta_ssde"]:
            if method in requested_baselines:
                judge_rows.append((f"same40_{method}", requested_baselines[method]))
        for name, metrics in judge_rows:
            lines.append(
                f"| `{name}` | {metrics.get('support')} | {_metric(metrics.get('balanced_accuracy'))} | "
                f"{_metric(metrics.get('f1'))} | {_metric(metrics.get('roc_auc'))} | "
                f"{_metric(metrics.get('average_precision'))} | {_metric(metrics.get('precision'))} | "
                f"{_metric(metrics.get('recall'))} | {_metric(metrics.get('specificity'))} | "
                f"tp={metrics.get('tp')}, tn={metrics.get('tn')}, fp={metrics.get('fp')}, fn={metrics.get('fn')} |"
            )
        reference = gpt_judge.get("ssde_real_only_reference", {})
        if reference:
            lines.append(
                f"- Full real-only SSDE reference: BalAcc={_metric(reference.get('balanced_accuracy'))}, "
                f"Recall={_metric(reference.get('recall'))}, F1={_metric(reference.get('f1'))}, "
                f"AUC={_metric(reference.get('roc_auc'))}, support={reference.get('support')}."
            )
        lines.append("")

    if gpt_judge or multi_llm_judges.get("rows"):
        lines.append("## LLM Judge Model Comparison")
        lines.append("")
        lines.append("| Model | Requested | Successful | Errors | BalAcc | F1 | AUC | Errors-Neg BalAcc | Errors-Neg F1 |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        multi_llm_rows = multi_llm_judges.get("rows", [])
        multi_llm_display_models = {
            str(row.get("display_model") or _display_model_name(row.get("model")))
            for row in multi_llm_rows
        }
        if gpt_judge:
            judge_meta = gpt_judge.get("judge", {})
            successful = gpt_judge.get("judge_successful_metrics", {})
            all_metrics = gpt_judge.get("judge_all_metrics", {})
            display_model = _display_model_name(judge_meta.get("model"))
            if display_model not in multi_llm_display_models:
                lines.append(
                    f"| `{display_model}` | {judge_meta.get('requested')} | "
                    f"{judge_meta.get('successful')} | {judge_meta.get('errors')} | "
                    f"{_metric(successful.get('balanced_accuracy'))} | {_metric(successful.get('f1'))} | "
                    f"{_metric(successful.get('roc_auc'))} | {_metric(all_metrics.get('balanced_accuracy'))} | "
                    f"{_metric(all_metrics.get('f1'))} |"
                )
        for row in multi_llm_rows:
            successful = row.get("successful_only", {})
            all_metrics = row.get("errors_as_negative", {})
            lines.append(
                f"| `{row.get('display_model') or _display_model_name(row.get('model'))}` | {row.get('requested')} | "
                f"{row.get('successful')} | {row.get('errors')} | "
                f"{_metric(successful.get('balanced_accuracy'))} | {_metric(successful.get('f1'))} | "
                f"{_metric(successful.get('roc_auc'))} | "
                f"{_metric(all_metrics.get('balanced_accuracy'))} | {_metric(all_metrics.get('f1'))} |"
            )
        lines.append("")
        if multi_llm_judges.get("ensembles"):
            lines.append("### LLM Judge Ensemble Variants")
            lines.append("")
            lines.append("| Ensemble | Support | BalAcc | F1 | AUC | AP | Precision | Recall | Specificity |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for row in multi_llm_judges.get("ensembles", []):
                metrics = row.get("metrics", {})
                lines.append(
                    f"| `{row.get('display_method')}` | {metrics.get('support')} | "
                    f"{_metric(metrics.get('balanced_accuracy'))} | {_metric(metrics.get('f1'))} | "
                    f"{_metric(metrics.get('roc_auc'))} | {_metric(metrics.get('average_precision'))} | "
                    f"{_metric(metrics.get('precision'))} | {_metric(metrics.get('recall'))} | "
                    f"{_metric(metrics.get('specificity'))} |"
                )
            lines.append("")

    lines.append("## MR Coverage")
    lines.append("")
    lines.append("| MR / Anomaly Type | Count |")
    lines.append("| --- | ---: |")
    lines.extend(_coverage_rows(benchmark, "mr_types", limit=100))
    lines.append("")

    if coverage:
        lines.append("## Anomaly Family Coverage")
        lines.append("")
        lines.append("| Family | Count |")
        lines.append("| --- | ---: |")
        lines.extend(_coverage_rows(benchmark, "anomaly_families"))
        lines.append("")

    lines.append("## Who&When External Generalization")
    lines.append("")
    lines.append("| Dataset | Method | Agent Acc. | Step Acc. |")
    lines.append("| --- | --- | ---: | ---: |")
    for dataset, methods in whowhen_graphmeta.get("datasets", {}).items():
        root = methods.get("graphmeta_root_cause")
        if root:
            lines.append(f"| {dataset} | `graphmeta_root_cause` | {_metric(root.get('agent_accuracy'), True)} | {_metric(root.get('step_accuracy'), True)} |")
    for dataset, result in whowhen_head.get("datasets", {}).items():
        lines.append(f"| {dataset} | `supervised_extra_trees` | {_metric(result.get('agent_accuracy'), True)} | {_metric(result.get('step_accuracy'), True)} |")
    for dataset, result in whowhen_hybrid.get("datasets", {}).items():
        lines.append(f"| {dataset} | `hybrid:{result.get('source')}` | {_metric(result.get('agent_accuracy'), True)} | {_metric(result.get('step_accuracy'), True)} |")
    lines.append("")

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote paper experiment tables to {output}.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark-json", type=str, default="data/output/benchmark_report.json")
    parser.add_argument("--baseline-json", type=str, default="data/output/experiments/baseline_ablation_report.json")
    parser.add_argument("--coverage-json", type=str, default="data/output/experiments/mr_anomaly_coverage.json")
    parser.add_argument("--gnn-with-benign-json", type=str, default="data/output/experiments/gnn_with_benign_report.json")
    parser.add_argument("--gnn-without-benign-json", type=str, default="data/output/experiments/gnn_without_benign_report.json")
    parser.add_argument("--whowhen-graphmeta-json", type=str, default="data/output/experiments/whowhen_graphmeta_report.json")
    parser.add_argument("--whowhen-head-json", type=str, default="data/output/experiments/whowhen_attribution_head_report.json")
    parser.add_argument("--whowhen-hybrid-json", type=str, default="data/output/experiments/whowhen_hybrid_report.json")
    parser.add_argument("--ssde-ablation-json", type=str, default="data/output/experiments/ssde_ablation_report.json")
    parser.add_argument("--icse-improvement-json", type=str, default="data/output/experiments/icse_improvement_report.json")
    parser.add_argument("--runtime-cost-json", type=str, default="data/output/experiments/runtime_cost_report.json")
    parser.add_argument("--gpt-judge-summary-json", type=str, default="data/output/experiments/gpt_judge_baseline_summary.json")
    parser.add_argument("--multi-llm-judge-json", type=str, default="data/output/experiments/llm_judge_model_comparison.json")
    parser.add_argument("--literature-baseline-json", type=str, default="data/output/experiments/literature_baseline_report.json")
    parser.add_argument("--output", type=str, default="data/output/experiments/paper_experiment_tables.md")
    _write_tables(parser.parse_args())


if __name__ == "__main__":
    main()
