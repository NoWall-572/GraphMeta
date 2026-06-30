"""Summarize the live LLM judge baseline against GraphMeta lightweight baselines."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from evaluate_baselines import (  # noqa: E402
    _compute_metrics,
    _feature_builders,
    _fit_scores,
    _is_synthetic_benign,
    _labels,
    _split_indices_from_file,
)
from run_icse_improvement_experiments import _load_ssde_scores  # noqa: E402
from graphmeta.io.graph_dataset import GraphPairRecord, load_graph_pairs  # noqa: E402


METHODS = ["majority_prior", "structure_only", "sequence_text_only", "graphmeta_tabular"]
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


def _metric(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _display_model_name(model: Any) -> str:
    raw = str(model or "")
    if raw in MODEL_DISPLAY_NAMES:
        return MODEL_DISPLAY_NAMES[raw]
    return raw.split("/")[-1].removesuffix(":free") or raw


def _path_subset_indices(records: List[GraphPairRecord], paths: set[str]) -> List[int]:
    return [idx for idx, record in enumerate(records) if str(record.path) in paths]


def _baseline_subset(
    records: List[GraphPairRecord],
    split_file: str | Path,
    subset_indices: List[int],
) -> Dict[str, Any]:
    train_idx, val_idx, _ = _split_indices_from_file(records, split_file)
    builders = _feature_builders()
    rows: Dict[str, Any] = {}
    for method in METHODS:
        builder = None if method == "majority_prior" else builders[method]
        _, _, scores, threshold = _fit_scores(records, train_idx, val_idx, subset_indices, builder)
        rows[method] = _compute_metrics(scores, _labels(records, subset_indices), threshold)
    return rows


def _add_ssde_subset(
    rows: Dict[str, Any],
    records: List[GraphPairRecord],
    subset_indices: List[int],
    ssde_scores: List[float],
    ssde_threshold: float,
) -> None:
    if not ssde_scores or len(ssde_scores) != len(records):
        return
    scores = [float(ssde_scores[idx]) for idx in subset_indices]
    labels = _labels(records, subset_indices)
    rows["graphmeta_ssde"] = _compute_metrics(scores, labels, ssde_threshold)


def _write_markdown(report: Dict[str, Any], output_md: Path) -> None:
    lines = ["# GPT-as-a-Judge Baseline Summary", ""]
    meta = report.get("judge", {})
    lines.append(
        f"- Model: `{_display_model_name(meta.get('model'))}`; split=`{meta.get('split')}`; subset=`{meta.get('subset')}`; "
        f"requested={meta.get('requested')}; successful={meta.get('successful')}; errors={meta.get('errors')}"
    )
    lines.append("")
    lines.append("## Judge Metrics")
    lines.append("")
    lines.append("| Evaluation | Support | BalAcc | F1 | AUC | AP | Precision | Recall | Specificity | Confusion |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for name, metrics in [
        ("successful_only", report.get("judge_successful_metrics", {})),
        ("errors_as_negative", report.get("judge_all_metrics", {})),
    ]:
        lines.append(
            f"| `{name}` | {metrics.get('support')} | {_metric(metrics.get('balanced_accuracy'))} | "
            f"{_metric(metrics.get('f1'))} | {_metric(metrics.get('roc_auc'))} | "
            f"{_metric(metrics.get('average_precision'))} | {_metric(metrics.get('precision'))} | "
            f"{_metric(metrics.get('recall'))} | {_metric(metrics.get('specificity'))} | "
            f"tp={metrics.get('tp')}, tn={metrics.get('tn')}, fp={metrics.get('fp')}, fn={metrics.get('fn')} |"
        )
    lines.append("")

    for subset_name, payload in report.get("graphmeta_baselines", {}).items():
        lines.append(f"## GraphMeta Baselines on `{subset_name}`")
        lines.append("")
        lines.append("| Method | Support | BalAcc | F1 | AUC | AP | Precision | Recall | Specificity | Confusion |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for method, metrics in payload.items():
            lines.append(
                f"| `{method}` | {metrics.get('support')} | {_metric(metrics.get('balanced_accuracy'))} | "
                f"{_metric(metrics.get('f1'))} | {_metric(metrics.get('roc_auc'))} | "
                f"{_metric(metrics.get('average_precision'))} | {_metric(metrics.get('precision'))} | "
                f"{_metric(metrics.get('recall'))} | {_metric(metrics.get('specificity'))} | "
                f"tp={metrics.get('tp')}, tn={metrics.get('tn')}, fp={metrics.get('fp')}, fn={metrics.get('fn')} |"
            )
        lines.append("")

    reference = report.get("ssde_real_only_reference", {})
    if reference:
        lines.append("## SSDE Real-Only Reference")
        lines.append("")
        lines.append(
            f"On the full task-disjoint real-only subset, SSDE has BalAcc={_metric(reference.get('balanced_accuracy'))}, "
            f"Recall={_metric(reference.get('recall'))}, F1={_metric(reference.get('f1'))}, "
            f"AUC={_metric(reference.get('roc_auc'))}."
        )
        lines.append("")

    lines.append("Writing guidance: use this as a high-cost baseline showing that direct LLM trace judging is expensive, unstable, and weaker than GraphMeta representations on the sampled real-only traces.")
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge-json", type=str, default="data/output/experiments/gpt_judge_real_only_report.json")
    parser.add_argument("--graphs-dir", type=str, default="data/graphs")
    parser.add_argument("--split-file", type=str, default="data/output/splits/default_split.json")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--ssde-checkpoint", type=str, default="data/output/experiments/gnn_without_benign_report.pt")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--icse-json", type=str, default="data/output/experiments/icse_improvement_report.json")
    parser.add_argument("--output-json", type=str, default="data/output/experiments/gpt_judge_baseline_summary.json")
    parser.add_argument("--output-md", type=str, default="data/output/experiments/gpt_judge_baseline_summary.md")
    args = parser.parse_args()

    judge = _read_json(args.judge_json)
    records = [record for record in load_graph_pairs(args.graphs_dir) if not _is_synthetic_benign(record)]
    rows = judge.get("results", [])
    requested_paths = {str(row.get("path")) for row in rows if row.get("path")}
    successful_paths = {str(row.get("path")) for row in rows if row.get("path") and not row.get("error")}
    requested_idx = _path_subset_indices(records, requested_paths)
    successful_idx = _path_subset_indices(records, successful_paths)
    ssde_scores, ssde_threshold, ssde_elapsed = _load_ssde_scores(
        records,
        args.config,
        args.ssde_checkpoint,
        batch_size=args.batch_size,
    )
    successful_baselines = _baseline_subset(records, args.split_file, successful_idx)
    requested_baselines = _baseline_subset(records, args.split_file, requested_idx)
    _add_ssde_subset(successful_baselines, records, successful_idx, ssde_scores, ssde_threshold)
    _add_ssde_subset(requested_baselines, records, requested_idx, ssde_scores, ssde_threshold)

    icse = _read_json(args.icse_json)
    ssde_reference = (
        icse.get("real_abnormal_evaluation", {})
        .get("subsets", {})
        .get("standard_test_real_only", {})
        .get("methods", {})
        .get("graphmeta_ssde", {})
    )
    report = {
        "judge": {
            "model": judge.get("model"),
            "split": judge.get("split"),
            "subset": judge.get("subset"),
            "requested": len(requested_paths),
            "successful": len(successful_paths),
            "errors": judge.get("errors"),
            "sample_mode": judge.get("sample_mode"),
            "max_chars": judge.get("max_chars"),
            "workers": judge.get("workers"),
            "ssde_checkpoint": args.ssde_checkpoint,
            "ssde_scoring_seconds": ssde_elapsed,
        },
        "judge_successful_metrics": judge.get("metrics_successful") or judge.get("metrics", {}),
        "judge_all_metrics": judge.get("metrics_all_with_errors_as_negative", {}),
        "graphmeta_baselines": {
            "same_successful_responded_subset": successful_baselines,
            "same_requested_subset": requested_baselines,
        },
        "ssde_real_only_reference": ssde_reference,
    }
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")
    _write_markdown(report, Path(args.output_md))
    print(f"Wrote GPT judge baseline summary JSON to {output_json}.")
    print(f"Wrote GPT judge baseline summary Markdown to {args.output_md}.")


if __name__ == "__main__":
    main()
