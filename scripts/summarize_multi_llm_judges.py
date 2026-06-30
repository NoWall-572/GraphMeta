"""Summarize multiple LLM judge baseline reports."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
from sklearn.metrics import average_precision_score, balanced_accuracy_score, precision_recall_fscore_support, roc_auc_score


MODEL_DISPLAY_NAMES = {
    "mimo-v2.5-pro": "MIMO-V2.5-Pro",
    "google/gemini-3.5-flash": "Gemini-3.5-Flash",
    "deepseek/deepseek-v4-pro:free": "DeepSeek-V4-Pro",
    "qwen/qwen3.6-plus:free": "Qwen3.6-Plus",
    "z-ai/glm-5.1:free": "GLM-5.1",
}


def _display_model_name(model: Any) -> str:
    raw = str(model or "")
    if raw in MODEL_DISPLAY_NAMES:
        return MODEL_DISPLAY_NAMES[raw]
    name = raw.split("/")[-1].removesuffix(":free")
    return name or raw


def _read_json(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _metric(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if math.isnan(value):
            return "n/a"
        return f"{value:.4f}"
    return str(value)


def _row(report: Dict[str, Any], path: Path) -> Dict[str, Any]:
    successful = report.get("metrics_successful") or report.get("metrics", {})
    all_metrics = report.get("metrics_all_with_errors_as_negative", {})
    results = report.get("results", []) if isinstance(report.get("results"), list) else []
    requested = len(results)
    successful_count = sum(1 for item in results if isinstance(item, dict) and not item.get("error"))
    return {
        "path": str(path),
        "provider": report.get("provider", ""),
        "model": report.get("model", ""),
        "display_model": _display_model_name(report.get("model", "")),
        "split": report.get("split", ""),
        "subset": report.get("subset", ""),
        "scenario": report.get("scenario", ""),
        "requested": requested,
        "successful": successful_count,
        "errors": int(report.get("errors", max(requested - successful_count, 0)) or 0),
        "successful_only": successful,
        "errors_as_negative": all_metrics,
    }


def _raw_report(report: Dict[str, Any], path: Path | None = None) -> Dict[str, Any] | None:
    results = report.get("results", [])
    if not isinstance(results, list) or not results:
        return None
    return {
        "path": str(path or ""),
        "model": report.get("model", ""),
        "display_model": _display_model_name(report.get("model", "")),
        "results": {
            str(row.get("path")): row
            for row in results
            if isinstance(row, dict) and row.get("path")
        },
    }


def _collect(paths: Iterable[Path]) -> List[Dict[str, Any]]:
    rows = []
    for path in sorted(paths):
        report = _read_json(path)
        if not report:
            continue
        rows.append(_row(report, path))
    return rows


def _collect_raw(paths: Iterable[Path], gpt_report_path: str | Path) -> List[Dict[str, Any]]:
    raw: List[Dict[str, Any]] = []
    gpt_report = _raw_report(_read_json(gpt_report_path), Path(gpt_report_path))
    if gpt_report:
        raw.append(gpt_report)
    for path in sorted(paths):
        report = _raw_report(_read_json(path), path)
        if report:
            raw.append(report)
    return raw


def _row_from_gpt_summary(report: Dict[str, Any]) -> Dict[str, Any] | None:
    judge = report.get("judge", {})
    if not judge:
        return None
    return {
        "path": "",
        "provider": "",
        "model": judge.get("model", ""),
        "display_model": _display_model_name(judge.get("model", "")),
        "split": judge.get("split", ""),
        "subset": judge.get("subset", ""),
        "scenario": "",
        "requested": judge.get("requested"),
        "successful": judge.get("successful"),
        "errors": judge.get("errors"),
        "successful_only": report.get("judge_successful_metrics", {}),
        "errors_as_negative": report.get("judge_all_metrics", {}),
    }


def _prepend_reference_judge(rows: List[Dict[str, Any]], summary_path: str | Path) -> List[Dict[str, Any]]:
    summary = _read_json(summary_path)
    row = _row_from_gpt_summary(summary)
    if not row:
        return rows
    existing_names = {str(item.get("display_model") or item.get("model")) for item in rows}
    if str(row.get("display_model") or row.get("model")) in existing_names:
        return rows
    return [row, *rows]


def _compute_metrics(scores: List[float], labels: List[int]) -> Dict[str, Any]:
    if not scores or len(set(labels)) < 2:
        return {"support": len(scores)}
    score_array = np.asarray(scores, dtype=float)
    label_array = np.asarray(labels, dtype=int)
    pred_array = (score_array >= 0.5).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(label_array, pred_array, average="binary", zero_division=0)
    tp = int(np.sum((pred_array == 1) & (label_array == 1)))
    tn = int(np.sum((pred_array == 0) & (label_array == 0)))
    fp = int(np.sum((pred_array == 1) & (label_array == 0)))
    fn = int(np.sum((pred_array == 0) & (label_array == 1)))
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(label_array, score_array)),
        "average_precision": float(average_precision_score(label_array, score_array)),
        "balanced_accuracy": float(balanced_accuracy_score(label_array, pred_array)),
        "specificity": float(tn / max(tn + fp, 1)),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "support": int(len(scores)),
    }


def _ensemble_scores(raw_reports: List[Dict[str, Any]], mode: str) -> Dict[str, Any]:
    if not raw_reports:
        return {}
    common_paths = set(raw_reports[0].get("results", {}))
    for report in raw_reports[1:]:
        common_paths &= set(report.get("results", {}))
    paths = sorted(common_paths)
    if not paths:
        return {}
    use_reports = raw_reports
    if mode.endswith("_new_models") and len(raw_reports) > 1:
        use_reports = raw_reports[1:]
    labels: List[int] = []
    scores: List[float] = []
    for path in paths:
        labels.append(int(raw_reports[0]["results"][path].get("label", 0)))
        model_scores: List[float] = []
        model_preds: List[int] = []
        for report in use_reports:
            row = report["results"][path]
            if row.get("error"):
                score = 0.0
                pred = 0
            else:
                score = float(row.get("score", 0.0))
                pred = int(row.get("pred_label", 0))
            model_scores.append(score)
            model_preds.append(pred)
        if mode.startswith("mean_score"):
            scores.append(float(sum(model_scores) / max(len(model_scores), 1)))
        elif mode.startswith("majority_vote"):
            scores.append(float(sum(model_preds) / max(len(model_preds), 1)))
        elif mode.startswith("any_positive"):
            scores.append(1.0 if any(model_preds) else 0.0)
        elif mode.startswith("unanimous_positive"):
            scores.append(1.0 if all(model_preds) else 0.0)
        else:
            raise ValueError(f"Unknown ensemble mode: {mode}")
    return _compute_metrics(scores, labels)


def _ensembles(raw_reports: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    methods = [
        ("mean_score_all_models", "Mean score, all LLM judges"),
        ("majority_vote_all_models", "Majority vote, all LLM judges"),
        ("mean_score_new_models", "Mean score, completed additional LLM judges"),
        ("majority_vote_new_models", "Majority vote, completed additional LLM judges"),
        ("unanimous_positive_new_models", "Unanimous positive, completed additional LLM judges"),
    ]
    rows = []
    for method, display in methods:
        metrics = _ensemble_scores(raw_reports, method)
        if metrics:
            rows.append({"method": method, "display_method": display, "metrics": metrics})
    return rows


def _write_markdown(rows: List[Dict[str, Any]], output: Path) -> None:
    lines = ["# Multi-LLM Judge Baseline Comparison", ""]
    lines.append(
        "Direct LLM judges use compact source/follow-up trace prompts and return JSON labels. "
        "Errors-as-negative treats API/parse failures as normal predictions for a conservative deployment view."
    )
    lines.append("")
    lines.append("| Model | Requested | Successful | Errors | Successful BalAcc | Successful F1 | Successful AUC | Errors-Neg BalAcc | Errors-Neg F1 |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        succ = row.get("successful_only", {})
        all_metrics = row.get("errors_as_negative", {})
        lines.append(
            f"| `{row.get('display_model') or _display_model_name(row.get('model'))}` | {row.get('requested')} | "
            f"{row.get('successful')} | {row.get('errors')} | "
            f"{_metric(succ.get('balanced_accuracy'))} | {_metric(succ.get('f1'))} | "
            f"{_metric(succ.get('roc_auc'))} | {_metric(all_metrics.get('balanced_accuracy'))} | "
            f"{_metric(all_metrics.get('f1'))} |"
        )
    lines.append("")
    ensembles = getattr(_write_markdown, "ensembles", [])
    if ensembles:
        lines.append("## LLM Judge Ensemble Variants")
        lines.append("")
        lines.append("| Ensemble | Support | BalAcc | F1 | AUC | AP | Precision | Recall | Specificity | Confusion |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for row in ensembles:
            metrics = row.get("metrics", {})
            lines.append(
                f"| `{row.get('display_method')}` | {metrics.get('support')} | "
                f"{_metric(metrics.get('balanced_accuracy'))} | {_metric(metrics.get('f1'))} | "
                f"{_metric(metrics.get('roc_auc'))} | {_metric(metrics.get('average_precision'))} | "
                f"{_metric(metrics.get('precision'))} | {_metric(metrics.get('recall'))} | "
                f"{_metric(metrics.get('specificity'))} | "
                f"tp={metrics.get('tp')}, tn={metrics.get('tn')}, fp={metrics.get('fp')}, fn={metrics.get('fn')} |"
            )
        lines.append("")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports-dir", type=str, default="data/output/experiments/llm_judges")
    parser.add_argument("--report-glob", type=str, default="*_report.json")
    parser.add_argument("--gpt-judge-summary-json", type=str, default="data/output/experiments/gpt_judge_baseline_summary.json")
    parser.add_argument("--gpt-judge-report-json", type=str, default="data/output/experiments/gpt_judge_real_only_report.json")
    parser.add_argument("--output-json", type=str, default="data/output/experiments/llm_judge_model_comparison.json")
    parser.add_argument("--output-md", type=str, default="data/output/experiments/llm_judge_model_comparison.md")
    args = parser.parse_args()

    reports_dir = Path(args.reports_dir)
    rows = _collect(reports_dir.glob(args.report_glob))
    rows = _prepend_reference_judge(rows, args.gpt_judge_summary_json)
    raw_reports = _collect_raw(reports_dir.glob(args.report_glob), args.gpt_judge_report_json)
    ensemble_rows = _ensembles(raw_reports)
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(
            {
                "reports_dir": str(reports_dir),
                "rows": rows,
                "ensembles": ensemble_rows,
            },
            ensure_ascii=True,
            indent=2,
        ),
        encoding="utf-8",
    )
    _write_markdown.ensembles = ensemble_rows  # type: ignore[attr-defined]
    _write_markdown(rows, Path(args.output_md))
    print(f"Wrote multi-LLM judge summary to {output_json} and {args.output_md}.")


if __name__ == "__main__":
    main()
