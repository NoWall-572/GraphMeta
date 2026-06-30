"""Combine the strongest Who&When attribution predictors by dataset split."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


GOLD_AGENT_KEYS = ["mistake_agent", "failed_agent", "failure_agent", "agent"]
GOLD_STEP_KEYS = ["mistake_step", "failed_step", "failure_step", "step"]


def _first_value(payload: Dict[str, Any], keys: Iterable[str], default: str = "") -> str:
    for key in keys:
        value = payload.get(key)
        if value not in {None, ""}:
            return str(value)
    return default


def _load_gold(dataset_dir: Path) -> Dict[str, Dict[str, str]]:
    gold = {}
    for path in sorted(dataset_dir.glob("*.json"), key=lambda item: int(item.stem) if item.stem.isdigit() else item.name):
        record = json.loads(path.read_text(encoding="utf-8"))
        gold[path.name] = {
            "agent": _first_value(record, GOLD_AGENT_KEYS),
            "step": _first_value(record, GOLD_STEP_KEYS),
        }
    return gold


def _parse_prediction_log(path: Path) -> Dict[str, Dict[str, str]]:
    predictions: Dict[str, Dict[str, str]] = {}
    current_file = ""
    if not path.exists():
        return predictions
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        file_match = re.match(r"Prediction for (.+):", line)
        if file_match:
            current_file = file_match.group(1).strip()
            predictions[current_file] = {"agent": "Unknown", "step": "0"}
            continue
        if not current_file:
            continue
        agent_match = re.match(r"Agent Name:\s*(.+)", line)
        if agent_match:
            predictions[current_file]["agent"] = agent_match.group(1).strip()
            continue
        step_match = re.match(r"Step Number:\s*(.+)", line)
        if step_match:
            predictions[current_file]["step"] = step_match.group(1).strip()
    return predictions


def _official_agent_match(gold: str, pred: str) -> bool:
    match = re.search(r"([\w_]+)", str(pred), re.IGNORECASE)
    official_pred = match.group(1) if match else str(pred)
    return bool(gold and official_pred and str(gold).strip().lower() in official_pred.strip().lower())


def _official_step_match(gold: str, pred: str) -> bool:
    return bool(gold and str(gold).strip() in str(pred).strip())


def _majority(gold: Dict[str, Dict[str, str]], field: str) -> Dict[str, Any]:
    counts = Counter(item[field] for item in gold.values() if item[field])
    if not counts:
        return {"prediction": "", "accuracy": 0.0, "correct": 0}
    prediction, correct = counts.most_common(1)[0]
    return {"prediction": prediction, "accuracy": correct / len(gold), "correct": correct}


def _evaluate_dataset(gold: Dict[str, Dict[str, str]], predictions: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
    rows = []
    agent_correct = 0
    step_correct = 0
    for filename, actual in gold.items():
        prediction = predictions.get(filename, {"agent": "Unknown", "step": "0"})
        is_agent_correct = _official_agent_match(actual["agent"], prediction["agent"])
        is_step_correct = _official_step_match(actual["step"], prediction["step"])
        agent_correct += int(is_agent_correct)
        step_correct += int(is_step_correct)
        rows.append(
            {
                "file": filename,
                "gold_agent": actual["agent"],
                "gold_step": actual["step"],
                "pred_agent": prediction["agent"],
                "pred_step": prediction["step"],
                "agent_correct": is_agent_correct,
                "step_correct": is_step_correct,
            }
        )
    total = len(gold)
    return {
        "total": total,
        "agent_correct": agent_correct,
        "step_correct": step_correct,
        "agent_accuracy": agent_correct / total if total else 0.0,
        "step_accuracy": step_correct / total if total else 0.0,
        "majority_agent": _majority(gold, "agent"),
        "majority_step": _majority(gold, "step"),
        "predictions": rows,
    }


def _write_prediction_log(predictions: Dict[str, Dict[str, str]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for filename in sorted(predictions, key=lambda item: int(Path(item).stem) if Path(item).stem.isdigit() else item):
        lines.append(f"Prediction for {filename}:")
        lines.append(f"Agent Name: {predictions[filename]['agent']}")
        lines.append(f"Step Number: {predictions[filename]['step']}")
        lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _write_markdown(report: Dict[str, Any], output_path: Path) -> None:
    lines = ["# Who&When Hybrid Attribution Report", ""]
    lines.append("This report uses the strongest current GraphMeta attribution path per Who&When subset.")
    lines.append("")
    lines.append("| Dataset | Source | Agent Accuracy | Step Accuracy | Majority Agent | Majority Step | Total |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for dataset, result in report["datasets"].items():
        lines.append(
            f"| {dataset} | `{result['source']}` | "
            f"{result['agent_accuracy']:.4f} ({result['agent_accuracy'] * 100:.2f}%) | "
            f"{result['step_accuracy']:.4f} ({result['step_accuracy'] * 100:.2f}%) | "
            f"{result['majority_agent']['accuracy']:.4f} | {result['majority_step']['accuracy']:.4f} | "
            f"{result['total']} |"
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="third_party/Agents_Failure_Attribution/Who&When")
    parser.add_argument("--algorithm-log", type=str, default="data/output/experiments/whowhen_attribution_head_predictions/Algorithm-Generated.txt")
    parser.add_argument("--hand-log", type=str, default="data/output/experiments/whowhen_predictions/graphmeta_root_cause/Hand-Crafted.txt")
    parser.add_argument("--prediction-dir", type=str, default="data/output/experiments/whowhen_hybrid_predictions")
    parser.add_argument("--output-json", type=str, default="data/output/experiments/whowhen_hybrid_report.json")
    parser.add_argument("--output-md", type=str, default="data/output/experiments/whowhen_hybrid_report.md")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    sources = {
        "Algorithm-Generated": ("supervised_extra_trees", Path(args.algorithm_log)),
        "Hand-Crafted": ("graphmeta_root_cause", Path(args.hand_log)),
    }
    report: Dict[str, Any] = {"data_root": str(data_root), "datasets": {}}
    for dataset, (source_name, log_path) in sources.items():
        gold = _load_gold(data_root / dataset)
        predictions = _parse_prediction_log(log_path)
        result = _evaluate_dataset(gold, predictions)
        result["source"] = source_name
        report["datasets"][dataset] = result
        _write_prediction_log(predictions, Path(args.prediction_dir) / f"{dataset}.txt")
        print(
            f"{dataset} [{source_name}]: Agent Accuracy={result['agent_accuracy']:.4f}, "
            f"Step Accuracy={result['step_accuracy']:.4f}, total={result['total']}"
        )

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")
    _write_markdown(report, Path(args.output_md))
    print(f"Wrote JSON report to {output_json}.")
    print(f"Wrote Markdown report to {args.output_md}.")


if __name__ == "__main__":
    main()
