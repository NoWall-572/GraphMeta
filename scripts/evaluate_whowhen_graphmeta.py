"""Evaluate GraphMeta-style failure attribution on Who&When Bench."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graphmeta.graph.features import event_text, build_node_feature


FAILURE_TERMS = {
    "traceback": 4.0,
    "exception": 3.5,
    "error": 2.5,
    "failed": 2.5,
    "failure": 2.5,
    "incorrect": 2.0,
    "wrong": 2.0,
    "invalid": 2.0,
    "not found": 2.0,
    "cannot": 1.8,
    "unable": 1.8,
    "timeout": 2.5,
    "timed out": 2.5,
    "retry": 1.2,
    "hallucinat": 2.0,
    "inconsistent": 1.8,
    "contradict": 1.8,
    "missing": 1.5,
    "unavailable": 1.5,
    "permission denied": 3.0,
    "test failed": 3.0,
}

AGENT_KEYS = ["agent", "agent_name", "name", "role", "speaker", "sender", "from"]
TEXT_KEYS = ["content", "message", "text", "thought", "action", "observation", "response", "output"]
STEP_KEYS = ["step", "step_number", "round", "turn", "index"]


def _load_records(dataset_dir: Path) -> List[Tuple[Path, Dict[str, Any]]]:
    records = []
    for path in sorted(dataset_dir.glob("*.json"), key=lambda item: item.name):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        records.append((path, payload))
    return records


def _first_value(payload: Dict[str, Any], keys: Iterable[str], default: str = "") -> str:
    for key in keys:
        value = payload.get(key)
        if value not in {None, ""}:
            return str(value)
    return default


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _history_items(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    for key in ["history", "messages", "trajectory", "trace", "conversation", "steps", "log"]:
        value = record.get(key)
        if isinstance(value, list):
            return [item if isinstance(item, dict) else {"content": item} for item in value]
        if isinstance(value, str):
            return [{"content": line} for line in value.splitlines() if line.strip()]
    return [{"content": record.get("question") or record.get("prompt") or ""}]


def _agent_name(item: Dict[str, Any]) -> str:
    value = _first_value(item, AGENT_KEYS)
    if value:
        return value
    text = _item_text(item)
    match = re.match(r"\s*([A-Za-z][A-Za-z0-9 _.-]{0,40})\s*:", text)
    if match:
        return match.group(1).strip()
    return "Unknown"


def _step_number(item: Dict[str, Any], fallback: int) -> str:
    value = _first_value(item, STEP_KEYS)
    return str(value) if value else str(fallback)


def _item_text(item: Dict[str, Any]) -> str:
    chunks = []
    for key in TEXT_KEYS:
        if key in item and item[key] not in {None, ""}:
            chunks.append(_stringify(item[key]))
    if not chunks:
        chunks.append(_stringify(item))
    return "\n".join(chunks)


def _graphmeta_step_score(item: Dict[str, Any], index: int, total: int) -> float:
    text = _item_text(item)
    lower = text.lower()
    lexical_score = sum(weight * lower.count(term) for term, weight in FAILURE_TERMS.items())

    payload = {
        "role": _agent_name(item),
        "content": text,
        "tool": item.get("tool") or item.get("action_type") or "",
        "args": {key: value for key, value in item.items() if key not in TEXT_KEYS},
        "state_id": item.get("state_id") or item.get("type") or "",
        "stdout": text,
        "screenshot_path": item.get("screenshot_path") or "",
        "dom_path": item.get("dom_path") or "",
    }
    kind = "message"
    if any(key in item for key in ["tool", "args", "action", "action_type"]):
        kind = "action"
    if any(key in item for key in ["observation", "stdout", "state_id"]):
        kind = "state"
    feature_vec = build_node_feature(
        kind=kind,
        timestamp=float(index),
        previous_timestamp=float(index - 1) if index > 1 else None,
        next_timestamp=float(index + 1) if index < total else None,
        min_timestamp=1.0,
        time_range=float(max(total - 1, 1)),
        index=index - 1,
        event_count=total,
        payload=payload,
    )
    marker_score = sum(feature_vec[24:63])
    length_score = min(math.log1p(len(text)) / math.log1p(8000), 1.0)
    recency_score = index / max(total, 1)
    negative_verdict = 2.0 if re.search(r"\b(no|not|never|failed|wrong|incorrect)\b", lower) else 0.0
    return lexical_score + marker_score + 0.4 * length_score + 0.25 * recency_score + negative_verdict


def _predict_symptom(record: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    items = _history_items(record)
    if not items:
        return "Unknown", "1", {"reason": "empty_history"}
    scored = []
    total = len(items)
    for idx, item in enumerate(items):
        scored.append((_graphmeta_step_score(item, idx + 1, total), idx, item))
    scored.sort(key=lambda value: (value[0], value[1]), reverse=True)
    score, idx, item = scored[0]
    agent = _agent_name(item)
    step = _step_number(item, idx)
    return agent, step, {"method": "graphmeta_symptom", "score": score, "rank": idx, "history_len": total}


def _first_named_agent(record: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    for idx, item in enumerate(_history_items(record)):
        agent = _agent_name(item)
        if agent not in {
            "user",
            "human",
            "Computer_terminal",
            "ComputerTerminal",
            "Orchestrator (thought)",
            "Orchestrator (-> WebSurfer)",
        }:
            return agent, str(idx), {"method": "first_named_agent", "rank": idx}
    items = _history_items(record)
    return _agent_name(items[0]), "0", {"method": "first_named_agent", "rank": 0}


def _last_non_orchestrator(record: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    items = _history_items(record)
    for idx in range(len(items) - 1, -1, -1):
        agent = _agent_name(items[idx])
        if not agent.startswith("Orchestrator") and agent not in {
            "user",
            "human",
            "Computer_terminal",
            "ComputerTerminal",
        }:
            return agent, str(idx), {"method": "last_non_orchestrator", "rank": idx}
    return _agent_name(items[-1]), str(len(items) - 1), {"method": "last_non_orchestrator", "rank": len(items) - 1}


def _predict_root_cause(record: Dict[str, Any]) -> Tuple[str, str, Dict[str, Any]]:
    """Heuristic root-cause attribution without reading labels.

    Algorithm-generated traces tend to place the decisive expert mistake at the
    first substantive specialist response, while hand-crafted Magentic-One logs
    often fail after repeated web/file/tool interaction. We combine this
    structural prior with the symptom-localization score for the step when
    available.
    """
    if "system_prompt" in record:
        agent, _, agent_meta = _first_named_agent(record)
        _, step, symptom_meta = _predict_symptom(record)
        return agent, step, {
            "method": "graphmeta_root_cause",
            "agent_rule": agent_meta,
            "step_rule": symptom_meta,
        }
    agent, step, meta = _last_non_orchestrator(record)
    return agent, step, {"method": "graphmeta_root_cause", "rule": meta}


def _predict(record: Dict[str, Any], method: str) -> Tuple[str, str, Dict[str, Any]]:
    if method == "graphmeta_symptom":
        return _predict_symptom(record)
    if method == "graphmeta_root_cause":
        return _predict_root_cause(record)
    raise ValueError(f"Unknown method: {method}")


def _gold(record: Dict[str, Any]) -> Tuple[str, str]:
    agent = _first_value(record, ["mistake_agent", "failed_agent", "failure_agent", "agent"])
    step = _first_value(record, ["mistake_step", "failed_step", "failure_step", "step"])
    return agent, step


def _official_match(gold: str, pred: str) -> bool:
    if not gold or not pred:
        return False
    return str(gold).strip().lower() in str(pred).strip().lower()


def _evaluate(records: List[Tuple[Path, Dict[str, Any]]], method: str) -> Dict[str, Any]:
    predictions = []
    agent_correct = 0
    step_correct = 0
    skipped = 0
    for path, record in records:
        gold_agent, gold_step = _gold(record)
        pred_agent, pred_step, meta = _predict(record, method)
        if not gold_agent or not gold_step:
            skipped += 1
        if _official_match(gold_agent, pred_agent):
            agent_correct += 1
        if _official_match(gold_step, pred_step):
            step_correct += 1
        predictions.append(
            {
                "file": path.name,
                "gold_agent": gold_agent,
                "gold_step": gold_step,
                "pred_agent": pred_agent,
                "pred_step": pred_step,
                "meta": meta,
            }
        )

    total = len(records)
    return {
        "total": total,
        "method": method,
        "skipped_missing_gold": skipped,
        "agent_correct": agent_correct,
        "step_correct": step_correct,
        "agent_accuracy": agent_correct / total if total else 0.0,
        "step_accuracy": step_correct / total if total else 0.0,
        "majority_agent": _majority_baseline(records, "agent"),
        "majority_step": _majority_baseline(records, "step"),
        "predictions": predictions,
    }


def _majority_baseline(records: List[Tuple[Path, Dict[str, Any]]], target: str) -> Dict[str, Any]:
    values = []
    for _, record in records:
        agent, step = _gold(record)
        values.append(agent if target == "agent" else step)
    counts = Counter(str(value) for value in values if value not in {None, ""})
    if not records or not counts:
        return {"prediction": "", "correct": 0, "accuracy": 0.0}
    prediction, correct = counts.most_common(1)[0]
    return {
        "prediction": prediction,
        "correct": correct,
        "accuracy": correct / len(records),
    }


def _write_official_prediction_log(predictions: List[Dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for item in predictions:
        lines.append(f"Prediction for {item['file']}:")
        lines.append(f"Agent Name: {item['pred_agent']}")
        lines.append(f"Step Number: {item['pred_step']}")
        lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _write_markdown(report: Dict[str, Any], output_path: Path) -> None:
    lines = ["# Who&When Bench GraphMeta Attribution Report", ""]
    for name, method_results in report["datasets"].items():
        lines.append(f"## {name}")
        first_result = next(iter(method_results.values()))
        lines.append(f"- Total: {first_result['total']}")
        lines.append(
            f"- Majority Agent Baseline: {first_result['majority_agent']['accuracy']:.4f} "
            f"({first_result['majority_agent']['prediction']})"
        )
        lines.append(
            f"- Majority Step Baseline: {first_result['majority_step']['accuracy']:.4f} "
            f"({first_result['majority_step']['prediction']})"
        )
        lines.append("")
        lines.append("| Method | Agent Accuracy | Step Accuracy | Agent Correct | Step Correct |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for method, result in method_results.items():
            lines.append(
                f"| `{method}` | {result['agent_accuracy']:.4f} ({result['agent_accuracy'] * 100:.2f}%) | "
                f"{result['step_accuracy']:.4f} ({result['step_accuracy'] * 100:.2f}%) | "
                f"{result['agent_correct']} | {result['step_correct']} |"
            )
        lines.append(f"- Missing gold labels: {first_result['skipped_missing_gold']}")
        lines.append("")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data/external/whowhen")
    parser.add_argument("--datasets", type=str, default="Algorithm-Generated,Hand-Crafted")
    parser.add_argument("--output-json", type=str, default="data/output/experiments/whowhen_graphmeta_report.json")
    parser.add_argument("--output-md", type=str, default="data/output/experiments/whowhen_graphmeta_report.md")
    parser.add_argument("--prediction-dir", type=str, default="data/output/experiments/whowhen_predictions")
    parser.add_argument("--methods", type=str, default="graphmeta_symptom,graphmeta_root_cause")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    requested = [item.strip() for item in args.datasets.split(",") if item.strip()]
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    report = {"data_root": str(data_root), "datasets": {}}
    for dataset_name in requested:
        dataset_dir = data_root / dataset_name
        records = _load_records(dataset_dir)
        if not records:
            print(f"Warning: no JSON records found in {dataset_dir}.")
            continue
        report["datasets"][dataset_name] = {}
        for method in methods:
            result = _evaluate(records, method)
            report["datasets"][dataset_name][method] = result
            _write_official_prediction_log(
                result["predictions"],
                Path(args.prediction_dir) / method / f"{dataset_name}.txt",
            )
            print(
                f"{dataset_name} [{method}]: Agent Accuracy={result['agent_accuracy']:.4f}, "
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
