"""Train a supervised GraphMeta attribution head on Who&When Bench."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

if __package__:
    from .whowhen_metrics import agent_match, step_match
else:
    from whowhen_metrics import agent_match, step_match

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graphmeta.graph.features import build_node_feature


AGENT_KEYS = ["agent", "agent_name", "name", "role", "speaker", "sender", "from"]
TEXT_KEYS = ["content", "message", "text", "thought", "action", "observation", "response", "output"]
STEP_KEYS = ["step", "step_number", "round", "turn", "index"]
ROLE_HASH_DIM = 32
FAILURE_TERMS = [
    "traceback",
    "exception",
    "error",
    "failed",
    "failure",
    "incorrect",
    "wrong",
    "invalid",
    "not found",
    "cannot",
    "unable",
    "timeout",
    "timed out",
    "retry",
    "in_loop",
    "stuck",
    "irrelevant",
]


@dataclass
class Example:
    dataset: str
    path: Path
    record: Dict[str, Any]
    items: List[Dict[str, Any]]
    gold_agent: str
    gold_step: int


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
        return _normalize_agent_name(value)
    text = _item_text(item)
    match = re.match(r"\s*([A-Za-z][A-Za-z0-9 _.-]{0,40})\s*:", text)
    if match:
        return _normalize_agent_name(match.group(1).strip())
    return "Unknown"


def _normalize_agent_name(value: str) -> str:
    text = str(value).strip()
    if text.startswith("Orchestrator"):
        return "Orchestrator"
    match = re.match(r"([\w_]+)", text)
    return match.group(1) if match else text


def _item_text(item: Dict[str, Any]) -> str:
    chunks = []
    for key in TEXT_KEYS:
        if key in item and item[key] not in {None, ""}:
            chunks.append(_stringify(item[key]))
    if not chunks:
        chunks.append(_stringify(item))
    return "\n".join(chunks)


def _step_number(item: Dict[str, Any], fallback: int) -> int:
    value = _first_value(item, STEP_KEYS)
    if value:
        try:
            return int(value)
        except ValueError:
            pass
    return fallback


def _gold(record: Dict[str, Any]) -> Tuple[str, int]:
    agent = _first_value(record, ["mistake_agent", "failed_agent", "failure_agent", "agent"])
    step = _first_value(record, ["mistake_step", "failed_step", "failure_step", "step"])
    try:
        step_int = int(step)
    except ValueError:
        step_int = -1
    return agent, step_int


def _kind(item: Dict[str, Any]) -> str:
    if any(key in item for key in ["observation", "stdout", "state_id"]):
        return "state"
    if any(key in item for key in ["tool", "args", "action", "action_type"]):
        return "action"
    return "message"


def _role_hash(agent: str) -> np.ndarray:
    values = np.zeros(ROLE_HASH_DIM, dtype=np.float32)
    tokens = re.findall(r"[A-Za-z0-9_]+", agent.lower()) or [agent.lower()]
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        number = int.from_bytes(digest, byteorder="little", signed=False)
        values[number % ROLE_HASH_DIM] += 1.0 if (number >> 8) % 2 == 0 else -1.0
    norm = np.linalg.norm(values)
    if norm > 1e-9:
        values /= norm
    return values


def _node_feature(item: Dict[str, Any], idx: int, total: int) -> np.ndarray:
    text = _item_text(item)
    kind = _kind(item)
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
    values = build_node_feature(
        kind=kind,
        timestamp=float(idx + 1),
        previous_timestamp=float(idx) if idx > 0 else None,
        next_timestamp=float(idx + 2) if idx < total - 1 else None,
        min_timestamp=1.0,
        time_range=float(max(total - 1, 1)),
        index=idx,
        event_count=total,
        payload=payload,
    )
    return np.asarray(values, dtype=np.float32)


def _cosine_distance(left: np.ndarray, right: np.ndarray) -> float:
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom <= 1e-9:
        return 0.0
    return float(1.0 - np.dot(left, right) / denom)


def _features_for_example(example: Example) -> Tuple[np.ndarray, List[str], List[int]]:
    items = example.items
    total = len(items)
    node_features = [_node_feature(item, idx, total) for idx, item in enumerate(items)]
    if not node_features:
        return np.zeros((0, 1), dtype=np.float32), [], []

    global_mean = np.mean(node_features, axis=0)
    first_named_idx = _first_named_index(items)
    last_non_orch_idx = _last_non_orchestrator_index(items)
    symptom_scores = np.asarray([_symptom_score(item) for item in items], dtype=np.float32)
    max_symptom = float(np.max(symptom_scores)) if symptom_scores.size else 1.0
    symptom_rank = {
        idx: rank
        for rank, idx in enumerate(np.argsort(-symptom_scores).tolist())
    }
    rows = []
    agents = []
    steps = []
    for idx, (item, node) in enumerate(zip(items, node_features)):
        prev_node = node_features[idx - 1] if idx > 0 else np.zeros_like(node)
        next_node = node_features[idx + 1] if idx < total - 1 else np.zeros_like(node)
        prev_delta = np.abs(node - prev_node)
        next_delta = np.abs(next_node - node)
        context_delta = np.abs(node - global_mean)
        agent = _agent_name(item)
        agent_lower = agent.lower()
        agent_norm = agent_lower.replace("_", "")
        previous_text = _item_text(items[idx - 1]).lower() if idx > 0 else ""
        prior_features = np.asarray(
            [
                1.0 if idx == first_named_idx else 0.0,
                1.0 if idx == last_non_orch_idx else 0.0,
                float(symptom_scores[idx] / max(max_symptom, 1e-6)),
                float(1.0 / (1.0 + symptom_rank.get(idx, len(items)))),
                1.0 if "websurfer" in agent_lower else 0.0,
                1.0 if "orchestrator" in agent_lower else 0.0,
                1.0 if "assistant" == agent_lower else 0.0,
                1.0 if "filesurfer" in agent_lower else 0.0,
                1.0 if "terminal" in agent_lower or "computer" in agent_lower else 0.0,
                1.0 if "human" == agent_lower or "user" == agent_lower else 0.0,
                1.0 if "expert" in agent_lower else 0.0,
                1.0 if "verification" in agent_lower or "validation" in agent_lower else 0.0,
                1.0 if "python" in agent_lower or "debug" in agent_lower or "program" in agent_lower else 0.0,
                1.0 if "data" in agent_lower or "analysis" in agent_lower or "statistics" in agent_lower else 0.0,
                1.0 if "web" in agent_lower or "serving" in agent_lower else 0.0,
                1.0 if "filesurfer" in agent_norm else 0.0,
                1.0 if "computerterminal" in agent_norm else 0.0,
                1.0 if any(term in previous_text for term in ["error", "failed", "traceback", "exception"]) else 0.0,
                1.0 if idx > 0 and _agent_name(items[idx - 1]) != agent else 0.0,
                1.0 if idx < total - 1 and _agent_name(items[idx + 1]) != agent else 0.0,
            ],
            dtype=np.float32,
        )
        position = np.asarray(
            [
                idx / max(total - 1, 1),
                idx / max(total, 1),
                1.0 if idx == 0 else 0.0,
                1.0 if idx == total - 1 else 0.0,
                math.log1p(len(_item_text(item))) / math.log1p(20000),
                _cosine_distance(node, prev_node),
                _cosine_distance(node, next_node),
                _cosine_distance(node, global_mean),
            ],
            dtype=np.float32,
        )
        rows.append(np.concatenate([node, prev_delta, next_delta, context_delta, _role_hash(agent), position, prior_features]))
        agents.append(agent)
        steps.append(_step_number(item, idx))
    return np.vstack(rows).astype(np.float32), agents, steps


def _symptom_score(item: Dict[str, Any]) -> float:
    lower = _item_text(item).lower()
    return float(sum(lower.count(term) for term in FAILURE_TERMS))


def _first_named_index(items: Sequence[Dict[str, Any]]) -> int:
    for idx, item in enumerate(items):
        agent = _agent_name(item)
        if agent not in {"user", "human", "Computer_terminal", "ComputerTerminal", "Orchestrator"}:
            return idx
    return 0


def _last_non_orchestrator_index(items: Sequence[Dict[str, Any]]) -> int:
    for idx in range(len(items) - 1, -1, -1):
        agent = _agent_name(items[idx])
        if agent not in {"user", "human", "Computer_terminal", "ComputerTerminal", "Orchestrator"}:
            return idx
    return max(len(items) - 1, 0)


def _load_examples(data_root: Path, dataset_names: Sequence[str]) -> List[Example]:
    examples = []
    for dataset_name in dataset_names:
        for path in sorted((data_root / dataset_name).glob("*.json"), key=lambda item: int(item.stem) if item.stem.isdigit() else item.stem):
            record = json.loads(path.read_text(encoding="utf-8"))
            gold_agent, gold_step = _gold(record)
            examples.append(
                Example(
                    dataset=dataset_name,
                    path=path,
                    record=record,
                    items=_history_items(record),
                    gold_agent=gold_agent,
                    gold_step=gold_step,
                )
            )
    return examples


def _build_training_matrix(examples: Sequence[Example]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    matrices = []
    y_step = []
    y_agent = []
    for example in examples:
        features, agents, steps = _features_for_example(example)
        if features.shape[0] == 0:
            continue
        matrices.append(features)
        y_step.extend(1 if step == example.gold_step else 0 for step in steps)
        y_agent.extend(1 if example.gold_agent and example.gold_agent in agent else 0 for agent in agents)
    if not matrices:
        return np.zeros((0, 1), dtype=np.float32), np.asarray([], dtype=int), np.asarray([], dtype=int)
    return np.vstack(matrices), np.asarray(y_step, dtype=int), np.asarray(y_agent, dtype=int)


def _make_model(model_type: str, seed: int):
    if model_type == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=3000, solver="liblinear", random_state=seed),
        )
    if model_type == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=250,
            class_weight="balanced",
            min_samples_leaf=1,
            random_state=seed,
            n_jobs=1,
        )
    if model_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
            random_state=seed,
            n_jobs=1,
        )
    if model_type == "hist_gbdt":
        return HistGradientBoostingClassifier(max_iter=120, learning_rate=0.05, l2_regularization=0.1, random_state=seed)
    raise ValueError(f"Unknown model type: {model_type}")


def _fit_head(x: np.ndarray, y: np.ndarray, model_type: str, seed: int):
    if len(set(y.tolist())) < 2:
        raise RuntimeError("Attribution head needs both positive and negative labels.")
    model = _make_model(model_type, seed)
    model.fit(x, y)
    return model


def _probability(model, x: np.ndarray) -> np.ndarray:
    if x.shape[0] == 0:
        return np.asarray([], dtype=float)
    return model.predict_proba(x)[:, 1]


def _predict_example(example: Example, step_model, agent_model) -> Dict[str, Any]:
    features, agents, steps = _features_for_example(example)
    if features.shape[0] == 0:
        return {
            "file": example.path.name,
            "dataset": example.dataset,
            "gold_agent": example.gold_agent,
            "gold_step": str(example.gold_step),
            "pred_agent": "Unknown",
            "pred_step": "",
            "step_prob": 0.0,
            "agent_prob": 0.0,
        }
    step_probs = _probability(step_model, features)
    agent_probs = _probability(agent_model, features)
    step_idx = int(np.argmax(step_probs))

    by_agent: Dict[str, float] = defaultdict(float)
    for agent, prob in zip(agents, agent_probs):
        by_agent[agent] = max(by_agent[agent], float(prob))
    pred_agent, pred_agent_prob = max(by_agent.items(), key=lambda item: item[1])

    return {
        "file": example.path.name,
        "dataset": example.dataset,
        "gold_agent": example.gold_agent,
        "gold_step": str(example.gold_step),
        "pred_agent": pred_agent,
        "pred_step": str(steps[step_idx]),
        "step_prob": float(step_probs[step_idx]),
        "agent_prob": float(pred_agent_prob),
    }


def _metrics(predictions: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(predictions)
    agent_correct = sum(1 for item in predictions if agent_match(item["gold_agent"], item["pred_agent"]))
    step_correct = sum(1 for item in predictions if step_match(item["gold_step"], item["pred_step"]))
    return {
        "total": total,
        "agent_correct": agent_correct,
        "step_correct": step_correct,
        "agent_accuracy": agent_correct / total if total else 0.0,
        "step_accuracy": step_correct / total if total else 0.0,
    }


def _majority_baseline(examples: Sequence[Example], target: str) -> Dict[str, Any]:
    values = [example.gold_agent if target == "agent" else str(example.gold_step) for example in examples]
    counts = Counter(value for value in values if value not in {None, ""})
    if not examples or not counts:
        return {"prediction": "", "accuracy": 0.0}
    prediction, correct = counts.most_common(1)[0]
    return {"prediction": prediction, "accuracy": correct / len(examples), "correct": correct}


def _fold_assignments(examples: Sequence[Example], n_splits: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    labels = [f"{example.dataset}:{example.gold_agent}" for example in examples]
    counts = Counter(labels)
    strat_labels = [label if counts[label] >= n_splits else example.dataset for label, example in zip(labels, examples)]
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.arange(len(examples)), strat_labels))


def _evaluate_oof(examples: Sequence[Example], n_splits: int, seed: int, model_type: str) -> List[Dict[str, Any]]:
    predictions = []
    for fold_idx, (train_idx, test_idx) in enumerate(_fold_assignments(examples, n_splits, seed), start=1):
        train_examples = [examples[idx] for idx in train_idx]
        test_examples = [examples[idx] for idx in test_idx]
        train_x, train_y_step, train_y_agent = _build_training_matrix(train_examples)
        step_model = _fit_head(train_x, train_y_step, model_type, seed)
        agent_model = _fit_head(train_x, train_y_agent, model_type, seed)
        for example in test_examples:
            prediction = _predict_example(example, step_model, agent_model)
            prediction["fold"] = fold_idx
            predictions.append(prediction)
    return predictions


def _train_final(examples: Sequence[Example], model_type: str, seed: int) -> Dict[str, Any]:
    train_x, train_y_step, train_y_agent = _build_training_matrix(examples)
    return {
        "step_model": _fit_head(train_x, train_y_step, model_type, seed),
        "agent_model": _fit_head(train_x, train_y_agent, model_type, seed),
        "feature_dim": int(train_x.shape[1]),
        "train_steps": int(train_x.shape[0]),
        "positive_step_labels": int(train_y_step.sum()),
        "positive_agent_labels": int(train_y_agent.sum()),
    }


def _write_prediction_log(predictions: Sequence[Dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for item in sorted(predictions, key=lambda row: int(Path(row["file"]).stem) if Path(row["file"]).stem.isdigit() else row["file"]):
        lines.append(f"Prediction for {item['file']}:")
        lines.append(f"Agent Name: {item['pred_agent']}")
        lines.append(f"Step Number: {item['pred_step']}")
        lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _write_markdown(report: Dict[str, Any], output_path: Path) -> None:
    lines = ["# Who&When Supervised Attribution Head Report", ""]
    lines.append(f"- Evaluation: {report['evaluation']}")
    lines.append(f"- Model: {report['model_type']}")
    lines.append(f"- Folds: {report['folds']}")
    lines.append("")
    lines.append("| Dataset | Agent Accuracy | Step Accuracy | Majority Agent | Majority Step | Total |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for dataset, result in report["datasets"].items():
        lines.append(
            f"| {dataset} | {result['agent_accuracy']:.4f} ({result['agent_accuracy'] * 100:.2f}%) | "
            f"{result['step_accuracy']:.4f} ({result['step_accuracy'] * 100:.2f}%) | "
            f"{result['majority_agent']['accuracy']:.4f} | {result['majority_step']['accuracy']:.4f} | {result['total']} |"
        )
    lines.append("")
    lines.append("## Final Model")
    for key, value in report["final_model"].items():
        if key != "path":
            lines.append(f"- {key}: {value}")
    lines.append(f"- path: `{report['final_model']['path']}`")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines.insert(1, "\nExact agent identifiers and numeric step indices (exact-v1).")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="third_party/Agents_Failure_Attribution/Who&When")
    parser.add_argument("--datasets", type=str, default="Algorithm-Generated,Hand-Crafted")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="extra_trees", choices=["logreg", "extra_trees", "random_forest", "hist_gbdt"])
    parser.add_argument("--output-json", type=str, default="data/output/experiments/whowhen_attribution_head_report.json")
    parser.add_argument("--output-md", type=str, default="data/output/experiments/whowhen_attribution_head_report.md")
    parser.add_argument("--prediction-dir", type=str, default="data/output/experiments/whowhen_attribution_head_predictions")
    parser.add_argument("--model-out", type=str, default="data/output/models/whowhen_attribution_head.joblib")
    args = parser.parse_args()

    dataset_names = [item.strip() for item in args.datasets.split(",") if item.strip()]
    examples = _load_examples(Path(args.data_root), dataset_names)
    if not examples:
        raise RuntimeError(f"No Who&When JSON examples found under {args.data_root}.")

    predictions = _evaluate_oof(examples, args.folds, args.seed, args.model)
    by_dataset: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    examples_by_dataset: Dict[str, List[Example]] = defaultdict(list)
    for prediction in predictions:
        by_dataset[prediction["dataset"]].append(prediction)
    for example in examples:
        examples_by_dataset[example.dataset].append(example)

    report = {
        "data_root": args.data_root,
        "evaluation": "out_of_fold",
        "model_type": args.model,
        "folds": args.folds,
        "seed": args.seed,
        "datasets": {},
        "final_model": {},
    }
    for dataset in dataset_names:
        dataset_predictions = by_dataset[dataset]
        dataset_examples = examples_by_dataset[dataset]
        result = _metrics(dataset_predictions)
        result["predictions"] = [
            {key: row[key] for key in ("file", "gold_agent", "gold_step", "pred_agent", "pred_step", "fold")}
            for row in dataset_predictions
        ]
        result["majority_agent"] = _majority_baseline(dataset_examples, "agent")
        result["majority_step"] = _majority_baseline(dataset_examples, "step")
        report["datasets"][dataset] = result
        _write_prediction_log(dataset_predictions, Path(args.prediction_dir) / f"{dataset}.txt")
        print(
            f"{dataset}: Agent Accuracy={result['agent_accuracy']:.4f}, "
            f"Step Accuracy={result['step_accuracy']:.4f}, total={result['total']}"
        )

    final_model = _train_final(examples, args.model, args.seed)
    model_payload = {
        "step_model": final_model["step_model"],
        "agent_model": final_model["agent_model"],
        "feature_dim": final_model["feature_dim"],
        "datasets": dataset_names,
        "seed": args.seed,
        "model_type": args.model,
    }
    model_out = Path(args.model_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_payload, model_out)
    report["final_model"] = {
        "path": str(model_out),
        "feature_dim": final_model["feature_dim"],
        "train_steps": final_model["train_steps"],
        "positive_step_labels": final_model["positive_step_labels"],
        "positive_agent_labels": final_model["positive_agent_labels"],
    }

    report["matching"] = "exact-v1"
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")
    _write_markdown(report, Path(args.output_md))
    print(f"Wrote JSON report to {output_json}.")
    print(f"Wrote Markdown report to {args.output_md}.")
    print(f"Saved final attribution head to {model_out}.")


if __name__ == "__main__":
    main()
