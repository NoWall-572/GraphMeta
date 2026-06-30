"""Evaluate lightweight baselines and ablations on serialized graph pairs."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

import numpy as np
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: F401  # Import torch before sklearn to avoid Windows DLL/OpenMP init conflicts.
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graphmeta.graph.features import NODE_FEATURE_NAMES
from graphmeta.io.graph_dataset import GraphPairRecord, load_graph_pairs


METRIC_NAMES = [
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "average_precision",
    "balanced_accuracy",
    "specificity",
]


def _nan_metrics() -> Dict[str, float | int]:
    values: Dict[str, float | int] = {name: float("nan") for name in METRIC_NAMES}
    values.update({"threshold": float("nan"), "tp": 0, "tn": 0, "fp": 0, "fn": 0, "support": 0})
    return values


def _compute_metrics(scores: Sequence[float], labels: Sequence[int], threshold: float) -> Dict[str, float | int]:
    if not scores:
        return _nan_metrics()
    labels_array = np.asarray(labels, dtype=int)
    scores_array = np.asarray(scores, dtype=float)
    if len(set(labels_array.tolist())) < 2:
        result = _nan_metrics()
        result["support"] = int(len(labels_array))
        return result

    preds = (scores_array >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(labels_array, preds, average="binary", zero_division=0)
    try:
        roc_auc = float(roc_auc_score(labels_array, scores_array))
    except ValueError:
        roc_auc = float("nan")
    try:
        average_precision = float(average_precision_score(labels_array, scores_array))
    except ValueError:
        average_precision = float("nan")
    tp = int(np.sum((preds == 1) & (labels_array == 1)))
    tn = int(np.sum((preds == 0) & (labels_array == 0)))
    fp = int(np.sum((preds == 1) & (labels_array == 0)))
    fn = int(np.sum((preds == 0) & (labels_array == 1)))
    specificity = float(tn / max(tn + fp, 1))
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "balanced_accuracy": float(balanced_accuracy_score(labels_array, preds)),
        "specificity": specificity,
        "threshold": float(threshold),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "support": int(len(labels_array)),
    }


def _select_threshold(scores: Sequence[float], labels: Sequence[int]) -> float:
    if not scores or len(set(labels)) < 2:
        return 0.0
    values = sorted(set(float(value) for value in scores))
    candidates = [values[0] - 1e-9, values[-1] + 1e-9]
    candidates.extend(values)
    candidates.extend((left + right) / 2.0 for left, right in zip(values, values[1:]))
    best_threshold = 0.0
    best_score = -1.0
    for threshold in sorted(set(candidates)):
        preds = (np.asarray(scores) >= threshold).astype(int)
        bal_acc = float(balanced_accuracy_score(labels, preds))
        _, _, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
        score = bal_acc + 1e-4 * float(f1)
        if score > best_score:
            best_score = score
            best_threshold = threshold
    return float(best_threshold)


def _split_indices_from_file(records: List[GraphPairRecord], split_file: str | Path) -> Tuple[List[int], List[int], List[int]]:
    payload = json.loads(Path(split_file).read_text(encoding="utf-8"))
    splits = payload.get("splits", {})
    train_tasks = set(str(item) for item in splits.get("train", {}).get("task_ids", []))
    val_tasks = set(str(item) for item in splits.get("val", {}).get("task_ids", []))
    test_tasks = set(str(item) for item in splits.get("test", {}).get("task_ids", []))
    train_idx = [idx for idx, record in enumerate(records) if str(record.task_id) in train_tasks]
    val_idx = [idx for idx, record in enumerate(records) if str(record.task_id) in val_tasks]
    test_idx = [idx for idx, record in enumerate(records) if str(record.task_id) in test_tasks]
    return train_idx, val_idx, test_idx


def _safe_array(values: List[float]) -> np.ndarray:
    return np.asarray(values, dtype=np.float32)


def _feature_indices(mode: str) -> List[int]:
    names = list(NODE_FEATURE_NAMES)
    if mode == "all":
        return list(range(len(names)))
    if mode == "structure":
        prefixes = ("type_", "time_", "delta_", "index_")
        return [idx for idx, name in enumerate(names) if name.startswith(prefixes)]
    if mode == "text":
        excluded = ("type_", "time_", "delta_", "index_")
        return [idx for idx, name in enumerate(names) if not name.startswith(excluded)]
    if mode == "text_no_markers":
        excluded = ("type_", "time_", "delta_", "index_", "marker_")
        return [idx for idx, name in enumerate(names) if not name.startswith(excluded)]
    if mode == "no_hash":
        return [idx for idx, name in enumerate(names) if not name.startswith(("word_hash_", "char_hash_"))]
    if mode == "no_hash_no_markers":
        return [
            idx
            for idx, name in enumerate(names)
            if not name.startswith(("word_hash_", "char_hash_", "marker_"))
        ]
    if mode == "no_temporal":
        return [idx for idx, name in enumerate(names) if not name.startswith(("time_", "delta_", "index_"))]
    if mode == "no_temporal_no_markers":
        return [
            idx
            for idx, name in enumerate(names)
            if not name.startswith(("time_", "delta_", "index_", "marker_"))
        ]
    if mode == "no_markers":
        return [idx for idx, name in enumerate(names) if not name.startswith("marker_")]
    raise ValueError(f"Unknown feature mode: {mode}")


def _graph_stats(record_graph) -> np.ndarray:
    node_count = int(record_graph.num_nodes or 0)
    edge_count = int(record_graph.edge_index.shape[1]) if getattr(record_graph, "edge_index", None) is not None else 0
    node_type = getattr(record_graph, "node_type", None)
    if node_type is None or node_count == 0:
        type_counts = np.zeros(3, dtype=np.float32)
    else:
        node_types = node_type.detach().cpu().numpy()
        type_counts = np.asarray([np.sum(node_types == idx) for idx in range(3)], dtype=np.float32)
    type_props = type_counts / max(float(node_count), 1.0)
    edge_density = edge_count / max(float(node_count * max(node_count - 1, 1)), 1.0)
    return np.asarray(
        [
            math.log1p(node_count),
            math.log1p(edge_count),
            edge_density,
            *type_props.tolist(),
        ],
        dtype=np.float32,
    )


def _pool_graph(record_graph, *, mode: str, keep_states: bool = True) -> np.ndarray:
    x = record_graph.x.detach().cpu()
    if x.numel() == 0:
        indices = _feature_indices(mode)
        return np.zeros((len(indices) * 3) + 6, dtype=np.float32)
    node_type = getattr(record_graph, "node_type", None)
    if not keep_states and node_type is not None:
        mask = node_type.detach().cpu() != 2
        x = x[mask]
    indices = _feature_indices(mode)
    if x.shape[0] == 0:
        pooled = np.zeros(len(indices) * 3, dtype=np.float32)
    else:
        selected = x[:, indices].numpy()
        pooled = np.concatenate(
            [
                selected.mean(axis=0),
                selected.std(axis=0),
                selected.max(axis=0),
            ]
        ).astype(np.float32)
    return np.concatenate([pooled, _graph_stats(record_graph)]).astype(np.float32)


def _pair_features(record: GraphPairRecord, *, mode: str, keep_states: bool = True) -> np.ndarray:
    src = _pool_graph(record.src, mode=mode, keep_states=keep_states)
    fol = _pool_graph(record.fol, mode=mode, keep_states=keep_states)
    return np.concatenate([src, fol, np.abs(src - fol), fol - src]).astype(np.float32)


FeatureBuilder = Callable[[GraphPairRecord], np.ndarray]


def _feature_builders() -> Dict[str, FeatureBuilder]:
    return {
        "structure_only": lambda record: _pair_features(record, mode="structure"),
        "sequence_text_only": lambda record: _pair_features(record, mode="text"),
        "sequence_text_no_markers": lambda record: _pair_features(record, mode="text_no_markers"),
        "graphmeta_tabular": lambda record: _pair_features(record, mode="all"),
        "graphmeta_tabular_no_markers": lambda record: _pair_features(record, mode="no_markers"),
        "ablation_no_state_nodes": lambda record: _pair_features(record, mode="all", keep_states=False),
        "ablation_no_state_nodes_no_markers": lambda record: _pair_features(record, mode="no_markers", keep_states=False),
        "ablation_no_semantic_hash": lambda record: _pair_features(record, mode="no_hash"),
        "ablation_no_semantic_hash_no_markers": lambda record: _pair_features(record, mode="no_hash_no_markers"),
        "ablation_no_temporal_features": lambda record: _pair_features(record, mode="no_temporal"),
        "ablation_no_temporal_features_no_markers": lambda record: _pair_features(record, mode="no_temporal_no_markers"),
        "ablation_no_anomaly_markers": lambda record: _pair_features(record, mode="no_markers"),
    }


def _labels(records: List[GraphPairRecord], indices: Iterable[int]) -> List[int]:
    return [records[idx].label for idx in indices]


def _matrix(records: List[GraphPairRecord], indices: Iterable[int], builder: FeatureBuilder) -> np.ndarray:
    features = [builder(records[idx]) for idx in indices]
    if not features:
        return np.zeros((0, 1), dtype=np.float32)
    return np.vstack(features).astype(np.float32)


def _fit_scores(
    records: List[GraphPairRecord],
    train_idx: List[int],
    val_idx: List[int],
    test_idx: List[int],
    builder: FeatureBuilder | None,
) -> Tuple[List[float], List[float], List[float], float]:
    train_labels = _labels(records, train_idx)
    val_labels = _labels(records, val_idx)

    if builder is None or len(set(train_labels)) < 2:
        prior = float(np.mean(train_labels)) if train_labels else 0.0
        train_scores = [prior for _ in train_idx]
        val_scores = [prior for _ in val_idx]
        test_scores = [prior for _ in test_idx]
        return train_scores, val_scores, test_scores, _select_threshold(val_scores, val_labels)

    train_x = _matrix(records, train_idx, builder)
    val_x = _matrix(records, val_idx, builder)
    test_x = _matrix(records, test_idx, builder)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000, solver="liblinear", random_state=42),
    )
    model.fit(train_x, train_labels)
    train_scores = model.decision_function(train_x).astype(float).tolist()
    val_scores = model.decision_function(val_x).astype(float).tolist()
    test_scores = model.decision_function(test_x).astype(float).tolist()
    threshold = _select_threshold(val_scores, val_labels)
    return train_scores, val_scores, test_scores, threshold


def _subset_metrics(
    records: List[GraphPairRecord],
    indices: List[int],
    scores: List[float],
    threshold: float,
    attr: str,
) -> Dict[str, Dict[str, float | int]]:
    grouped: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
    for idx, score in zip(indices, scores):
        value = getattr(records[idx], attr)
        grouped[str(value or "unknown")].append((idx, score))

    result = {}
    for value, items in sorted(grouped.items()):
        labels = [records[idx].label for idx, _ in items]
        if len(set(labels)) < 2:
            continue
        result[value] = _compute_metrics([score for _, score in items], labels, threshold)
    return result


def _summarize_split(records: List[GraphPairRecord], indices: List[int]) -> Dict[str, object]:
    return {
        "pairs": len(indices),
        "tasks": len({records[idx].task_id for idx in indices}),
        "labels": dict(Counter(str(records[idx].label) for idx in indices)),
        "platforms": dict(Counter(str(records[idx].platform) for idx in indices)),
    }


def _is_synthetic_benign(record: GraphPairRecord) -> bool:
    return bool(getattr(record, "synthetic_benign", False)) or str(record.mr_type).startswith("benign_")


def _evaluate_scenario(
    name: str,
    records: List[GraphPairRecord],
    split_file: str | Path,
    methods: List[str],
) -> Dict[str, object]:
    train_idx, val_idx, test_idx = _split_indices_from_file(records, split_file)
    builders = _feature_builders()
    method_results: Dict[str, object] = {}

    for method in methods:
        builder = None if method == "majority_prior" else builders[method]
        _, val_scores, test_scores, threshold = _fit_scores(records, train_idx, val_idx, test_idx, builder)
        method_results[method] = {
            "validation": _compute_metrics(val_scores, _labels(records, val_idx), threshold),
            "test": _compute_metrics(test_scores, _labels(records, test_idx), threshold),
            "by_platform": _subset_metrics(records, test_idx, test_scores, threshold, "platform"),
            "by_mr_type": _subset_metrics(records, test_idx, test_scores, threshold, "mr_type"),
        }

    return {
        "scenario": name,
        "split": {
            "train": _summarize_split(records, train_idx),
            "val": _summarize_split(records, val_idx),
            "test": _summarize_split(records, test_idx),
        },
        "methods": method_results,
    }


def _clean_float(value: object) -> object:
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {key: _clean_float(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean_float(item) for item in value]
    return value


def _format_metric(value: object) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if math.isnan(value):
            return "n/a"
        return f"{value:.4f}"
    return str(value)


def _write_markdown(report: Dict[str, object], output_path: Path) -> None:
    lines = ["# GraphMeta Baseline and Ablation Report", ""]
    lines.append(f"- Graphs dir: `{report['graphs_dir']}`")
    lines.append(f"- Split file: `{report['split_file']}`")
    lines.append("")
    for scenario in report["scenarios"]:
        lines.append(f"## {scenario['scenario']}")
        split = scenario["split"]
        for split_name in ["train", "val", "test"]:
            summary = split[split_name]
            lines.append(
                f"- {split_name}: pairs={summary['pairs']}, tasks={summary['tasks']}, "
                f"labels={summary['labels']}, platforms={summary['platforms']}"
            )
        lines.append("")
        lines.append("| Method | BalAcc | F1 | AUC | AP | Precision | Recall | Specificity | Confusion |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for method, result in scenario["methods"].items():
            metrics = result["test"]
            confusion = f"tp={metrics['tp']}, tn={metrics['tn']}, fp={metrics['fp']}, fn={metrics['fn']}"
            lines.append(
                f"| `{method}` | {_format_metric(metrics['balanced_accuracy'])} | "
                f"{_format_metric(metrics['f1'])} | {_format_metric(metrics['roc_auc'])} | "
                f"{_format_metric(metrics['average_precision'])} | {_format_metric(metrics['precision'])} | "
                f"{_format_metric(metrics['recall'])} | {_format_metric(metrics['specificity'])} | {confusion} |"
            )
        lines.append("")
        best_method = max(
            scenario["methods"].items(),
            key=lambda item: -1.0 if item[1]["test"]["balanced_accuracy"] is None else float(item[1]["test"]["balanced_accuracy"]),
        )
        lines.append(f"Best by balanced accuracy: `{best_method[0]}`.")
        lines.append("")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graphs-dir", type=str, default="data/graphs")
    parser.add_argument("--split-file", type=str, default="data/output/splits/default_split.json")
    parser.add_argument("--output-json", type=str, default="data/output/experiments/baseline_ablation_report.json")
    parser.add_argument("--output-md", type=str, default="data/output/experiments/baseline_ablation_report.md")
    parser.add_argument(
        "--methods",
        type=str,
        default=(
            "majority_prior,structure_only,sequence_text_no_markers,graphmeta_tabular_no_markers,"
            "sequence_text_only,graphmeta_tabular,"
            "ablation_no_state_nodes_no_markers,ablation_no_semantic_hash_no_markers,"
            "ablation_no_temporal_features_no_markers,ablation_no_anomaly_markers"
        ),
    )
    parser.add_argument(
        "--scenarios",
        type=str,
        default="with_benign,without_benign",
        help="Comma-separated scenarios: with_benign, without_benign.",
    )
    args = parser.parse_args()

    records = load_graph_pairs(args.graphs_dir)
    if not records:
        raise RuntimeError(f"No graph pairs found in {args.graphs_dir}.")

    available_methods = {"majority_prior", *_feature_builders().keys()}
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    unknown_methods = [method for method in methods if method not in available_methods]
    if unknown_methods:
        raise ValueError(f"Unknown methods: {unknown_methods}. Available: {sorted(available_methods)}")

    scenarios = []
    for scenario_name in [item.strip() for item in args.scenarios.split(",") if item.strip()]:
        if scenario_name == "with_benign":
            scenario_records = records
        elif scenario_name == "without_benign":
            scenario_records = [record for record in records if not _is_synthetic_benign(record)]
        else:
            raise ValueError("Scenarios must be one of: with_benign, without_benign")
        scenarios.append(_evaluate_scenario(scenario_name, scenario_records, args.split_file, methods))

    report = {
        "graphs_dir": args.graphs_dir,
        "split_file": args.split_file,
        "methods": methods,
        "scenarios": scenarios,
    }
    clean_report = _clean_float(report)
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(clean_report, ensure_ascii=True, indent=2), encoding="utf-8")
    _write_markdown(clean_report, Path(args.output_md))
    print(f"Wrote JSON report to {output_json}.")
    print(f"Wrote Markdown report to {args.output_md}.")
    for scenario in clean_report["scenarios"]:
        print(f"[{scenario['scenario']}]")
        for method, result in scenario["methods"].items():
            test = result["test"]
            print(
                f"  {method}: bal_acc={_format_metric(test['balanced_accuracy'])}, "
                f"f1={_format_metric(test['f1'])}, auc={_format_metric(test['roc_auc'])}, "
                f"specificity={_format_metric(test['specificity'])}"
            )


if __name__ == "__main__":
    main()
