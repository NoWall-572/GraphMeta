"""Evaluate literature-adapted baselines on GraphMeta graph pairs.

These baselines are not claimed as exact reproductions of the original papers.
They adapt the most relevant modeling ideas to GraphMeta's paired MAS trace
graphs so that the paper can compare against recent top-venue method families:

1. LogSD-style frequency-masked sequence modeling (FSE 2024).
2. MotifCAR-style motif/core-context graph-level anomaly features (KDD 2024).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graphmeta.graph.features import NODE_FEATURE_NAMES  # noqa: E402
from graphmeta.io.graph_dataset import GraphPairRecord, load_graph_pairs  # noqa: E402


LITERATURE_BASELINES: Dict[str, Dict[str, str]] = {
    "logsd_fm_sequence": {
        "paper": "LogSD: Detecting Anomalies from System Logs through Self-Supervised Learning and Frequency-Based Masking",
        "venue": "FSE 2024",
        "doi": "10.1145/3660800",
        "adaptation": (
            "Treat each MAS trace graph as an ordered log-event sequence, build frequency-weighted "
            "event/ngram statistics from normal training traces, and classify source/follow-up "
            "frequency-masked residual features with the same task-disjoint split. Explicit GraphMeta "
            "marker features are excluded."
        ),
    },
    "motifcar_graph": {
        "paper": "Motif-Consistent Counterfactuals with Adversarial Refinement for Graph-Level Anomaly Detection",
        "venue": "KDD 2024",
        "doi": "10.1145/3637528.3672050",
        "adaptation": (
            "Use motif/core-context graph signatures and source/follow-up counterfactual difference "
            "features as a lightweight graph-level anomaly classifier. Explicit GraphMeta marker "
            "features are zeroed/excluded."
        ),
    },
}


METRIC_NAMES = [
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "average_precision",
    "balanced_accuracy",
    "specificity",
]


def _is_synthetic_benign(record: GraphPairRecord) -> bool:
    return bool(getattr(record, "synthetic_benign", False)) or str(record.mr_type).startswith("benign_")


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


def _labels(records: Sequence[GraphPairRecord], indices: Iterable[int]) -> List[int]:
    return [int(records[idx].label) for idx in indices]


def _compute_metrics(scores: Sequence[float], labels: Sequence[int], threshold: float) -> Dict[str, float | int]:
    if not scores or len(set(labels)) < 2:
        values: Dict[str, float | int] = {name: float("nan") for name in METRIC_NAMES}
        values.update({"threshold": float(threshold), "tp": 0, "tn": 0, "fp": 0, "fn": 0, "support": len(scores)})
        return values
    scores_array = np.asarray(scores, dtype=float)
    labels_array = np.asarray(labels, dtype=int)
    preds = (scores_array >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(labels_array, preds, average="binary", zero_division=0)
    tp = int(np.sum((preds == 1) & (labels_array == 1)))
    tn = int(np.sum((preds == 0) & (labels_array == 0)))
    fp = int(np.sum((preds == 1) & (labels_array == 0)))
    fn = int(np.sum((preds == 0) & (labels_array == 1)))
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(labels_array, scores_array)),
        "average_precision": float(average_precision_score(labels_array, scores_array)),
        "balanced_accuracy": float(balanced_accuracy_score(labels_array, preds)),
        "specificity": float(tn / max(tn + fp, 1)),
        "threshold": float(threshold),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "support": int(len(scores)),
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
        preds = (np.asarray(scores, dtype=float) >= threshold).astype(int)
        bal_acc = float(balanced_accuracy_score(labels, preds))
        _, _, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
        score = bal_acc + 1e-4 * float(f1)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def _node_order(graph: Any) -> np.ndarray:
    node_count = int(getattr(graph, "num_nodes", 0) or 0)
    if node_count <= 0:
        return np.asarray([], dtype=np.int64)
    node_time = getattr(graph, "node_time", None)
    if node_time is None or int(node_time.numel()) != node_count:
        return np.arange(node_count, dtype=np.int64)
    return np.argsort(node_time.detach().cpu().numpy(), kind="stable")


def _feature_name_indices(prefix: str) -> List[int]:
    return [idx for idx, name in enumerate(NODE_FEATURE_NAMES) if name.startswith(prefix)]


MARKER_INDICES = _feature_name_indices("marker_")
WORD_HASH_INDICES = _feature_name_indices("word_hash_")
CHAR_HASH_INDICES = _feature_name_indices("char_hash_")


def _event_tokens(
    graph: Any,
    *,
    max_nodes: int = 256,
    top_semantic_dims: int = 3,
    include_markers: bool = False,
) -> List[str]:
    x = getattr(graph, "x", None)
    if x is None or int(x.numel()) == 0:
        return []
    x_np = x.detach().cpu().numpy()
    node_type = getattr(graph, "node_type", None)
    node_types = (
        node_type.detach().cpu().numpy().astype(int).tolist()
        if node_type is not None and int(node_type.numel()) == x_np.shape[0]
        else np.argmax(x_np[:, :3], axis=1).astype(int).tolist()
    )
    ordered = _node_order(graph).tolist()[:max_nodes]
    tokens: List[str] = []
    for node_idx in ordered:
        parts = [f"t{int(node_types[node_idx])}"]
        if include_markers:
            markers = [midx for midx in MARKER_INDICES if midx < x_np.shape[1] and x_np[node_idx, midx] > 0.25]
            parts.extend(f"m{midx - MARKER_INDICES[0]}" for midx in markers[:3])
        semantic_values: List[Tuple[float, str]] = []
        for feature_idx in WORD_HASH_INDICES[:128]:
            if feature_idx < x_np.shape[1]:
                semantic_values.append((abs(float(x_np[node_idx, feature_idx])), f"w{feature_idx - WORD_HASH_INDICES[0]}"))
        for feature_idx in CHAR_HASH_INDICES[:64]:
            if feature_idx < x_np.shape[1]:
                semantic_values.append((abs(float(x_np[node_idx, feature_idx])), f"c{feature_idx - CHAR_HASH_INDICES[0]}"))
        semantic_values.sort(reverse=True)
        parts.extend(name for value, name in semantic_values[:top_semantic_dims] if value > 1e-6)
        tokens.append(":".join(parts))
    return tokens


def _ngrams(tokens: Sequence[str], n: int) -> List[str]:
    if len(tokens) < n:
        return []
    return ["|".join(tokens[idx : idx + n]) for idx in range(len(tokens) - n + 1)]


def _normal_frequency_model(records: Sequence[GraphPairRecord], train_idx: Sequence[int]) -> Dict[str, Any]:
    unigram_counts: Counter[str] = Counter()
    bigram_counts: Counter[str] = Counter()
    total_unigrams = 0
    total_bigrams = 0
    normal_idx = [idx for idx in train_idx if int(records[idx].label) == 0]
    if not normal_idx:
        normal_idx = list(train_idx)
    for idx in normal_idx:
        record = records[idx]
        for graph in [record.src, record.fol]:
            tokens = _event_tokens(graph)
            unigram_counts.update(tokens)
            bigrams = _ngrams(tokens, 2)
            bigram_counts.update(bigrams)
            total_unigrams += len(tokens)
            total_bigrams += len(bigrams)
    vocab = set(unigram_counts)
    bigram_vocab = set(bigram_counts)
    return {
        "unigram_counts": unigram_counts,
        "bigram_counts": bigram_counts,
        "total_unigrams": max(total_unigrams, 1),
        "total_bigrams": max(total_bigrams, 1),
        "vocab_size": max(len(vocab), 1),
        "bigram_vocab_size": max(len(bigram_vocab), 1),
    }


def _token_nll(tokens: Sequence[str], counts: Counter[str], total: int, vocab_size: int) -> float:
    if not tokens:
        return 0.0
    denom = float(total + vocab_size)
    nll = 0.0
    for token in tokens:
        prob = (counts.get(token, 0) + 1.0) / denom
        nll += -math.log(prob)
    return float(nll / len(tokens))


def _weighted_bag(tokens: Sequence[str], counts: Counter[str]) -> Dict[str, float]:
    values: Dict[str, float] = defaultdict(float)
    for token in tokens:
        weight = 1.0 / math.sqrt(float(counts.get(token, 0)) + 1.0)
        values[token] += weight
    return dict(values)


def _weighted_l1(left: Dict[str, float], right: Dict[str, float]) -> float:
    keys = set(left) | set(right)
    if not keys:
        return 0.0
    return float(sum(abs(left.get(key, 0.0) - right.get(key, 0.0)) for key in keys) / len(keys))


def _weighted_jaccard_distance(left: Dict[str, float], right: Dict[str, float]) -> float:
    keys = set(left) | set(right)
    if not keys:
        return 0.0
    numerator = sum(min(left.get(key, 0.0), right.get(key, 0.0)) for key in keys)
    denominator = sum(max(left.get(key, 0.0), right.get(key, 0.0)) for key in keys)
    if denominator <= 1e-12:
        return 0.0
    return float(1.0 - numerator / denominator)


def _length_delta(src_tokens: Sequence[str], fol_tokens: Sequence[str]) -> float:
    return float((len(fol_tokens) - len(src_tokens)) / max(len(src_tokens), 1))


def _logsd_features(record: GraphPairRecord, model: Dict[str, Any]) -> np.ndarray:
    src_tokens = _event_tokens(record.src)
    fol_tokens = _event_tokens(record.fol)
    src_bigrams = _ngrams(src_tokens, 2)
    fol_bigrams = _ngrams(fol_tokens, 2)
    unigram_counts: Counter[str] = model["unigram_counts"]
    bigram_counts: Counter[str] = model["bigram_counts"]
    src_bag = _weighted_bag(src_tokens, unigram_counts)
    fol_bag = _weighted_bag(fol_tokens, unigram_counts)
    src_bigram_bag = _weighted_bag(src_bigrams, bigram_counts)
    fol_bigram_bag = _weighted_bag(fol_bigrams, bigram_counts)
    src_oov = sum(1 for token in src_tokens if token not in unigram_counts) / max(len(src_tokens), 1)
    fol_oov = sum(1 for token in fol_tokens if token not in unigram_counts) / max(len(fol_tokens), 1)
    src_bigram_oov = sum(1 for token in src_bigrams if token not in bigram_counts) / max(len(src_bigrams), 1)
    fol_bigram_oov = sum(1 for token in fol_bigrams if token not in bigram_counts) / max(len(fol_bigrams), 1)
    features = [
        math.log1p(len(src_tokens)),
        math.log1p(len(fol_tokens)),
        _length_delta(src_tokens, fol_tokens),
        _token_nll(src_tokens, unigram_counts, model["total_unigrams"], model["vocab_size"]),
        _token_nll(fol_tokens, unigram_counts, model["total_unigrams"], model["vocab_size"]),
        _token_nll(src_bigrams, bigram_counts, model["total_bigrams"], model["bigram_vocab_size"]),
        _token_nll(fol_bigrams, bigram_counts, model["total_bigrams"], model["bigram_vocab_size"]),
        src_oov,
        fol_oov,
        fol_oov - src_oov,
        src_bigram_oov,
        fol_bigram_oov,
        fol_bigram_oov - src_bigram_oov,
        _weighted_l1(src_bag, fol_bag),
        _weighted_jaccard_distance(src_bag, fol_bag),
        _weighted_l1(src_bigram_bag, fol_bigram_bag),
        _weighted_jaccard_distance(src_bigram_bag, fol_bigram_bag),
    ]
    return np.asarray(features, dtype=np.float32)


def _edge_arrays(graph: Any) -> Tuple[np.ndarray, np.ndarray]:
    node_count = int(getattr(graph, "num_nodes", 0) or 0)
    edge_index = getattr(graph, "edge_index", None)
    if edge_index is None or int(edge_index.numel()) == 0:
        return np.asarray([], dtype=np.int64), np.asarray([], dtype=np.int64)
    edges = edge_index.detach().cpu().numpy().astype(np.int64)
    src = np.clip(edges[0], 0, max(node_count - 1, 0))
    dst = np.clip(edges[1], 0, max(node_count - 1, 0))
    return src, dst


def _degree_stats(values: np.ndarray) -> List[float]:
    if values.size == 0:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    return [
        float(values.mean()),
        float(values.std()),
        float(values.max(initial=0.0)),
        float(np.quantile(values, 0.5)),
        float(np.quantile(values, 0.9)),
    ]


def _node_types(graph: Any, node_count: int) -> np.ndarray:
    node_type = getattr(graph, "node_type", None)
    if node_type is not None and int(node_type.numel()) == node_count:
        return np.clip(node_type.detach().cpu().numpy().astype(np.int64), 0, 2)
    x = getattr(graph, "x", None)
    if x is not None and int(x.numel()) and x.shape[0] == node_count and x.shape[1] >= 3:
        return np.argmax(x.detach().cpu().numpy()[:, :3], axis=1).astype(np.int64)
    return np.zeros((node_count,), dtype=np.int64)


def _triangle_wedge_stats(node_count: int, src: np.ndarray, dst: np.ndarray) -> Tuple[float, float, float]:
    if node_count <= 0:
        return 0.0, 0.0, 0.0
    neighbors = [set() for _ in range(node_count)]
    for left, right in zip(src.tolist(), dst.tolist()):
        if left == right:
            continue
        neighbors[left].add(right)
        neighbors[right].add(left)
    wedges = sum(len(items) * max(len(items) - 1, 0) / 2.0 for items in neighbors)
    triangles = 0
    for i in range(node_count):
        ni = neighbors[i]
        for j in ni:
            if j <= i:
                continue
            common = ni & neighbors[j]
            triangles += sum(1 for k in common if k > j)
    clustering = float((3.0 * triangles) / max(wedges, 1.0))
    return float(math.log1p(triangles)), float(math.log1p(wedges)), clustering


def _motif_signature(graph: Any, *, include_markers: bool = False) -> np.ndarray:
    node_count = int(getattr(graph, "num_nodes", 0) or 0)
    if node_count <= 0:
        return np.zeros(70, dtype=np.float32)
    src, dst = _edge_arrays(graph)
    edge_count = int(len(src))
    node_types = _node_types(graph, node_count)
    out_degree = np.bincount(src, minlength=node_count).astype(np.float32) if edge_count else np.zeros(node_count, dtype=np.float32)
    in_degree = np.bincount(dst, minlength=node_count).astype(np.float32) if edge_count else np.zeros(node_count, dtype=np.float32)
    degree = in_degree + out_degree
    edge_density = float(edge_count / max(node_count * max(node_count - 1, 1), 1))
    type_counts = np.asarray([np.sum(node_types == idx) for idx in range(3)], dtype=np.float32)
    type_props = type_counts / max(float(node_count), 1.0)

    transition = np.zeros((3, 3), dtype=np.float32)
    reciprocal = 0
    edge_set = set(zip(src.tolist(), dst.tolist()))
    for left, right in edge_set:
        transition[node_types[left], node_types[right]] += 1.0
        if (right, left) in edge_set:
            reciprocal += 1
    transition = (transition / max(float(edge_count), 1.0)).reshape(-1)
    reciprocity = float(reciprocal / max(edge_count, 1))
    triangles, wedges, clustering = _triangle_wedge_stats(node_count, src, dst)

    core_size = max(1, int(math.ceil(node_count * 0.2)))
    core_idx = np.argsort(-degree, kind="stable")[:core_size]
    context_mask = np.ones(node_count, dtype=bool)
    context_mask[core_idx] = False
    core_types = np.asarray([np.sum(node_types[core_idx] == idx) for idx in range(3)], dtype=np.float32) / max(core_size, 1)
    context_types = (
        np.asarray([np.sum(node_types[context_mask] == idx) for idx in range(3)], dtype=np.float32)
        / max(int(context_mask.sum()), 1)
    )
    core_degree = degree[core_idx]
    context_degree = degree[context_mask] if bool(context_mask.any()) else np.zeros(0, dtype=np.float32)

    neighbor_type_mean = np.zeros((3, 3), dtype=np.float32)
    if edge_count:
        for node_idx in range(node_count):
            outgoing = dst[src == node_idx]
            if outgoing.size:
                counts = np.asarray([np.sum(node_types[outgoing] == kind) for kind in range(3)], dtype=np.float32)
                neighbor_type_mean[node_types[node_idx]] += counts / max(float(outgoing.size), 1.0)
        for kind in range(3):
            denom = max(float(np.sum(node_types == kind)), 1.0)
            neighbor_type_mean[kind] /= denom

    x = getattr(graph, "x", None)
    marker_summary: List[float] = []
    if include_markers and x is not None and int(x.numel()) and MARKER_INDICES:
        x_np = x.detach().cpu().numpy()
        valid_markers = [idx for idx in MARKER_INDICES if idx < x_np.shape[1]]
        marker_values = x_np[:, valid_markers] if valid_markers else np.zeros((node_count, 0), dtype=np.float32)
        marker_summary = [
            float(marker_values.mean()) if marker_values.size else 0.0,
            float(marker_values.max(initial=0.0)) if marker_values.size else 0.0,
            float(np.mean(marker_values > 0.25)) if marker_values.size else 0.0,
        ]
    else:
        marker_summary = [0.0, 0.0, 0.0]

    features = [
        math.log1p(node_count),
        math.log1p(edge_count),
        edge_density,
        reciprocity,
        triangles,
        wedges,
        clustering,
        *type_props.tolist(),
        *_degree_stats(in_degree),
        *_degree_stats(out_degree),
        *_degree_stats(degree),
        *transition.tolist(),
        *core_types.tolist(),
        *context_types.tolist(),
        *_degree_stats(core_degree),
        *_degree_stats(context_degree),
        *neighbor_type_mean.reshape(-1).tolist(),
        *marker_summary,
    ]
    return np.asarray(features, dtype=np.float32)


def _motifcar_features(record: GraphPairRecord) -> np.ndarray:
    src = _motif_signature(record.src, include_markers=False)
    fol = _motif_signature(record.fol, include_markers=False)
    core = np.concatenate([src, fol, np.abs(src - fol), fol - src]).astype(np.float32)
    return core


def _matrix(records: Sequence[GraphPairRecord], indices: Sequence[int], builder) -> np.ndarray:
    features = [builder(records[idx]) for idx in indices]
    if not features:
        return np.zeros((0, 1), dtype=np.float32)
    return np.vstack(features).astype(np.float32)


def _fit_supervised_scores(
    records: Sequence[GraphPairRecord],
    train_idx: Sequence[int],
    val_idx: Sequence[int],
    test_idx: Sequence[int],
    builder,
    *,
    score_log: list | None = None,
) -> Dict[str, Any]:
    train_labels = _labels(records, train_idx)
    val_labels = _labels(records, val_idx)
    test_labels = _labels(records, test_idx)
    train_x = _matrix(records, train_idx, builder)
    val_x = _matrix(records, val_idx, builder)
    test_x = _matrix(records, test_idx, builder)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=3000, solver="liblinear", random_state=42),
    )
    if len(set(train_labels)) < 2:
        prior = float(np.mean(train_labels)) if train_labels else 0.0
        train_scores = [prior for _ in train_idx]
        val_scores = [prior for _ in val_idx]
        test_scores = [prior for _ in test_idx]
    else:
        model.fit(train_x, train_labels)
        train_scores = model.decision_function(train_x).astype(float).tolist()
        val_scores = model.decision_function(val_x).astype(float).tolist()
        test_scores = model.decision_function(test_x).astype(float).tolist()
    threshold = _select_threshold(val_scores, val_labels)
    if score_log is not None:
        for split, indices, scores in (
            ("train", train_idx, train_scores),
            ("val", val_idx, val_scores),
            ("test", test_idx, test_scores),
        ):
            for idx, score in zip(indices, scores, strict=True):
                record = records[idx]
                score_log.append({
                    "split": split, "path": record.path, "task_id": record.task_id,
                    "mr_type": record.mr_type, "label": int(record.label),
                    "score": score, "threshold": threshold, "prediction": int(score >= threshold),
                })
    return {
        "threshold": threshold,
        "feature_dim": int(train_x.shape[1]) if len(train_x.shape) == 2 else 0,
        "train": _compute_metrics(train_scores, train_labels, threshold),
        "val": _compute_metrics(val_scores, val_labels, threshold),
        "test": _compute_metrics(test_scores, test_labels, threshold),
    }


def _split_summary(records: Sequence[GraphPairRecord], indices: Sequence[int]) -> Dict[str, Any]:
    return {
        "pairs": len(indices),
        "tasks": len({records[idx].task_id for idx in indices}),
        "labels": {str(key): int(value) for key, value in Counter(records[idx].label for idx in indices).items()},
        "platforms": {str(key): int(value) for key, value in Counter(records[idx].platform for idx in indices).items()},
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if math.isnan(value):
            return "n/a"
        return f"{value:.4f}"
    return str(value)


def _write_markdown(report: Dict[str, Any], output: Path) -> None:
    lines = ["# Literature-Adapted Baseline Report", ""]
    lines.append(
        "These rows adapt recent top-venue method ideas to GraphMeta paired MAS trace graphs; "
        "they should be described as adapted baselines, not official reproductions."
    )
    lines.append("")
    lines.append("## Source Papers")
    lines.append("")
    lines.append("| Method | Venue | Paper | DOI | Adaptation |")
    lines.append("| --- | --- | --- | --- | --- |")
    for name, payload in report.get("method_notes", {}).items():
        lines.append(
            f"| `{name}` | {payload.get('venue')} | {payload.get('paper')} | "
            f"`{payload.get('doi')}` | {payload.get('adaptation')} |"
        )
    lines.append("")
    for scenario in report.get("scenarios", []):
        lines.append(f"## {scenario.get('scenario')}")
        lines.append("")
        for split_name in ["train", "val", "test"]:
            summary = scenario.get("split", {}).get(split_name, {})
            lines.append(
                f"- {split_name}: pairs={summary.get('pairs')}, tasks={summary.get('tasks')}, "
                f"labels={summary.get('labels')}, platforms={summary.get('platforms')}"
            )
        lines.append("")
        lines.append("| Method | Feature Dim | BalAcc | F1 | AUC | AP | Precision | Recall | Specificity | Confusion |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for method, payload in scenario.get("methods", {}).items():
            metrics = payload.get("test", {})
            lines.append(
                f"| `{method}` | {payload.get('feature_dim')} | {_fmt(metrics.get('balanced_accuracy'))} | "
                f"{_fmt(metrics.get('f1'))} | {_fmt(metrics.get('roc_auc'))} | "
                f"{_fmt(metrics.get('average_precision'))} | {_fmt(metrics.get('precision'))} | "
                f"{_fmt(metrics.get('recall'))} | {_fmt(metrics.get('specificity'))} | "
                f"tp={metrics.get('tp')}, tn={metrics.get('tn')}, fp={metrics.get('fp')}, fn={metrics.get('fn')} |"
            )
        lines.append("")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graphs-dir", type=str, default="data/graphs")
    parser.add_argument("--split-file", type=str, default="data/output/splits/default_split.json")
    parser.add_argument("--output-json", type=str, default="data/output/experiments/literature_baseline_report.json")
    parser.add_argument("--output-md", type=str, default="data/output/experiments/literature_baseline_report.md")
    parser.add_argument("--output-predictions-jsonl", help="Optional per-pair decision scores for each scenario and method.")
    args = parser.parse_args()
    predictions = []

    all_records = load_graph_pairs(args.graphs_dir)
    if not all_records:
        raise RuntimeError(f"No graph pairs found in {args.graphs_dir}.")

    scenarios = []
    for scenario_name, records in [
        ("with_benign", all_records),
        ("without_benign", [record for record in all_records if not _is_synthetic_benign(record)]),
    ]:
        train_idx, val_idx, test_idx = _split_indices_from_file(records, args.split_file)
        logsd_model = _normal_frequency_model(records, train_idx)
        logs = {name: [] if args.output_predictions_jsonl else None for name in LITERATURE_BASELINES}
        methods = {
            "logsd_fm_sequence": _fit_supervised_scores(
                records,
                train_idx,
                val_idx,
                test_idx,
                lambda record, model=logsd_model: _logsd_features(record, model),
                score_log=logs["logsd_fm_sequence"],
            ),
            "motifcar_graph": _fit_supervised_scores(
                records,
                train_idx,
                val_idx,
                test_idx,
                _motifcar_features,
                score_log=logs["motifcar_graph"],
            ),
        }
        for method, rows in logs.items():
            for row in rows or []:
                predictions.append({"scenario": scenario_name, "method": method, **row})
        scenarios.append(
            {
                "scenario": scenario_name,
                "split": {
                    "train": _split_summary(records, train_idx),
                    "val": _split_summary(records, val_idx),
                    "test": _split_summary(records, test_idx),
                },
                "methods": methods,
            }
        )

    report = {
        "graphs_dir": args.graphs_dir,
        "split_file": args.split_file,
        "method_notes": LITERATURE_BASELINES,
        "scenarios": scenarios,
    }
    if args.output_predictions_jsonl:
        output = Path(args.output_predictions_jsonl)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8", newline="\n") as fp:
            for row in predictions:
                fp.write(json.dumps(row, allow_nan=False) + "\n")
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")
    _write_markdown(report, Path(args.output_md))
    print(f"Wrote literature baseline report to {output_json} and {args.output_md}.")


if __name__ == "__main__":
    main()
