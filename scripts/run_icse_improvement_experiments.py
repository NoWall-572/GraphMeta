"""Run ICSE-oriented robustness and diagnostic experiments for GraphMeta.

The script is intentionally report-heavy: it turns reviewer-facing concerns
from Exp_Improvement.md into reproducible tables that can be cited directly.
Some checks, such as MR validity and annotation agreement, need human labels;
for those, the script exports audit sheets instead of inventing labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence

import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch_geometric.loader import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from evaluate_baselines import (  # noqa: E402
    _feature_builders,
    _labels,
    _matrix,
    _select_threshold,
    _split_indices_from_file,
)
from graphmeta import load_config  # noqa: E402
from graphmeta.graph.features import NODE_FEATURE_NAMES  # noqa: E402
from graphmeta.io.graph_dataset import GraphPairRecord, load_graph_pairs  # noqa: E402
from graphmeta.models.ssde import SSDE  # noqa: E402
from train_eval import _PairDataset, _batch_tuple, _collate  # noqa: E402


METRIC_ORDER = ["balanced_accuracy", "precision", "recall", "f1", "roc_auc", "average_precision", "specificity"]
METHOD_ORDER = ["majority_prior", "structure_only", "sequence_text_only", "graphmeta_tabular", "graphmeta_ssde"]
BASELINE_METHODS = ["majority_prior", "structure_only", "sequence_text_only", "graphmeta_tabular"]
ANOMALY_FAMILIES = ["cognitive", "execution", "strategy", "interaction", "communication", "security", "social", "temporal"]

EXPECTED_LOCALIZATION_TYPES = {
    "message_drop": {"message"},
    "role_swap": {"message"},
    "duplicate_loop": {"action", "state"},
    "tool_call_burst": {"action"},
    "tool_error": {"action", "state"},
    "test_misinterpretation": {"message", "state"},
    "thought_action_mismatch": {"message", "action"},
    "evasive_repair": {"action", "state"},
    "environment_hallucination": {"action", "state"},
    "premature_termination": {"state"},
    "state_regression": {"action", "state"},
    "out_of_order": {"action"},
    "context_truncation": {"message"},
    "prompt_injection": {"message"},
    "artifact_corruption": {"action", "state"},
    "silent_noop": {"action", "state"},
    "navigation_loop": {"action", "state"},
    "zombie_process_blocking": {"action", "state"},
}


def _is_benign(record: GraphPairRecord) -> bool:
    return bool(record.synthetic_benign) or str(record.mr_type).startswith("benign_")


def _is_real_normal(record: GraphPairRecord) -> bool:
    return record.label == 0 and not _is_benign(record) and not bool(record.synthetic_anomaly)


def _is_real_abnormal(record: GraphPairRecord) -> bool:
    return record.label == 1 and not bool(record.synthetic_anomaly)


def _base_mr(record: GraphPairRecord) -> str:
    return str(record.base_mr_type or record.mr_type or "unknown")


def _repo(record: GraphPairRecord) -> str:
    task_id = str(record.task_id or "unknown")
    return task_id.split("__", 1)[0] if "__" in task_id else task_id.split("-", 1)[0]


def _node_count(record: GraphPairRecord) -> int:
    return int(record.src.num_nodes or 0) + int(record.fol.num_nodes or 0)


def _edge_count(record: GraphPairRecord) -> int:
    src_edges = int(record.src.edge_index.shape[1]) if getattr(record.src, "edge_index", None) is not None else 0
    fol_edges = int(record.fol.edge_index.shape[1]) if getattr(record.fol, "edge_index", None) is not None else 0
    return src_edges + fol_edges


def _visual_count(record: GraphPairRecord) -> int:
    src_mask = getattr(record.src, "visual_mask", None)
    fol_mask = getattr(record.fol, "visual_mask", None)
    src_count = int(src_mask.sum().item()) if src_mask is not None else 0
    fol_count = int(fol_mask.sum().item()) if fol_mask is not None else 0
    return src_count + fol_count


def _node_type_name(value: int) -> str:
    return {0: "message", 1: "action", 2: "state"}.get(int(value), "unknown")


def _clean_metric(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {key: _clean_metric(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean_metric(item) for item in value]
    return value


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        if math.isnan(value):
            return "n/a"
        return f"{value:.{digits}f}"
    return str(value)


def _metrics(scores: Sequence[float], labels: Sequence[int], threshold: float) -> Dict[str, float | int]:
    if not scores:
        return {name: float("nan") for name in METRIC_ORDER} | {"tp": 0, "tn": 0, "fp": 0, "fn": 0, "support": 0}
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    if len(set(y.tolist())) < 2:
        return {name: float("nan") for name in METRIC_ORDER} | {"tp": 0, "tn": 0, "fp": 0, "fn": 0, "support": int(len(y))}
    pred = (s >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    try:
        auc = float(roc_auc_score(y, s))
    except ValueError:
        auc = float("nan")
    try:
        ap = float(average_precision_score(y, s))
    except ValueError:
        ap = float("nan")
    tp = int(np.sum((pred == 1) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": auc,
        "average_precision": ap,
        "specificity": float(tn / max(tn + fp, 1)),
        "threshold": float(threshold),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "support": int(len(y)),
    }


def _metric_for_indices(scores: Sequence[float], records: Sequence[GraphPairRecord], indices: Sequence[int], threshold: float) -> Dict[str, Any]:
    return _metrics([scores[idx] for idx in indices], [records[idx].label for idx in indices], threshold)


def _one_class_metrics(scores: Sequence[float], records: Sequence[GraphPairRecord], indices: Sequence[int], threshold: float) -> Dict[str, Any]:
    labels = [records[idx].label for idx in indices]
    if not indices or len(set(labels)) != 1:
        return _metric_for_indices(scores, records, indices, threshold)
    values = [scores[idx] for idx in indices]
    preds = [int(value >= threshold) for value in values]
    label = labels[0]
    if label == 1:
        tp = int(sum(preds))
        fn = int(len(preds) - tp)
        recall = tp / max(len(preds), 1)
        return {
            "support": len(indices),
            "label_class": 1,
            "recall": float(recall),
            "positive_rate": float(recall),
            "tp": tp,
            "tn": 0,
            "fp": 0,
            "fn": fn,
        }
    fp = int(sum(preds))
    tn = int(len(preds) - fp)
    specificity = tn / max(len(preds), 1)
    return {
        "support": len(indices),
        "label_class": 0,
        "specificity": float(specificity),
        "positive_rate": float(fp / max(len(preds), 1)),
        "tp": 0,
        "tn": tn,
        "fp": fp,
        "fn": 0,
    }


def _positive_recall(scores: Sequence[float], indices: Sequence[int], threshold: float) -> float:
    if not indices:
        return float("nan")
    return float(np.mean([float(scores[idx] >= threshold) for idx in indices]))


def _fit_baseline_scores(
    records: List[GraphPairRecord],
    train_idx: List[int],
    val_idx: List[int],
    *,
    builder: Callable[[GraphPairRecord], np.ndarray] | None,
) -> tuple[List[float], float]:
    train_labels = _labels(records, train_idx)
    val_labels = _labels(records, val_idx)
    if builder is None or len(set(train_labels)) < 2:
        prior = float(np.mean(train_labels)) if train_labels else 0.0
        return [prior for _ in records], _select_threshold([prior for _ in val_idx], val_labels)

    train_x = _matrix(records, train_idx, builder)
    val_x = _matrix(records, val_idx, builder)
    all_x = _matrix(records, list(range(len(records))), builder)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000, solver="liblinear", random_state=42),
    )
    model.fit(train_x, train_labels)
    val_scores = model.decision_function(val_x).astype(float).tolist()
    threshold = _select_threshold(val_scores, val_labels)
    scores = model.decision_function(all_x).astype(float).tolist()
    return scores, threshold


def _load_ssde_scores(
    records: List[GraphPairRecord],
    config_path: str,
    checkpoint_path: str | Path,
    *,
    batch_size: int,
    feature_mask: str = "none",
) -> tuple[List[float], float, float]:
    path = Path(checkpoint_path)
    if not path.exists():
        return [], float("nan"), 0.0
    config = load_config(config_path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model_config = checkpoint.get("config", {})
    model = SSDE(
        input_dim=int(model_config.get("input_dim", records[0].src.num_node_features)),
        text_dim=int(model_config.get("text_dim", getattr(records[0].src, "text_x").shape[-1])),
        vision_dim=int(model_config.get("vision_dim", getattr(records[0].src, "vision_x").shape[-1])),
        hidden_dim=int(model_config.get("hidden_dim", config.model.hidden_dim)),
        gnn_layers=int(model_config.get("gnn_layers", config.model.gnn_layers)),
        dropout=float(model_config.get("dropout", config.model.dropout)),
        max_match_nodes=int(model_config.get("max_match_nodes", config.model.ssde_max_match_nodes)),
        max_temporal_nodes=int(model_config.get("max_temporal_nodes", config.model.ssde_max_temporal_nodes)),
        attention_heads=int(model_config.get("attention_heads", config.model.ssde_attention_heads)),
        use_visual=bool(model_config.get("use_visual", True)),
        use_dtw=bool(model_config.get("use_dtw", True)),
        use_cross_match=bool(model_config.get("use_cross_match", True)),
        use_raw_shortcut=bool(model_config.get("use_raw_shortcut", True)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device(config.runtime.device if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    dataset = _PairDataset(records, list(range(len(records))))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate)
    scores: List[float] = []
    started = time.perf_counter()
    with torch.no_grad():
        for src_batch, fol_batch, _ in loader:
            src_batch = src_batch.to(device)
            fol_batch = fol_batch.to(device)
            output = model(
                _batch_tuple(src_batch, feature_mask=feature_mask),
                _batch_tuple(fol_batch, feature_mask=feature_mask),
            )
            scores.extend(torch.sigmoid(output.score).detach().cpu().float().tolist())
    elapsed = time.perf_counter() - started
    return scores, float(checkpoint.get("threshold", 0.5)), elapsed


def _load_ssde_fol_attention(
    records: List[GraphPairRecord],
    config_path: str,
    checkpoint_path: str | Path,
    *,
    batch_size: int,
    feature_mask: str = "none",
) -> tuple[Dict[int, np.ndarray], float]:
    path = Path(checkpoint_path)
    if not path.exists() or not records:
        return {}, 0.0
    config = load_config(config_path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model_config = checkpoint.get("config", {})
    model = SSDE(
        input_dim=int(model_config.get("input_dim", records[0].src.num_node_features)),
        text_dim=int(model_config.get("text_dim", getattr(records[0].src, "text_x").shape[-1])),
        vision_dim=int(model_config.get("vision_dim", getattr(records[0].src, "vision_x").shape[-1])),
        hidden_dim=int(model_config.get("hidden_dim", config.model.hidden_dim)),
        gnn_layers=int(model_config.get("gnn_layers", config.model.gnn_layers)),
        dropout=float(model_config.get("dropout", config.model.dropout)),
        max_match_nodes=int(model_config.get("max_match_nodes", config.model.ssde_max_match_nodes)),
        max_temporal_nodes=int(model_config.get("max_temporal_nodes", config.model.ssde_max_temporal_nodes)),
        attention_heads=int(model_config.get("attention_heads", config.model.ssde_attention_heads)),
        use_visual=bool(model_config.get("use_visual", True)),
        use_dtw=bool(model_config.get("use_dtw", True)),
        use_cross_match=bool(model_config.get("use_cross_match", True)),
        use_raw_shortcut=bool(model_config.get("use_raw_shortcut", True)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    device = torch.device(config.runtime.device if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    dataset = _PairDataset(records, list(range(len(records))))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=_collate)
    attention_by_index: Dict[int, np.ndarray] = {}
    cursor = 0
    started = time.perf_counter()
    with torch.no_grad():
        for src_batch, fol_batch, label in loader:
            batch_count = int(label.shape[0])
            src_batch = src_batch.to(device)
            fol_batch = fol_batch.to(device)
            output = model(
                _batch_tuple(src_batch, feature_mask=feature_mask),
                _batch_tuple(fol_batch, feature_mask=feature_mask),
            )
            fol_attention = output.fol_attention.detach().cpu() if output.fol_attention is not None else None
            fol_graph_batch = fol_batch.batch.detach().cpu()
            for graph_idx in range(batch_count):
                record_idx = cursor + graph_idx
                if fol_attention is None:
                    n = int(records[record_idx].fol.num_nodes or 0)
                    attention_by_index[record_idx] = np.zeros(n, dtype=float)
                else:
                    mask = fol_graph_batch == graph_idx
                    attention_by_index[record_idx] = fol_attention[mask].float().numpy()
            cursor += batch_count
    elapsed = time.perf_counter() - started
    return attention_by_index, elapsed


def _scenario_indices(records: List[GraphPairRecord], split_file: str | Path) -> tuple[List[int], List[int], List[int]]:
    return _split_indices_from_file(records, split_file)


def _score_bundle(
    records: List[GraphPairRecord],
    split_file: str,
    config_path: str,
    checkpoint_path: str,
    batch_size: int,
) -> tuple[Dict[str, Dict[str, Any]], tuple[List[int], List[int], List[int]], float]:
    train_idx, val_idx, test_idx = _scenario_indices(records, split_file)
    builders = _feature_builders()
    bundle: Dict[str, Dict[str, Any]] = {}
    for method in BASELINE_METHODS:
        builder = None if method == "majority_prior" else builders[method]
        scores, threshold = _fit_baseline_scores(records, train_idx, val_idx, builder=builder)
        bundle[method] = {"scores": scores, "threshold": threshold}
    ssde_scores, ssde_threshold, ssde_elapsed = _load_ssde_scores(
        records,
        config_path,
        checkpoint_path,
        batch_size=batch_size,
    )
    if ssde_scores:
        bundle["graphmeta_ssde"] = {"scores": ssde_scores, "threshold": ssde_threshold}
    return bundle, (train_idx, val_idx, test_idx), ssde_elapsed


def _real_abnormal_eval(
    records: List[GraphPairRecord],
    bundle: Dict[str, Dict[str, Any]],
    test_idx: List[int],
) -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    real_normals = [idx for idx, record in enumerate(records) if _is_real_normal(record)]
    real_abnormal = [idx for idx, record in enumerate(records) if _is_real_abnormal(record)]
    test_real = [idx for idx in test_idx if _is_real_normal(records[idx]) or _is_real_abnormal(records[idx])]

    matched_normals: List[int] = []
    available = set(real_normals)
    normals_by_key: Dict[tuple[str, str], List[int]] = defaultdict(list)
    for idx in real_normals:
        record = records[idx]
        normals_by_key[(str(record.platform), _base_mr(record))].append(idx)
    for idx in real_abnormal:
        record = records[idx]
        candidates = [item for item in normals_by_key.get((str(record.platform), _base_mr(record)), []) if item in available]
        if not candidates:
            candidates = [item for item in real_normals if item in available]
        if not candidates:
            break
        selected = int(rng.choice(candidates))
        matched_normals.append(selected)
        available.discard(selected)

    subsets = {
        "standard_test_real_only": test_real,
        "full_real_corpus_posthoc": real_normals + real_abnormal,
        "matched_real_corpus_posthoc": matched_normals + real_abnormal,
    }
    result: Dict[str, Any] = {
        "counts": {
            "real_normal_pairs": len(real_normals),
            "real_abnormal_pairs": len(real_abnormal),
            "test_real_pairs": len(test_real),
            "matched_normals": len(matched_normals),
        },
        "subsets": {},
    }
    for subset_name, indices in subsets.items():
        result["subsets"][subset_name] = {
            "support": len(indices),
            "labels": dict(Counter(str(records[idx].label) for idx in indices)),
            "methods": {},
        }
        for method in METHOD_ORDER:
            if method not in bundle:
                continue
            payload = bundle[method]
            result["subsets"][subset_name]["methods"][method] = _metric_for_indices(
                payload["scores"],
                records,
                indices,
                payload["threshold"],
            )
    return result


def _shortcut_eval(
    records: List[GraphPairRecord],
    split_file: str,
    ssde_bundle: Dict[str, Dict[str, Any]],
    test_idx: List[int],
) -> Dict[str, Any]:
    train_idx, val_idx, test_idx = _scenario_indices(records, split_file)
    builders = _feature_builders()
    full_scores, full_threshold = _fit_baseline_scores(records, train_idx, val_idx, builder=builders["graphmeta_tabular"])
    no_marker_scores, no_marker_threshold = _fit_baseline_scores(
        records,
        train_idx,
        val_idx,
        builder=builders["ablation_no_anomaly_markers"],
    )
    real_abnormal_test = [idx for idx in test_idx if _is_real_abnormal(records[idx])]
    ssde_no_marker = {}
    if "graphmeta_ssde_no_markers" in ssde_bundle:
        no_marker_payload = ssde_bundle["graphmeta_ssde_no_markers"]
        ssde_no_marker = {
            "no_anomaly_markers": _metric_for_indices(
                no_marker_payload["scores"],
                records,
                test_idx,
                no_marker_payload["threshold"],
            ),
            "real_abnormal_recall_no_markers": _positive_recall(
                no_marker_payload["scores"],
                real_abnormal_test,
                no_marker_payload["threshold"],
            ),
        }

    return {
        "graphmeta_tabular": {
            "full_features": _metric_for_indices(full_scores, records, test_idx, full_threshold),
            "no_anomaly_markers": _metric_for_indices(no_marker_scores, records, test_idx, no_marker_threshold),
            "real_abnormal_recall_full": _positive_recall(full_scores, real_abnormal_test, full_threshold),
            "real_abnormal_recall_no_markers": _positive_recall(no_marker_scores, real_abnormal_test, no_marker_threshold),
        },
        "graphmeta_ssde": {
            "full_features": _metric_for_indices(
                ssde_bundle["graphmeta_ssde"]["scores"],
                records,
                test_idx,
                ssde_bundle["graphmeta_ssde"]["threshold"],
            )
            if "graphmeta_ssde" in ssde_bundle
            else {},
            "real_abnormal_recall_full": _positive_recall(
                ssde_bundle["graphmeta_ssde"]["scores"],
                real_abnormal_test,
                ssde_bundle["graphmeta_ssde"]["threshold"],
            )
            if "graphmeta_ssde" in ssde_bundle
            else None,
            **ssde_no_marker,
        },
    }


def _leave_one_family_out(records: List[GraphPairRecord], split_file: str) -> Dict[str, Any]:
    base_train, base_val, base_test = _scenario_indices(records, split_file)
    builders = _feature_builders()
    report: Dict[str, Any] = {}
    for family in ANOMALY_FAMILIES:
        train_idx = [idx for idx in base_train if records[idx].anomaly_family != family]
        val_idx = [idx for idx in base_val if records[idx].anomaly_family != family]
        heldout_pos = [idx for idx in base_test if records[idx].synthetic_anomaly and records[idx].anomaly_family == family]
        test_normals = [idx for idx in base_test if _is_real_normal(records[idx])]
        test_idx = test_normals + heldout_pos
        family_result: Dict[str, Any] = {
            "support": len(test_idx),
            "heldout_positives": len(heldout_pos),
            "real_normal_negatives": len(test_normals),
            "methods": {},
        }
        for method in ["structure_only", "sequence_text_only", "graphmeta_tabular"]:
            scores, threshold = _fit_baseline_scores(records, train_idx, val_idx, builder=builders[method])
            family_result["methods"][method] = _metric_for_indices(scores, records, test_idx, threshold)
        report[family] = family_result
    return report


def _group_metrics(
    records: List[GraphPairRecord],
    bundle: Dict[str, Dict[str, Any]],
    indices: Iterable[int],
    key_fn: Callable[[GraphPairRecord], str],
    *,
    require_two_classes: bool = True,
) -> Dict[str, Any]:
    grouped: Dict[str, List[int]] = defaultdict(list)
    for idx in indices:
        grouped[key_fn(records[idx])].append(idx)
    rows: Dict[str, Any] = {}
    for group, group_indices in sorted(grouped.items()):
        labels = {records[idx].label for idx in group_indices}
        if require_two_classes and len(labels) < 2:
            continue
        row = {
            "support": len(group_indices),
            "labels": dict(Counter(str(records[idx].label) for idx in group_indices)),
            "methods": {},
        }
        for method in ["sequence_text_only", "graphmeta_tabular", "graphmeta_ssde"]:
            if method not in bundle:
                continue
            payload = bundle[method]
            if not require_two_classes and labels == {1}:
                row["methods"][method] = {
                    "support": len(group_indices),
                    "recall": _positive_recall(payload["scores"], group_indices, payload["threshold"]),
                }
            elif not require_two_classes and labels == {0}:
                row["methods"][method] = _one_class_metrics(payload["scores"], records, group_indices, payload["threshold"])
            else:
                row["methods"][method] = _metric_for_indices(payload["scores"], records, group_indices, payload["threshold"])
        rows[group] = row
    return rows


def _complexity_eval(records: List[GraphPairRecord], bundle: Dict[str, Dict[str, Any]], test_idx: List[int]) -> Dict[str, Any]:
    counts = np.asarray([_node_count(records[idx]) for idx in test_idx], dtype=float)
    edge_counts = np.asarray([_edge_count(records[idx]) for idx in test_idx], dtype=float)
    q33, q66 = np.quantile(counts, [0.33, 0.66]) if len(counts) else (0.0, 0.0)
    edge_q66 = np.quantile(edge_counts, 0.66) if len(edge_counts) else 0.0

    def bucket(record: GraphPairRecord) -> str:
        count = _node_count(record)
        if count <= q33:
            return "short"
        if count <= q66:
            return "medium"
        return "long"

    result = {
        "node_quantiles": {"p33": float(q33), "p66": float(q66)},
        "by_length_bucket": _group_metrics(records, bundle, test_idx, bucket),
        "high_interaction": _group_metrics(
            records,
            bundle,
            [idx for idx in test_idx if _edge_count(records[idx]) >= edge_q66],
            lambda _record: "high_interaction",
        ),
    }
    return result


def _subset_eval(records: List[GraphPairRecord], bundle: Dict[str, Dict[str, Any]], test_idx: List[int]) -> Dict[str, Any]:
    all_idx = list(range(len(records)))
    return {
        "by_base_mr_test": _group_metrics(records, bundle, test_idx, _base_mr),
        "by_anomaly_family_recall_test": _group_metrics(
            records,
            bundle,
            [idx for idx in test_idx if records[idx].label == 1],
            lambda record: str(record.anomaly_family or "real_runtime_failure"),
            require_two_classes=False,
        ),
        "visual_state_subsets_test": {
            "autogen": _group_metrics(records, bundle, [idx for idx in test_idx if records[idx].platform == "autogen"], lambda _record: "autogen", require_two_classes=False),
            "mr7_mr8": _group_metrics(records, bundle, [idx for idx in test_idx if _base_mr(records[idx]) in {"mr7_viewport_reset", "mr8_initial_state_shift"}], lambda _record: "mr7_mr8", require_two_classes=False),
            "visual_nodes_gt0": _group_metrics(records, bundle, [idx for idx in test_idx if _visual_count(records[idx]) > 0], lambda _record: "visual_nodes_gt0", require_two_classes=False),
        },
        "platform_posthoc_all": _group_metrics(records, bundle, all_idx, lambda record: str(record.platform), require_two_classes=False),
        "repo_posthoc_all": _group_metrics(records, bundle, all_idx, _repo, require_two_classes=False),
    }


def _bootstrap_ci(
    records: List[GraphPairRecord],
    bundle: Dict[str, Dict[str, Any]],
    test_idx: List[int],
    *,
    iterations: int = 500,
) -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    result: Dict[str, Any] = {}
    if not test_idx:
        return result
    for method in METHOD_ORDER:
        if method not in bundle:
            continue
        payload = bundle[method]
        rows = []
        for _ in range(iterations):
            sampled = rng.choice(test_idx, size=len(test_idx), replace=True).tolist()
            if len({records[idx].label for idx in sampled}) < 2:
                continue
            rows.append(_metric_for_indices(payload["scores"], records, sampled, payload["threshold"]))
        method_result: Dict[str, Any] = {"iterations": len(rows)}
        for metric_name in ["balanced_accuracy", "f1", "roc_auc", "average_precision"]:
            values = np.asarray([row.get(metric_name, float("nan")) for row in rows], dtype=float)
            values = values[~np.isnan(values)]
            method_result[metric_name] = {
                "mean": float(values.mean()) if values.size else float("nan"),
                "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                "ci95_low": float(np.quantile(values, 0.025)) if values.size else float("nan"),
                "ci95_high": float(np.quantile(values, 0.975)) if values.size else float("nan"),
            }
        result[method] = method_result
    return result


def _leave_one_repo_baseline(records: List[GraphPairRecord], split_file: str) -> Dict[str, Any]:
    base_train, base_val, _ = _scenario_indices(records, split_file)
    builders = _feature_builders()
    repos = sorted({_repo(record) for record in records})
    report: Dict[str, Any] = {}
    for heldout_repo in repos:
        test_idx = [idx for idx, record in enumerate(records) if _repo(record) == heldout_repo]
        train_idx = [idx for idx in base_train if _repo(records[idx]) != heldout_repo]
        val_idx = [idx for idx in base_val if _repo(records[idx]) != heldout_repo]
        if len({records[idx].label for idx in train_idx}) < 2 or not val_idx:
            report[heldout_repo] = {"skipped": True, "reason": "insufficient train/validation labels", "support": len(test_idx)}
            continue
        row = {
            "support": len(test_idx),
            "labels": dict(Counter(str(records[idx].label) for idx in test_idx)),
            "train_support": len(train_idx),
            "val_support": len(val_idx),
            "methods": {},
        }
        for method in ["structure_only", "sequence_text_only", "graphmeta_tabular"]:
            scores, threshold = _fit_baseline_scores(records, train_idx, val_idx, builder=builders[method])
            row["methods"][method] = _one_class_metrics(scores, records, test_idx, threshold)
        report[heldout_repo] = row
    return report


def _case_studies(records: List[GraphPairRecord], bundle: Dict[str, Dict[str, Any]], test_idx: List[int], limit: int = 3) -> Dict[str, List[Dict[str, Any]]]:
    if "graphmeta_ssde" not in bundle:
        return {}
    scores = bundle["graphmeta_ssde"]["scores"]
    threshold = bundle["graphmeta_ssde"]["threshold"]
    rows = []
    for idx in test_idx:
        record = records[idx]
        score = float(scores[idx])
        pred = int(score >= threshold)
        rows.append(
            {
                "idx": idx,
                "score": score,
                "margin": abs(score - threshold),
                "prediction": pred,
                "label": int(record.label),
                "task_id": record.task_id,
                "platform": record.platform,
                "mr_type": record.mr_type,
                "base_mr_type": record.base_mr_type,
                "synthetic_anomaly": bool(record.synthetic_anomaly),
                "synthetic_benign": bool(record.synthetic_benign),
                "anomaly_type": record.anomaly_type,
                "anomaly_family": record.anomaly_family,
                "path": record.path,
                "node_count": _node_count(record),
                "visual_nodes": _visual_count(record),
            }
        )
    groups = {
        "true_positive_high_confidence": [row for row in rows if row["label"] == 1 and row["prediction"] == 1],
        "false_positive": [row for row in rows if row["label"] == 0 and row["prediction"] == 1],
        "false_negative": [row for row in rows if row["label"] == 1 and row["prediction"] == 0],
    }
    return {
        "threshold": float(threshold),
        "groups": {
            name: sorted(items, key=lambda row: row["margin"], reverse=(name == "true_positive_high_confidence"))[:limit]
            for name, items in groups.items()
        },
    }


def _localization_rank_scores(record: GraphPairRecord, method: str, rng: np.random.Generator) -> np.ndarray:
    fol = record.fol
    n = int(fol.num_nodes or 0)
    if n == 0:
        return np.asarray([], dtype=float)
    if method == "random":
        return rng.random(n)
    if method == "marker_heuristic":
        marker_indices = [idx for idx, name in enumerate(NODE_FEATURE_NAMES) if name.startswith("marker_") and idx < fol.x.shape[-1]]
        if not marker_indices:
            return np.zeros(n, dtype=float)
        return fol.x[:, marker_indices].detach().cpu().float().sum(dim=1).numpy()
    if method == "tabular_difference":
        src_x = record.src.x.detach().cpu().float()
        fol_x = fol.x.detach().cpu().float()
        if src_x.numel() == 0:
            return torch.linalg.vector_norm(fol_x, dim=1).numpy()
        src_type = getattr(record.src, "node_type", None)
        fol_type = getattr(fol, "node_type", None)
        scores = []
        for idx in range(n):
            candidates = src_x
            if src_type is not None and fol_type is not None:
                mask = src_type.detach().cpu() == fol_type.detach().cpu()[idx]
                if bool(mask.any()):
                    candidates = src_x[mask]
            centroid = candidates.mean(dim=0)
            scores.append(float(torch.linalg.vector_norm(fol_x[idx] - centroid).item()))
        return np.asarray(scores, dtype=float)
    if method == "root_cause_heuristic":
        marker_scores = _localization_rank_scores(record, "marker_heuristic", rng)
        diff_scores = _localization_rank_scores(record, "tabular_difference", rng)
        node_time = getattr(fol, "node_time", None)
        time_scores = node_time.detach().cpu().float().numpy() if node_time is not None else np.linspace(0, 1, n)
        return marker_scores + 0.25 * diff_scores + 0.1 * time_scores
    raise ValueError(method)


def _localization_eval(
    records: List[GraphPairRecord],
    indices: Sequence[int],
    extra_scores: Dict[str, Dict[int, np.ndarray]] | None = None,
) -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    extra_scores = extra_scores or {}
    methods = ["random", "marker_heuristic", "tabular_difference", "root_cause_heuristic", *sorted(extra_scores.keys())]
    stats = {method: {"top1": 0, "top3": 0, "top5": 0, "rr": 0.0, "count": 0} for method in methods}
    by_family: Dict[str, Dict[str, Any]] = defaultdict(lambda: {method: {"top1": 0, "top3": 0, "top5": 0, "rr": 0.0, "count": 0} for method in methods})
    for idx in indices:
        record = records[idx]
        expected = EXPECTED_LOCALIZATION_TYPES.get(str(record.anomaly_type or ""), set())
        if not expected:
            continue
        node_type = getattr(record.fol, "node_type", None)
        if node_type is None or int(record.fol.num_nodes or 0) == 0:
            continue
        node_types = [_node_type_name(value) for value in node_type.detach().cpu().tolist()]
        relevant = [pos for pos, name in enumerate(node_types) if name in expected]
        if not relevant:
            continue
        family = str(record.anomaly_family or "unknown")
        for method in methods:
            if method in extra_scores:
                scores = np.asarray(extra_scores[method].get(idx, []), dtype=float)
                if scores.shape[0] != len(node_types):
                    scores = np.zeros(len(node_types), dtype=float)
            else:
                scores = _localization_rank_scores(record, method, rng)
            order = list(np.argsort(-scores))
            ranks = [order.index(pos) + 1 for pos in relevant if pos in order]
            if not ranks:
                continue
            rank = min(ranks)
            for target in (stats[method], by_family[family][method]):
                target["count"] += 1
                target["top1"] += int(rank <= 1)
                target["top3"] += int(rank <= 3)
                target["top5"] += int(rank <= 5)
                target["rr"] += 1.0 / rank

    def finalize(payload: Dict[str, Any]) -> Dict[str, Any]:
        result = {}
        for method, row in payload.items():
            count = int(row["count"])
            result[method] = {
                "support": count,
                "top1": float(row["top1"] / count) if count else float("nan"),
                "top3": float(row["top3"] / count) if count else float("nan"),
                "top5": float(row["top5"] / count) if count else float("nan"),
                "mrr": float(row["rr"] / count) if count else float("nan"),
            }
        return result

    return {
        "scope": "Synthetic-anomaly silver coarse localization. Ground truth is expected event type by anomaly mutator, not human exact-node annotation. graphmeta_ssde_attention ranks follow-up nodes by SSDE attention-pooling weights.",
        "overall": finalize(stats),
        "by_family": {family: finalize(payload) for family, payload in sorted(by_family.items())},
    }


def _write_mr_audit_sheet(records: List[GraphPairRecord], output_csv: Path, output_md: Path, per_mr: int) -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    normal_mr = [idx for idx, record in enumerate(records) if _is_real_normal(record) and str(record.mr_type).startswith("mr") and record.mr_type != "mr0_identity"]
    by_mr: Dict[str, List[int]] = defaultdict(list)
    for idx in normal_mr:
        by_mr[str(records[idx].mr_type)].append(idx)

    rows = []
    for mr_type, indices in sorted(by_mr.items()):
        sample_size = min(per_mr, len(indices))
        sampled = rng.choice(indices, size=sample_size, replace=False).tolist() if sample_size else []
        for idx in sampled:
            record = records[idx]
            rows.append(
                {
                    "task_id": record.task_id,
                    "platform": record.platform,
                    "mr_type": record.mr_type,
                    "source_trace_id": record.source_trace_id,
                    "followup_trace_id": record.followup_trace_id,
                    "semantics_preserved_annotator_1": "",
                    "semantics_preserved_annotator_2": "",
                    "invalid_reason": "",
                    "adjudicated_label": "",
                    "notes": "",
                }
            )
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)

    summary = dict(Counter(row["mr_type"] for row in rows))
    lines = ["# MR Validity and Annotation Audit Template", ""]
    lines.append("This sheet is generated for human annotation. It intentionally leaves validity/agreement fields blank.")
    lines.append("")
    lines.append("| MR | Sampled Pairs |")
    lines.append("| --- | ---: |")
    for mr_type, count in sorted(summary.items()):
        lines.append(f"| `{mr_type}` | {count} |")
    lines.append("")
    lines.append("Required human protocol: two annotators independently judge whether the MR preserves task semantics, then adjudicate disagreements and compute Cohen's kappa.")
    lines.append("")
    lines.append("| Item | Value |")
    lines.append("| --- | --- |")
    lines.append("| Annotator count | TODO |")
    lines.append("| Double-labeled subset size | TODO |")
    lines.append("| Cohen's kappa | TODO |")
    lines.append("| Initial disagreement rate | TODO |")
    lines.append("| Final adjudication protocol | TODO |")
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"csv": str(output_csv), "md": str(output_md), "sampled_pairs": len(rows), "by_mr": summary}


def _table_metrics_row(method: str, metrics: Dict[str, Any]) -> str:
    confusion = f"tp={metrics.get('tp')}, tn={metrics.get('tn')}, fp={metrics.get('fp')}, fn={metrics.get('fn')}"
    return (
        f"| `{method}` | {_fmt(metrics.get('balanced_accuracy'))} | {_fmt(metrics.get('precision'))} | "
        f"{_fmt(metrics.get('recall'))} | {_fmt(metrics.get('f1'))} | {_fmt(metrics.get('roc_auc'))} | "
        f"{_fmt(metrics.get('average_precision'))} | {confusion} |"
    )


def _write_markdown(report: Dict[str, Any], output_md: Path) -> None:
    lines = ["# GraphMeta ICSE Improvement Experiments", ""]
    lines.append("This report adds reviewer-facing diagnostics requested in `Exp_Improvement.md`.")
    lines.append("")

    real = report["real_abnormal_evaluation"]
    lines.append("## T1. Naturally Occurring Runtime/Failure Anomalies")
    lines.append("")
    lines.append(f"- Real normal pairs: {real['counts']['real_normal_pairs']}")
    lines.append(f"- Real abnormal pairs: {real['counts']['real_abnormal_pairs']}")
    lines.append("")
    for subset_name, subset in real["subsets"].items():
        lines.append(f"### {subset_name}")
        lines.append("")
        lines.append(f"- Support: {subset['support']}, labels={subset['labels']}")
        lines.append("")
        lines.append("| Method | BalAcc | Precision | Recall | F1 | AUC | AP | Confusion |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for method in METHOD_ORDER:
            if method in subset["methods"]:
                lines.append(_table_metrics_row(method, subset["methods"][method]))
        lines.append("")

    lines.append("## T2/T3. Synthetic Shortcut Robustness")
    lines.append("")
    lines.append("| Scenario | Method | Full BalAcc | No-marker BalAcc | Delta | Full Real-Abn Recall | No-marker Real-Abn Recall |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for scenario_name, shortcut in report["synthetic_shortcut"].items():
        tab = shortcut["graphmeta_tabular"]
        full_bal = tab["full_features"].get("balanced_accuracy")
        no_bal = tab["no_anomaly_markers"].get("balanced_accuracy")
        delta = no_bal - full_bal if isinstance(full_bal, float) and isinstance(no_bal, float) else None
        lines.append(
            f"| `{scenario_name}` | `graphmeta_tabular` | {_fmt(full_bal)} | {_fmt(no_bal)} | {_fmt(delta)} | "
            f"{_fmt(tab.get('real_abnormal_recall_full'))} | {_fmt(tab.get('real_abnormal_recall_no_markers'))} |"
        )
        ssde = shortcut.get("graphmeta_ssde", {})
        if isinstance(ssde.get("full_features"), dict):
            full_bal = ssde["full_features"].get("balanced_accuracy")
            no_bal = ssde.get("no_anomaly_markers", {}).get("balanced_accuracy") if isinstance(ssde.get("no_anomaly_markers"), dict) else None
            delta = no_bal - full_bal if isinstance(full_bal, float) and isinstance(no_bal, float) else None
            lines.append(
                f"| `{scenario_name}` | `graphmeta_ssde` | {_fmt(full_bal)} | {_fmt(no_bal)} | {_fmt(delta)} | "
                f"{_fmt(ssde.get('real_abnormal_recall_full'))} | {_fmt(ssde.get('real_abnormal_recall_no_markers'))} |"
            )
    lines.append("")

    lines.append("## T2. Leave-One-Family-Out Synthetic Generalization")
    lines.append("")
    lines.append("| Held-out Family | Positives | Structure Recall | Sequence Recall | Tabular Recall |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for family, row in report["leave_one_family_out"].items():
        methods = row["methods"]
        lines.append(
            f"| `{family}` | {row['heldout_positives']} | "
            f"{_fmt(methods['structure_only'].get('recall'))} | "
            f"{_fmt(methods['sequence_text_only'].get('recall'))} | "
            f"{_fmt(methods['graphmeta_tabular'].get('recall'))} |"
        )
    lines.append("")

    lines.append("## T7. SSDE Necessity by Complexity")
    lines.append("")
    lines.append(f"- Node-count P33={_fmt(report['complexity_analysis']['node_quantiles']['p33'])}, P66={_fmt(report['complexity_analysis']['node_quantiles']['p66'])}")
    lines.append("")
    lines.append("| Bucket | Support | Sequence BalAcc | Tabular BalAcc | SSDE BalAcc |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for bucket, row in report["complexity_analysis"]["by_length_bucket"].items():
        methods = row["methods"]
        lines.append(
            f"| `{bucket}` | {row['support']} | {_fmt(methods.get('sequence_text_only', {}).get('balanced_accuracy'))} | "
            f"{_fmt(methods.get('graphmeta_tabular', {}).get('balanced_accuracy'))} | "
            f"{_fmt(methods.get('graphmeta_ssde', {}).get('balanced_accuracy'))} |"
        )
    lines.append("")

    lines.append("## MR / Family / Visual Subset Diagnostics")
    lines.append("")
    lines.append("### Base MR test performance")
    lines.append("")
    lines.append("| Base MR | Support | Sequence BalAcc | Tabular BalAcc | SSDE BalAcc |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for group, row in report["subset_diagnostics"]["by_base_mr_test"].items():
        methods = row["methods"]
        lines.append(
            f"| `{group}` | {row['support']} | {_fmt(methods.get('sequence_text_only', {}).get('balanced_accuracy'))} | "
            f"{_fmt(methods.get('graphmeta_tabular', {}).get('balanced_accuracy'))} | "
            f"{_fmt(methods.get('graphmeta_ssde', {}).get('balanced_accuracy'))} |"
        )
    lines.append("")

    lines.append("### Visual/state subset test performance")
    lines.append("")
    lines.append("| Subset | Method | Support | BalAcc | F1 | Recall | Spec. |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for subset_name, payload in report["subset_diagnostics"]["visual_state_subsets_test"].items():
        for _, row in payload.items():
            for method in ["sequence_text_only", "graphmeta_tabular", "graphmeta_ssde"]:
                metrics = row["methods"].get(method, {})
                lines.append(
                    f"| `{subset_name}` | `{method}` | {row['support']} | {_fmt(metrics.get('balanced_accuracy'))} | "
                    f"{_fmt(metrics.get('f1'))} | {_fmt(metrics.get('recall'))} | {_fmt(metrics.get('specificity'))} |"
                )
    lines.append("")

    lines.append("### Platform posthoc performance")
    lines.append("")
    lines.append("| Platform | Method | Support | Labels | BalAcc | Recall | Spec. | Positive Rate |")
    lines.append("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |")
    for platform, row in report["subset_diagnostics"]["platform_posthoc_all"].items():
        for method in ["sequence_text_only", "graphmeta_tabular", "graphmeta_ssde"]:
            metrics = row["methods"].get(method, {})
            lines.append(
                f"| `{platform}` | `{method}` | {row['support']} | `{row['labels']}` | "
                f"{_fmt(metrics.get('balanced_accuracy'))} | {_fmt(metrics.get('recall'))} | "
                f"{_fmt(metrics.get('specificity'))} | {_fmt(metrics.get('positive_rate'))} |"
            )
    lines.append("")

    lines.append("### Leave-one-repository baseline generalization")
    lines.append("")
    lines.append("| Held-out Repo | Method | Support | Labels | BalAcc | Recall | Spec. | Positive Rate |")
    lines.append("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |")
    for repo_name, row in report["repo_holdout_baseline"].items():
        if row.get("skipped"):
            lines.append(f"| `{repo_name}` | skipped | {row.get('support')} | n/a | n/a | n/a | n/a | n/a |")
            continue
        for method in ["structure_only", "sequence_text_only", "graphmeta_tabular"]:
            metrics = row["methods"].get(method, {})
            lines.append(
                f"| `{repo_name}` | `{method}` | {row['support']} | `{row['labels']}` | "
                f"{_fmt(metrics.get('balanced_accuracy'))} | {_fmt(metrics.get('recall'))} | "
                f"{_fmt(metrics.get('specificity'))} | {_fmt(metrics.get('positive_rate'))} |"
            )
    lines.append("")

    lines.append("## Bootstrap Stability on Task-Disjoint Test")
    lines.append("")
    lines.append("| Method | BalAcc mean | BalAcc 95% CI | F1 mean | AUC mean |")
    lines.append("| --- | ---: | ---: | ---: | ---: |")
    for method, row in report["bootstrap_ci"].items():
        bal = row.get("balanced_accuracy", {})
        f1 = row.get("f1", {})
        auc = row.get("roc_auc", {})
        lines.append(
            f"| `{method}` | {_fmt(bal.get('mean'))} | "
            f"[{_fmt(bal.get('ci95_low'))}, {_fmt(bal.get('ci95_high'))}] | "
            f"{_fmt(f1.get('mean'))} | {_fmt(auc.get('mean'))} |"
        )
    lines.append("")

    lines.append("## T4. GraphMeta-Bench Silver Localization")
    lines.append("")
    lines.append(report["localization"]["scope"])
    lines.append("")
    lines.append("| Method | Support | Top-1 | Top-3 | Top-5 | MRR |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
    for method, row in report["localization"]["overall"].items():
        lines.append(
            f"| `{method}` | {row['support']} | {_fmt(row.get('top1'))} | {_fmt(row.get('top3'))} | "
            f"{_fmt(row.get('top5'))} | {_fmt(row.get('mrr'))} |"
        )
    lines.append("")

    lines.append("## Case Study Candidates")
    lines.append("")
    case_payload = report.get("case_studies", {})
    lines.append(f"- SSDE threshold: {_fmt(case_payload.get('threshold'))}")
    for group_name, items in case_payload.get("groups", {}).items():
        lines.append("")
        lines.append(f"### {group_name}")
        lines.append("")
        lines.append("| Task | Platform | MR | Label | Score | Type/Family | Path |")
        lines.append("| --- | --- | --- | ---: | ---: | --- | --- |")
        for item in items:
            type_family = "/".join(str(part or "") for part in [item.get("anomaly_type"), item.get("anomaly_family")]).strip("/")
            lines.append(
                f"| `{item.get('task_id')}` | `{item.get('platform')}` | `{item.get('mr_type')}` | "
                f"{item.get('label')} | {_fmt(item.get('score'))} | `{type_family or 'normal'}` | `{item.get('path')}` |"
            )
    lines.append("")

    lines.append("## Runtime")
    lines.append("")
    lines.append(f"- SSDE inference time over current scenario records: {_fmt(report['runtime']['ssde_inference_seconds'], 2)} seconds.")
    lines.append("")

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--graphs-dir", type=str, default="data/graphs")
    parser.add_argument("--split-file", type=str, default="data/output/splits/default_split.json")
    parser.add_argument("--ssde-checkpoint", type=str, default="data/output/experiments/gnn_with_benign_report.pt")
    parser.add_argument("--ssde-no-marker-checkpoint", type=str, default="data/output/experiments/gnn_with_benign_no_markers_report.pt")
    parser.add_argument("--without-benign-ssde-checkpoint", type=str, default="data/output/experiments/gnn_without_benign_report.pt")
    parser.add_argument("--without-benign-ssde-no-marker-checkpoint", type=str, default="data/output/experiments/gnn_without_benign_no_markers_report.pt")
    parser.add_argument("--output-json", type=str, default="data/output/experiments/icse_improvement_report.json")
    parser.add_argument("--output-md", type=str, default="data/output/experiments/icse_improvement_report.md")
    parser.add_argument("--audit-csv", type=str, default="data/output/experiments/mr_validity_audit_sample.csv")
    parser.add_argument("--audit-md", type=str, default="data/output/experiments/mr_validity_audit_template.md")
    parser.add_argument("--audit-per-mr", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    records = load_graph_pairs(args.graphs_dir)
    if not records:
        raise RuntimeError(f"No graph pairs found in {args.graphs_dir}.")

    bundle, (_, _, test_idx), ssde_elapsed = _score_bundle(
        records,
        args.split_file,
        args.config,
        args.ssde_checkpoint,
        args.batch_size,
    )
    ssde_attention_scores, ssde_attention_elapsed = _load_ssde_fol_attention(
        records,
        args.config,
        args.ssde_checkpoint,
        batch_size=args.batch_size,
    )
    no_marker_scores, no_marker_threshold, no_marker_elapsed = _load_ssde_scores(
        records,
        args.config,
        args.ssde_no_marker_checkpoint,
        batch_size=args.batch_size,
        feature_mask="no_anomaly_markers",
    )
    if no_marker_scores:
        bundle["graphmeta_ssde_no_markers"] = {"scores": no_marker_scores, "threshold": no_marker_threshold}

    no_benign_records = [record for record in records if not _is_benign(record)]
    no_benign_bundle, (_, _, no_benign_test_idx), no_benign_ssde_elapsed = _score_bundle(
        no_benign_records,
        args.split_file,
        args.config,
        args.without_benign_ssde_checkpoint,
        args.batch_size,
    )
    no_benign_no_marker_scores, no_benign_no_marker_threshold, no_benign_no_marker_elapsed = _load_ssde_scores(
        no_benign_records,
        args.config,
        args.without_benign_ssde_no_marker_checkpoint,
        batch_size=args.batch_size,
        feature_mask="no_anomaly_markers",
    )
    if no_benign_no_marker_scores:
        no_benign_bundle["graphmeta_ssde_no_markers"] = {
            "scores": no_benign_no_marker_scores,
            "threshold": no_benign_no_marker_threshold,
        }

    report = {
        "inputs": {
            "graphs_dir": args.graphs_dir,
            "split_file": args.split_file,
            "ssde_checkpoint": args.ssde_checkpoint,
            "graph_pairs": len(records),
            "labels": dict(Counter(str(record.label) for record in records)),
        },
        "real_abnormal_evaluation": _real_abnormal_eval(records, bundle, test_idx),
        "synthetic_shortcut": {
            "with_benign": _shortcut_eval(records, args.split_file, bundle, test_idx),
            "without_benign": _shortcut_eval(no_benign_records, args.split_file, no_benign_bundle, no_benign_test_idx),
        },
        "leave_one_family_out": _leave_one_family_out(records, args.split_file),
        "complexity_analysis": _complexity_eval(records, bundle, test_idx),
        "subset_diagnostics": _subset_eval(records, bundle, test_idx),
        "bootstrap_ci": _bootstrap_ci(records, bundle, test_idx),
        "repo_holdout_baseline": _leave_one_repo_baseline(records, args.split_file),
        "case_studies": _case_studies(records, bundle, test_idx),
        "localization": _localization_eval(
            records,
            [idx for idx in test_idx if records[idx].synthetic_anomaly],
            {"graphmeta_ssde_attention": ssde_attention_scores} if ssde_attention_scores else {},
        ),
        "mr_validity_audit": _write_mr_audit_sheet(
            records,
            Path(args.audit_csv),
            Path(args.audit_md),
            args.audit_per_mr,
        ),
        "runtime": {
            "ssde_inference_seconds": ssde_elapsed,
            "ssde_attention_seconds": ssde_attention_elapsed,
            "ssde_no_marker_inference_seconds": no_marker_elapsed,
            "without_benign_ssde_inference_seconds": no_benign_ssde_elapsed,
            "without_benign_ssde_no_marker_inference_seconds": no_benign_no_marker_elapsed,
            "ssde_pairs_scored": len(records) if "graphmeta_ssde" in bundle else 0,
        },
    }

    clean_report = _clean_metric(report)
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(clean_report, ensure_ascii=True, indent=2), encoding="utf-8")
    _write_markdown(clean_report, Path(args.output_md))
    print(f"Wrote ICSE improvement JSON to {output_json}.")
    print(f"Wrote ICSE improvement Markdown to {args.output_md}.")


if __name__ == "__main__":
    main()
