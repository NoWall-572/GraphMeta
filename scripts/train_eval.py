"""Train/eval entrypoint for SSDE prototype."""

from __future__ import annotations

import sys

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from sklearn.metrics import average_precision_score, balanced_accuracy_score, precision_recall_fscore_support, roc_auc_score
from torch import nn
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader
from torch.utils.data import WeightedRandomSampler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graphmeta import load_config
from graphmeta.graph.features import NODE_FEATURE_NAMES
from graphmeta.io.graph_dataset import GraphPairRecord, load_graph_pairs
from graphmeta.models.ssde import SSDE
from graphmeta.train import compute_contrastive_loss


def _split_indices(records: List[GraphPairRecord], seed: int) -> Tuple[List[int], List[int], List[int]]:
    rng = np.random.default_rng(seed)
    indices = np.arange(len(records))
    task_ids = [record.task_id for record in records]

    def split_counts(n_total: int) -> Tuple[int, int]:
        if n_total >= 3:
            n_train = max(int(n_total * 0.7), 1)
            n_val = max(int(n_total * 0.15), 1)
            if n_train + n_val >= n_total:
                n_train = max(n_total - 2, 1)
                n_val = 1
            return n_train, n_val
        if n_total == 2:
            return 1, 1
        return 1, 0

    if all(task_id is not None for task_id in task_ids):
        unique_ids = sorted({task_id for task_id in task_ids if task_id is not None})
        rng.shuffle(unique_ids)
        n_total = len(unique_ids)
        n_train, n_val = split_counts(n_total)
        train_ids = set(unique_ids[:n_train])
        val_ids = set(unique_ids[n_train : n_train + n_val])
        train_idx = [i for i, record in enumerate(records) if record.task_id in train_ids]
        val_idx = [i for i, record in enumerate(records) if record.task_id in val_ids]
        test_idx = [i for i, record in enumerate(records) if record.task_id not in train_ids | val_ids]
        return train_idx, val_idx, test_idx

    rng.shuffle(indices)
    n_total = len(indices)
    n_train, n_val = split_counts(n_total)
    train_idx = indices[:n_train].tolist()
    val_idx = indices[n_train : n_train + n_val].tolist()
    test_idx = indices[n_train + n_val :].tolist()
    return train_idx, val_idx, test_idx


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


class _PairDataset(torch.utils.data.Dataset):
    def __init__(self, records: List[GraphPairRecord], indices: List[int]) -> None:
        self.records = records
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[Data, Data, int]:
        record = self.records[self.indices[idx]]
        return record.src, record.fol, record.label


def _collate(batch: List[Tuple[Data, Data, int]]) -> Tuple[Batch, Batch, torch.Tensor]:
    src_list, fol_list, labels = zip(*batch)
    src_batch = Batch.from_data_list(list(src_list))
    fol_batch = Batch.from_data_list(list(fol_list))
    label_tensor = torch.tensor(labels, dtype=torch.float)
    return src_batch, fol_batch, label_tensor


def _feature_mask_indices(name: str) -> List[int]:
    if name in {"", "none"}:
        return []
    if name == "no_anomaly_markers":
        return [idx for idx, feature_name in enumerate(NODE_FEATURE_NAMES) if feature_name.startswith("marker_")]
    raise ValueError(f"Unknown feature mask: {name}")


def _batch_tuple(batch: Batch, *, feature_mask: str = "none") -> Tuple[torch.Tensor, ...]:
    """Build the SSDE graph tuple while staying compatible with old .pt files."""
    x = batch.x
    mask_indices = _feature_mask_indices(feature_mask)
    if mask_indices:
        x = x.clone()
        valid_indices = [idx for idx in mask_indices if idx < x.shape[-1]]
        if valid_indices:
            x[:, valid_indices] = 0.0
    edge_index = batch.edge_index
    graph_batch = batch.batch
    edge_attr = getattr(batch, "edge_attr", None)
    node_type = getattr(batch, "node_type", None)
    node_time = getattr(batch, "node_time", None)
    text_x = getattr(batch, "text_x", None)
    vision_x = getattr(batch, "vision_x", None)
    visual_mask = getattr(batch, "visual_mask", None)
    packed = (x, edge_index, graph_batch, edge_attr, node_type, node_time, text_x, vision_x, visual_mask)
    flags = getattr(batch, "pixel_schema", None)
    if flags is not None and flags.any():
        if not flags.all():
            raise ValueError("Mixed pixel and legacy schemas")
        return packed + (True,)
    return packed


def _compute_loss(score: torch.Tensor, label: torch.Tensor, loss_name: str) -> torch.Tensor:
    if loss_name == "contrastive":
        return compute_contrastive_loss(score.float(), label.float())
    return nn.functional.binary_cross_entropy_with_logits(score.float(), label.float())


def _run_epoch(
    model: SSDE,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    loss_name: str,
    feature_mask: str = "none",
) -> Tuple[float, List[float], List[int]]:
    losses = []
    scores: List[float] = []
    labels: List[int] = []

    if optimizer:
        model.train()
    else:
        model.eval()

    for src_batch, fol_batch, label in loader:
        src_batch = src_batch.to(device)
        fol_batch = fol_batch.to(device)
        label = label.to(device)
        if optimizer:
            optimizer.zero_grad()

        output = model(
            _batch_tuple(src_batch, feature_mask=feature_mask),
            _batch_tuple(fol_batch, feature_mask=feature_mask),
        )
        loss = _compute_loss(output.score, label, loss_name)

        if optimizer:
            loss.backward()
            optimizer.step()

        losses.append(loss.item())
        scores.extend(output.score.detach().cpu().tolist())
        labels.extend(label.detach().cpu().int().tolist())

    avg_loss = float(np.mean(losses)) if losses else 0.0
    return avg_loss, scores, labels


def _compute_metrics(scores: List[float], labels: List[int], threshold: float = 0.5) -> dict:
    if not scores:
        return {
            "precision": float("nan"),
            "recall": float("nan"),
            "f1": float("nan"),
            "roc_auc": float("nan"),
            "average_precision": float("nan"),
            "balanced_accuracy": float("nan"),
            "specificity": float("nan"),
            "tp": 0,
            "tn": 0,
            "fp": 0,
            "fn": 0,
        }

    if len(set(labels)) < 2:
        return {
            "precision": float("nan"),
            "recall": float("nan"),
            "f1": float("nan"),
            "roc_auc": float("nan"),
            "average_precision": float("nan"),
            "balanced_accuracy": float("nan"),
            "specificity": float("nan"),
            "tp": 0,
            "tn": 0,
            "fp": 0,
            "fn": 0,
        }

    probs = torch.sigmoid(torch.tensor(scores)).numpy()
    preds = (probs >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    try:
        roc_auc = float(roc_auc_score(labels, probs))
    except ValueError:
        roc_auc = float("nan")
    try:
        average_precision = float(average_precision_score(labels, probs))
    except ValueError:
        average_precision = float("nan")
    labels_array = np.asarray(labels)
    tp = int(np.sum((preds == 1) & (labels_array == 1)))
    tn = int(np.sum((preds == 0) & (labels_array == 0)))
    fp = int(np.sum((preds == 1) & (labels_array == 0)))
    fn = int(np.sum((preds == 0) & (labels_array == 1)))
    specificity = float(tn / max(tn + fp, 1))
    balanced_accuracy = float(balanced_accuracy_score(labels, preds))
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": roc_auc,
        "average_precision": average_precision,
        "balanced_accuracy": balanced_accuracy,
        "specificity": specificity,
        "threshold": float(threshold),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def _select_threshold(scores: List[float], labels: List[int]) -> float:
    if not scores or len(set(labels)) < 2:
        return 0.5
    probs = torch.sigmoid(torch.tensor(scores)).numpy()
    values = sorted(set(float(value) for value in probs))
    candidates = [0.0, 1.0]
    candidates.extend(values)
    candidates.extend((left + right) / 2.0 for left, right in zip(values, values[1:]))
    candidates = sorted(set(candidates))
    if not candidates:
        return 0.5
    best_threshold = 0.5
    best_score = -1.0
    candidate_records = []
    for threshold in candidates:
        preds = (probs >= threshold).astype(int)
        bal_acc = float(balanced_accuracy_score(labels, preds))
        precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
        score = bal_acc + 1e-4 * float(f1)
        candidate_records.append((bal_acc, float(recall), float(precision), float(f1), float(threshold)))
        if score > best_score:
            best_score = score
            best_threshold = threshold
    if candidate_records:
        best_bal_acc = max(item[0] for item in candidate_records)
        robust_candidates = [
            item
            for item in candidate_records
            if item[0] >= best_bal_acc - 0.006
        ]
        # In anomaly detection we prefer the lower threshold among near-optimal
        # balanced-accuracy candidates, because validation splits can miss rare
        # low-score anomaly subtypes while still preserving high specificity.
        robust_candidates.sort(key=lambda item: (-item[1], -item[0], -item[3], item[4]))
        best_threshold = robust_candidates[0][4]
    return best_threshold


def _format_metric(value: float) -> str:
    if np.isnan(value):
        return "n/a"
    return f"{value:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--graphs-dir", type=str, default=None)
    parser.add_argument("--split-file", type=str, default=None)
    parser.add_argument("--loss", choices=["bce", "contrastive"], default="bce")
    parser.add_argument("--epochs", type=int, default=None, help="Override train.num_epochs from the config.")
    parser.add_argument("--output-json", type=str, default=None, help="Optional path for a JSON metrics report.")
    parser.add_argument("--output-model", type=str, default=None, help="Optional path to save the best SSDE checkpoint.")
    parser.add_argument(
        "--ssde-ablation",
        choices=["full", "no_visual", "no_dtw", "no_cross_match", "no_raw_shortcut"],
        default="full",
        help="Disable one SSDE module for module-level ablation.",
    )
    parser.add_argument(
        "--exclude-synthetic-benign",
        action="store_true",
        help="Drop generated benign label-0 variants for no-benign evaluation.",
    )
    parser.add_argument(
        "--feature-mask",
        choices=["none", "no_anomaly_markers"],
        default="none",
        help="Zero selected node feature groups during SSDE training/evaluation.",
    )
    parser.add_argument(
        "--output-predictions-jsonl",
        type=str,
        default=None,
        help="Optional path for per-record predictions on train/val/test splits.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    num_epochs = args.epochs if args.epochs is not None else config.train.num_epochs
    torch.manual_seed(config.train.seed)
    np.random.seed(config.train.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.train.seed)
    graphs_dir = args.graphs_dir or config.data.graphs_dir

    records = load_graph_pairs(graphs_dir)
    if not records:
        raise RuntimeError(f"No graph pairs found in {graphs_dir}.")
    if args.exclude_synthetic_benign:
        before_count = len(records)
        records = [
            record
            for record in records
            if not bool(getattr(record, "synthetic_benign", False)) and not str(record.mr_type).startswith("benign_")
        ]
        print(f"Excluded synthetic benign graph pairs: {before_count - len(records)} removed, {len(records)} remaining.")

    label_counts = Counter(record.label for record in records)
    source_missing_count = sum(1 for record in records if record.source_missing)
    print(f"Loaded {len(records)} graph pairs from {graphs_dir}.")
    print(f"Labels: {dict(label_counts)}")
    if len(label_counts) < 2:
        print("Warning: only one label class is present; supervised anomaly metrics are not meaningful yet.")
    if source_missing_count:
        print(f"Warning: {source_missing_count} graph pairs use placeholder source graphs.")

    if args.split_file:
        train_idx, val_idx, test_idx = _split_indices_from_file(records, args.split_file)
        print(f"Using split file: {args.split_file}")
    else:
        train_idx, val_idx, test_idx = _split_indices(records, config.train.seed)
    print(f"Split sizes: train={len(train_idx)}, val={len(val_idx)}, test={len(test_idx)}")
    if not val_idx or not test_idx:
        print("Warning: validation or test split is empty; collect more tasks before interpreting metrics.")

    train_dataset = _PairDataset(records, train_idx)
    val_dataset = _PairDataset(records, val_idx)
    test_dataset = _PairDataset(records, test_idx)

    train_labels = [records[idx].label for idx in train_idx]
    train_label_counts = Counter(train_labels)
    if len(train_label_counts) > 1:
        weights = [1.0 / train_label_counts[label] for label in train_labels]
        train_sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
        train_loader = DataLoader(train_dataset, batch_size=config.train.batch_size, sampler=train_sampler, collate_fn=_collate)
        print("Using class-balanced sampling for training.")
    else:
        train_loader = DataLoader(train_dataset, batch_size=config.train.batch_size, shuffle=True, collate_fn=_collate)
    val_loader = DataLoader(val_dataset, batch_size=config.train.batch_size, shuffle=False, collate_fn=_collate)
    test_loader = DataLoader(test_dataset, batch_size=config.train.batch_size, shuffle=False, collate_fn=_collate)

    device = torch.device(config.runtime.device if torch.cuda.is_available() else "cpu")
    model = SSDE(
        input_dim=records[0].src.num_node_features,
        hidden_dim=config.model.hidden_dim,
        gnn_layers=config.model.gnn_layers,
        dropout=config.model.dropout,
        text_dim=int(getattr(records[0].src, "text_x", torch.zeros(1, config.model.text_embedding_dim)).shape[-1]),
        vision_dim=int(getattr(records[0].src, "vision_x", torch.zeros(1, config.model.vision_embedding_dim)).shape[-1]),
        edge_dim=int(getattr(records[0].src, "edge_attr", torch.zeros(0, 5)).shape[-1]) if getattr(records[0].src, "edge_attr", None) is not None else 5,
        max_match_nodes=config.model.ssde_max_match_nodes,
        max_temporal_nodes=config.model.ssde_max_temporal_nodes,
        attention_heads=config.model.ssde_attention_heads,
        use_visual=args.ssde_ablation != "no_visual",
        use_dtw=args.ssde_ablation != "no_dtw",
        use_cross_match=args.ssde_ablation != "no_cross_match",
        use_raw_shortcut=args.ssde_ablation != "no_raw_shortcut",
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.train.learning_rate)

    best_state = None
    best_threshold = 0.5
    best_val_score = -1.0
    for epoch in range(num_epochs):
        train_loss, _, _ = _run_epoch(model, train_loader, optimizer, device, args.loss, feature_mask=args.feature_mask)
        val_loss, val_scores, val_labels = _run_epoch(model, val_loader, None, device, args.loss, feature_mask=args.feature_mask)
        val_threshold = _select_threshold(val_scores, val_labels)
        metrics = _compute_metrics(val_scores, val_labels, threshold=val_threshold)
        val_selection_score = metrics["balanced_accuracy"] if not np.isnan(metrics["balanced_accuracy"]) else -1.0
        if val_selection_score > best_val_score:
            best_val_score = val_selection_score
            best_threshold = val_threshold
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        print(
            f"Epoch {epoch + 1}/{num_epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_f1={_format_metric(metrics['f1'])} | "
            f"val_auc={_format_metric(metrics['roc_auc'])} | "
            f"val_ap={_format_metric(metrics['average_precision'])} | "
            f"val_bal_acc={_format_metric(metrics['balanced_accuracy'])} | "
            f"val_tnr={_format_metric(metrics['specificity'])} | "
            f"threshold={_format_metric(metrics['threshold'])}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)
    _, test_scores, test_labels = _run_epoch(model, test_loader, None, device, args.loss, feature_mask=args.feature_mask)
    test_metrics = _compute_metrics(test_scores, test_labels, threshold=best_threshold)
    print(
        "Test metrics: "
        f"precision={_format_metric(test_metrics['precision'])}, "
        f"recall={_format_metric(test_metrics['recall'])}, "
        f"f1={_format_metric(test_metrics['f1'])}, "
        f"auc={_format_metric(test_metrics['roc_auc'])}, "
        f"ap={_format_metric(test_metrics['average_precision'])}, "
        f"balanced_accuracy={_format_metric(test_metrics['balanced_accuracy'])}, "
        f"specificity={_format_metric(test_metrics['specificity'])}, "
        f"threshold={_format_metric(best_threshold)}, "
        f"confusion={{'tp': {test_metrics['tp']}, 'tn': {test_metrics['tn']}, 'fp': {test_metrics['fp']}, 'fn': {test_metrics['fn']}}}"
    )
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "graphs_dir": str(graphs_dir),
            "split_file": args.split_file,
            "loss": args.loss,
            "epochs": num_epochs,
            "exclude_synthetic_benign": bool(args.exclude_synthetic_benign),
            "feature_mask": args.feature_mask,
            "labels": dict(label_counts),
            "split_sizes": {
                "train": len(train_idx),
                "val": len(val_idx),
                "test": len(test_idx),
            },
            "best_val_balanced_accuracy": float(best_val_score),
            "best_threshold": float(best_threshold),
            "test": test_metrics,
            "model": {
                "name": "ssde_gmn_dtw_visual_alignment",
                "input_dim": int(records[0].src.num_node_features),
                "text_dim": int(getattr(records[0].src, "text_x", torch.zeros(1, config.model.text_embedding_dim)).shape[-1]),
                "vision_dim": int(getattr(records[0].src, "vision_x", torch.zeros(1, config.model.vision_embedding_dim)).shape[-1]),
                "hidden_dim": int(config.model.hidden_dim),
                "gnn_layers": int(config.model.gnn_layers),
                "max_match_nodes": int(config.model.ssde_max_match_nodes),
                "max_temporal_nodes": int(config.model.ssde_max_temporal_nodes),
                "attention_heads": int(config.model.ssde_attention_heads),
                "text_encoder": str(config.model.text_encoder),
                "vision_encoder": str(config.model.vision_encoder),
                "encoder_mode": str(config.model.encoder_mode),
                "ssde_ablation": args.ssde_ablation,
                "feature_mask": args.feature_mask,
            },
        }
        output_path.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")
        print(f"Wrote metrics report to {output_path}.")
    output_model = args.output_model
    if output_model is None and args.output_json:
        output_model = str(Path(args.output_json).with_suffix(".pt"))
    if output_model:
        model_path = Path(output_model)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "threshold": float(best_threshold),
                "config": {
                    "input_dim": int(records[0].src.num_node_features),
                    "text_dim": int(getattr(records[0].src, "text_x", torch.zeros(1, config.model.text_embedding_dim)).shape[-1]),
                    "vision_dim": int(getattr(records[0].src, "vision_x", torch.zeros(1, config.model.vision_embedding_dim)).shape[-1]),
                    "hidden_dim": int(config.model.hidden_dim),
                    "gnn_layers": int(config.model.gnn_layers),
                    "dropout": float(config.model.dropout),
                    "max_match_nodes": int(config.model.ssde_max_match_nodes),
                    "max_temporal_nodes": int(config.model.ssde_max_temporal_nodes),
                    "attention_heads": int(config.model.ssde_attention_heads),
                    "use_visual": args.ssde_ablation != "no_visual",
                    "use_dtw": args.ssde_ablation != "no_dtw",
                    "use_cross_match": args.ssde_ablation != "no_cross_match",
                    "use_raw_shortcut": args.ssde_ablation != "no_raw_shortcut",
                    "feature_mask": args.feature_mask,
                },
            },
            model_path,
        )
        print(f"Wrote SSDE checkpoint to {model_path}.")
    if args.output_predictions_jsonl:
        prediction_path = Path(args.output_predictions_jsonl)
        prediction_path.parent.mkdir(parents=True, exist_ok=True)
        split_payload = {
            "train": (train_idx, DataLoader(train_dataset, batch_size=config.train.batch_size, shuffle=False, collate_fn=_collate)),
            "val": (val_idx, DataLoader(val_dataset, batch_size=config.train.batch_size, shuffle=False, collate_fn=_collate)),
            "test": (test_idx, DataLoader(test_dataset, batch_size=config.train.batch_size, shuffle=False, collate_fn=_collate)),
        }
        with prediction_path.open("w", encoding="utf-8") as handle:
            for split_name, (indices, loader) in split_payload.items():
                _, split_scores, split_labels = _run_epoch(
                    model,
                    loader,
                    None,
                    device,
                    args.loss,
                    feature_mask=args.feature_mask,
                )
                for idx, score, label in zip(indices, split_scores, split_labels):
                    record = records[idx]
                    probability = float(torch.sigmoid(torch.tensor(float(score))).item())
                    payload = {
                        "split": split_name,
                        "index": int(idx),
                        "score": float(score),
                        "probability": probability,
                        "threshold": float(best_threshold),
                        "prediction": int(probability >= best_threshold),
                        "label": int(label),
                        "task_id": record.task_id,
                        "platform": record.platform,
                        "mr_type": record.mr_type,
                        "synthetic_anomaly": bool(record.synthetic_anomaly),
                        "synthetic_benign": bool(record.synthetic_benign),
                        "anomaly_type": record.anomaly_type,
                        "anomaly_family": record.anomaly_family,
                        "path": record.path,
                    }
                    handle.write(json.dumps(payload, ensure_ascii=True) + "\n")
        print(f"Wrote prediction records to {prediction_path}.")


if __name__ == "__main__":
    main()
