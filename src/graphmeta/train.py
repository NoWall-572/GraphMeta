"""Training entrypoints for SSDE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data

from .models.ssde import SSDE


@dataclass
class Batch:
    src: Data
    fol: Data
    label: torch.Tensor


def compute_contrastive_loss(score: torch.Tensor, label: torch.Tensor, margin: float = 1.0) -> torch.Tensor:
    """Margin-based contrastive loss."""
    distance = F.softplus(score)
    positive = label * torch.relu(margin - distance)
    negative = (1 - label) * distance
    return (positive + negative).mean()


def train_epoch(model: SSDE, batches: Iterable[Batch], optimizer: torch.optim.Optimizer) -> float:
    """Train for one epoch."""
    model.train()
    losses: List[float] = []
    for batch in batches:
        optimizer.zero_grad()
        src = (batch.src.x, batch.src.edge_index, batch.src.batch)
        fol = (batch.fol.x, batch.fol.edge_index, batch.fol.batch)
        output = model(src, fol)
        loss = compute_contrastive_loss(output.score, batch.label)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return float(sum(losses) / max(len(losses), 1))


def build_model(input_dim: int, hidden_dim: int, gnn_layers: int, dropout: float) -> SSDE:
    """Factory for SSDE model."""
    return SSDE(input_dim=input_dim, hidden_dim=hidden_dim, gnn_layers=gnn_layers, dropout=dropout)
