"""SSDE: Semantic-Structural Difference Encoder for GraphMeta.

This implementation follows the paper design more closely than the initial
dual-GCN skeleton:

1. Independent structural/text/visual node projections.
2. Interaction-gated multimodal fusion.
3. Edge-conditioned graph message passing.
4. Cross-graph attention matching between source/follow-up traces.
5. Temporal DTW and visual-state alignment features.
6. Attention pooling that can be exported as a localization heatmap.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Tuple

import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class SSDEOutput:
    score: torch.Tensor
    embedding_src: torch.Tensor
    embedding_fol: torch.Tensor
    pair_features: torch.Tensor | None = None
    src_attention: torch.Tensor | None = None
    fol_attention: torch.Tensor | None = None
    pair_scalars: torch.Tensor | None = None
    local_features: torch.Tensor | None = None


@dataclass
class _GraphInputs:
    x: torch.Tensor
    edge_index: torch.Tensor
    batch: torch.Tensor
    edge_attr: torch.Tensor
    node_type: torch.Tensor
    node_time: torch.Tensor
    text_x: torch.Tensor
    vision_x: torch.Tensor
    visual_mask: torch.Tensor
    pixel_schema: bool = False


class EdgeGatedConv(nn.Module):
    """A lightweight edge-conditioned convolution.

    It avoids the very large edge networks used by NNConv while still letting
    edge type/time attributes gate messages.
    """

    def __init__(self, hidden_dim: int, edge_dim: int, dropout: float) -> None:
        super().__init__()
        self.edge_dim = edge_dim
        self.self_proj = nn.Linear(hidden_dim, hidden_dim)
        self.msg_proj = nn.Linear(hidden_dim, hidden_dim)
        self.edge_gate = nn.Sequential(
            nn.Linear(edge_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() == 0:
            return self.norm(x + self.dropout(F.relu(self.self_proj(x))))
        if edge_attr.numel() == 0 or edge_attr.shape[0] != edge_index.shape[1]:
            edge_attr = x.new_zeros((edge_index.shape[1], self.edge_dim))
        src, dst = edge_index
        gate = self.edge_gate(edge_attr.float())
        messages = self.msg_proj(x[src]) * gate
        aggregated = torch.zeros_like(x)
        aggregated.index_add_(0, dst, messages)
        degree = torch.zeros((x.shape[0], 1), dtype=x.dtype, device=x.device)
        degree.index_add_(0, dst, torch.ones((dst.numel(), 1), dtype=x.dtype, device=x.device))
        aggregated = aggregated / degree.clamp_min(1.0)
        updated = self.self_proj(x) + aggregated
        return self.norm(x + self.dropout(F.relu(updated)))


class AttentionPool(nn.Module):
    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = int(batch.max().item()) + 1 if batch.numel() else 1
        pooled = []
        weights = torch.zeros((x.shape[0],), dtype=x.dtype, device=x.device)
        raw_scores = self.scorer(x).squeeze(-1)
        for graph_idx in range(batch_size):
            mask = batch == graph_idx
            if not bool(mask.any()):
                pooled.append(x.new_zeros((x.shape[1],)))
                continue
            graph_scores = raw_scores[mask]
            graph_weights = torch.softmax(graph_scores, dim=0)
            weights[mask] = graph_weights
            pooled.append((x[mask] * graph_weights.unsqueeze(-1)).sum(dim=0))
        return torch.stack(pooled, dim=0), weights


class SSDE(nn.Module):
    """Hierarchical multimodal graph matching network."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        gnn_layers: int,
        dropout: float,
        *,
        text_dim: int = 128,
        vision_dim: int = 128,
        edge_dim: int = 5,
        max_match_nodes: int = 96,
        max_temporal_nodes: int = 48,
        attention_heads: int = 4,
        use_visual: bool = True,
        use_dtw: bool = True,
        use_cross_match: bool = True,
        use_raw_shortcut: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.edge_dim = edge_dim
        self.max_match_nodes = max(8, int(max_match_nodes))
        self.max_temporal_nodes = max(8, int(max_temporal_nodes))
        self.use_visual = bool(use_visual)
        self.use_dtw = bool(use_dtw)
        self.use_cross_match = bool(use_cross_match)
        self.use_raw_shortcut = bool(use_raw_shortcut)

        self.structure_proj = nn.Linear(input_dim, hidden_dim)
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.vision_proj = nn.Linear(vision_dim, hidden_dim)
        self.type_embedding = nn.Embedding(3, hidden_dim)
        self.modality_gate = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 3),
        )
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

        self.edge_convs = nn.ModuleList(
            EdgeGatedConv(hidden_dim=hidden_dim, edge_dim=edge_dim, dropout=dropout)
            for _ in range(max(1, int(gnn_layers)))
        )

        self.cross_attn_src_to_fol = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=max(1, int(attention_heads)),
            dropout=dropout,
            batch_first=True,
        )
        self.cross_attn_fol_to_src = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=max(1, int(attention_heads)),
            dropout=dropout,
            batch_first=True,
        )
        self.match_update = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.match_norm = nn.LayerNorm(hidden_dim)
        self.pool = AttentionPool(hidden_dim)
        self.raw_pair_proj = nn.Sequential(
            nn.Linear(input_dim * 12, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )

        pair_dim = hidden_dim * 5 + 8
        self.scorer = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def _unpack(self, graph: Tuple[Any, ...]) -> _GraphInputs:
        x, edge_index, batch = graph[:3]
        edge_attr = graph[3] if len(graph) > 3 and graph[3] is not None else x.new_zeros((edge_index.shape[1], self.edge_dim))
        node_type = graph[4] if len(graph) > 4 and graph[4] is not None else x.new_zeros((x.shape[0],), dtype=torch.long)
        node_time = graph[5] if len(graph) > 5 and graph[5] is not None else x.new_zeros((x.shape[0],))
        text_x = graph[6] if len(graph) > 6 and graph[6] is not None else x.new_zeros((x.shape[0], self.text_proj.in_features))
        vision_x = graph[7] if len(graph) > 7 and graph[7] is not None else x.new_zeros((x.shape[0], self.vision_proj.in_features))
        visual_mask = graph[8] if len(graph) > 8 and graph[8] is not None else x.new_zeros((x.shape[0],))
        if edge_attr.numel() == 0:
            edge_attr = x.new_zeros((edge_index.shape[1], self.edge_dim))
        if edge_attr.shape[-1] != self.edge_dim:
            padded = x.new_zeros((edge_attr.shape[0], self.edge_dim))
            width = min(self.edge_dim, edge_attr.shape[-1])
            padded[:, :width] = edge_attr[:, :width]
            edge_attr = padded
        return _GraphInputs(
            x=x.float(),
            edge_index=edge_index.long(),
            batch=batch.long(),
            edge_attr=edge_attr.float(),
            node_type=node_type.long().clamp(min=0, max=2),
            node_time=node_time.float(),
            text_x=text_x.float(),
            vision_x=vision_x.float(),
            visual_mask=visual_mask.float(),
            pixel_schema=len(graph) > 9 and bool(graph[9]),
        )

    def _fuse_modalities(self, graph: _GraphInputs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        structural = self.structure_proj(graph.x)
        text = self.text_proj(graph.text_x)
        valid = (graph.visual_mask > 0.5).view(-1, 1) & self.use_visual
        vision_input = torch.where(valid, graph.vision_x, torch.zeros_like(graph.vision_x))
        vision = self.vision_proj(vision_input)
        if graph.pixel_schema:
            vision = torch.where(valid, vision, torch.zeros_like(vision))
        type_vec = self.type_embedding(graph.node_type)
        logits = self.modality_gate(torch.cat([structural, text, vision, type_vec], dim=-1))
        if graph.pixel_schema:
            logits = torch.cat((logits[:, :2], logits[:, 2:].masked_fill(~valid, -torch.inf)), dim=-1)
        gates = torch.softmax(logits, dim=-1)
        fused = (
            gates[:, 0:1] * structural
            + gates[:, 1:2] * text
            + gates[:, 2:3] * vision
            + type_vec
        )
        return self.input_norm(fused), text, vision

    def encode_nodes(self, graph: _GraphInputs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, text, vision = self._fuse_modalities(graph)
        h = self.dropout(F.relu(h))
        for conv in self.edge_convs:
            h = conv(h, graph.edge_index, graph.edge_attr)
        return h, text, vision

    def _sample(self, values: torch.Tensor, max_nodes: int) -> torch.Tensor:
        if values.shape[0] <= max_nodes:
            return values
        positions = torch.linspace(0, values.shape[0] - 1, max_nodes, device=values.device).round().long()
        return values[positions.unique()]

    def _raw_pool(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        batch_size = int(batch.max().item()) + 1 if batch.numel() else 1
        pooled = []
        for graph_idx in range(batch_size):
            mask = batch == graph_idx
            if not bool(mask.any()):
                pooled.append(x.new_zeros((x.shape[1] * 3,)))
                continue
            graph_x = x[mask]
            # A singleton has zero within-graph spread. Keep the trained sample SD for every larger graph.
            spread = graph_x.std(dim=0) if graph_x.shape[0] > 1 else torch.zeros_like(graph_x[0])
            pooled.append(torch.cat([graph_x.mean(dim=0), spread, graph_x.max(dim=0).values], dim=0))
        return torch.stack(pooled, dim=0)

    def _cross_match(
        self,
        src_h: torch.Tensor,
        fol_h: torch.Tensor,
        src_batch: torch.Tensor,
        fol_batch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = max(
            int(src_batch.max().item()) + 1 if src_batch.numel() else 1,
            int(fol_batch.max().item()) + 1 if fol_batch.numel() else 1,
        )
        matched_src = torch.zeros_like(src_h)
        matched_fol = torch.zeros_like(fol_h)
        stats = []
        for graph_idx in range(batch_size):
            src_mask = src_batch == graph_idx
            fol_mask = fol_batch == graph_idx
            if not bool(src_mask.any()) or not bool(fol_mask.any()):
                stats.append(src_h.new_zeros((2,)))
                continue
            src_nodes = src_h[src_mask]
            fol_nodes = fol_h[fol_mask]
            fol_context = self._sample(fol_nodes, self.max_match_nodes).unsqueeze(0)
            src_context = self._sample(src_nodes, self.max_match_nodes).unsqueeze(0)
            src_matched, _ = self.cross_attn_src_to_fol(src_nodes.unsqueeze(0), fol_context, fol_context)
            fol_matched, _ = self.cross_attn_fol_to_src(fol_nodes.unsqueeze(0), src_context, src_context)
            matched_src[src_mask] = src_matched.squeeze(0)
            matched_fol[fol_mask] = fol_matched.squeeze(0)
            residual = torch.cat(
                [
                    torch.linalg.vector_norm(src_nodes - src_matched.squeeze(0), dim=-1),
                    torch.linalg.vector_norm(fol_nodes - fol_matched.squeeze(0), dim=-1),
                ]
            )
            stats.append(torch.stack([residual.mean(), residual.max()]))
        src_update = self.match_update(torch.cat([src_h, src_h - matched_src, src_h * matched_src], dim=-1))
        fol_update = self.match_update(torch.cat([fol_h, fol_h - matched_fol, fol_h * matched_fol], dim=-1))
        return (
            self.match_norm(src_h + src_update),
            self.match_norm(fol_h + fol_update),
            torch.stack(stats, dim=0),
        )

    def _temporal_dtw(self, src_nodes: torch.Tensor, fol_nodes: torch.Tensor) -> torch.Tensor:
        """Compute a bounded DTW distance over sampled node sequences."""
        src_seq = self._sample(src_nodes.detach(), self.max_temporal_nodes)
        fol_seq = self._sample(fol_nodes.detach(), self.max_temporal_nodes)
        if src_seq.numel() == 0 or fol_seq.numel() == 0:
            return src_nodes.new_tensor(0.0)
        src_seq = F.normalize(src_seq, dim=-1)
        fol_seq = F.normalize(fol_seq, dim=-1)
        costs = 1.0 - torch.mm(src_seq, fol_seq.t()).clamp(-1.0, 1.0)
        n, m = costs.shape
        dp = costs.new_full((n + 1, m + 1), float("inf"))
        dp[0, 0] = 0.0
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                dp[i, j] = costs[i - 1, j - 1] + torch.min(torch.stack([dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1]]))
        return dp[n, m] / max(float(n + m), 1.0)

    def _visual_alignment(
        self,
        src_vision: torch.Tensor,
        fol_vision: torch.Tensor,
        src_graph: _GraphInputs,
        fol_graph: _GraphInputs,
        graph_idx: int,
    ) -> torch.Tensor:
        if not self.use_visual:
            return torch.stack([src_vision.new_tensor(0.0), src_vision.new_tensor(0.0)])
        src_graph_mask = src_graph.batch == graph_idx
        fol_graph_mask = fol_graph.batch == graph_idx
        src_mask = src_graph_mask & (src_graph.visual_mask > 0.5)
        fol_mask = fol_graph_mask & (fol_graph.visual_mask > 0.5)
        src_support = (
            src_mask.float().sum() / src_graph_mask.float().sum().clamp_min(1.0)
            if bool(src_graph_mask.any())
            else src_vision.new_tensor(0.0)
        )
        fol_support = (
            fol_mask.float().sum() / fol_graph_mask.float().sum().clamp_min(1.0)
            if bool(fol_graph_mask.any())
            else src_vision.new_tensor(0.0)
        )
        if not bool(src_mask.any()) or not bool(fol_mask.any()):
            return torch.stack([src_vision.new_tensor(0.0), torch.abs(src_support - fol_support)])
        src_mean = F.normalize(src_vision[src_mask].mean(dim=0), dim=0)
        fol_mean = F.normalize(fol_vision[fol_mask].mean(dim=0), dim=0)
        visual_distance = 1.0 - torch.dot(src_mean, fol_mean).clamp(-1.0, 1.0)
        return torch.stack([visual_distance, torch.abs(src_support - fol_support)])

    def _pair_scalars(
        self,
        src_h: torch.Tensor,
        fol_h: torch.Tensor,
        src_vision: torch.Tensor,
        fol_vision: torch.Tensor,
        src_graph: _GraphInputs,
        fol_graph: _GraphInputs,
        match_stats: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = match_stats.shape[0]
        rows = []
        for graph_idx in range(batch_size):
            src_mask = src_graph.batch == graph_idx
            fol_mask = fol_graph.batch == graph_idx
            src_nodes = src_h[src_mask]
            fol_nodes = fol_h[fol_mask]
            dtw = self._temporal_dtw(src_nodes, fol_nodes) if self.use_dtw else src_h.new_tensor(0.0)
            src_len = src_nodes.shape[0]
            fol_len = fol_nodes.shape[0]
            length_ratio = abs(math.log((src_len + 1.0) / (fol_len + 1.0)))
            src_time = src_graph.node_time[src_mask].mean() if src_len else src_h.new_tensor(0.0)
            fol_time = fol_graph.node_time[fol_mask].mean() if fol_len else src_h.new_tensor(0.0)
            visual = self._visual_alignment(src_vision, fol_vision, src_graph, fol_graph, graph_idx)
            rows.append(
                torch.cat(
                    [
                        match_stats[graph_idx],
                        dtw.view(1),
                        src_h.new_tensor([length_ratio]),
                        torch.abs(src_time - fol_time).view(1),
                        visual,
                        src_h.new_tensor([float(src_len == 0 or fol_len == 0)]),
                    ]
                )
            )
        return torch.stack(rows, dim=0)

    def forward(
        self,
        src: Tuple[Any, ...],
        fol: Tuple[Any, ...],
    ) -> SSDEOutput:
        src_graph = self._unpack(src)
        fol_graph = self._unpack(fol)
        src_h, _, src_vision = self.encode_nodes(src_graph)
        fol_h, _, fol_vision = self.encode_nodes(fol_graph)
        if not self.use_cross_match:
            batch_size = max(
                int(src_graph.batch.max().item()) + 1 if src_graph.batch.numel() else 1,
                int(fol_graph.batch.max().item()) + 1 if fol_graph.batch.numel() else 1,
            )
            match_stats = src_h.new_zeros((batch_size, 2))
        else:
            src_h, fol_h, match_stats = self._cross_match(src_h, fol_h, src_graph.batch, fol_graph.batch)
        emb_src, src_attention = self.pool(src_h, src_graph.batch)
        emb_fol, fol_attention = self.pool(fol_h, fol_graph.batch)
        pair_scalars = self._pair_scalars(src_h, fol_h, src_vision, fol_vision, src_graph, fol_graph, match_stats)
        raw_src = self._raw_pool(src_graph.x, src_graph.batch)
        raw_fol = self._raw_pool(fol_graph.x, fol_graph.batch)
        raw_pair = self.raw_pair_proj(torch.cat([raw_src, raw_fol, torch.abs(raw_src - raw_fol), raw_fol - raw_src], dim=-1))
        if not self.use_raw_shortcut:
            raw_pair = torch.zeros_like(raw_pair)
        pair_features = torch.cat(
            [emb_src, emb_fol, torch.abs(emb_src - emb_fol), emb_src * emb_fol, raw_pair, pair_scalars],
            dim=-1,
        )
        score = self.scorer(pair_features).squeeze(-1)
        return SSDEOutput(
            score=score,
            embedding_src=emb_src,
            embedding_fol=emb_fol,
            pair_features=pair_features,
            pair_scalars=pair_scalars,
            src_attention=src_attention,
            fol_attention=fol_attention,
        )

    @torch.no_grad()
    def temporal_heatmap(self, src: Tuple[Any, ...], fol: Tuple[Any, ...]) -> list[dict[str, Any]]:
        """Return per-pair node attention and temporal DTW summaries."""
        output = self.forward(src, fol)
        src_graph = self._unpack(src)
        fol_graph = self._unpack(fol)
        batch_size = output.embedding_src.shape[0]
        rows = []
        for graph_idx in range(batch_size):
            src_mask = src_graph.batch == graph_idx
            fol_mask = fol_graph.batch == graph_idx
            rows.append(
                {
                    "pair_index": graph_idx,
                    "src_attention": output.src_attention[src_mask].detach().cpu().tolist() if output.src_attention is not None else [],
                    "fol_attention": output.fol_attention[fol_mask].detach().cpu().tolist() if output.fol_attention is not None else [],
                    "src_time": src_graph.node_time[src_mask].detach().cpu().tolist(),
                    "fol_time": fol_graph.node_time[fol_mask].detach().cpu().tolist(),
                    "score": float(output.score[graph_idx].detach().cpu()),
                    # Keep the historical key for the eight comparison scalars.
                    # Extensions can append features to the classifier input.
                    "pair_features": output.pair_scalars[graph_idx].detach().cpu().tolist()
                    if output.pair_scalars is not None else [],
                    "local_features": output.local_features[graph_idx].detach().cpu().tolist()
                    if output.local_features is not None else [],
                }
            )
        return rows
