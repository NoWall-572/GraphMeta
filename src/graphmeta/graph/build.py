"""Graph construction for interaction traces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import torch
from torch_geometric.data import Data

from ..encoders.multimodal import MultimodalNodeEncoder, NodeEncoderConfig
from ..schema import Trace
from .features import FEATURE_SCHEMA_ID, NODE_FEATURE_DIM, build_node_feature


@dataclass
class GraphPair:
    src: Data
    fol: Data
    label: int
    mr_type: str


_DEFAULT_ENCODER: MultimodalNodeEncoder | None = None


def _fallback_encoder() -> MultimodalNodeEncoder:
    global _DEFAULT_ENCODER
    if _DEFAULT_ENCODER is None:
        _DEFAULT_ENCODER = MultimodalNodeEncoder(NodeEncoderConfig(mode="fallback"))
    return _DEFAULT_ENCODER


def build_graph(trace: Trace, node_encoder: MultimodalNodeEncoder | None = None) -> Data:
    """Build a PyG graph from a Trace with typed nodes and edges."""
    encoder = node_encoder or _fallback_encoder()
    events: List[Tuple[str, float, Dict[str, Any]]] = []

    for message in trace.messages:
        events.append(
            (
                "message",
                message.timestamp,
                {"role": message.role, "content": message.content},
            )
        )
    for action in trace.actions:
        events.append(
            (
                "action",
                action.timestamp,
                {"tool": action.tool, "args": action.args},
            )
        )
    for state in trace.states:
        events.append(
            (
                "state",
                state.timestamp,
                {
                    "state_id": state.state_id,
                    "stdout": state.stdout or "",
                    "screenshot_path": state.screenshot_path or "",
                    "dom_path": state.dom_path or "",
                },
            )
        )

    if not events:
        x = torch.zeros((1, NODE_FEATURE_DIM), dtype=torch.float)
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 5), dtype=torch.float)
        node_type = torch.zeros((1,), dtype=torch.long)
        text_x = torch.zeros((1, encoder.text_dim), dtype=torch.float)
        vision_x = torch.zeros((1, encoder.vision_dim), dtype=torch.float)
        return Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            node_type=node_type,
            node_time=torch.zeros((1,), dtype=torch.float),
            text_x=text_x,
            vision_x=vision_x,
            text_mask=torch.zeros((1,), dtype=torch.float),
            pixel_schema=torch.tensor([not encoder.config.legacy_state_hash]),
            visual_mask=torch.zeros((1,), dtype=torch.float),
            feature_schema_id=torch.tensor([FEATURE_SCHEMA_ID], dtype=torch.long),
            text_embedding_dim=torch.tensor([encoder.text_dim], dtype=torch.long),
            vision_embedding_dim=torch.tensor([encoder.vision_dim], dtype=torch.long),
        )

    events.sort(key=lambda item: item[1])

    node_features: List[List[float]] = []
    node_types: List[int] = []
    node_times: List[float] = []
    text_features: List[torch.Tensor] = []
    vision_features: List[torch.Tensor] = []
    text_masks: List[float] = []
    visual_masks: List[float] = []
    timestamps = [event[1] for event in events]
    min_ts = min(timestamps)
    max_ts = max(timestamps)
    ts_range = max(max_ts - min_ts, 1e-6)

    for idx, (kind, ts, payload) in enumerate(events):
        if kind == "message":
            type_id = 0
        elif kind == "action":
            type_id = 1
        else:
            type_id = 2

        previous_ts = events[idx - 1][1] if idx > 0 else None
        next_ts = events[idx + 1][1] if idx < len(events) - 1 else None
        node_features.append(
            build_node_feature(
                kind=kind,
                timestamp=ts,
                previous_timestamp=previous_ts,
                next_timestamp=next_ts,
                min_timestamp=min_ts,
                time_range=ts_range,
                index=idx,
                event_count=len(events),
                payload=payload if encoder.config.legacy_state_hash else encoder.text_payload(payload),
            )
        )
        node_types.append(type_id)
        node_times.append(max(0.0, min(1.0, (ts - min_ts) / max(ts_range, 1e-6))))
        text_embedding, vision_embedding, has_text, has_vision = encoder.encode_event(kind, payload)
        text_features.append(text_embedding)
        vision_features.append(vision_embedding)
        text_masks.append(has_text)
        visual_masks.append(has_vision)

    edges: List[Tuple[int, int]] = []
    edge_attrs: List[List[float]] = []

    def add_edge(src: int, dst: int, edge_type: int) -> None:
        delta = abs(events[dst][1] - events[src][1]) / ts_range
        edges.append((src, dst))
        edge_attrs.append(
            [
                float(edge_type == 0),
                float(edge_type == 1),
                float(edge_type == 2),
                max(0.0, min(1.0, delta)),
                float(events[dst][1] < events[src][1]),
            ]
        )

    for idx in range(len(events) - 1):
        add_edge(idx, idx + 1, 0)

    last_action_idx = None
    for idx, (kind, _, _) in enumerate(events):
        if kind == "action":
            last_action_idx = idx
        if kind == "state" and last_action_idx is not None:
            add_edge(last_action_idx, idx, 1)
            add_edge(idx, last_action_idx, 2)
            last_action_idx = None

    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 5), dtype=torch.float)
    x = torch.tensor(node_features, dtype=torch.float)
    node_type = torch.tensor(node_types, dtype=torch.long)
    text_x = torch.stack(text_features).float() if text_features else torch.zeros((len(events), encoder.text_dim), dtype=torch.float)
    vision_x = (
        torch.stack(vision_features).float()
        if vision_features
        else torch.zeros((len(events), encoder.vision_dim), dtype=torch.float)
    )

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        node_type=node_type,
        node_time=torch.tensor(node_times, dtype=torch.float),
        text_x=text_x,
        vision_x=vision_x,
        text_mask=torch.tensor(text_masks, dtype=torch.float),
        pixel_schema=torch.tensor([not encoder.config.legacy_state_hash]),
        visual_mask=torch.tensor(visual_masks, dtype=torch.float),
        feature_schema_id=torch.tensor([FEATURE_SCHEMA_ID], dtype=torch.long),
        text_embedding_dim=torch.tensor([encoder.text_dim], dtype=torch.long),
        vision_embedding_dim=torch.tensor([encoder.vision_dim], dtype=torch.long),
    )


def build_graph_pair(
    trace_src: Trace,
    trace_fol: Trace,
    label: int,
    mr_type: str,
    node_encoder: MultimodalNodeEncoder | None = None,
) -> GraphPair:
    """Build a graph pair for SSDE."""
    return GraphPair(
        src=build_graph(trace_src, node_encoder=node_encoder),
        fol=build_graph(trace_fol, node_encoder=node_encoder),
        label=label,
        mr_type=mr_type,
    )
