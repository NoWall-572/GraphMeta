"""Core schemas for traces and metamorphic groups."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class TraceMessage:
    role: str
    content: str
    timestamp: float


@dataclass
class TraceAction:
    tool: str
    args: Dict[str, Any]
    timestamp: float


@dataclass
class TraceState:
    state_id: str
    timestamp: float
    stdout: Optional[str] = None
    screenshot_path: Optional[str] = None
    dom_path: Optional[str] = None


@dataclass
class Trace:
    trace_id: str
    platform: str
    task_id: str
    messages: List[TraceMessage] = field(default_factory=list)
    actions: List[TraceAction] = field(default_factory=list)
    states: List[TraceState] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MetamorphicGroup:
    group_id: str
    trace_src: Trace
    trace_fol: Trace
    label: int
    mr_type: str
    metadata: Dict[str, Any] = field(default_factory=dict)
