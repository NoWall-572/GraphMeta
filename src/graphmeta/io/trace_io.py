"""Trace IO helpers (JSONL)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Iterator

from ..schema import Trace


def write_traces_jsonl(path: str | Path, traces: Iterable[Trace]) -> None:
    """Write traces to JSONL."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for trace in traces:
            payload = asdict(trace)
            handle.write(json.dumps(payload, ensure_ascii=True) + "\n")


def append_trace_jsonl(path: str | Path, trace: Trace) -> None:
    """Append a single trace to JSONL."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(trace)
    with out_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=True) + "\n")


def iter_traces_jsonl(path: str | Path) -> Iterator[dict]:
    """Iterate raw trace payloads from JSONL."""
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)
