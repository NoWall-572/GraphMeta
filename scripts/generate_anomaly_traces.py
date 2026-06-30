"""Generate synthetic anomalous traces for GraphMeta benchmark construction."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graphmeta.benchmark import ANOMALY_TYPES, generate_synthetic_anomalies
from graphmeta.io.trace import normalize_trace_payload
from graphmeta.io.trace_io import iter_traces_jsonl, write_traces_jsonl
from graphmeta.schema import Trace


def _load_traces(traces_dir: Path, output_path: Path) -> List[Trace]:
    traces: List[Trace] = []
    for path in traces_dir.rglob("*.jsonl"):
        if path.resolve() == output_path.resolve():
            continue
        for payload in iter_traces_jsonl(path):
            traces.append(normalize_trace_payload(payload))
    return traces


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces-dir", type=str, default="data/traces")
    parser.add_argument("--output", type=str, default="data/traces/synthetic/anomaly_traces.jsonl")
    parser.add_argument(
        "--types",
        type=str,
        default="all",
        help="Comma-separated anomaly types, or 'all'.",
    )
    parser.add_argument(
        "--limit-per-type",
        type=int,
        default=1,
        help="Number of base traces to mutate per anomaly type. Use 0 for all candidate traces.",
    )
    parser.add_argument(
        "--exclude-sources",
        action="store_true",
        help="Do not mutate source/baseline traces.",
    )
    args = parser.parse_args()

    traces_dir = Path(args.traces_dir)
    output_path = Path(args.output)
    if args.types == "all":
        anomaly_types = ANOMALY_TYPES
    else:
        anomaly_types = [item.strip() for item in args.types.split(",") if item.strip()]

    traces = _load_traces(traces_dir, output_path)
    generated = generate_synthetic_anomalies(
        traces,
        anomaly_types=anomaly_types,
        limit_per_type=args.limit_per_type,
        include_sources=not args.exclude_sources,
    )
    write_traces_jsonl(output_path, generated)

    type_counts = Counter(str(trace.metadata.get("anomaly_type", "unknown")) for trace in generated)
    platform_counts = Counter(trace.platform for trace in generated)
    print(f"Loaded {len(traces)} traces from {traces_dir}.")
    print(f"Wrote {len(generated)} synthetic anomaly traces to {output_path}.")
    print("anomaly_types=" + str(dict(type_counts)))
    print("platforms=" + str(dict(platform_counts)))


if __name__ == "__main__":
    main()
