"""Import a ChatDev SDK Warehouse run into GraphMeta JSONL traces."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graphmeta.io.chatdev_warehouse import find_latest_chatdev_warehouse, trace_from_chatdev_warehouse
from graphmeta.io.trace_io import append_trace_jsonl, write_traces_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warehouse-dir", type=str, default=None)
    parser.add_argument("--warehouse-root", type=str, default="data/runs/chatdev_warehouse")
    parser.add_argument("--output", type=str, default="data/traces/chatdev/chatdev_traces.jsonl")
    parser.add_argument("--task-id", type=str, required=True)
    parser.add_argument("--mr-type", type=str, default="mr0_identity")
    parser.add_argument("--mr-task-id", type=str, default=None)
    parser.add_argument("--trace-id", type=str, default=None)
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--max-text-chars", type=int, default=12000)
    parser.add_argument("--max-state-chars", type=int, default=6000)
    args = parser.parse_args()

    run_dir = Path(args.warehouse_dir) if args.warehouse_dir else find_latest_chatdev_warehouse(args.warehouse_root)
    if run_dir is None:
        raise RuntimeError(f"No ChatDev Warehouse run found under {args.warehouse_root}.")

    trace = trace_from_chatdev_warehouse(
        run_dir,
        task_id=args.task_id,
        mr_type=args.mr_type,
        mr_task_id=args.mr_task_id,
        trace_id=args.trace_id,
        max_text_chars=args.max_text_chars,
        max_state_chars=args.max_state_chars,
    )

    out_path = Path(args.output)
    if args.append:
        append_trace_jsonl(out_path, trace)
    else:
        write_traces_jsonl(out_path, [trace])

    print(
        f"Wrote ChatDev Warehouse trace {trace.trace_id} to {out_path} "
        f"({len(trace.messages)} messages, {len(trace.actions)} actions, {len(trace.states)} states)."
    )


if __name__ == "__main__":
    main()
