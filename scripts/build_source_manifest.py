"""Build source/baseline task manifest from an existing task manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graphmeta.io.datasets import TaskRecord
from graphmeta.mr import generate_source_task


def _task_from_payload(payload: dict) -> TaskRecord:
    return TaskRecord(
        task_id=str(payload.get("task_id", "unknown")),
        platform=str(payload.get("platform", "unknown")),
        prompt=str(payload.get("prompt", "")),
        repo=str(payload.get("repo", "")),
        meta={str(k): str(v) for k, v in (payload.get("meta") or {}).items()},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-manifest", type=str, default="data/output/task_manifest.jsonl")
    parser.add_argument("--output", type=str, default="data/output/source_task_manifest.jsonl")
    args = parser.parse_args()

    task_manifest = Path(args.task_manifest)
    if not task_manifest.exists():
        raise RuntimeError(f"Task manifest not found: {task_manifest}")

    count = 0
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with task_manifest.open("r", encoding="utf-8") as source, out_path.open("w", encoding="utf-8") as out:
        for line in source:
            line = line.strip()
            if not line:
                continue
            task = _task_from_payload(json.loads(line))
            source_task = generate_source_task(task)
            out.write(json.dumps(source_task.__dict__, ensure_ascii=True) + "\n")
            count += 1

    print(f"Wrote {count} source tasks to {out_path}.")


if __name__ == "__main__":
    main()
