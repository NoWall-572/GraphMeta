"""Download/normalize Who&When Bench for GraphMeta attribution evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


CONFIGS = {
    "Algorithm-Generated": "Algorithm-Generated",
    "Hand-Crafted": "Hand-Crafted",
}


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if hasattr(value, "tolist"):
        return _jsonable(value.tolist())
    return value


def _row_id(row: Dict[str, Any], fallback_index: int) -> str:
    for key in ["question_ID", "question_id", "id", "idx"]:
        value = row.get(key)
        if value not in {None, ""}:
            return str(value)
    return str(fallback_index)


def _write_rows(rows: Iterable[Dict[str, Any]], output_dir: Path) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for idx, row in enumerate(rows, start=1):
        payload = _jsonable(dict(row))
        file_id = _row_id(payload, idx)
        path = output_dir / f"{file_id}.json"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        count += 1
    return count


def _download_with_datasets(config_name: str) -> List[Dict[str, Any]]:
    from datasets import load_dataset

    dataset = load_dataset("Kevin355/Who_and_When", config_name)
    split_name = "train" if "train" in dataset else next(iter(dataset.keys()))
    return [dict(item) for item in dataset[split_name]]


def _download_with_pandas(config_name: str) -> List[Dict[str, Any]]:
    import pandas as pd

    url = f"https://huggingface.co/datasets/Kevin355/Who_and_When/resolve/main/{config_name}.parquet"
    frame = pd.read_parquet(url)
    return frame.to_dict(orient="records")


def _load_local_parquet(path: Path) -> List[Dict[str, Any]]:
    import pandas as pd

    frame = pd.read_parquet(path)
    return frame.to_dict(orient="records")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=str, default="data/external/whowhen")
    parser.add_argument(
        "--configs",
        type=str,
        default="Algorithm-Generated,Hand-Crafted",
        help="Comma-separated configs: Algorithm-Generated,Hand-Crafted.",
    )
    parser.add_argument(
        "--local-parquet-root",
        type=str,
        default="",
        help="Optional directory containing Algorithm-Generated.parquet and/or Hand-Crafted.parquet.",
    )
    args = parser.parse_args()

    output_root = Path(args.output_root)
    local_root = Path(args.local_parquet_root) if args.local_parquet_root else None
    requested = [item.strip() for item in args.configs.split(",") if item.strip()]

    summary = {}
    for config_name in requested:
        if config_name not in CONFIGS:
            raise ValueError(f"Unknown config: {config_name}. Expected one of {sorted(CONFIGS)}")
        rows: List[Dict[str, Any]]
        parquet_path = local_root / f"{config_name}.parquet" if local_root else None
        if parquet_path and parquet_path.exists():
            rows = _load_local_parquet(parquet_path)
            source = str(parquet_path)
        else:
            try:
                rows = _download_with_datasets(config_name)
                source = "datasets:Kevin355/Who_and_When"
            except Exception as first_error:
                try:
                    rows = _download_with_pandas(config_name)
                    source = "pandas:huggingface_parquet"
                except Exception as second_error:
                    raise RuntimeError(
                        f"Could not load Who&When config {config_name}. "
                        f"datasets error={first_error}; pandas error={second_error}"
                    ) from second_error

        count = _write_rows(rows, output_root / config_name)
        summary[config_name] = {"count": count, "source": source}
        print(f"Wrote {count} {config_name} records to {output_root / config_name}.")

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "prepare_summary.json").write_text(json.dumps(summary, ensure_ascii=True, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
