"""Run module-level SSDE ablations and summarize their metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any


ABLATIONS = ["full", "no_visual", "no_dtw", "no_cross_match", "no_raw_shortcut"]


def _run(cmd: list[str]) -> None:
    print("running=" + " ".join(cmd))
    result = subprocess.run(cmd, text=True)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _metric(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    if value is None:
        return "n/a"
    return str(value)


def _write_summary(rows: list[dict[str, Any]], output_md: Path, output_json: Path) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps({"rows": rows}, ensure_ascii=True, indent=2), encoding="utf-8")
    lines = ["# SSDE Module Ablation", ""]
    lines.append("| Scenario | Ablation | BalAcc | F1 | AUC | AP | Specificity | Confusion |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |")
    for row in rows:
        test = row.get("test", {})
        lines.append(
            f"| `{row.get('scenario')}` | `{row.get('ablation')}` | "
            f"{_metric(test.get('balanced_accuracy'))} | {_metric(test.get('f1'))} | "
            f"{_metric(test.get('roc_auc'))} | {_metric(test.get('average_precision'))} | "
            f"{_metric(test.get('specificity'))} | "
            f"tp={test.get('tp')}, tn={test.get('tn')}, fp={test.get('fp')}, fn={test.get('fn')} |"
        )
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--split-file", type=str, default="data/output/splits/default_split.json")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--ablations", type=str, default=",".join(ABLATIONS))
    parser.add_argument("--scenarios", type=str, default="with_benign,without_benign")
    parser.add_argument("--output-dir", type=str, default="data/output/experiments/ssde_ablations")
    parser.add_argument("--summary-json", type=str, default="data/output/experiments/ssde_ablation_report.json")
    parser.add_argument("--summary-md", type=str, default="data/output/experiments/ssde_ablation_report.md")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    rows: list[dict[str, Any]] = []
    ablations = [item.strip() for item in args.ablations.split(",") if item.strip()]
    scenarios = [item.strip() for item in args.scenarios.split(",") if item.strip()]
    for scenario in scenarios:
        for ablation in ablations:
            output_json = output_dir / f"{scenario}_{ablation}.json"
            output_model = output_dir / f"{scenario}_{ablation}.pt"
            cmd = [
                sys.executable,
                "-B",
                "scripts/train_eval.py",
                "--config",
                args.config,
                "--split-file",
                args.split_file,
                "--loss",
                "bce",
                "--epochs",
                str(args.epochs),
                "--ssde-ablation",
                ablation,
                "--output-json",
                str(output_json),
                "--output-model",
                str(output_model),
            ]
            if scenario == "without_benign":
                cmd.append("--exclude-synthetic-benign")
            _run(cmd)
            report = _read_json(output_json)
            rows.append(
                {
                    "scenario": scenario,
                    "ablation": ablation,
                    "test": report.get("test", {}),
                    "best_val_balanced_accuracy": report.get("best_val_balanced_accuracy"),
                    "path": str(output_json),
                }
            )

    _write_summary(rows, Path(args.summary_md), Path(args.summary_json))
    print(f"Wrote SSDE ablation summary to {args.summary_json} and {args.summary_md}.")


if __name__ == "__main__":
    main()
