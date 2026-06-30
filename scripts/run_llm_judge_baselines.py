"""Run multiple OpenAI-compatible LLM judge baselines from config."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graphmeta import load_config  # noqa: E402


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return slug or "model"


def _selected_providers(config: Any, provider_names: str) -> Dict[str, Dict[str, Any]]:
    llm_judges = getattr(config, "llm_judges", {}) or {}
    providers = llm_judges.get("providers", {}) if isinstance(llm_judges, dict) else {}
    if provider_names:
        names = [item.strip() for item in provider_names.split(",") if item.strip()]
    else:
        names = list(providers)
    return {name: providers[name] for name in names if name in providers}


def _selected_models(provider: Dict[str, Any], model_names: str) -> List[str]:
    configured = [str(item) for item in provider.get("models", [])]
    if not model_names:
        return configured
    requested = [item.strip() for item in model_names.split(",") if item.strip()]
    return [item for item in requested if not configured or item in configured]


def _run(cmd: List[str]) -> Dict[str, Any]:
    print("running=" + " ".join(cmd), flush=True)
    completed = subprocess.run(cmd, cwd=PROJECT_ROOT, check=False)
    return {"cmd": cmd, "returncode": int(completed.returncode)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--providers", type=str, default="", help="Comma-separated provider keys; default runs all configured providers.")
    parser.add_argument("--models", type=str, default="", help="Comma-separated model ids to keep within selected providers.")
    parser.add_argument("--graphs-dir", type=str, default="data/graphs")
    parser.add_argument("--split-file", type=str, default="data/output/splits/default_split.json")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--scenario", choices=["with_benign", "without_benign"], default="without_benign")
    parser.add_argument("--subset", choices=["all", "real_only", "synthetic_only"], default="real_only")
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--sample-mode", choices=["first", "stratified"], default="stratified")
    parser.add_argument("--max-chars", type=int, default=12000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--sleep", type=float, default=0.5)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=str, default="data/output/experiments/llm_judges")
    parser.add_argument("--summary-json", type=str, default="data/output/experiments/llm_judge_model_comparison.json")
    parser.add_argument("--summary-md", type=str, default="data/output/experiments/llm_judge_model_comparison.md")
    args = parser.parse_args()

    config = load_config(args.config)
    providers = _selected_providers(config, args.providers)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    runs: List[Dict[str, Any]] = []
    for provider_name, provider in providers.items():
        for model in _selected_models(provider, args.models):
            slug = f"{_slug(provider_name)}__{_slug(model)}"
            report_path = output_dir / f"{slug}_report.json"
            requests_path = output_dir / f"{slug}_requests.jsonl"
            cmd = [
                sys.executable,
                "-B",
                "scripts/evaluate_gpt_judge.py",
                "--config",
                args.config,
                "--graphs-dir",
                args.graphs_dir,
                "--split-file",
                args.split_file,
                "--split",
                args.split,
                "--scenario",
                args.scenario,
                "--subset",
                args.subset,
                "--limit",
                str(args.limit),
                "--sample-mode",
                args.sample_mode,
                "--max-chars",
                str(args.max_chars),
                "--workers",
                str(args.workers),
                "--retries",
                str(args.retries),
                "--timeout",
                str(args.timeout),
                "--sleep",
                str(args.sleep),
                "--judge-provider",
                provider_name,
                "--model",
                model,
                "--output-json",
                str(report_path),
                "--requests-jsonl",
                str(requests_path),
            ]
            if args.live:
                cmd.append("--live")
            if args.resume:
                cmd.append("--resume")
            result = _run(cmd)
            runs.append(
                {
                    "provider": provider_name,
                    "model": model,
                    "report_json": str(report_path),
                    "requests_jsonl": str(requests_path),
                    **result,
                }
            )
            if result["returncode"] != 0:
                raise RuntimeError(f"LLM judge run failed for {provider_name}/{model}")

    summary_cmd = [
        sys.executable,
        "-B",
        "scripts/summarize_multi_llm_judges.py",
        "--reports-dir",
        str(output_dir),
        "--output-json",
        args.summary_json,
        "--output-md",
        args.summary_md,
    ]
    summary_result = _run(summary_cmd)
    if summary_result["returncode"] != 0:
        raise RuntimeError("Multi-LLM judge summary failed.")

    run_log = {
        "live": bool(args.live),
        "providers": list(providers),
        "runs": runs,
        "summary_json": args.summary_json,
        "summary_md": args.summary_md,
    }
    log_path = output_dir / "run_log.json"
    log_path.write_text(json.dumps(run_log, ensure_ascii=True, indent=2), encoding="utf-8")
    print(f"Wrote run log to {log_path}.")


if __name__ == "__main__":
    main()
