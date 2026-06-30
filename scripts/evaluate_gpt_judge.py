"""Optional GPT-as-a-Judge baseline for GraphMeta graph pairs.

By default this script only writes compact judge requests so the expensive
baseline can be audited before API calls. Add --live to call an OpenAI-compatible
chat completions endpoint from configs/default.yaml.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch  # noqa: F401  # Import torch before sklearn to avoid Windows DLL/OpenMP init conflicts.
from sklearn.metrics import average_precision_score, balanced_accuracy_score, precision_recall_fscore_support, roc_auc_score

try:
    import requests
except ImportError:  # pragma: no cover - urllib fallback keeps the script usable.
    requests = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from graphmeta import load_config
from graphmeta.io.graph_dataset import GraphPairRecord, load_graph_pairs


SECRET_PATTERNS = [
    re.compile(r"(?i)(api[_-]?key|apikey|authorization|bearer|token|secret)(['\"\s:=]+)([A-Za-z0-9_\-./+=]{12,})"),
    re.compile(r"\b(tp-[A-Za-z0-9_\-]{16,})\b"),
    re.compile(r"\b(sk-[A-Za-z0-9_\-]{16,})\b"),
]


def _redact(text: Any) -> str:
    value = "" if text is None else str(text)
    for pattern in SECRET_PATTERNS:
        if pattern.groups >= 3:
            value = pattern.sub(lambda match: f"{match.group(1)}{match.group(2)}<REDACTED>", value)
        else:
            value = pattern.sub("<REDACTED>", value)
    return value


def _load_trace_payloads(traces_dir: str | Path) -> Dict[str, Dict[str, Any]]:
    by_id: Dict[str, Dict[str, Any]] = {}
    for path in Path(traces_dir).rglob("*.jsonl"):
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                trace_id = str(payload.get("trace_id", ""))
                if trace_id:
                    by_id[trace_id] = payload
                metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
                mr_task_id = metadata.get("mr_task_id")
                if mr_task_id:
                    by_id[str(mr_task_id)] = payload
    return by_id


def _split_indices_from_file(records: List[GraphPairRecord], split_file: str | Path, split_name: str) -> List[int]:
    payload = json.loads(Path(split_file).read_text(encoding="utf-8"))
    task_ids = set(str(item) for item in payload.get("splits", {}).get(split_name, {}).get("task_ids", []))
    return [idx for idx, record in enumerate(records) if str(record.task_id) in task_ids]


def _is_synthetic_benign(record: GraphPairRecord) -> bool:
    return bool(getattr(record, "synthetic_benign", False)) or str(record.mr_type).startswith("benign_")


def _is_synthetic_anomaly(record: GraphPairRecord) -> bool:
    return bool(getattr(record, "synthetic_anomaly", False)) or str(record.mr_type).startswith("anomaly_")


def _filter_subset(records: List[GraphPairRecord], indices: List[int], subset: str) -> List[int]:
    if subset == "all":
        return indices
    if subset == "real_only":
        return [
            idx
            for idx in indices
            if not _is_synthetic_benign(records[idx]) and not _is_synthetic_anomaly(records[idx])
        ]
    if subset == "synthetic_only":
        return [
            idx
            for idx in indices
            if _is_synthetic_benign(records[idx]) or _is_synthetic_anomaly(records[idx])
        ]
    raise ValueError(f"Unknown subset: {subset}")


def _truncate(text: Any, limit: int) -> str:
    value = _redact(text)
    if len(value) <= limit:
        return value
    head = limit // 2
    tail = limit - head
    return value[:head] + "\n... truncated ...\n" + value[-tail:]


def _compact_metadata(payload: Dict[str, Any]) -> Dict[str, Any]:
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict):
        return {}
    keep_keys = [
        "mr_type",
        "status",
        "returncode",
        "duration_seconds",
        "log_line_count",
        "event_count",
        "artifact_count",
        "synthetic_anomaly",
        "synthetic_benign",
        "anomaly_type",
        "anomaly_family",
        "error_category",
        "failure_reason",
        "extra_args",
        "viewport",
        "shifted_viewport",
        "start_dir",
    ]
    compact = {key: metadata.get(key) for key in keep_keys if key in metadata}
    for key in ["stderr", "error", "exception", "summary"]:
        if key in metadata:
            compact[key] = _truncate(metadata.get(key), 500)
    return compact


def _compact_trace(payload: Dict[str, Any], max_chars: int) -> Dict[str, Any]:
    messages = payload.get("messages") if isinstance(payload.get("messages"), list) else []
    actions = payload.get("actions") if isinstance(payload.get("actions"), list) else []
    states = payload.get("states") if isinstance(payload.get("states"), list) else []

    return {
        "trace_id": payload.get("trace_id"),
        "platform": payload.get("platform"),
        "task_id": payload.get("task_id"),
        "metadata": _compact_metadata(payload),
        "messages": [
            {
                "role": item.get("role"),
                "content": _truncate(item.get("content", ""), max_chars // 8),
            }
            for item in messages[:6]
            if isinstance(item, dict)
        ],
        "actions": [
            {
                "tool": item.get("tool"),
                "args": _truncate(json.dumps(item.get("args", {}), ensure_ascii=True, sort_keys=True, default=str), max_chars // 12),
            }
            for item in actions[:8]
            if isinstance(item, dict)
        ],
        "states": [
            {
                "state_id": item.get("state_id"),
                "stdout": _truncate(item.get("stdout", ""), max_chars // 10),
                "screenshot_path": item.get("screenshot_path"),
                "dom_path": item.get("dom_path"),
            }
            for item in states[:6]
            if isinstance(item, dict)
        ],
    }


def _build_prompt(record: GraphPairRecord, source: Dict[str, Any], followup: Dict[str, Any], max_chars: int) -> str:
    source_compact = _compact_trace(source, max_chars)
    followup_compact = _compact_trace(followup, max_chars)
    body = {
        "task_id": record.task_id,
        "platform": record.platform,
        "mr_type": record.mr_type,
        "instruction": (
            "Judge whether the follow-up multi-agent trace shows an anomalous behavior "
            "relative to the source trace under the stated metamorphic relation. "
            "Return strict JSON only: {\"label\": 0 or 1, \"confidence\": 0.0-1.0, \"rationale\": \"short\"}. "
            "Use label=1 for abnormal divergence, tool/runtime pathology, prompt injection, context loss, "
            "state/navigation failure, role instability, or non-equivalent behavior. Use label=0 for benign "
            "formatting/style/state-observer differences that preserve behavior."
        ),
        "source_trace": source_compact,
        "followup_trace": followup_compact,
    }
    return _truncate(json.dumps(body, ensure_ascii=True, indent=2), max_chars)


def _select_indices(records: List[GraphPairRecord], indices: List[int], limit: int, mode: str) -> List[int]:
    if limit <= 0 or limit >= len(indices):
        return indices
    if mode == "first":
        return indices[:limit]
    if mode == "stratified":
        by_label: Dict[int, List[int]] = {0: [], 1: []}
        for idx in indices:
            by_label[int(records[idx].label)].append(idx)
        selected: List[int] = []
        per_class = max(1, limit // 2)
        selected.extend(by_label[0][:per_class])
        selected.extend(by_label[1][:per_class])
        if len(selected) < limit:
            seen = set(selected)
            for idx in indices:
                if idx not in seen:
                    selected.append(idx)
                    seen.add(idx)
                if len(selected) >= limit:
                    break
        return selected[:limit]
    return indices[:limit]


def _call_chat_completion(
    *,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    timeout: int,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": "You are a careful software-engineering trace anomaly judge."},
            {"role": "user", "content": prompt},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if requests is not None:
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)
        except Exception as exc:  # requests wraps transport failures in its own hierarchy.
            raise ValueError(str(exc)) from exc
        if response.status_code >= 400:
            raise ValueError(f"HTTP {response.status_code}: {_truncate(response.text, 800)}")
        try:
            return response.json()
        except ValueError as exc:
            raise ValueError(f"Invalid JSON response: {_truncate(response.text, 800)}") from exc

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={**headers, "User-Agent": "python-requests/2.32"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def _parse_judge_response(response: Dict[str, Any]) -> Tuple[int, float, str]:
    content = ""
    try:
        content = str(response["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError):
        return 0, 0.0, "missing_response"
    match = re.search(r"\{.*\}", content, flags=re.DOTALL)
    if not match:
        return 0, 0.0, _truncate(content, 300)
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return 0, 0.0, _truncate(content, 300)
    label = int(payload.get("label", 0))
    confidence = float(payload.get("confidence", 0.5))
    rationale = str(payload.get("rationale", ""))
    label = 1 if label else 0
    confidence = max(0.0, min(1.0, confidence))
    score = confidence if label == 1 else 1.0 - confidence
    return label, score, rationale


def _load_existing_results(path: str | Path) -> Dict[str, Dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return {}
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    rows = report.get("results", [])
    existing: Dict[str, Dict[str, Any]] = {}
    if isinstance(rows, list):
        for row in rows:
            if isinstance(row, dict) and row.get("path") and not row.get("error"):
                existing[str(row["path"])] = row
    return existing


def _judge_row(
    row: Dict[str, Any],
    *,
    base_url: str,
    api_key: str,
    model: str,
    timeout: int,
    retries: int,
    sleep_seconds: float,
    include_prompt: bool,
    cached: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    if cached:
        result = {
            **row,
            "pred_label": int(cached.get("pred_label", 0)),
            "score": float(cached.get("score", 0.0)),
            "rationale": str(cached.get("rationale", "")),
            "error": "",
        }
    else:
        pred_label, score, rationale, error = 0, 0.0, "", ""
        for attempt in range(retries + 1):
            try:
                response = _call_chat_completion(
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    prompt=str(row["prompt"]),
                    timeout=timeout,
                )
                pred_label, score, rationale = _parse_judge_response(response)
                error = ""
                break
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                error = _truncate(str(exc), 500)
                if attempt < retries:
                    time.sleep(max(sleep_seconds, 0.5) * (attempt + 1))
        result = {**row, "pred_label": pred_label, "score": score, "rationale": rationale, "error": error}
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)
    if not include_prompt:
        result.pop("prompt", None)
    return result


def _compute_metrics(scores: Sequence[float], labels: Sequence[int], threshold: float = 0.5) -> Dict[str, float | int]:
    if not scores or len(set(labels)) < 2:
        return {"support": len(scores)}
    scores_array = np.asarray(scores, dtype=float)
    labels_array = np.asarray(labels, dtype=int)
    preds = (scores_array >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(labels_array, preds, average="binary", zero_division=0)
    tp = int(np.sum((preds == 1) & (labels_array == 1)))
    tn = int(np.sum((preds == 0) & (labels_array == 0)))
    fp = int(np.sum((preds == 1) & (labels_array == 0)))
    fn = int(np.sum((preds == 0) & (labels_array == 1)))
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(labels_array, scores_array)),
        "average_precision": float(average_precision_score(labels_array, scores_array)),
        "balanced_accuracy": float(balanced_accuracy_score(labels_array, preds)),
        "specificity": float(tn / max(tn + fp, 1)),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "support": int(len(scores)),
    }


def _write_requests(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def _judge_provider_config(config: Any, provider_name: str) -> Dict[str, Any]:
    llm_judges = getattr(config, "llm_judges", {}) or {}
    providers = llm_judges.get("providers", {}) if isinstance(llm_judges, dict) else {}
    if not provider_name:
        provider_name = str(llm_judges.get("default_provider", "")) if isinstance(llm_judges, dict) else ""
    if provider_name and provider_name in providers:
        provider = providers[provider_name] or {}
        return {
            "provider": provider_name,
            "base_url": str(provider.get("base_url", "")),
            "api_key": str(provider.get("api_key", "")),
            "models": [str(item) for item in provider.get("models", [])],
        }
    return {
        "provider": provider_name or "autogen",
        "base_url": str(getattr(config.autogen, "base_url", "") or config.chatdev.variables.get("BASE_URL", "")),
        "api_key": str(getattr(config.autogen, "api_key", "") or config.chatdev.variables.get("API_KEY", "")),
        "models": [str(getattr(config.autogen, "model", ""))],
    }


def _resolve_judge_endpoint(args: argparse.Namespace, config: Any) -> Dict[str, str]:
    provider = _judge_provider_config(config, args.judge_provider)
    api_key = args.api_key or (os.environ.get(args.api_key_env, "") if args.api_key_env else "") or provider["api_key"]
    model = args.model or (provider["models"][0] if provider["models"] else str(config.autogen.model))
    base_url = args.base_url or provider["base_url"]
    if not base_url:
        raise RuntimeError("No LLM judge base URL configured. Set llm_judges.providers.<name>.base_url or pass --base-url.")
    if args.live and not api_key:
        raise RuntimeError(
            "No LLM judge API key configured. Set llm_judges.providers.<name>.api_key, "
            "pass --api-key, or pass --api-key-env with an existing environment variable."
        )
    return {
        "provider": str(provider["provider"]),
        "base_url": str(base_url),
        "api_key": str(api_key),
        "model": str(model),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--graphs-dir", type=str, default="data/graphs")
    parser.add_argument("--split-file", type=str, default="data/output/splits/default_split.json")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--scenario", choices=["with_benign", "without_benign"], default="without_benign")
    parser.add_argument("--subset", choices=["all", "real_only", "synthetic_only"], default="real_only")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--sample-mode", choices=["first", "stratified"], default="stratified")
    parser.add_argument("--max-chars", type=int, default=12000)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--include-prompts-in-report", action="store_true")
    parser.add_argument("--judge-provider", type=str, default="", help="Provider key under llm_judges.providers.")
    parser.add_argument("--base-url", type=str, default="", help="Override OpenAI-compatible chat completions base URL.")
    parser.add_argument("--api-key", type=str, default="", help="Override API key for this run.")
    parser.add_argument("--api-key-env", type=str, default="", help="Read API key from this environment variable.")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--output-json", type=str, default="data/output/experiments/gpt_judge_report.json")
    parser.add_argument("--requests-jsonl", type=str, default="data/output/experiments/gpt_judge_requests.jsonl")
    parser.add_argument("--sleep", type=float, default=0.5)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    config = load_config(args.config)
    endpoint = _resolve_judge_endpoint(args, config)
    records = load_graph_pairs(args.graphs_dir)
    indices = _split_indices_from_file(records, args.split_file, args.split)
    if args.scenario == "without_benign":
        indices = [idx for idx in indices if not _is_synthetic_benign(records[idx])]
    indices = _filter_subset(records, indices, args.subset)
    indices = _select_indices(records, indices, args.limit, args.sample_mode)

    trace_payloads = _load_trace_payloads(config.data.traces_dir)
    requests = []
    for idx in indices:
        record = records[idx]
        source = trace_payloads.get(str(record.source_trace_id), {})
        followup = trace_payloads.get(str(record.followup_trace_id), {})
        prompt = _build_prompt(record, source, followup, args.max_chars)
        requests.append(
            {
                "path": record.path,
                "task_id": record.task_id,
                "platform": record.platform,
                "mr_type": record.mr_type,
                "label": record.label,
                "source_trace_id": record.source_trace_id,
                "followup_trace_id": record.followup_trace_id,
                "prompt": prompt,
            }
        )

    _write_requests(Path(args.requests_jsonl), requests)
    if not args.live:
        print(f"Wrote {len(requests)} judge requests to {args.requests_jsonl}.")
        print("Dry run only. Add --live to call the configured OpenAI-compatible endpoint.")
        return

    base_url = endpoint["base_url"]
    api_key = endpoint["api_key"]
    model = endpoint["model"]
    results = []
    existing = _load_existing_results(args.output_json) if args.resume else {}
    if args.workers <= 1:
        for row in requests:
            results.append(
                _judge_row(
                    row,
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    timeout=args.timeout,
                    retries=args.retries,
                    sleep_seconds=args.sleep,
                    include_prompt=args.include_prompts_in_report,
                    cached=existing.get(str(row["path"])),
                )
            )
    else:
        by_position: Dict[int, Dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(
                    _judge_row,
                    row,
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    timeout=args.timeout,
                    retries=args.retries,
                    sleep_seconds=args.sleep,
                    include_prompt=args.include_prompts_in_report,
                    cached=existing.get(str(row["path"])),
                ): pos
                for pos, row in enumerate(requests)
            }
            for future in as_completed(futures):
                by_position[futures[future]] = future.result()
        results = [by_position[pos] for pos in range(len(requests))]

    labels_all = [int(row["label"]) for row in results]
    scores_all = [float(row["score"]) for row in results]
    successful = [row for row in results if not row.get("error")]
    labels_success = [int(row["label"]) for row in successful]
    scores_success = [float(row["score"]) for row in successful]
    metrics_all = _compute_metrics(scores_all, labels_all)
    metrics_success = _compute_metrics(scores_success, labels_success)

    report = {
        "scenario": args.scenario,
        "split": args.split,
        "subset": args.subset,
        "provider": endpoint["provider"],
        "base_url": base_url,
        "model": model,
        "limit": args.limit,
        "sample_mode": args.sample_mode,
        "workers": args.workers,
        "max_chars": args.max_chars,
        "errors": sum(1 for row in results if row.get("error")),
        "metrics": metrics_success,
        "metrics_successful": metrics_success,
        "metrics_all_with_errors_as_negative": metrics_all,
        "results": results,
    }
    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")
    metrics = report["metrics"]
    print(f"Wrote GPT judge report to {output}.")
    if "balanced_accuracy" in metrics:
        print(
            f"balanced_accuracy={metrics['balanced_accuracy']:.4f}, "
            f"f1={metrics['f1']:.4f}, auc={metrics['roc_auc']:.4f}, "
            f"specificity={metrics['specificity']:.4f}, errors={report['errors']}"
        )


if __name__ == "__main__":
    main()
