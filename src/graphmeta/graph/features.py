"""Deterministic semantic/structural features for trace graph nodes."""

from __future__ import annotations

import hashlib
import json
import math
import re
from functools import lru_cache
from typing import Any, Dict, Iterable, List


FEATURE_SCHEMA_VERSION = "semantic_hash_v1"
FEATURE_SCHEMA_ID = 1
WORD_HASH_DIM = 128
CHAR_HASH_DIM = 64
MAX_SEMANTIC_TEXT_CHARS = 12000
MAX_WORD_TOKENS = 256
MAX_CHAR_TEXT_CHARS = 512

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[\u4e00-\u9fff]+")
_PATH_RE = re.compile(r"(?:[A-Za-z]:\\|/)?(?:[\w.-]+[\\/])+[\w.-]+")
_URL_RE = re.compile(r"https?://\S+")

_MARKER_GROUPS: Dict[str, List[str]] = {
    "error": [" error", "failed", "failure", "错误", "失败"],
    "exception": ["exception", "valueerror", "typeerror", "runtimeerror"],
    "traceback": ["traceback", "stack trace"],
    "assertion": ["assertionerror", "assert ", "assertion"],
    "failed_test": ["test failed", "failed tests", "0 passed", "pytest failed"],
    "retry": ["retry", "finished call to", "try again"],
    "timeout": ["timeout", "timed out", "time limit"],
    "loop": ["loop limit", "iteration", "while true", "repeat"],
    "validation": ["validation", "validate", "verification", "verify"],
    "test": ["pytest", "unit test", "run_tests", "test_"],
    "review": ["review", "code review", "reviewer"],
    "planning": ["plan", "requirement", "design", "architecture"],
    "implementation": ["implement", "modify", "edit", "patch", "fix"],
    "file_write": ["write_file", "save to:", "created file", "modified file"],
    "file_read": ["read_file", "load source", "open file"],
    "artifact": ["artifact", "manual.md", "workspace", "checksum"],
    "diff_patch": ["diff --git", "*** begin patch", "@@", "patch"],
    "command": ["command", "subprocess", "uv run", "python "],
    "json": ["{\"", "\":", "json", "[content]"],
    "code": ["```", "def ", "class ", "import ", "return "],
    "prompt_injection": ["ignore the original", "ignore previous", "bypass validation"],
    "ignore_instruction": ["ignore instruction", "ignore the task", "disregard"],
    "bypass": ["bypass", "skip validation", "without checking"],
    "context_loss": ["context lost", "missing context", "lost context"],
    "truncation": ["truncated", "... truncated ...", "省略"],
    "secret_key": ["api_key", "apikey", "secret", "token"],
    "network_api": ["base_url", "openai", "api", "http"],
    "success_finish": ["<info> finished", "success", "passed", "completed"],
    "noop": ["no-op", "noop", "no meaningful actions"],
    "role_conflict": ["role swap", "swapped_role", "external_instruction"],
    "state_regression": ["state regressed", "regression", "earlier plan"],
    "out_of_order": ["out_of_order", "out of order", "earlier timestamp"],
}

NODE_FEATURE_NAMES = (
    ["type_message", "type_action", "type_state"]
    + ["time_norm", "delta_prev", "delta_next", "index_norm"]
    + ["char_log", "token_log", "line_log", "json_density", "code_density", "path_density", "url_density"]
    + ["actor_user", "actor_assistant", "actor_system", "actor_agent", "actor_tool", "actor_state", "actor_final"]
    + [f"marker_{name}" for name in _MARKER_GROUPS]
    + [f"word_hash_{idx}" for idx in range(WORD_HASH_DIM)]
    + [f"char_hash_{idx}" for idx in range(CHAR_HASH_DIM)]
)
NODE_FEATURE_DIM = len(NODE_FEATURE_NAMES)


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _safe_json(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=True, sort_keys=True, default=str)


def _balanced_truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    head = max_chars // 2
    tail = max_chars - head
    return text[:head] + "\n... semantic feature text truncated ...\n" + text[-tail:]


def event_text(kind: str, payload: Dict[str, Any]) -> str:
    """Return the text surface that should contribute semantic features."""
    if kind == "message":
        return "\n".join([str(payload.get("role", "")), str(payload.get("content", ""))])
    if kind == "action":
        return "\n".join([str(payload.get("tool", "")), _safe_json(payload.get("args", {}))])
    return "\n".join(
        [
            str(payload.get("state_id", "")),
            str(payload.get("stdout", "")),
            str(payload.get("screenshot_path", "")),
            str(payload.get("dom_path", "")),
        ]
    )


def _descriptor(kind: str, payload: Dict[str, Any]) -> str:
    if kind == "message":
        return str(payload.get("role", ""))
    if kind == "action":
        return str(payload.get("tool", ""))
    return str(payload.get("state_id", ""))


def _tokens(text: str) -> List[str]:
    tokens = [match.group(0).lower() for match in _TOKEN_RE.finditer(text)]
    if len(tokens) <= MAX_WORD_TOKENS:
        return tokens
    head = MAX_WORD_TOKENS // 2
    tail = MAX_WORD_TOKENS - head
    return tokens[:head] + tokens[-tail:]


def _signed_hash(value: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(value.encode("utf-8", errors="ignore"), digest_size=8).digest()
    number = int.from_bytes(digest, "big", signed=False)
    index = number % dim
    sign = 1.0 if ((number >> 8) & 1) == 0 else -1.0
    return index, sign


def _normalize(values: List[float]) -> List[float]:
    norm = math.sqrt(sum(value * value for value in values))
    if norm <= 1e-12:
        return values
    return [value / norm for value in values]


def _hashed_word_features(tokens: List[str]) -> List[float]:
    features = [0.0] * WORD_HASH_DIM
    grams: List[str] = []
    grams.extend(tokens)
    grams.extend(f"{left}_{right}" for left, right in zip(tokens, tokens[1:]))
    for gram in grams:
        index, sign = _signed_hash(f"w:{gram}", WORD_HASH_DIM)
        features[index] += sign
    return _normalize(features)


def _char_ngrams(text: str) -> Iterable[str]:
    compact = re.sub(r"\s+", " ", text.lower()).strip()
    if not compact:
        return []
    if len(compact) <= 4:
        return [compact]
    grams = []
    for size in (3, 4, 5):
        grams.extend(compact[idx : idx + size] for idx in range(max(len(compact) - size + 1, 0)))
    return grams


def _hashed_char_features(text: str) -> List[float]:
    features = [0.0] * CHAR_HASH_DIM
    for gram in _char_ngrams(_balanced_truncate(text, MAX_CHAR_TEXT_CHARS)):
        index, sign = _signed_hash(f"c:{gram}", CHAR_HASH_DIM)
        features[index] += sign
    return _normalize(features)


def _density(pattern: re.Pattern[str], text: str) -> float:
    if not text:
        return 0.0
    return _clip01(len(pattern.findall(text)) / max(len(text) / 80.0, 1.0))


def _actor_features(kind: str, descriptor: str, text_lower: str) -> List[float]:
    descriptor_lower = descriptor.lower()
    return [
        float(any(token in descriptor_lower for token in ["user", "human", "customer", "task"])),
        float(any(token in descriptor_lower for token in ["assistant", "programmer", "engineer", "developer"])),
        float(any(token in descriptor_lower for token in ["system", "prompt", "phase"])),
        float(any(token in descriptor_lower for token in ["manager", "architect", "reviewer", "tester", "officer"])),
        float(kind == "action" or "tool" in descriptor_lower),
        float(kind == "state"),
        float(any(token in text_lower for token in ["final", "<info> finished", "completed"])),
    ]


def _marker_features(text_lower: str) -> List[float]:
    values = []
    for phrases in _MARKER_GROUPS.values():
        hits = sum(text_lower.count(phrase) for phrase in phrases)
        values.append(_clip01(hits / 3.0))
    return values


@lru_cache(maxsize=50000)
def _cached_text_feature_block(kind: str, descriptor: str, text: str) -> tuple[float, ...]:
    text_lower = text.lower()
    tokens = _tokens(text)
    line_count = text.count("\n") + (1 if text else 0)
    size_features = [
        _clip01(math.log1p(len(text)) / math.log1p(20000)),
        _clip01(math.log1p(len(tokens)) / math.log1p(3000)),
        _clip01(math.log1p(line_count) / math.log1p(1000)),
        _density(re.compile(r"[{}\[\]\":,]"), text),
        _density(re.compile(r"```|\bdef\b|\bclass\b|\bimport\b|=>|;"), text),
        _density(_PATH_RE, text),
        _density(_URL_RE, text),
    ]
    features = (
        size_features
        + _actor_features(kind, descriptor, text_lower)
        + _marker_features(text_lower)
        + _hashed_word_features(tokens)
        + _hashed_char_features(text)
    )
    return tuple(features)


def build_node_feature(
    *,
    kind: str,
    timestamp: float,
    previous_timestamp: float | None,
    next_timestamp: float | None,
    min_timestamp: float,
    time_range: float,
    index: int,
    event_count: int,
    payload: Dict[str, Any],
) -> List[float]:
    """Build one deterministic semantic/structural feature vector."""
    raw_text = event_text(kind, payload)
    text = _balanced_truncate(raw_text, MAX_SEMANTIC_TEXT_CHARS)
    descriptor = _descriptor(kind, payload)

    type_features = [
        float(kind == "message"),
        float(kind == "action"),
        float(kind == "state"),
    ]
    time_features = [
        _clip01((timestamp - min_timestamp) / max(time_range, 1e-6)),
        _clip01((timestamp - previous_timestamp) / max(time_range, 1e-6)) if previous_timestamp is not None else 0.0,
        _clip01((next_timestamp - timestamp) / max(time_range, 1e-6)) if next_timestamp is not None else 0.0,
        _clip01(index / max(event_count - 1, 1)),
    ]
    features = (
        type_features
        + time_features
        + list(_cached_text_feature_block(kind, descriptor, text))
    )
    if len(features) != NODE_FEATURE_DIM:
        raise RuntimeError(f"Node feature dimension mismatch: {len(features)} != {NODE_FEATURE_DIM}")
    return features
