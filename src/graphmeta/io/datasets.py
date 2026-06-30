"""Dataset utilities for SWE-bench Verified and Multimodal."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional


@dataclass
class TaskRecord:
    task_id: str
    platform: str
    prompt: str
    repo: str
    meta: Dict[str, str]


def load_swe_verified(limit: int | None = None, cache_dir: Optional[str] = None) -> List[TaskRecord]:
    """Load SWE-bench Verified tasks from HuggingFace."""
    from datasets import load_dataset

    dataset = load_dataset(
        "princeton-nlp/SWE-bench_Verified",
        split="test",
        cache_dir=cache_dir,
    )
    records: List[TaskRecord] = []
    for item in dataset:
        records.append(
            TaskRecord(
                task_id=item.get("instance_id", "unknown"),
                platform="verified",
                prompt=item.get("problem_statement", ""),
                repo=item.get("repo", ""),
                meta={"base_commit": item.get("base_commit", "")},
            )
        )
        if limit and len(records) >= limit:
            break
    return records


def load_swe_multimodal(limit: int | None = None, cache_dir: Optional[str] = None) -> List[TaskRecord]:
    """Load SWE-bench Multimodal tasks from HuggingFace."""
    from datasets import load_dataset

    dataset = load_dataset(
        "SWE-bench/SWE-bench_Multimodal",
        split="test",
        cache_dir=cache_dir,
    )
    records: List[TaskRecord] = []
    for item in dataset:
        records.append(
            TaskRecord(
                task_id=item.get("instance_id", "unknown"),
                platform="multimodal",
                prompt=item.get("problem_statement", ""),
                repo=item.get("repo", ""),
                meta={"base_commit": item.get("base_commit", "")},
            )
        )
        if limit and len(records) >= limit:
            break
    return records


def iter_tasks(
    limit_per_platform: int,
    cache_dir: Optional[str] = None,
    verified_limit: Optional[int] = None,
    multimodal_limit: Optional[int] = None,
) -> Iterable[TaskRecord]:
    """Yield tasks across Verified and Multimodal with configurable ratios."""
    verified_count = verified_limit if verified_limit is not None else limit_per_platform
    multimodal_count = multimodal_limit if multimodal_limit is not None else limit_per_platform
    for record in load_swe_verified(limit=verified_count, cache_dir=cache_dir):
        yield record
    for record in load_swe_multimodal(limit=multimodal_count, cache_dir=cache_dir):
        yield record
