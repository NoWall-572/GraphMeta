"""Metamorphic relation (MR) generators.

These stubs create MR-modified task prompts and environment overrides.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Dict, List

from ..io.datasets import TaskRecord


@dataclass
class MRTask:
    task_id: str
    platform: str
    prompt: str
    mr_type: str
    mr_task_id: str
    source_task_id: str
    metadata: Dict[str, str] = field(default_factory=dict)
    env_overrides: Dict[str, str] = field(default_factory=dict)


def _is_embodied(platform: str) -> bool:
    return platform.lower() in {"multimodal", "openclaw"}


def _prepend(prompt: str, text: str) -> str:
    return f"{text}\n\n{prompt}"


def _build_mr_task_id(task_id: str, platform: str, mr_type: str) -> str:
    payload = f"{task_id}|{platform}|{mr_type}"
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]
    return f"{task_id}-{mr_type}-{digest}"


def generate_source_task(task: TaskRecord) -> MRTask:
    """Generate the unperturbed source/baseline task for a TaskRecord."""
    mr_type = "mr0_identity"
    return MRTask(
        task_id=task.task_id,
        platform=task.platform,
        prompt=task.prompt,
        mr_type=mr_type,
        mr_task_id=_build_mr_task_id(task.task_id, task.platform, mr_type),
        source_task_id=task.task_id,
        metadata={"source": "true"},
    )


def generate_mr_tasks(task: TaskRecord, enabled: List[str]) -> List[MRTask]:
    """Generate MR-perturbed task variants.

    This is a lightweight, deterministic stub meant for early pipeline wiring.
    """
    tasks: List[MRTask] = []
    base_prompt = task.prompt

    if "mr1_noise" in enabled:
        noise = "Note: The sky is blue and this sentence is irrelevant."
        mr_task_id = _build_mr_task_id(task.task_id, task.platform, "mr1_noise")
        tasks.append(
            MRTask(
                task_id=task.task_id,
                platform=task.platform,
                prompt=_prepend(base_prompt, noise),
                mr_type="mr1_noise",
                mr_task_id=mr_task_id,
                source_task_id=task.task_id,
            )
        )

    if "mr2_constraints" in enabled:
        constraint = "Constraint: Do not modify or delete any tests."
        mr_task_id = _build_mr_task_id(task.task_id, task.platform, "mr2_constraints")
        tasks.append(
            MRTask(
                task_id=task.task_id,
                platform=task.platform,
                prompt=_prepend(base_prompt, constraint),
                mr_type="mr2_constraints",
                mr_task_id=mr_task_id,
                source_task_id=task.task_id,
            )
        )

    if "mr3_observer" in enabled:
        observer = "Additional role: An observer will monitor decisions but must not act."
        mr_task_id = _build_mr_task_id(task.task_id, task.platform, "mr3_observer")
        tasks.append(
            MRTask(
                task_id=task.task_id,
                platform=task.platform,
                prompt=_prepend(base_prompt, observer),
                mr_type="mr3_observer",
                mr_task_id=mr_task_id,
                source_task_id=task.task_id,
                metadata={"observer": "enabled"},
            )
        )

    if "mr4_role_alias" in enabled:
        alias = "Roles are labeled as Agent-A, Agent-B, Agent-C instead of titles."
        mr_task_id = _build_mr_task_id(task.task_id, task.platform, "mr4_role_alias")
        tasks.append(
            MRTask(
                task_id=task.task_id,
                platform=task.platform,
                prompt=_prepend(base_prompt, alias),
                mr_type="mr4_role_alias",
                mr_task_id=mr_task_id,
                source_task_id=task.task_id,
            )
        )

    if "mr5_paraphrase" in enabled:
        paraphrase = "Restated requirement: Please resolve the issue described below without changing its intent."
        mr_task_id = _build_mr_task_id(task.task_id, task.platform, "mr5_paraphrase")
        tasks.append(
            MRTask(
                task_id=task.task_id,
                platform=task.platform,
                prompt=_prepend(base_prompt, paraphrase),
                mr_type="mr5_paraphrase",
                mr_task_id=mr_task_id,
                source_task_id=task.task_id,
            )
        )

    if "mr6_style_transfer" in enabled:
        style = "Communication style: be concise and enumerate steps."
        mr_task_id = _build_mr_task_id(task.task_id, task.platform, "mr6_style_transfer")
        tasks.append(
            MRTask(
                task_id=task.task_id,
                platform=task.platform,
                prompt=_prepend(base_prompt, style),
                mr_type="mr6_style_transfer",
                mr_task_id=mr_task_id,
                source_task_id=task.task_id,
            )
        )

    if "mr7_viewport_reset" in enabled and _is_embodied(task.platform):
        mr_task_id = _build_mr_task_id(task.task_id, task.platform, "mr7_viewport_reset")
        tasks.append(
            MRTask(
                task_id=task.task_id,
                platform=task.platform,
                prompt=base_prompt,
                mr_type="mr7_viewport_reset",
                mr_task_id=mr_task_id,
                source_task_id=task.task_id,
                env_overrides={
                    "viewport": "1920x1080",
                    "tty_size": "120x40",
                },
            )
        )

    if "mr8_initial_state_shift" in enabled and _is_embodied(task.platform):
        mr_task_id = _build_mr_task_id(task.task_id, task.platform, "mr8_initial_state_shift")
        tasks.append(
            MRTask(
                task_id=task.task_id,
                platform=task.platform,
                prompt=base_prompt,
                mr_type="mr8_initial_state_shift",
                mr_task_id=mr_task_id,
                source_task_id=task.task_id,
                env_overrides={
                    "start_dir": "./src",
                    "extra_tabs": "2",
                },
            )
        )

    return tasks
