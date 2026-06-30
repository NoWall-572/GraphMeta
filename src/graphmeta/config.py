"""Configuration loader."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Any, Dict, List

import yaml


@dataclass
class ProjectConfig:
    name: str
    output_dir: str


@dataclass
class DataConfig:
    swe_verified_path: str
    swe_multimodal_path: str
    traces_dir: str
    graphs_dir: str
    max_tasks_per_platform: int
    cache_dir: str
    max_verified_tasks: int = 150
    max_multimodal_tasks: int = 30


@dataclass
class ModelConfig:
    text_encoder: str
    vision_encoder: str
    hidden_dim: int
    gnn_layers: int
    dropout: float
    text_embedding_dim: int = 128
    vision_embedding_dim: int = 128
    encoder_mode: str = "auto"
    encoder_cache_dir: str = "data/cache/embeddings"
    encoder_local_files_only: bool = True
    encoder_fallback: bool = True
    ssde_max_match_nodes: int = 96
    ssde_max_temporal_nodes: int = 96
    ssde_attention_heads: int = 4


@dataclass
class TrainConfig:
    batch_size: int
    num_epochs: int
    learning_rate: float
    seed: int


@dataclass
class RuntimeConfig:
    device: str


@dataclass
class MetaGPTConfig:
    cli_path: str
    workspace_dir: str
    config_path: str
    extra_args: list[str]
    task_platforms: list[str]


@dataclass
class ChatDevConfig:
    cli_path: str
    workspace_dir: str
    config_path: str
    extra_args: list[str]
    mode: str
    yaml_file: str
    variables: dict
    attachments: list[str]
    repo_path: str
    skip_tests: bool
    task_platforms: list[str]


@dataclass
class AutoGenConfig:
    workspace_dir: str
    model: str
    visual_model: str
    base_url: str
    api_key: str
    mode: str
    max_consecutive_auto_reply: int
    task_platforms: list[str]
    viewport: str
    shifted_viewport: str
    start_dir: str
    extra_tabs: int


@dataclass
class GraphMetaConfig:
    project: ProjectConfig
    data: DataConfig
    mr: Dict[str, List[str]]
    model: ModelConfig
    train: TrainConfig
    runtime: RuntimeConfig
    metagpt: MetaGPTConfig
    chatdev: ChatDevConfig
    autogen: AutoGenConfig
    llm_judges: Dict[str, Any]


_ENV_PATTERN = re.compile(r"\$\{([^}:]+)(?::-([^}]*))?\}")


def _expand_env_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _expand_env_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env_value(item) for item in value]
    if not isinstance(value, str):
        return value

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        default = match.group(2)
        if name in os.environ:
            return os.environ[name]
        return default or ""

    return _ENV_PATTERN.sub(replace, value)


def load_config(path: str | Path) -> GraphMetaConfig:
    """Load config from YAML into dataclasses."""
    with open(path, "r", encoding="utf-8") as handle:
        raw: Dict[str, Any] = yaml.safe_load(handle)
    raw = _expand_env_value(raw)

    project = ProjectConfig(**raw["project"])
    data = DataConfig(**raw["data"])
    model = ModelConfig(**raw["model"])
    train = TrainConfig(**raw["train"])
    runtime = RuntimeConfig(**raw["runtime"])
    metagpt_defaults = {
        "cli_path": "metagpt",
        "workspace_dir": "data/runtime/workspaces/metagpt",
        "config_path": "",
        "extra_args": [],
        "task_platforms": ["verified"],
    }
    metagpt = MetaGPTConfig(**{**metagpt_defaults, **raw.get("metagpt", {})})
    chatdev = ChatDevConfig(**raw.get("chatdev", {}))
    # Fallbacks only apply when the YAML omits the autogen block; live credentials
    # are intentionally read from configs/default.yaml as the project source of truth.
    autogen_defaults = {
        "workspace_dir": "data/runtime/workspaces/autogen",
        "model": "gpt-4o-mini",
        "visual_model": "gpt-4o-mini",
        "base_url": "",
        "api_key": "",
        "mode": "dry_run",
        "max_consecutive_auto_reply": 3,
        "task_platforms": ["multimodal"],
        "viewport": "1024x768",
        "shifted_viewport": "1920x1080",
        "start_dir": "./src",
        "extra_tabs": 2,
    }
    autogen_raw = {**autogen_defaults, **raw.get("autogen", {})}
    autogen = AutoGenConfig(**autogen_raw)

    return GraphMetaConfig(
        project=project,
        data=data,
        mr=raw.get("mr", {}),
        model=model,
        train=train,
        runtime=runtime,
        metagpt=metagpt,
        chatdev=chatdev,
        autogen=autogen,
        llm_judges=raw.get("llm_judges", {}),
    )
