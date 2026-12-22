"""Offline text/vision node encoders for SSDE graph construction.

The encoder uses real HuggingFace UniXcoder/CLIP models when they are
available locally. Images require real pixels. State hashing is opt-in only
for archived graph reproduction.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re
from typing import Any

import torch

from graphmeta.graph.features import event_text


_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[\u4e00-\u9fff]+")


@dataclass
class NodeEncoderConfig:
    text_encoder: str = "microsoft/unixcoder-base"
    vision_encoder: str = "openai/clip-vit-base-patch32"
    text_dim: int = 128
    vision_dim: int = 128
    mode: str = "auto"
    cache_dir: str = "data/cache/embeddings"
    local_files_only: bool = True
    fallback: bool = True
    max_text_chars: int = 12000
    max_dom_chars: int = 8000
    legacy_state_hash: bool = False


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
    return text[:head] + "\n... encoder text truncated ...\n" + text[-tail:]


def _l2_normalize(values: torch.Tensor) -> torch.Tensor:
    norm = torch.linalg.vector_norm(values.float())
    if float(norm) <= 1e-12:
        return values.float()
    return values.float() / norm


def _resize_vector(values: torch.Tensor, dim: int) -> torch.Tensor:
    values = values.detach().flatten().float()
    if values.numel() == dim:
        return _l2_normalize(values)
    if values.numel() == 0:
        return torch.zeros(dim, dtype=torch.float)
    if values.numel() < dim:
        repeat = int(math.ceil(dim / max(values.numel(), 1)))
        values = values.repeat(repeat)[:dim]
        return _l2_normalize(values)
    chunks = torch.chunk(values, dim)
    resized = torch.stack([chunk.mean() for chunk in chunks])
    return _l2_normalize(resized)


def _signed_hash_vector(text: str, dim: int, namespace: str) -> torch.Tensor:
    values = torch.zeros(dim, dtype=torch.float)
    tokens = [match.group(0).lower() for match in _TOKEN_RE.finditer(text)]
    if not tokens:
        tokens = [text.lower()[:256]] if text else []
    grams: list[str] = []
    grams.extend(tokens[:256])
    grams.extend(f"{left}_{right}" for left, right in zip(tokens[:256], tokens[1:257]))
    compact = re.sub(r"\s+", " ", text.lower()).strip()[:1024]
    grams.extend(compact[idx : idx + 4] for idx in range(max(len(compact) - 3, 0)))
    for gram in grams:
        digest = hashlib.blake2b(f"{namespace}:{gram}".encode("utf-8", errors="ignore"), digest_size=8).digest()
        number = int.from_bytes(digest, "big", signed=False)
        index = number % dim
        sign = 1.0 if ((number >> 8) & 1) == 0 else -1.0
        values[index] += sign
    return _l2_normalize(values)


class MultimodalNodeEncoder:
    """Encode graph nodes into text and visual streams.

    `mode` can be:
    - `fallback`: deterministic hashing only.
    - `auto`: use local pretrained models if available, otherwise fallback.
    - `pretrained`: require pretrained models unless `fallback=True`.
    """

    def __init__(self, config: NodeEncoderConfig) -> None:
        self.config = config
        self.cache_root = Path(config.cache_dir)
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self._text_tokenizer = None
        self._text_model = None
        self._clip_processor = None
        self._clip_model = None
        self._text_load_error = ""
        self._vision_load_error = ""
        self._text_load_attempted = False
        self._vision_load_attempted = False

    @property
    def text_dim(self) -> int:
        return int(self.config.text_dim)

    @property
    def vision_dim(self) -> int:
        return int(self.config.vision_dim)

    @property
    def status(self) -> dict[str, str]:
        return {
            "mode": self.config.mode,
            "text_encoder": self.config.text_encoder,
            "vision_encoder": self.config.vision_encoder,
            "text_backend": "pretrained" if self._text_model is not None else "fallback",
            "vision_backend": "legacy_hash" if self.config.legacy_state_hash else ("pretrained" if self._clip_model is not None else "absent"),
            "text_load_error": self._text_load_error,
            "vision_load_error": self._vision_load_error,
        }

    def encode_event(self, kind: str, payload: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, float, float]:
        # File names are provenance, never visual evidence or text features.
        surface = payload if self.config.legacy_state_hash else self.text_payload(payload)
        raw_text = event_text(kind, surface)
        if kind == "state":
            raw_text = "\n".join([raw_text, self._read_dom(payload.get("dom_path", ""))])
        text = _balanced_truncate(raw_text, self.config.max_text_chars)
        text_embedding = self.encode_text(text)

        vision_embedding = torch.zeros(self.vision_dim, dtype=torch.float)
        if kind == "state":
            if self.config.legacy_state_hash:
                # Exact historical text proxy, excluded from pixel experiments.
                surface_text = self._visual_surface(kind, payload)
                if surface_text:
                    proxy = (payload.get("screenshot_path") or "") + "\n" + surface_text
                    vision_embedding = _signed_hash_vector(proxy, self.vision_dim, "clip_fallback")
            elif payload.get("screenshot_path"):
                vision_embedding = self.encode_vision(str(payload["screenshot_path"]))
        has_vision = float(bool(vision_embedding.count_nonzero()))

        has_text = 1.0 if text.strip() else 0.0
        return text_embedding, vision_embedding, has_text, has_vision

    def encode_text(self, text: str) -> torch.Tensor:
        model = self._load_text_model()
        backend = "pretrained" if model is not None else "fallback"
        cache_path = self._cache_path(f"text_{backend}", text, self.text_dim)
        cached = self._load_cached(cache_path, self.text_dim)
        if cached is not None:
            return cached

        vector: torch.Tensor
        if model is not None:
            try:
                tokenizer = self._text_tokenizer
                assert tokenizer is not None
                with torch.no_grad():
                    inputs = tokenizer(
                        _balanced_truncate(text, self.config.max_text_chars),
                        return_tensors="pt",
                        truncation=True,
                        max_length=512,
                    )
                    outputs = model(**inputs)
                    hidden = getattr(outputs, "last_hidden_state", outputs[0])
                    mask = inputs.get("attention_mask")
                    if mask is not None:
                        weights = mask.unsqueeze(-1).float()
                        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
                    else:
                        pooled = hidden.mean(dim=1)
                    vector = _resize_vector(pooled.squeeze(0).cpu(), self.text_dim)
            except Exception as exc:  # pragma: no cover - defensive fallback
                self._text_load_error = str(exc)
                cache_path = self._cache_path("text_fallback", text, self.text_dim)
                vector = _signed_hash_vector(text, self.text_dim, "unixcoder_fallback")
        else:
            vector = _signed_hash_vector(text, self.text_dim, "unixcoder_fallback")

        self._save_cached(cache_path, vector)
        return vector

    @staticmethod
    def text_payload(payload):
        return {k: v for k, v in payload.items() if k not in ("screenshot_path", "dom_path")}

    def encode_vision(self, screenshot_path: str, visual_text: str = "") -> torch.Tensor:
        """Return a CLIP embedding or a masked zero. Text never substitutes for pixels."""
        empty = torch.zeros(self.vision_dim, dtype=torch.float)
        if not screenshot_path:
            return empty
        try:
            from PIL import Image
            raw = Path(screenshot_path).read_bytes()
            with Image.open(BytesIO(raw)) as im:
                image = im.convert("RGB")
                image.load()
            model = self._load_vision_model()
            if model is None:
                raise RuntimeError("CLIP unavailable")
            digest = hashlib.sha256(raw).hexdigest()
            revision = getattr(model.config, "_commit_hash", None) or "local"
            cache = self._cache_path("clip_pixels_v1", digest + ":" + revision, self.vision_dim)
            cached = self._load_cached(cache, self.vision_dim)
            if cached is not None and torch.isfinite(cached).all() and cached.norm() > 0:
                return cached
            with torch.inference_mode():
                inputs = self._clip_processor(images=image, return_tensors="pt")
                output = model.get_image_features(**inputs)
                tensor = output if isinstance(output, torch.Tensor) else getattr(output, "image_embeds", None)
                if tensor is None:
                    tensor = getattr(output, "pooler_output", None)
                if tensor is None or tensor.ndim != 2 or tensor.size(0) != 1:
                    raise ValueError("Invalid CLIP output")
                vec = _resize_vector(tensor[0].cpu(), self.vision_dim)
            if not torch.isfinite(vec).all() or vec.norm() <= 0:
                raise ValueError("Invalid visual vector")
            self._save_cached(cache, vec)
            return vec
        except Exception as exc:
            self._last_image_error = type(exc).__name__
            if not self.config.fallback:
                raise RuntimeError("Cannot encode declared screenshot") from exc
            return empty

    def _visual_surface(self, kind: str, payload: dict[str, Any]) -> str:
        if kind != "state":
            return ""
        parts = [
            str(payload.get("screenshot_path", "") or ""),
            str(payload.get("dom_path", "") or ""),
            self._read_dom(payload.get("dom_path", "")),
            str(payload.get("stdout", "") or ""),
        ]
        text = "\n".join(part for part in parts if part)
        visual_markers = ["screenshot", "viewport", "dom", "render", "visual", "browser", "button", "page"]
        if any(marker in text.lower() for marker in visual_markers):
            return _balanced_truncate(text, self.config.max_dom_chars)
        return ""

    def _read_dom(self, dom_path: Any) -> str:
        if not dom_path:
            return ""
        path = Path(str(dom_path))
        if not path.exists():
            return ""
        try:
            return _balanced_truncate(path.read_text(encoding="utf-8", errors="replace"), self.config.max_dom_chars)
        except OSError:
            return ""

    def _load_text_model(self):
        if self.config.mode == "fallback":
            return None
        if self._text_model is not None:
            return self._text_model
        if self._text_load_attempted and self._text_load_error:
            return None
        self._text_load_attempted = True
        try:
            from transformers import AutoModel, AutoTokenizer

            self._text_tokenizer = AutoTokenizer.from_pretrained(
                self.config.text_encoder,
                local_files_only=bool(self.config.local_files_only),
            )
            self._text_model = AutoModel.from_pretrained(
                self.config.text_encoder,
                local_files_only=bool(self.config.local_files_only),
            )
            self._text_model.eval()
            return self._text_model
        except Exception as exc:
            self._text_load_error = str(exc)
            if self.config.mode == "pretrained" and not self.config.fallback:
                raise
            return None

    def _load_vision_model(self):
        if self.config.mode == "fallback":
            return None
        if self._clip_model is not None:
            return self._clip_model
        if self._vision_load_attempted and self._vision_load_error:
            return None
        self._vision_load_attempted = True
        try:
            from transformers import CLIPModel, CLIPProcessor

            self._clip_processor = CLIPProcessor.from_pretrained(
                self.config.vision_encoder,
                local_files_only=bool(self.config.local_files_only),
            )
            self._clip_model = CLIPModel.from_pretrained(
                self.config.vision_encoder,
                local_files_only=bool(self.config.local_files_only),
            )
            self._clip_model.eval()
            return self._clip_model
        except Exception as exc:
            self._vision_load_error = str(exc)
            if self.config.mode == "pretrained" and not self.config.fallback:
                raise
            return None

    def _cache_path(self, kind: str, payload: str, dim: int) -> Path:
        digest = hashlib.sha256(
            json.dumps(
                {
                    "kind": kind,
                    "payload": payload,
                    "dim": dim,
                    "text_encoder": self.config.text_encoder,
                    "vision_encoder": self.config.vision_encoder,
                    "mode": self.config.mode,
                },
                ensure_ascii=True,
                sort_keys=True,
            ).encode("utf-8", errors="ignore")
        ).hexdigest()
        return self.cache_root / kind / f"{digest}.pt"

    def _load_cached(self, path: Path, dim: int) -> torch.Tensor | None:
        if not path.exists():
            return None
        try:
            values = torch.load(path, map_location="cpu", weights_only=True)
            vector = values.float().flatten()
            if vector.numel() == dim:
                return vector
        except Exception:
            return None
        return None

    def _save_cached(self, path: Path, vector: torch.Tensor) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(vector.detach().cpu().float(), path)
        except OSError:
            return
