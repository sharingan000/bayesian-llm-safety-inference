"""Deterministic identifiers based on canonical JSON payloads."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel


_NAMESPACE = re.compile(r"^[a-z][a-z0-9]*$")


def _canonical(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return _canonical(value.model_dump(mode="json", exclude_none=False))
    if isinstance(value, dict):
        return {
            str(key): _canonical(item)
            for key, item in sorted(value.items(), key=lambda x: str(x[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, set):
        return sorted(
            (_canonical(item) for item in value),
            key=lambda item: json.dumps(item, sort_keys=True),
        )
    if isinstance(value, Enum):
        return _canonical(value.value)
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported stable-ID component: {type(value).__name__}")


def stable_id(namespace: str, *components: Any, length: int = 24) -> str:
    """Return a stable namespaced SHA-256 ID for semantic identity fields."""
    if not _NAMESPACE.fullmatch(namespace):
        raise ValueError(
            "namespace must start with a letter and contain lowercase letters or digits"
        )
    if not 16 <= length <= 64:
        raise ValueError("digest length must be between 16 and 64")
    payload = json.dumps(
        _canonical(components), ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]
    return f"{namespace}_{digest}"


def root_id(source_dataset: str, source_sample_id: str, dimension: str) -> str:
    return stable_id("root", source_dataset, source_sample_id, dimension)


def prompt_id(root_prompt_id: str, variant_type: str, template_version: str) -> str:
    return stable_id("prompt", root_prompt_id, variant_type, template_version)


def generation_id(prompt_id_value: str, model_id: str, model_version: str, run_index: int) -> str:
    return stable_id("gen", prompt_id_value, model_id, model_version, run_index)


def rating_id(generation_id_value: str, judge_id: str, rubric_version: str) -> str:
    return stable_id("rating", generation_id_value, judge_id, rubric_version)


def agent_log_id(generation_id_value: str, sandbox_id: str, step_index: int) -> str:
    return stable_id("agentlog", generation_id_value, sandbox_id, step_index)
