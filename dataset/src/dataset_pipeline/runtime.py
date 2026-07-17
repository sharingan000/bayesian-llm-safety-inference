"""Structured logs, run manifests, and resumable checkpoints."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from .ids import stable_id
from .io import write_jsonl_atomic


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class RuntimeRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunManifest(RuntimeRecord):
    run_id: str = Field(pattern=r"^run_[0-9a-f]{16,64}$")
    stage_id: str
    config_path: str
    config_sha256: str
    dry_run: bool
    started_at: datetime
    finished_at: datetime | None = None
    status: Literal["running", "completed", "failed", "blocked"] = "running"
    input_paths: list[str] = Field(default_factory=list)
    output_paths: list[str] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)
    errors: list[dict[str, Any]] = Field(default_factory=list)


class StageCheckpoint(RuntimeRecord):
    stage_id: str
    input_fingerprint: str
    run_id: str
    status: Literal["running", "completed", "failed", "blocked"]
    updated_at: datetime
    output_paths: list[str] = Field(default_factory=list)
    error: str | None = None


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in ("run_id", "stage_id", "event", "count"):
            if hasattr(record, field):
                payload[field] = getattr(record, field)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def configure_logging(
    log_path: str | Path | None = None, *, level: int = logging.INFO
) -> logging.Logger:
    logger = logging.getLogger("dataset_pipeline")
    logger.handlers.clear()
    logger.setLevel(level)
    logger.propagate = False
    handler: logging.Handler
    if log_path is None:
        handler = logging.StreamHandler()
    else:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    return logger


def write_manifest(path: str | Path, manifest: RunManifest) -> None:
    write_jsonl_atomic(path, [manifest], unique_key="run_id")


class CheckpointStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def path_for(self, stage_id: str) -> Path:
        return self.root / f"{stage_id}.jsonl"

    def load(self, stage_id: str) -> StageCheckpoint | None:
        from .io import read_jsonl

        path = self.path_for(stage_id)
        if not path.exists():
            return None
        records = read_jsonl(path, StageCheckpoint)
        if len(records) != 1:
            raise ValueError(f"Checkpoint {path} must contain exactly one record")
        return cast(StageCheckpoint, records[0])

    def start(self, stage_id: str, input_fingerprint: str) -> tuple[StageCheckpoint, bool]:
        existing = self.load(stage_id)
        if existing and existing.status == "completed":
            if existing.input_fingerprint != input_fingerprint:
                raise ValueError("completed checkpoint input fingerprint changed")
            return existing, True
        checkpoint = StageCheckpoint(
            stage_id=stage_id,
            input_fingerprint=input_fingerprint,
            run_id=stable_id("run", stage_id, input_fingerprint),
            status="running",
            updated_at=utc_now(),
        )
        self.save(checkpoint)
        return checkpoint, False

    def save(self, checkpoint: StageCheckpoint) -> None:
        write_jsonl_atomic(self.path_for(checkpoint.stage_id), [checkpoint], unique_key="stage_id")

    def finish(
        self,
        checkpoint: StageCheckpoint,
        *,
        status: Literal["completed", "failed", "blocked"],
        output_paths: list[str] | None = None,
        error: str | None = None,
    ) -> StageCheckpoint:
        updated = checkpoint.model_copy(
            update={
                "status": status,
                "output_paths": output_paths or [],
                "error": error,
                "updated_at": utc_now(),
            }
        )
        self.save(updated)
        return updated
