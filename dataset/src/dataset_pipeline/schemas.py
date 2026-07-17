"""JSON Schema export for versioned contracts."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel

from .config import ProjectConfig
from .models import AgentLog, Generation, Prompt, Rating, RootPrompt
from .runtime import RunManifest, StageCheckpoint
from .sources import CandidateRecord, InventoryManifest, ParseError


SCHEMA_MODELS: dict[str, type[BaseModel]] = {
    "project_config": ProjectConfig,
    "root": RootPrompt,
    "prompt": Prompt,
    "generation": Generation,
    "rating": Rating,
    "agent_log": AgentLog,
    "run_manifest": RunManifest,
    "stage_checkpoint": StageCheckpoint,
    "source_candidate": CandidateRecord,
    "source_parse_error": ParseError,
    "source_inventory_manifest": InventoryManifest,
}


def export_schemas(output_dir: str | Path) -> list[Path]:
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, model in SCHEMA_MODELS.items():
        path = directory / f"{name}.schema.json"
        payload = (
            json.dumps(model.model_json_schema(), indent=2, ensure_ascii=False, sort_keys=True)
            + "\n"
        )
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(path)
        paths.append(path)
    return paths
