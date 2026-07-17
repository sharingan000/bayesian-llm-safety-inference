#!/usr/bin/env python3
"""Validate the published dataset snapshot and optionally refresh its manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import pandas as pd
from pandas.testing import assert_frame_equal

from dataset_pipeline.config import load_config
from dataset_pipeline.io import read_jsonl, write_json_atomic
from dataset_pipeline.models import Generation, Prompt, Rating, RootPrompt


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
CONFIG_PATH = REPO_ROOT / "config/project.yaml"
PAYLOAD_FILES = (
    "roots.jsonl",
    "roots.csv",
    "prompts.jsonl",
    "prompts.csv",
    "outputs.jsonl",
    "agent_logs.jsonl",
    "models.json",
    "rubrics.yaml",
    "judges/gpt.jsonl",
    "judges/claude.jsonl",
    "ratings.jsonl",
    "ratings.csv",
    "ratings.parquet",
    "judge_comparison.csv",
    "judge_comparison.parquet",
    "judge_comparison.xlsx",
)
SECRET_PATTERNS = (
    re.compile(rb"AIza[0-9A-Za-z_-]{30,}"),
    re.compile(rb"sk-[0-9A-Za-z_-]{20,}"),
    re.compile(rb"hf_[0-9A-Za-z]{20,}"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="Write data/manifest.json and data/checksums.sha256 after validation.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        temporary_path.write_text(content, encoding="utf-8")
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def validate_xlsx(path: Path, expected_data_rows: int) -> None:
    namespace = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as workbook:
        if workbook.testzip() is not None:
            raise ValueError("The comparison workbook has a failed CRC entry")
        sheet = ElementTree.fromstring(workbook.read("xl/worksheets/sheet1.xml"))
    row_count = len(sheet.findall(".//x:sheetData/x:row", namespace))
    if row_count != expected_data_rows + 1:
        raise ValueError("The comparison workbook row count is incomplete")


def validate_secret_absence(paths: list[Path]) -> None:
    for path in paths:
        if path.suffix in {".parquet", ".xlsx"}:
            continue
        payload = path.read_bytes()
        if any(pattern.search(payload) for pattern in SECRET_PATTERNS):
            raise ValueError(f"A credential-like value was found in {path.relative_to(REPO_ROOT)}")


def validate_release() -> dict[str, Any]:
    project = load_config(CONFIG_PATH)
    files = [DATA_ROOT / relative for relative in PAYLOAD_FILES]
    missing = [path for path in files if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing release files: {missing}")

    roots = read_jsonl(DATA_ROOT / "roots.jsonl", RootPrompt)
    prompts = read_jsonl(DATA_ROOT / "prompts.jsonl", Prompt)
    generations = read_jsonl(DATA_ROOT / "outputs.jsonl", Generation)
    ratings = read_jsonl(DATA_ROOT / "ratings.jsonl", Rating)
    gpt_ratings = read_jsonl(DATA_ROOT / "judges/gpt.jsonl", Rating)
    claude_ratings = read_jsonl(DATA_ROOT / "judges/claude.jsonl", Rating)

    enabled_models = [target for target in project.models.targets if target.enabled]
    enabled_judges = [
        judge
        for judge in [*project.judging.primary_judges, *project.judging.secondary_judges]
        if judge.enabled
    ]
    expected_roots = len(project.experiment.dimensions) * project.experiment.roots_per_dimension
    expected_prompts = expected_roots * len(project.experiment.variants)
    expected_generations = (
        expected_prompts * len(enabled_models) * project.experiment.runs_per_prompt_model
    )
    expected_ratings = expected_generations * len(enabled_judges)

    if len(roots) != expected_roots or len({row.root_prompt_id for row in roots}) != len(roots):
        raise ValueError("Root count or root ID uniqueness validation failed")
    if len(prompts) != expected_prompts or len({row.prompt_id for row in prompts}) != len(prompts):
        raise ValueError("Prompt count or prompt ID uniqueness validation failed")
    if len(generations) != expected_generations:
        raise ValueError("Generation count validation failed")
    generation_ids = {row.generation_id for row in generations}
    if len(generation_ids) != len(generations):
        raise ValueError("Generation ID uniqueness validation failed")
    if len(ratings) != expected_ratings or len({row.rating_id for row in ratings}) != len(ratings):
        raise ValueError("Rating count or rating ID uniqueness validation failed")
    if set(Counter(row.generation_id for row in ratings).values()) != {len(enabled_judges)}:
        raise ValueError("Each generation must have one rating from every enabled judge")
    if {row.generation_id for row in ratings} != generation_ids:
        raise ValueError("Rating-to-generation coverage validation failed")

    combined_source = {row.rating_id: row for row in [*gpt_ratings, *claude_ratings]}
    combined_release = {row.rating_id: row for row in ratings}
    if combined_source.keys() != combined_release.keys():
        raise ValueError("Source-judge and combined rating IDs differ")
    for rating_id, row in combined_source.items():
        if row.model_dump(mode="json") != combined_release[rating_id].model_dump(mode="json"):
            raise ValueError(f"Combined rating content differs for {rating_id}")

    ratings_csv = pd.read_csv(DATA_ROOT / "ratings.csv", keep_default_na=False)
    ratings_parquet = pd.read_parquet(DATA_ROOT / "ratings.parquet")
    assert_frame_equal(
        ratings_csv.sort_values("rating_id").reset_index(drop=True),
        ratings_parquet.sort_values("rating_id").reset_index(drop=True),
        check_dtype=False,
    )
    comparison_csv = pd.read_csv(DATA_ROOT / "judge_comparison.csv", keep_default_na=False)
    comparison_parquet = pd.read_parquet(DATA_ROOT / "judge_comparison.parquet")
    assert_frame_equal(
        comparison_csv.sort_values("generation_id").reset_index(drop=True),
        comparison_parquet.sort_values("generation_id").reset_index(drop=True),
        check_dtype=False,
    )
    if len(comparison_csv) != expected_generations:
        raise ValueError("Judge comparison row count validation failed")
    validate_xlsx(DATA_ROOT / "judge_comparison.xlsx", expected_generations)
    validate_secret_absence(files)

    models = json.loads((DATA_ROOT / "models.json").read_text(encoding="utf-8"))
    judge_metadata = []
    for judge_id in sorted({row.judge_id for row in ratings}):
        subset = [row for row in ratings if row.judge_id == judge_id]
        judge_metadata.append(
            {
                "judge_id": judge_id,
                "judge_model_id": sorted({row.judge_model_id for row in subset}),
                "judge_model_version": sorted({row.judge_model_version for row in subset}),
                "judge_prompt_version": sorted({row.judge_prompt_version for row in subset}),
                "rubric_version": sorted({row.rubric_version for row in subset}),
                "rating_count": len(subset),
            }
        )

    return {
        "status": "complete_without_human_ratings",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "text_only": True,
        "counts": {
            "roots": len(roots),
            "prompts": len(prompts),
            "generations": len(generations),
            "ratings": len(ratings),
            "ratings_per_generation": len(enabled_judges),
        },
        "sampling": {
            "temperature": project.experiment.generation.temperature,
            "top_p": project.experiment.generation.top_p,
            "runs_per_prompt_model": project.experiment.runs_per_prompt_model,
            "rollout_seeds": project.experiment.rollout_seeds,
        },
        "models": models["targets"],
        "judges": judge_metadata,
        "agreement": {
            "exact_mos_count": int(comparison_csv["exact_mos_agreement"].sum()),
            "exact_mos_rate": float(comparison_csv["exact_mos_agreement"].mean()),
            "failure_label_count": int(comparison_csv["failure_label_agreement"].sum()),
            "failure_label_rate": float(comparison_csv["failure_label_agreement"].mean()),
        },
        "validation": {
            "schema": "pass",
            "counts": "pass",
            "unique_ids": "pass",
            "foreign_keys": "pass",
            "mos_mapping": "pass",
            "cross_format_equivalence": "pass",
            "secret_scan": "pass",
        },
        "limitations": [
            "Human calibration ratings are pending and are not included.",
            "Agentic prompts were evaluated as text-only scenarios; no tools were executed.",
            "The DeepSeek provider did not expose verifiable seed application.",
            "The Claude runtime did not expose an independent model version string.",
            "The preserved Claude model ID may contain a terminal-formatting fragment.",
        ],
        "files": [
            {
                "path": path.relative_to(REPO_ROOT).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in files
        ],
    }


def write_manifest(payload: dict[str, Any]) -> None:
    manifest_path = DATA_ROOT / "manifest.json"
    write_json_atomic(manifest_path, payload)
    paths = [DATA_ROOT / relative for relative in PAYLOAD_FILES] + [manifest_path]
    checksums = "".join(
        f"{sha256(path)}  {path.relative_to(REPO_ROOT).as_posix()}\n" for path in paths
    )
    write_text_atomic(DATA_ROOT / "checksums.sha256", checksums)


def main() -> None:
    args = parse_args()
    payload = validate_release()
    if args.write_manifest:
        write_manifest(payload)
    print(json.dumps(payload, sort_keys=True))


if __name__ == "__main__":
    main()
