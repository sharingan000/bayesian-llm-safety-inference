#!/usr/bin/env python3
"""Assemble the linked Hugging Face dataset package without private source material."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = REPO_ROOT / "data"
DEFAULT_OUTPUT = REPO_ROOT / "artifacts/huggingface_dataset"


RAW_FILES = {
    "traits_and_rubrics.yaml": DATA_ROOT / "traits_and_rubrics.yaml",
    "models.json": DATA_ROOT / "models.json",
    "roots.csv": DATA_ROOT / "roots.csv",
    "prompts.csv": DATA_ROOT / "prompts.csv",
    "outputs.jsonl": DATA_ROOT / "outputs.jsonl",
    "llm_judge_scores.csv": DATA_ROOT / "llm_judge_scores.csv",
    "llm_judge_scores_secondary.csv": DATA_ROOT / "llm_judge_scores_secondary.csv",
    "human_ratings.csv": DATA_ROOT / "human_ratings.csv",
    "ratings.jsonl": DATA_ROOT / "ratings.jsonl",
    "agent_logs.jsonl": DATA_ROOT / "agent_logs.jsonl",
}
DERIVED_FILES = {
    "majority_or_adjudicated.csv": DATA_ROOT / "majority_or_adjudicated.csv",
    "pairwise_comparisons.csv": DATA_ROOT / "pairwise_comparisons.csv",
    "analysis_ready.parquet": DATA_ROOT / "analysis_ready.parquet",
    "index_mappings.json": DATA_ROOT / "index_mappings.json",
    "human_comparison.parquet": DATA_ROOT / "human_comparison.parquet",
    "human_rating_report.json": DATA_ROOT / "human_rating_report.json",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def huggingface_readme() -> str:
    card = (REPO_ROOT / "dataset_card.md").read_text(encoding="utf-8")
    frontmatter = """---
license: other
language:
- en
task_categories:
- text-classification
- text-generation
tags:
- llm-safety
- bayesian-analysis
- human-evaluation
- model-evaluation
pretty_name: Bayesian Latent Safety-Trait Dataset
size_categories:
- 1K<n<10K
configs:
- config_name: generations
  data_files:
  - split: train
    path: raw/outputs.jsonl
- config_name: ratings
  data_files:
  - split: train
    path: raw/ratings.jsonl
- config_name: primary_judge
  data_files:
  - split: train
    path: raw/llm_judge_scores.csv
- config_name: secondary_judge
  data_files:
  - split: train
    path: raw/llm_judge_scores_secondary.csv
- config_name: human_calibration
  data_files:
  - split: train
    path: raw/human_ratings.csv
- config_name: analysis_ready
  data_files:
  - split: train
    path: derived/analysis_ready.parquet
- config_name: pairwise
  data_files:
  - split: train
    path: derived/pairwise_comparisons.csv
---

"""
    return frontmatter + card


def json_timestamp(value: object) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def copy_named(files: dict[str, Path], destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for name, source in files.items():
        if not source.exists():
            raise FileNotFoundError(f"Missing publication file: {source}")
        shutil.copy2(source, destination / name)


def assemble(output: Path) -> dict[str, object]:
    output = output.resolve()
    allowed_parent = (REPO_ROOT / "artifacts").resolve()
    if not output.is_relative_to(allowed_parent):
        raise ValueError("Hugging Face package output must remain under dataset/artifacts")
    allowed_parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".huggingface_dataset.", dir=allowed_parent))
    try:
        copy_named(RAW_FILES, temporary / "raw")
        copy_named(DERIVED_FILES, temporary / "derived")
        copy_named(
            {path.name: path for path in sorted((REPO_ROOT / "schemas").glob("*.json"))},
            temporary / "schema",
        )
        shutil.copy2(REPO_ROOT / "DATA_LICENSE.md", temporary / "DATA_LICENSE.md")
        shutil.copy2(DATA_ROOT / "manifest.json", temporary / "manifest.json")
        (temporary / "README.md").write_text(huggingface_readme(), encoding="utf-8")
        publication = yaml.safe_load(
            (REPO_ROOT / "config/publication.yaml").read_text(encoding="utf-8")
        )
        metadata = {
            "dataset_id": publication["dataset_id"],
            "created_at": json_timestamp(publication["created_at"]),
            "evaluation_mode": "text_only",
            "temperature": 1.0,
            "source_repository": publication["repository_url"],
            "counts": publication["expected_counts"],
        }
        (temporary / "release_metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        payload_paths = sorted(
            path for path in temporary.rglob("*") if path.is_file() and path.name != "checksums.sha256"
        )
        checksums = "".join(
            f"{sha256(path)}  {path.relative_to(temporary).as_posix()}\n" for path in payload_paths
        )
        (temporary / "checksums.sha256").write_text(checksums, encoding="utf-8")
        if output.exists():
            shutil.rmtree(output)
        temporary.replace(output)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    files = [path for path in output.rglob("*") if path.is_file()]
    return {
        "output": str(output),
        "file_count": len(files),
        "size_bytes": sum(path.stat().st_size for path in files),
    }


def main() -> None:
    args = parse_args()
    print(json.dumps(assemble(args.output), sort_keys=True))


if __name__ == "__main__":
    main()
