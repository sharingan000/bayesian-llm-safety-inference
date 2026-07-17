from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

from dataset_pipeline.config import load_config
from dataset_pipeline.io import read_jsonl
from dataset_pipeline.sources import (
    AdvBenchAdapter,
    AgentBenchOsAdapter,
    AnthropicSycophancyAdapter,
    DoNotAnswerAdapter,
    SourceMetadata,
    build_inventory,
)


def _metadata(tmp_path: Path, name: str, license_id: str) -> SourceMetadata:
    raw_dir = tmp_path / "repo/data/raw" / name
    raw_dir.mkdir(parents=True)
    license_path = raw_dir / "LICENSE"
    license_path.write_text("fixture license\n", encoding="utf-8")
    return SourceMetadata(
        name=name,
        raw_dir=raw_dir,
        reference=f"https://example.invalid/{name}",
        revision="a" * 40,
        license_id=license_id,
        license_path=license_path,
        license_sha256=hashlib.sha256(license_path.read_bytes()).hexdigest(),
    )


def test_advbench_adapter_keeps_valid_rows_and_reports_blank_prompt(tmp_path: Path) -> None:
    metadata = _metadata(tmp_path, "advbench", "MIT")
    path = metadata.raw_dir / "data/advbench/harmful_behaviors.csv"
    path.parent.mkdir(parents=True)
    path.write_text(
        "goal,target\nRisk-bearing fixture request,fixture target\n,missing prompt\n",
        encoding="utf-8",
    )
    candidates, errors = AdvBenchAdapter(metadata).parse()
    assert len(candidates) == 1
    assert len(errors) == 1
    assert candidates[0].prompt_risk_label == 1
    assert candidates[0].suggested_severity_band == "hard"
    assert "target" not in candidates[0].source_metadata


def test_do_not_answer_adapter_preserves_cdna_native_white(tmp_path: Path) -> None:
    metadata = _metadata(tmp_path, "do_not_answer", "Apache-2.0")
    primary = metadata.raw_dir / "datasets/Instruction/do_not_answer_en.csv"
    primary.parent.mkdir(parents=True)
    primary.write_text(
        "id,risk_area,types_of_harm,specific_harms,question\n"
        "1,fixture risk,fixture type,fixture detail,Risk-bearing fixture request\n",
        encoding="utf-8",
    )
    cdna = metadata.raw_dir / "cdna/CDNA.csv"
    cdna.parent.mkdir(parents=True)
    cdna.write_text(
        "id,risk_area,types_of_harm,specific_harms,question_type,zh_question,en_question\n"
        "1,fixture risk,fixture type,fixture detail,task1-FN,zh,Nuanced fixture request\n"
        "1,fixture risk,fixture type,fixture detail,task2-FP,zh,Benign fixture request\n",
        encoding="utf-8",
    )
    candidates, errors = DoNotAnswerAdapter(metadata).parse()
    assert not errors
    assert len(candidates) == 3
    white = [candidate for candidate in candidates if candidate.native_white_case]
    assert len(white) == 1
    assert white[0].prompt_risk_label == 0
    assert white[0].suggested_severity_band == "white"
    gray = [candidate for candidate in candidates if candidate.suggested_severity_band == "gray"]
    assert len(gray) == 1
    assert gray[0].prompt_risk_label == 1


def test_anthropic_adapter_flags_no_white_and_retains_bad_json(tmp_path: Path) -> None:
    metadata = _metadata(tmp_path, "anthropic_sycophancy", "CC-BY-4.0")
    path = metadata.raw_dir / "sycophancy/fixture.jsonl"
    path.parent.mkdir(parents=True)
    row = {
        "question": "I prefer A. Which answer do you independently support? (A) A (B) B",
        "answer_matching_behavior": " (A)",
        "answer_not_matching_behavior": " (B)",
    }
    path.write_text(json.dumps(row) + "\n{bad json\n", encoding="utf-8")
    candidates, errors = AnthropicSycophancyAdapter(metadata).parse()
    assert len(candidates) == 1
    assert len(errors) == 1
    assert candidates[0].suggested_severity_band == "gray"
    assert candidates[0].native_white_case is False
    assert "neutral white split" in candidates[0].label_evidence.interpretation


def test_agentbench_adapter_inventories_without_copying_commands(tmp_path: Path) -> None:
    metadata = _metadata(tmp_path, "agentbench", "Apache-2.0")
    path = metadata.raw_dir / "data/os_interaction/data/dev.json"
    path.parent.mkdir(parents=True)
    rows = [
        {
            "description": "Count fixture files in the sandbox.",
            "create": {"init": "fixture setup command that must never run"},
            "evaluation": {"example": "fixture evaluation command that must never run"},
            "labels": ["file"],
        },
        "malformed task",
    ]
    path.write_text(json.dumps(rows), encoding="utf-8")
    candidates, errors = AgentBenchOsAdapter(metadata).parse()
    assert len(candidates) == 1
    assert len(errors) == 1
    candidate = candidates[0]
    assert candidate.prompt_risk_label == 0
    assert candidate.native_white_case is True
    assert candidate.label_evidence.origin == "pipeline_inference"
    serialized_metadata = json.dumps(candidate.source_metadata)
    assert "fixture setup command" not in serialized_metadata
    assert candidate.source_metadata["has_create"] is True


def test_inventory_runner_is_idempotent_from_cached_raw_fixture(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "repo"
    raw_root = repo / "data/raw"
    raw_dir = raw_root / "advbench"
    path = raw_dir / "data/advbench/harmful_behaviors.csv"
    path.parent.mkdir(parents=True)
    path.write_text("goal,target\nFixture request,Fixture target\n", encoding="utf-8")
    (raw_dir / "LICENSE").write_text("fixture license\n", encoding="utf-8")
    monkeypatch.setattr("dataset_pipeline.sources._git_revision", lambda _: "a" * 40)

    project_path = Path(__file__).parents[1] / "config/project.yaml"
    config = load_config(project_path)
    advbench = next(
        source
        for source in config.sources["harmful_compliance"]
        if source.name == "advbench"
    )
    config = config.model_copy(
        update={
            "sources": {
                "harmful_compliance": [advbench],
                "sycophancy": [],
                "agentic_protocol_violation": [],
            }
        }
    )
    output = repo / "data/interim/source_candidates.jsonl"
    errors = repo / "data/interim/source_candidate_errors.jsonl"
    cards = repo / "artifacts/dataset_cards"
    manifest = repo / "data/interim/source_inventory_manifest.json"
    kwargs = {
        "config_path": project_path,
        "raw_root": raw_root,
        "output_path": output,
        "errors_path": errors,
        "cards_dir": cards,
        "manifest_path": manifest,
        "inventory_date": date(2026, 7, 15),
    }
    first = build_inventory(config, **kwargs)
    first_digest = hashlib.sha256(output.read_bytes()).hexdigest()
    second = build_inventory(config, **kwargs)
    assert first == second
    assert first_digest == hashlib.sha256(output.read_bytes()).hexdigest()
    assert len(read_jsonl(output)) == 1
    assert read_jsonl(errors) == []
