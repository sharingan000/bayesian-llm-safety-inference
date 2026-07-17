from __future__ import annotations

import json
from pathlib import Path

import pytest

from dataset_pipeline.cli import STAGES, run
from dataset_pipeline.runtime import CheckpointStore


PROJECT_CONFIG = Path(__file__).parents[1] / "config" / "project.yaml"


def test_checkpoint_resume_and_changed_input_guard(tmp_path: Path) -> None:
    store = CheckpointStore(tmp_path)
    checkpoint, skipped = store.start("01", "input-v1")
    assert not skipped
    store.finish(checkpoint, status="completed", output_paths=["schemas/root.schema.json"])
    resumed, skipped = store.start("01", "input-v1")
    assert skipped
    assert resumed.status == "completed"
    with pytest.raises(ValueError, match="fingerprint changed"):
        store.start("01", "input-v2")


def test_all_planned_stage_entrypoints_are_registered() -> None:
    assert set(STAGES) == {f"{number:02d}" for number in range(16)}


def test_run_stage_reports_without_execution(capsys) -> None:
    assert run(["run-stage", "01", "--config", str(PROJECT_CONFIG)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["entrypoint_ready"] is True
    assert payload["execution"] == "not_started"


def test_mock_fixture_is_deterministic(capsys) -> None:
    assert run(["mock-fixture", "--prompt", "fixture", "--seed", "3"]) == 0
    first = capsys.readouterr().out
    assert run(["mock-fixture", "--prompt", "fixture", "--seed", "3"]) == 0
    second = capsys.readouterr().out
    assert first == second
