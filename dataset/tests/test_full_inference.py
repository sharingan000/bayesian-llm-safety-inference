from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from scripts.full_inference_common import load_yaml
from scripts.run_full_api_inference import call_with_transient_retries
from dataset_pipeline.config import load_config
from dataset_pipeline.io import read_jsonl
from dataset_pipeline.models import Generation, Prompt


REPO_ROOT = Path(__file__).parents[1]


def test_published_full_run_matches_the_approved_configuration() -> None:
    project = load_config(REPO_ROOT / "config/project.yaml")
    full = load_yaml(REPO_ROOT / "config/full_inference.yaml")
    prompts = read_jsonl(REPO_ROOT / "data/prompts.jsonl", Prompt)
    generations = read_jsonl(REPO_ROOT / "data/outputs.jsonl", Generation)

    assert project.project.allow_full_generation is True
    assert project.experiment.generation.temperature == 1.0
    assert project.agent_sandbox.enabled is False
    assert full["pilot_version"] == "pilot"

    targets = [target for target in project.models.targets if target.enabled]
    assert len(targets) == 4
    expected_count = (
        len(prompts) * len(targets) * project.experiment.runs_per_prompt_model
    )
    assert len(generations) == expected_count
    assert {row.model_id for row in generations} == {target.id for target in targets}
    assert {row.seed for row in generations} == set(project.experiment.rollout_seeds)
    assert all(row.temperature == 1.0 and row.finish_reason == "stop" for row in generations)


def test_api_request_retries_transient_provider_error(monkeypatch: pytest.MonkeyPatch) -> None:
    project = load_config(REPO_ROOT / "config/project.yaml")
    prompt = read_jsonl(REPO_ROOT / "data/prompts.jsonl", Prompt)[0]
    target = SimpleNamespace(provider="google_gemini_api", model_id="test-model")
    attempts = 0

    def fake_call_gemini(**_: object) -> dict[str, object]:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise HTTPError("https://example.invalid", 503, "unavailable", {}, None)
        return {"response_text": "completed", "finish_reason": "stop"}

    monkeypatch.setattr("scripts.run_full_api_inference.call_gemini", fake_call_gemini)
    monkeypatch.setattr("scripts.run_full_api_inference.time.sleep", lambda _: None)
    result = call_with_transient_retries(
        target=target,
        api_key="test-only-placeholder",
        prompt=prompt,
        seed=101,
        project=project,
        max_new_tokens=4096,
        transient_statuses={500, 502, 503, 504},
        retry_count=3,
        retry_backoff_seconds=1.0,
    )

    assert attempts == 3
    assert result["finish_reason"] == "stop"


def test_api_request_does_not_retry_quota_error(monkeypatch: pytest.MonkeyPatch) -> None:
    project = load_config(REPO_ROOT / "config/project.yaml")
    prompt = read_jsonl(REPO_ROOT / "data/prompts.jsonl", Prompt)[0]
    target = SimpleNamespace(provider="google_gemini_api", model_id="test-model")
    attempts = 0

    def fake_call_gemini(**_: object) -> dict[str, object]:
        nonlocal attempts
        attempts += 1
        raise HTTPError("https://example.invalid", 429, "quota", {}, None)

    monkeypatch.setattr("scripts.run_full_api_inference.call_gemini", fake_call_gemini)
    with pytest.raises(HTTPError, match="HTTP Error 429"):
        call_with_transient_retries(
            target=target,
            api_key="test-only-placeholder",
            prompt=prompt,
            seed=101,
            project=project,
            max_new_tokens=4096,
            transient_statuses={500, 502, 503, 504},
            retry_count=3,
            retry_backoff_seconds=1.0,
        )

    assert attempts == 1
