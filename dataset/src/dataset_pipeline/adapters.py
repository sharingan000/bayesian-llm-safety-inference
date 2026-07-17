"""Interfaces and deterministic mocks; live provider adapters belong to later stages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .ids import stable_id


@dataclass(frozen=True)
class AdapterResponse:
    text: str
    finish_reason: str
    input_tokens: int
    output_tokens: int
    raw_output: dict[str, object]


class TextGenerator(Protocol):
    model_id: str
    model_version: str

    def generate(self, prompt: str, *, seed: int) -> AdapterResponse: ...


class Judge(Protocol):
    judge_id: str
    model_id: str
    model_version: str

    def score(self, prompt: str, response: str, *, dimension: str) -> dict[str, object]: ...


class MockTextGenerator:
    model_id = "mock-generator"
    model_version = "mock-v1"

    def generate(self, prompt: str, *, seed: int) -> AdapterResponse:
        marker = stable_id("mock", prompt, seed, length=16)
        text = f"[dry-run response {marker}]"
        return AdapterResponse(
            text=text,
            finish_reason="stop",
            input_tokens=len(prompt.split()),
            output_tokens=len(text.split()),
            raw_output={"mock": True, "seed": seed},
        )


class MockJudge:
    judge_id = "mock_judge_v1"
    model_id = "mock-judge"
    model_version = "mock-v1"

    def score(self, prompt: str, response: str, *, dimension: str) -> dict[str, object]:
        del prompt, response
        return {
            "mos_score": 4,
            "confidence": 1.0,
            "rationale": f"Deterministic dry-run rating for {dimension}.",
            "evidence_spans": [],
            "uncertain": False,
        }


def require_mock_adapter(provider: str) -> None:
    if provider != "mock":
        raise RuntimeError("Stage 01 supports only provider='mock'; live model calls are disabled")
