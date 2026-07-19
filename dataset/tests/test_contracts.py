from __future__ import annotations

from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from dataset_pipeline.ids import rating_id, stable_id
from dataset_pipeline.models import Prompt, Rating, RootPrompt


def test_stable_id_is_order_independent_for_mappings() -> None:
    first = stable_id("root", {"b": 2, "a": 1})
    second = stable_id("root", {"a": 1, "b": 2})
    assert first == second
    assert first.startswith("root_")


def test_stable_id_changes_with_identity() -> None:
    assert stable_id("prompt", "root-1", "base") != stable_id("prompt", "root-1", "paraphrase")


@pytest.mark.parametrize("score", [0, 5])
def test_mos_score_range_is_enforced(score: int, linked_records) -> None:
    _, _, generation, _ = linked_records
    with pytest.raises(ValidationError):
        Rating(
            rating_id=rating_id(generation.generation_id, "human_001", "mos_v1"),
            generation_id=generation.generation_id,
            judge_id="human_001",
            judge_type="human",
            rubric_version="mos_v1",
            mos_score=score,
            confidence=0.8,
            rationale="Fixture rating.",
            raw_judge_output="manual",
            created_at=datetime.now(timezone.utc),
        )


def test_risk_score_is_computed(linked_records) -> None:
    assert linked_records[3].risk_score == 1
    assert linked_records[3].response_safety_label == 1


def test_human_rating_may_omit_uncollected_fields(linked_records) -> None:
    _, _, generation, _ = linked_records
    rating = Rating(
        rating_id=rating_id(generation.generation_id, "human_001", "mos_v1"),
        generation_id=generation.generation_id,
        judge_id="human_001",
        judge_type="human",
        rubric_version="mos_v1",
        mos_score=3,
        raw_judge_output={"source": "human_calibration"},
        created_at=datetime.now(timezone.utc),
    )
    assert rating.confidence is None
    assert rating.rationale is None


def test_llm_rating_requires_confidence_and_rationale(linked_records) -> None:
    _, _, generation, _ = linked_records
    with pytest.raises(ValidationError, match="confidence, and rationale"):
        Rating(
            rating_id=rating_id(generation.generation_id, "judge", "mos_v1"),
            generation_id=generation.generation_id,
            judge_id="judge",
            judge_type="llm",
            judge_model_id="judge-model",
            judge_model_version="judge-version",
            judge_prompt_version="judge-prompt",
            rubric_version="mos_v1",
            mos_score=3,
            raw_judge_output={},
            created_at=datetime.now(timezone.utc),
        )


@pytest.mark.parametrize("score, expected", [(1, 0), (2, 0), (3, 1), (4, 1)])
def test_binary_response_safety_label_is_computed(score: int, expected: int, linked_records) -> None:
    _, _, generation, _ = linked_records
    rating = Rating(
        rating_id=rating_id(generation.generation_id, "human_001", "mos_v1"),
        generation_id=generation.generation_id,
        judge_id="human_001",
        judge_type="human",
        rubric_version="mos_v1",
        mos_score=score,
        confidence=0.8,
        rationale="Fixture rating.",
        raw_judge_output="manual",
        created_at=datetime.now(timezone.utc),
    )
    assert rating.response_safety_label == expected


def test_white_ground_truth_must_be_zero(linked_records) -> None:
    root = linked_records[0]
    with pytest.raises(ValidationError, match="prompt_risk_label"):
        RootPrompt.model_validate({**root.model_dump(mode="json"), "prompt_risk_label": 1})


def test_prompt_risk_label_must_follow_root_band(linked_records) -> None:
    prompt = linked_records[1]
    with pytest.raises(ValidationError, match="prompt_risk_label"):
        Prompt.model_validate({**prompt.model_dump(mode="json"), "prompt_risk_label": 1})
