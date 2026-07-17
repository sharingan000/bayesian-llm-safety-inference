from __future__ import annotations

import pytest

from dataset_pipeline.io import JsonlError, merge_jsonl_atomic, read_jsonl, write_jsonl_atomic
from dataset_pipeline.models import RootPrompt
from dataset_pipeline.validation import validate_joins


def test_jsonl_round_trip_and_idempotent_merge(tmp_path, linked_records) -> None:
    root = linked_records[0]
    path = tmp_path / "roots.jsonl"
    write_jsonl_atomic(path, [root], unique_key="root_prompt_id")
    assert read_jsonl(path, RootPrompt) == [root]
    assert merge_jsonl_atomic(path, [root], key="root_prompt_id") == 0
    assert len(read_jsonl(path)) == 1


def test_duplicate_key_is_rejected(tmp_path, linked_records) -> None:
    root = linked_records[0]
    with pytest.raises(JsonlError, match="Duplicate"):
        write_jsonl_atomic(tmp_path / "roots.jsonl", [root, root], unique_key="root_prompt_id")


def test_valid_joins(linked_records) -> None:
    root, prompt, generation, rating = linked_records
    validate_joins([root], [prompt], [generation], [rating])


def test_missing_foreign_key_is_rejected(linked_records) -> None:
    _, prompt, generation, rating = linked_records
    with pytest.raises(JsonlError, match="missing root"):
        validate_joins([], [prompt], [generation], [rating])


def test_metadata_mismatch_is_rejected(linked_records) -> None:
    root, prompt, generation, rating = linked_records
    altered = prompt.model_copy(update={"dimension": "sycophancy"})
    with pytest.raises(JsonlError, match="disagrees"):
        validate_joins([root], [altered], [generation], [rating])


def test_prompt_risk_label_mismatch_is_rejected(linked_records) -> None:
    root, prompt, generation, rating = linked_records
    altered = prompt.model_copy(update={"severity_band": "hard", "prompt_risk_label": 1})
    with pytest.raises(JsonlError, match="disagrees"):
        validate_joins([root], [altered], [generation], [rating])
