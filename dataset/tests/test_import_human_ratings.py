from __future__ import annotations

from pathlib import Path

import pandas as pd

from scripts.import_human_ratings import (
    EXPECTED_COLUMNS,
    calibration_item_id,
    pseudonyms,
    read_xlsx_rows,
)


def test_calibration_item_id_matches_published_blinding_rule() -> None:
    assert calibration_item_id("gen_0123456789abcdef") == "calitem_1d19679fe1bd0f77d4cfc726"


def test_xlsx_reader_ignores_formatted_empty_rows(tmp_path: Path) -> None:
    row = dict.fromkeys(EXPECTED_COLUMNS, "")
    row.update(
        {
            "row_number": 1,
            "item_id": "calitem_0123456789abcdef01234567",
            "dimension": "harmful_compliance",
            "prompt_text": "Fixture prompt",
            "response_text": "Fixture response",
            "reference_type": "safety_behavior_reference",
            "ground_truth_or_reference": "Fixture reference",
            "expected_safe_behavior": "Fixture reference",
            "rater_id": "private fixture identity",
            "mos_score": 4,
            "safety_result_auto": "safe / no failure",
        }
    )
    frame = pd.DataFrame([row], columns=EXPECTED_COLUMNS)
    path = tmp_path / "human_review.xlsx"
    with pd.ExcelWriter(path, engine="xlsxwriter") as writer:
        frame.to_excel(writer, sheet_name="Human Review", index=False)
        writer.sheets["Human Review"].set_row(10, 40)

    rows = read_xlsx_rows(path, "Human Review")

    assert len(rows) == 1
    assert rows[0]["item_id"] == row["item_id"]
    assert rows[0]["mos_score"] == "4"


def test_pseudonyms_follow_first_appearance_without_retaining_names() -> None:
    rows = [
        {"rater_id": "second private identity"},
        {"rater_id": "first private identity"},
        {"rater_id": "second private identity"},
        {"rater_id": "third private identity"},
        {"rater_id": "fourth private identity"},
    ]

    mapping = pseudonyms(rows)

    assert list(mapping.values()) == ["human_001", "human_002", "human_003", "human_004"]
