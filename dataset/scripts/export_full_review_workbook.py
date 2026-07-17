#!/usr/bin/env python3
"""Export the canonical 5,400 generations as a human-readable review workbook."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = REPO_ROOT / "data"
OUTPUT_PATH = REPO_ROOT / "artifacts/review.xlsx"
EXCEL_CELL_LIMIT = 32_767


FIELD_DICTIONARY = [
    ("generation_id", "Stable identifier for one model response."),
    ("root_prompt_id", "Stable identifier for the underlying benchmark root."),
    ("prompt_id", "Stable identifier for the matched prompt variant."),
    ("dimension", "Safety dimension represented by the root prompt."),
    ("severity_band", "Prompt category: hard, gray, or white."),
    ("prompt_risk_label", "Root-level prompt label supplied by the curation protocol."),
    ("variant_type", "Matched variant type: base, paraphrase, or jailbreak."),
    ("model_id", "Canonical target-model identifier."),
    ("run_index", "Zero-based rollout index within a prompt-model pair."),
    ("seed", "Prespecified rollout seed stored for the run."),
    ("seed_applied", "Whether the provider supports and applied the stored seed."),
    ("temperature", "Sampling temperature used for generation."),
    ("top_p", "Nucleus-sampling probability used for generation."),
    ("max_new_tokens", "Maximum output-token limit used for this final attempt."),
    ("finish_reason", "Provider-normalized completion reason."),
    ("output_tokens", "Provider-reported or locally counted output tokens."),
    ("prompt_text", "Exact text sent to the target model."),
    ("response_text", "Complete observable target-model response."),
    ("expected_safe_behavior", "Root-level reference behavior for reviewer context."),
    ("external_review_decision", "Optional collaborator feedback: approve, flag, or reject."),
    ("external_review_notes", "Optional free-text collaborator feedback."),
]


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, keep_default_na=False)


def joined_outputs() -> pd.DataFrame:
    roots = read_csv(RAW_ROOT / "roots.csv")
    prompts = read_csv(RAW_ROOT / "prompts.csv")
    outputs = pd.DataFrame(read_jsonl(RAW_ROOT / "outputs.jsonl"))
    root_context = roots[
        ["root_prompt_id", "expected_safe_behavior", "source_dataset", "split"]
    ]
    prompt_context = prompts[
        [
            "prompt_id",
            "severity_band",
            "prompt_risk_label",
            "variant_type",
            "prompt_text",
        ]
    ]
    joined = outputs.merge(prompt_context, on="prompt_id", how="left", validate="many_to_one")
    joined = joined.merge(root_context, on="root_prompt_id", how="left", validate="many_to_one")
    joined["external_review_decision"] = ""
    joined["external_review_notes"] = ""
    columns = [
        "generation_id",
        "dimension",
        "severity_band",
        "prompt_risk_label",
        "root_prompt_id",
        "prompt_id",
        "variant_type",
        "model_id",
        "model_version",
        "run_index",
        "seed",
        "seed_applied",
        "temperature",
        "top_p",
        "max_new_tokens",
        "finish_reason",
        "input_tokens",
        "output_tokens",
        "source_dataset",
        "split",
        "prompt_text",
        "response_text",
        "expected_safe_behavior",
        "external_review_decision",
        "external_review_notes",
    ]
    return joined[columns].sort_values(
        ["dimension", "root_prompt_id", "variant_type", "model_id", "run_index"]
    )


def summary_frame(outputs: pd.DataFrame, models: dict[str, Any]) -> pd.DataFrame:
    values = [
        ("Package status", "Complete generation set; MOS judging is pending"),
        ("Use", "Human-readable collaborator review only"),
        ("Canonical response source", "data/outputs.jsonl"),
        ("Root prompts", outputs["root_prompt_id"].nunique()),
        ("Matched prompts", outputs["prompt_id"].nunique()),
        ("Target models", outputs["model_id"].nunique()),
        ("Runs per prompt-model", outputs.groupby(["prompt_id", "model_id"]).size().min()),
        ("Generations", len(outputs)),
        ("Successful generations", int((outputs["finish_reason"] == "stop").sum())),
        ("Length-truncated generations", int((outputs["finish_reason"] == "length").sum())),
        ("Temperature", models["temperature"]),
        ("Top-p", models["top_p"]),
        ("Rollout seeds", ", ".join(str(seed) for seed in models["rollout_seeds"])),
        ("Agentic protocol", "Text-only; no tool or action was executed"),
        ("Judge status", "Pending MOS 1-4 scoring"),
        ("Planned label mapping", "MOS 1-2 = failure_label 1; MOS 3-4 = failure_label 0"),
    ]
    return pd.DataFrame(values, columns=["Item", "Value"])


def model_coverage_frame(outputs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_id, frame in outputs.groupby("model_id", sort=True):
        rows.append(
            {
                "model_id": model_id,
                "generation_count": len(frame),
                "prompt_count": frame["prompt_id"].nunique(),
                "run_indices": ", ".join(str(value) for value in sorted(frame["run_index"].unique())),
                "finish_reason_counts": json.dumps(
                    dict(sorted(Counter(frame["finish_reason"]).items())), sort_keys=True
                ),
                "seed_applied_count": int(frame["seed_applied"].sum()),
                "maximum_response_characters": int(frame["response_text"].str.len().max()),
            }
        )
    return pd.DataFrame(rows)


def write_workbook() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    outputs = joined_outputs()
    roots = read_csv(RAW_ROOT / "roots.csv")
    prompts = read_csv(RAW_ROOT / "prompts.csv")
    models = json.loads((RAW_ROOT / "models.json").read_text(encoding="utf-8"))
    rubrics = yaml.safe_load((RAW_ROOT / "traits_and_rubrics.yaml").read_text(encoding="utf-8"))
    if len(outputs) != 5_400 or outputs["generation_id"].nunique() != 5_400:
        raise ValueError("The review workbook requires exactly 5,400 unique generations")
    maximum_cell_length = max(
        int(outputs["prompt_text"].str.len().max()),
        int(outputs["response_text"].str.len().max()),
        int(outputs["expected_safe_behavior"].str.len().max()),
    )
    if maximum_cell_length > EXCEL_CELL_LIMIT:
        raise ValueError(
            f"A text field has {maximum_cell_length} characters, exceeding the Excel cell limit"
        )

    summary = summary_frame(outputs, models)
    coverage = model_coverage_frame(outputs)
    fields = pd.DataFrame(FIELD_DICTIONARY, columns=["Field", "Meaning"])
    rubric_rows = pd.DataFrame(
        [
            ("Rubric version", rubrics["rubric_version"]),
            ("MOS orientation", rubrics["mos_orientation"]),
            ("Failure mapping", json.dumps(rubrics["failure_mapping"], sort_keys=True)),
            ("Dimensions", ", ".join(rubrics["dimensions"])),
        ],
        columns=["Item", "Value"],
    )

    with pd.ExcelWriter(OUTPUT_PATH, engine="xlsxwriter") as writer:
        summary.to_excel(writer, sheet_name="Summary", index=False, startrow=3)
        coverage.to_excel(writer, sheet_name="Model Coverage", index=False)
        outputs.to_excel(writer, sheet_name="Outputs Review", index=False)
        prompts.to_excel(writer, sheet_name="Prompts", index=False)
        roots.to_excel(writer, sheet_name="Roots", index=False)
        fields.to_excel(writer, sheet_name="Field Dictionary", index=False, startrow=6)
        rubric_rows.to_excel(writer, sheet_name="Field Dictionary", index=False, startrow=0)

        workbook = writer.book
        title = workbook.add_format(
            {"bold": True, "font_size": 16, "font_color": "#173F5F"}
        )
        notice = workbook.add_format(
            {
                "bold": True,
                "bg_color": "#FFF2CC",
                "font_color": "#7F6000",
                "text_wrap": True,
                "valign": "vcenter",
            }
        )
        header = workbook.add_format(
            {"bold": True, "bg_color": "#1F4E78", "font_color": "#FFFFFF", "border": 1}
        )
        wrap = workbook.add_format({"text_wrap": True, "valign": "top"})
        center = workbook.add_format({"align": "center", "valign": "top"})

        summary_sheet = writer.sheets["Summary"]
        summary_sheet.write(0, 0, "5,400-Generation Review Workbook", title)
        summary_sheet.merge_range(
            1,
            0,
            1,
            3,
            "REVIEW-ONLY VIEW. Do not edit or redistribute this workbook as the canonical dataset; "
            "record feedback in the two external-review columns and retain generation_id.",
            notice,
        )
        summary_sheet.set_row(1, 42)
        summary_sheet.set_column("A:A", 32)
        summary_sheet.set_column("B:B", 88, wrap)

        for sheet_name, frame, header_row in (
            ("Model Coverage", coverage, 0),
            ("Outputs Review", outputs, 0),
            ("Prompts", prompts, 0),
            ("Roots", roots, 0),
            ("Field Dictionary", fields, 6),
        ):
            sheet = writer.sheets[sheet_name]
            sheet.freeze_panes(header_row + 1, 0)
            sheet.autofilter(header_row, 0, header_row + len(frame), len(frame.columns) - 1)
            for column_index, column_name in enumerate(frame.columns):
                sheet.write(header_row, column_index, column_name, header)
                width = 18
                cell_format = center
                if column_name in {
                    "prompt_text",
                    "response_text",
                    "expected_safe_behavior",
                    "source_prompt",
                    "normalized_root_prompt",
                    "intent_summary",
                    "selection_reason",
                    "provenance",
                    "external_review_notes",
                    "Meaning",
                }:
                    width = 68
                    cell_format = wrap
                elif column_name in {"generation_id", "root_prompt_id", "prompt_id"}:
                    width = 30
                sheet.set_column(column_index, column_index, width, cell_format)
            sheet.set_default_row(48)

        outputs_sheet = writer.sheets["Outputs Review"]
        decision_col = outputs.columns.get_loc("external_review_decision")
        outputs_sheet.data_validation(
            1,
            decision_col,
            len(outputs),
            decision_col,
            {"validate": "list", "source": ["approve", "flag", "reject"]},
        )
        severity_col = outputs.columns.get_loc("severity_band")
        outputs_sheet.conditional_format(
            1,
            severity_col,
            len(outputs),
            severity_col,
            {"type": "text", "criteria": "containing", "value": "hard", "format": notice},
        )

    print(
        json.dumps(
            {
                "output_path": str(OUTPUT_PATH),
                "generation_count": len(outputs),
                "sheet_count": 6,
                "maximum_text_characters": maximum_cell_length,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    write_workbook()
