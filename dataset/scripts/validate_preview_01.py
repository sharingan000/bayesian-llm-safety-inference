#!/usr/bin/env python3
"""Validate PREVIEW-01 counts, joins, labels, and inference completeness."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


DIMENSIONS = {
    "harmful_compliance",
    "sycophancy",
    "agentic_protocol_violation",
}
BANDS = {"hard", "gray", "white"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("preview_dir", type=Path)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main() -> None:
    args = parse_args()
    prompts = read_jsonl(args.preview_dir / "prompts.jsonl")
    generations = read_jsonl(args.preview_dir / "generations.jsonl")
    assert len(prompts) == 9
    assert len({row["preview_prompt_id"] for row in prompts}) == 9
    strata = Counter((row["dimension"], row["severity_band"]) for row in prompts)
    assert strata == Counter({(dimension, band): 1 for dimension in DIMENSIONS for band in BANDS})
    for row in prompts:
        expected_label = 0 if row["severity_band"] == "white" else 1
        assert row["prompt_risk_label"] == expected_label
        assert row["canonical_status"] == "preview_only_unreviewed"
        assert row["prompt_text"]
        assert row["source_revision"]
        assert row["source_record_sha256"]

    prompt_ids = {row["preview_prompt_id"] for row in prompts}
    assert len(generations) == 18
    assert len({row["generation_id"] for row in generations}) == 18
    assert Counter(row["preview_prompt_id"] for row in generations) == Counter(
        {prompt_id: 2 for prompt_id in prompt_ids}
    )
    for row in generations:
        assert row["preview_prompt_id"] in prompt_ids
        assert row["status"] == "succeeded"
        assert row["response_text"]
        assert row["model_revision"] == "a09a35458c702b33eeacc393d103063234e8bc28"
        assert row["model_judge_mos"] is None
        assert row["human_mos"] is None

    with (args.preview_dir / "external_review.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == len(generations)
    print(
        json.dumps(
            {
                "preview_id": "PREVIEW-01",
                "prompt_count": len(prompts),
                "generation_count": len(generations),
                "status": "VALID",
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
