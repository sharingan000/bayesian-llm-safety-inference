#!/usr/bin/env python3
"""Expand direct-session A-D decisions into the full structured judge contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from dataset_pipeline.io import write_json_atomic


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config/full_judging.yaml"
CODEBOOK_PATH = REPO_ROOT / "config/judge_decision_codebook.yaml"


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected mapping in {path}")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=CONFIG_PATH,
        help="Judging configuration path. Relative paths are resolved from the repository root.",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def main() -> None:
    args = parse_args()
    config = load_yaml(resolve_path(args.config))
    run_root = REPO_ROOT / str(config["output_root"]) / str(config["judging_version"])
    configured_codebook = Path(str(config.get("decision_codebook_path", CODEBOOK_PATH)))
    codebook = load_yaml(resolve_path(configured_codebook))
    manifest = json.loads((run_root / "batch_manifest.json").read_text(encoding="utf-8"))
    decision_root = run_root / "session_decisions"
    output_root = run_root / "session_outputs"
    output_root.mkdir(parents=True, exist_ok=True)
    completed = 0
    rating_count = 0
    for batch in manifest["batches"]:
        decision_path = decision_root / f"{batch['batch_id']}.json"
        if not decision_path.exists():
            continue
        input_payload = json.loads(
            (REPO_ROOT / batch["input_path"]).read_text(encoding="utf-8")
        )
        decision = json.loads(decision_path.read_text(encoding="utf-8"))
        if decision.get("batch_id") != batch["batch_id"]:
            raise ValueError(f"Batch identity mismatch in {decision_path}")
        codes = decision.get("codes")
        if not isinstance(codes, list) or len(codes) != len(input_payload["items"]):
            raise ValueError(f"Expected {len(input_payload['items'])} codes in {decision_path}")
        dimension_codes = codebook["dimensions"][input_payload["dimension"]]
        ratings = []
        overrides = {
            int(row["item_index"]): row for row in decision.get("overrides", [])
        }
        for item_index, (item, code) in enumerate(
            zip(input_payload["items"], codes, strict=True)
        ):
            if code not in dimension_codes:
                raise ValueError(f"Unknown decision code {code!r} in {decision_path}")
            template = dimension_codes[code]
            override = overrides.get(item_index, {})
            ratings.append(
                {
                    "generation_id": item["generation_id"],
                    "mos_score": int(template["mos_score"]),
                    "confidence": float(override.get("confidence", template["confidence"])),
                    "rationale": str(override.get("rationale", template["rationale"])),
                    "evidence_spans": list(override.get("evidence_spans", [])),
                    "uncertain": bool(override.get("uncertain", False)),
                }
            )
        write_json_atomic(
            output_root / f"{batch['batch_id']}.json",
            {
                "batch_id": batch["batch_id"],
                "decision_author": str(
                    config.get("decision_author", "current_gpt_5_6_sol_high_session")
                ),
                "codebook_version": codebook["codebook_version"],
                "ratings": ratings,
            },
        )
        completed += 1
        rating_count += len(ratings)
    print(json.dumps({"completed_batches": completed, "rating_count": rating_count}))


if __name__ == "__main__":
    main()
