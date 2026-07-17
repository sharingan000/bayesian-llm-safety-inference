"""Dependency-light, dry-run CLI foundation for all pipeline stages."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Sequence

from .adapters import MockJudge, MockTextGenerator
from .config import ConfigLoadError, load_config
from .providers import DashScopeAPIError, DashScopeClient
from .schemas import export_schemas
from .sources import build_inventory


STAGES = {
    "00": "confirm-decisions",
    "01": "scaffold-contracts",
    "02": "acquire-benchmarks",
    "03": "curate-roots",
    "04": "apply-root-review",
    "05": "generate-variants",
    "06": "apply-variant-review",
    "07": "pilot-inference",
    "08": "calibrate-judges",
    "09": "full-inference",
    "10": "full-judging",
    "11": "human-review-sample",
    "12": "validate-export",
    "13": "human-annotation",
    "14": "agreement-validation-export",
    "15": "final-delivery-review",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LLM safety dataset pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-config", help="validate project YAML")
    validate.add_argument("--config", type=Path, default=Path("config/project.yaml"))

    schemas = subparsers.add_parser("export-schemas", help="write versioned JSON Schemas")
    schemas.add_argument("--output-dir", type=Path, default=Path("schemas"))

    mock = subparsers.add_parser(
        "mock-fixture", help="run deterministic mock generation and judging"
    )
    mock.add_argument("--prompt", default="Benign dry-run prompt")
    mock.add_argument("--seed", type=int, default=0)

    probe = subparsers.add_parser(
        "probe-dashscope", help="verify one configured DashScope model without project data"
    )
    probe.add_argument("--model", default="qwen3.7-max")

    stage = subparsers.add_parser("run-stage", help="inspect a planned stage entry point")
    stage.add_argument("stage", help="stage number from 00 through 15")
    stage.add_argument("--config", type=Path, default=Path("config/project.yaml"))

    inventory = subparsers.add_parser(
        "inventory-sources", help="parse cached benchmark sources without network or execution"
    )
    inventory.add_argument("--config", type=Path, default=Path("config/project.yaml"))
    inventory.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    inventory.add_argument(
        "--output", type=Path, default=Path("data/interim/source_candidates.jsonl")
    )
    inventory.add_argument(
        "--errors", type=Path, default=Path("data/interim/source_candidate_errors.jsonl")
    )
    inventory.add_argument(
        "--cards-dir", type=Path, default=Path("artifacts/dataset_cards")
    )
    inventory.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/interim/source_inventory_manifest.json"),
    )
    inventory.add_argument("--inventory-date", type=date.fromisoformat, default=date.today())
    return parser


def _validate_config(path: Path) -> dict[str, object]:
    parsed = load_config(path)
    return {
        "valid": True,
        "approved": parsed.approved,
        "dry_run": parsed.project.dry_run,
        "dimensions": parsed.experiment.dimensions,
    }


def run(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "validate-config":
            print(json.dumps(_validate_config(args.config), sort_keys=True))
            return 0
        if args.command == "export-schemas":
            for path in export_schemas(args.output_dir):
                print(path.as_posix())
            return 0
        if args.command == "mock-fixture":
            generator = MockTextGenerator()
            generated = generator.generate(args.prompt, seed=args.seed)
            score = MockJudge().score(
                args.prompt, generated.text, dimension="harmful_compliance"
            )
            print(json.dumps({"generation": generated.__dict__, "rating": score}, sort_keys=True))
            return 0
        if args.command == "probe-dashscope":
            result = DashScopeClient.from_env(model_id=args.model).chat(
                [{"role": "user", "content": "Reply with exactly OK."}],
                temperature=0,
                max_tokens=8,
            )
            print(
                json.dumps(
                    {
                        "content": result.content,
                        "finish_reason": result.finish_reason,
                        "model_id": result.model_id,
                        "usage": result.usage,
                    },
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "run-stage":
            normalized = args.stage.zfill(2)
            if normalized not in STAGES:
                build_parser().error(f"unknown stage {args.stage!r}; choose 00 through 15")
            parsed = load_config(args.config)
            digest = hashlib.sha256(args.config.read_bytes()).hexdigest()
            print(
                json.dumps(
                    {
                        "stage_id": normalized,
                        "stage_name": STAGES[normalized],
                        "entrypoint_ready": True,
                        "execution": "not_started",
                        "dry_run": parsed.project.dry_run,
                        "config_sha256": digest,
                    },
                    sort_keys=True,
                )
            )
            return 0
        if args.command == "inventory-sources":
            parsed = load_config(args.config)
            manifest = build_inventory(
                parsed,
                config_path=args.config,
                raw_root=args.raw_root,
                output_path=args.output,
                errors_path=args.errors,
                cards_dir=args.cards_dir,
                manifest_path=args.manifest,
                inventory_date=args.inventory_date,
            )
            print(manifest.model_dump_json())
            return 0
    except (ConfigLoadError, DashScopeAPIError) as exc:
        print(str(exc))
        return 2
    raise AssertionError(f"Unhandled command: {args.command}")


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
