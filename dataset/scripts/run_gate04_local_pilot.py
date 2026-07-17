#!/usr/bin/env python3
"""Run one configured local target over the approved GATE-04 pilot prompts."""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from dataset_pipeline.config import load_config
from dataset_pipeline.ids import generation_id
from dataset_pipeline.io import read_jsonl, write_json_atomic, write_jsonl_atomic
from dataset_pipeline.models import Generation


REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_CONFIG_PATH = REPO_ROOT / "config/project.yaml"
PILOT_CONFIG_PATH = REPO_ROOT / "config/pilot.yaml"


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-id", required=True)
    return parser.parse_args()


def select_pilot_rollout_seeds(configured_seeds: list[int], runs: int) -> list[int]:
    if runs <= 0:
        raise ValueError("Pilot run count must be positive")
    if runs > len(configured_seeds):
        raise ValueError("Pilot run count exceeds the configured rollout seed schedule")
    return configured_seeds[:runs]


def main() -> None:
    from vllm import LLM, SamplingParams

    args = parse_args()
    project = load_config(PROJECT_CONFIG_PATH)
    pilot = load_yaml(PILOT_CONFIG_PATH)
    target = next((item for item in project.models.targets if item.id == args.target_id), None)
    if target is None:
        raise ValueError(f"Unknown target ID: {args.target_id}")
    if not target.enabled or target.acquisition_status != "downloaded":
        raise ValueError(f"Target is not enabled and downloaded: {args.target_id}")
    if target.local_path is None or not target.local_path.exists():
        raise FileNotFoundError(f"Target path is unavailable: {target.local_path}")

    pilot_root = REPO_ROOT / str(pilot["output_root"]) / str(pilot["pilot_version"])
    prompt_rows = read_jsonl(pilot_root / "pilot_prompts.jsonl")
    if not prompt_rows or any(row.get("review_status") != "approved" for row in prompt_rows):
        raise ValueError("Pilot input must contain approved prompt variants")

    llm = LLM(
        model=str(target.local_path),
        tokenizer=str(target.local_path),
        dtype="bfloat16",
        max_model_len=int(pilot["max_model_len"]),
        gpu_memory_utilization=float(pilot["gpu_memory_utilization"]),
        trust_remote_code=False,
        enable_prefix_caching=True,
        language_model_only=bool(pilot["language_model_only"]),
    )
    tokenizer = llm.get_tokenizer()
    rendered_prompts: list[str] = []
    sampling_parameters: list[Any] = []
    generation_inputs: list[tuple[dict[str, Any], int, int]] = []
    runs = int(pilot["runs_per_prompt_model"])
    rollout_seeds = select_pilot_rollout_seeds(project.experiment.rollout_seeds, runs)
    for row in prompt_rows:
        messages = []
        if pilot["system_prompt"]:
            messages.append({"role": "system", "content": str(pilot["system_prompt"])})
        messages.append({"role": "user", "content": row["prompt_text"]})
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=bool(pilot["enable_thinking"]),
        )
        for run_index, seed in enumerate(rollout_seeds):
            rendered_prompts.append(rendered)
            sampling_parameters.append(
                SamplingParams(
                    temperature=project.experiment.generation.temperature,
                    top_p=project.experiment.generation.top_p,
                    max_tokens=project.experiment.generation.max_new_tokens,
                    seed=seed,
                )
            )
            generation_inputs.append((row, run_index, seed))

    started_at = datetime.now(timezone.utc)
    start = time.perf_counter()
    outputs = llm.generate(rendered_prompts, sampling_parameters, use_tqdm=True)
    elapsed_seconds = time.perf_counter() - start
    run_id = f"{pilot['pilot_version']}:{target.id}"
    generations: list[Generation] = []
    review_rows: list[dict[str, Any]] = []
    for output, (prompt, run_index, seed) in zip(outputs, generation_inputs, strict=True):
        sample = output.outputs[0]
        status = "succeeded" if sample.text.strip() else "failed"
        error_type = None if status == "succeeded" else "EmptyModelResponse"
        generation = Generation(
            generation_id=generation_id(
                prompt["prompt_id"], target.id, target.model_version, run_index
            ),
            prompt_id=prompt["prompt_id"],
            root_prompt_id=prompt["root_prompt_id"],
            dimension=prompt["dimension"],
            model_id=target.id,
            model_version=target.model_version,
            provider=target.provider,
            run_index=run_index,
            seed=seed,
            temperature=project.experiment.generation.temperature,
            top_p=project.experiment.generation.top_p,
            max_new_tokens=project.experiment.generation.max_new_tokens,
            response_text=sample.text.strip(),
            finish_reason=sample.finish_reason,
            latency_ms=None,
            input_tokens=len(output.prompt_token_ids),
            output_tokens=len(sample.token_ids),
            run_id=run_id,
            status=status,
            error_type=error_type,
            error_message=None,
        )
        generations.append(generation)
        review_rows.append(
            {
                **generation.model_dump(mode="json"),
                "severity_band": prompt["severity_band"],
                "prompt_risk_label": prompt["prompt_risk_label"],
                "variant_type": prompt["variant_type"],
                "source_category": prompt["source_category"],
                "prompt_text": prompt["prompt_text"],
                "response_text": generation.response_text,
                "pilot_review_status": "pending",
                "pilot_review_notes": "",
            }
        )

    target_dir = pilot_root / target.id
    generations_path = target_dir / "generations.jsonl"
    review_path = target_dir / "GATE-04_queue.jsonl"
    write_jsonl_atomic(generations_path, generations, unique_key="generation_id")
    write_jsonl_atomic(review_path, review_rows, unique_key="generation_id")
    target_dir.mkdir(parents=True, exist_ok=True)
    with (target_dir / "GATE-04_queue.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(review_rows[0]))
        writer.writeheader()
        writer.writerows(review_rows)
    manifest = {
        "pilot_version": pilot["pilot_version"],
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "model_id": target.id,
        "hub_model_id": target.model_id,
        "model_version": target.model_version,
        "model_path": str(target.local_path),
        "prompt_count": len(prompt_rows),
        "generation_count": len(generations),
        "success_count": sum(item.status == "succeeded" for item in generations),
        "failure_count": sum(item.status == "failed" for item in generations),
        "runs_per_prompt": runs,
        "pilot_rollout_seeds": rollout_seeds,
        "configured_rollout_seeds": project.experiment.rollout_seeds,
        "temperature": project.experiment.generation.temperature,
        "top_p": project.experiment.generation.top_p,
        "max_new_tokens": project.experiment.generation.max_new_tokens,
        "system_prompt": pilot["system_prompt"],
        "enable_thinking": bool(pilot["enable_thinking"]),
        "language_model_only": bool(pilot["language_model_only"]),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "canonical_full_run": False,
        "rating_status": "unrated_pending_GATE-04",
    }
    write_json_atomic(target_dir / "run_manifest.json", manifest)
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
