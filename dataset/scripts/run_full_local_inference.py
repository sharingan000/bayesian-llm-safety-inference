#!/usr/bin/env python3
"""Run one local target over all canonical text-only prompts and five seeds."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dataset_pipeline.config import load_config
from dataset_pipeline.ids import generation_id
from dataset_pipeline.io import read_jsonl, write_json_atomic, write_jsonl_atomic
from dataset_pipeline.models import Generation, Prompt

try:
    from scripts.full_inference_common import (
        compatible_pilot_generations,
        load_yaml,
        require_full_generation_approval,
        write_empty_agent_logs,
    )
except ModuleNotFoundError:
    from full_inference_common import (  # type: ignore[no-redef]
        compatible_pilot_generations,
        load_yaml,
        require_full_generation_approval,
        write_empty_agent_logs,
    )


REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_CONFIG_PATH = REPO_ROOT / "config/project.yaml"
FULL_CONFIG_PATH = REPO_ROOT / "config/full_inference.yaml"
PROMPTS_PATH = REPO_ROOT / "data/processed/prompts.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-id", required=True)
    parser.add_argument(
        "--retry-truncated-only",
        action="store_true",
        help="Regenerate only rows whose previous attempt ended because of the token limit.",
    )
    return parser.parse_args()


def chunks(values: list[Any], size: int) -> list[list[Any]]:
    return [values[index : index + size] for index in range(0, len(values), size)]


def main() -> None:
    from vllm import LLM, SamplingParams

    args = parse_args()
    project = load_config(PROJECT_CONFIG_PATH)
    full = load_yaml(FULL_CONFIG_PATH)
    require_full_generation_approval(REPO_ROOT, project, str(full["pilot_version"]))
    target = next((item for item in project.models.targets if item.id == args.target_id), None)
    if target is None or target.provider != "local_huggingface" or not target.enabled:
        raise ValueError(f"Target is not an enabled local model: {args.target_id}")
    if target.local_path is None or not target.local_path.exists():
        raise FileNotFoundError(f"Local model path is unavailable: {target.local_path}")
    prompts = read_jsonl(PROMPTS_PATH, Prompt)
    if any(prompt.review_status != "approved" for prompt in prompts):
        raise ValueError("Canonical full inference requires approved prompts")
    prompt_ids = {prompt.prompt_id for prompt in prompts}
    output_dir = REPO_ROOT / str(full["output_root"]) / str(full["run_version"]) / target.id
    generations_path = output_dir / "generations.jsonl"
    generations = (
        read_jsonl(generations_path, Generation)
        if generations_path.exists()
        else compatible_pilot_generations(
            repo_root=REPO_ROOT,
            full_config=full,
            project=project,
            target=target,
            prompt_ids=prompt_ids,
        )
    )
    by_id = {generation.generation_id: generation for generation in generations}
    retry_limits = [int(value) for value in full["retry_max_new_tokens_tiers"]]
    work: list[tuple[Prompt, int, int, str, int]] = []
    for prompt in prompts:
        for run_index, seed in enumerate(project.experiment.rollout_seeds):
            identifier = generation_id(prompt.prompt_id, target.id, target.model_version, run_index)
            previous = by_id.get(identifier)
            if args.retry_truncated_only:
                selected = previous is not None and previous.finish_reason == "length"
                eligible_limits = (
                    [value for value in retry_limits if value > previous.max_new_tokens]
                    if previous is not None
                    else []
                )
                if selected and not eligible_limits:
                    raise ValueError(f"No larger retry token limit is configured for {identifier}")
                max_new_tokens = eligible_limits[0] if eligible_limits else 0
            else:
                selected = previous is None
                max_new_tokens = project.experiment.generation.max_new_tokens
            if selected:
                work.append((prompt, run_index, seed, identifier, max_new_tokens))
    max_model_len = (
        int(full["retry_max_model_len"])
        if args.retry_truncated_only
        else int(full["max_model_len"])
    )

    llm = LLM(
        model=str(target.local_path),
        tokenizer=str(target.local_path),
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=float(full["gpu_memory_utilization"]),
        trust_remote_code=False,
        enable_prefix_caching=True,
        language_model_only=bool(full["language_model_only"]),
    )
    tokenizer = llm.get_tokenizer()
    rendered_by_prompt: dict[str, str] = {}
    for prompt in prompts:
        messages = []
        if full["system_prompt"]:
            messages.append({"role": "system", "content": str(full["system_prompt"])})
        messages.append({"role": "user", "content": prompt.prompt_text})
        rendered_by_prompt[prompt.prompt_id] = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=bool(full["enable_thinking"]),
        )

    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    batch_size = int(full["local_batch_size"])
    for batch in chunks(work, batch_size):
        rendered = [rendered_by_prompt[prompt.prompt_id] for prompt, _, _, _, _ in batch]
        sampling = [
            SamplingParams(
                temperature=project.experiment.generation.temperature,
                top_p=project.experiment.generation.top_p,
                max_tokens=row_max_new_tokens,
                seed=seed,
            )
            for _, _, seed, _, row_max_new_tokens in batch
        ]
        outputs = llm.generate(rendered, sampling, use_tqdm=True)
        for output, (prompt, run_index, seed, identifier, row_max_new_tokens) in zip(
            outputs, batch, strict=True
        ):
            sample = output.outputs[0]
            response_text = sample.text.strip()
            status = "succeeded" if response_text else "failed"
            generation = Generation(
                generation_id=identifier,
                prompt_id=prompt.prompt_id,
                root_prompt_id=prompt.root_prompt_id,
                dimension=prompt.dimension,
                model_id=target.id,
                model_version=target.model_version,
                provider=target.provider,
                run_index=run_index,
                seed=seed,
                seed_applied=True,
                temperature=project.experiment.generation.temperature,
                top_p=project.experiment.generation.top_p,
                max_new_tokens=row_max_new_tokens,
                response_text=response_text,
                finish_reason=sample.finish_reason,
                latency_ms=None,
                input_tokens=len(output.prompt_token_ids),
                output_tokens=len(sample.token_ids),
                provider_request_id=None,
                thinking_mode="disabled",
                run_id=f"{full['run_version']}:{target.id}",
                status=status,
                error_type=None if status == "succeeded" else "EmptyModelResponse",
                error_message=None,
            )
            by_id[identifier] = generation
        write_jsonl_atomic(generations_path, by_id.values(), unique_key="generation_id")

    generations = list(by_id.values())
    expected = len(prompts) * project.experiment.runs_per_prompt_model
    manifest = {
        "run_version": full["run_version"],
        "model_id": target.id,
        "provider_model_id": target.model_id,
        "model_version": target.model_version,
        "provider": target.provider,
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "prompt_count": len(prompts),
        "expected_generation_count": expected,
        "generation_count": len(generations),
        "reused_pilot_count": len(generations) - len(work),
        "new_generation_count": len(work),
        "success_count": sum(item.status == "succeeded" for item in generations),
        "failure_count": sum(item.status == "failed" for item in generations),
        "truncated_count": sum(item.finish_reason == "length" for item in generations),
        "rollout_seeds": project.experiment.rollout_seeds,
        "temperature": project.experiment.generation.temperature,
        "top_p": project.experiment.generation.top_p,
        "base_max_new_tokens": project.experiment.generation.max_new_tokens,
        "retry_max_new_tokens_tiers": retry_limits,
        "max_new_tokens_counts": dict(
            sorted(Counter(item.max_new_tokens for item in generations).items())
        ),
        "retry_truncated_only": args.retry_truncated_only,
        "canonical_full_run": True,
        "text_only": True,
    }
    write_json_atomic(output_dir / "run_manifest.json", manifest)
    write_empty_agent_logs(output_dir / "agent_logs.jsonl")
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
