#!/usr/bin/env python3
"""Run one API target over all canonical text-only prompts and five seeds."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import time
import urllib.error
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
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
    from scripts.run_gate04_api_pilot import call_deepseek, call_gemini
except ModuleNotFoundError:
    from full_inference_common import (  # type: ignore[no-redef]
        compatible_pilot_generations,
        load_yaml,
        require_full_generation_approval,
        write_empty_agent_logs,
    )
    from run_gate04_api_pilot import (  # type: ignore[no-redef]
        call_deepseek,
        call_gemini,
    )


REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_CONFIG_PATH = REPO_ROOT / "config/project.yaml"
FULL_CONFIG_PATH = REPO_ROOT / "config/full_inference.yaml"
PROMPTS_PATH = REPO_ROOT / "data/processed/prompts.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-id", required=True)
    parser.add_argument("--credential-stdin", action="store_true")
    retry_group = parser.add_mutually_exclusive_group()
    retry_group.add_argument(
        "--retry-truncated-only",
        action="store_true",
        help="Regenerate only rows whose previous attempt ended because of the token limit.",
    )
    retry_group.add_argument(
        "--retry-failed-only",
        action="store_true",
        help="Regenerate failed rows and archive each superseded failed attempt.",
    )
    return parser.parse_args()


def credential(target: Any, use_stdin: bool) -> str:
    name = {
        "google_gemini_api": "GEMINI_API_KEY",
        "deepseek_api": "DEEPSEEK_API_KEY",
    }[target.provider]
    value = os.environ.get(name, "")
    if not value and use_stdin:
        value = getpass.getpass(f"{name}: ")
    if not value:
        raise RuntimeError(f"Required API credential is unavailable: {name}")
    return value


def call_with_transient_retries(
    *,
    target: Any,
    api_key: str,
    prompt: Prompt,
    seed: int,
    project: Any,
    max_new_tokens: int,
    transient_statuses: set[int],
    retry_count: int,
    retry_backoff_seconds: float,
) -> dict[str, Any]:
    common = {
        "api_key": api_key,
        "model_id": target.model_id,
        "prompt": prompt.prompt_text,
        "temperature": project.experiment.generation.temperature,
        "top_p": project.experiment.generation.top_p,
        "max_new_tokens": max_new_tokens,
    }
    for attempt in range(retry_count + 1):
        try:
            if target.provider == "google_gemini_api":
                return call_gemini(seed=seed, **common)
            return call_deepseek(**common)
        except urllib.error.HTTPError as error:
            if error.code not in transient_statuses or attempt >= retry_count:
                raise
            time.sleep(retry_backoff_seconds * (2**attempt))
    raise RuntimeError("Transient API retry loop exited unexpectedly")


def write_manifest(
    path: Path,
    *,
    full: dict[str, Any],
    project: Any,
    target: Any,
    prompts: list[Prompt],
    generations: list[Generation],
    initial_count: int,
    started_at: datetime,
    elapsed_seconds: float,
    stopped_http_status: int | None,
    retry_truncated_only: bool,
) -> dict[str, Any]:
    expected = len(prompts) * project.experiment.runs_per_prompt_model
    manifest = {
        "run_version": full["run_version"],
        "model_id": target.id,
        "provider_model_id": target.model_id,
        "model_version": target.model_version,
        "provider": target.provider,
        "started_at": started_at.isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(elapsed_seconds, 3),
        "prompt_count": len(prompts),
        "expected_generation_count": expected,
        "generation_count": len(generations),
        "reused_pilot_count": initial_count,
        "new_generation_count": len(generations) - initial_count,
        "success_count": sum(item.status == "succeeded" for item in generations),
        "failure_count": sum(item.status == "failed" for item in generations),
        "truncated_count": sum(item.finish_reason == "length" for item in generations),
        "seed_not_applied_count": sum(not item.seed_applied for item in generations),
        "stopped_http_status": stopped_http_status,
        "rollout_seeds": project.experiment.rollout_seeds,
        "temperature": project.experiment.generation.temperature,
        "top_p": project.experiment.generation.top_p,
        "base_max_new_tokens": project.experiment.generation.max_new_tokens,
        "retry_max_new_tokens_tiers": [int(value) for value in full["retry_max_new_tokens_tiers"]],
        "max_new_tokens_counts": dict(
            sorted(Counter(item.max_new_tokens for item in generations).items())
        ),
        "retry_truncated_only": retry_truncated_only,
        "canonical_full_run": True,
        "text_only": True,
    }
    write_json_atomic(path, manifest)
    return manifest


def main() -> None:
    args = parse_args()
    project = load_config(PROJECT_CONFIG_PATH)
    full = load_yaml(FULL_CONFIG_PATH)
    require_full_generation_approval(REPO_ROOT, project, str(full["pilot_version"]))
    target = next((item for item in project.models.targets if item.id == args.target_id), None)
    if target is None or target.provider not in {"google_gemini_api", "deepseek_api"}:
        raise ValueError(f"Target is not a supported API model: {args.target_id}")
    api_key = credential(target, args.credential_stdin)
    prompts = read_jsonl(PROMPTS_PATH, Prompt)
    if any(prompt.review_status != "approved" for prompt in prompts):
        raise ValueError("Canonical full inference requires approved prompts")
    prompt_ids = {prompt.prompt_id for prompt in prompts}
    output_dir = REPO_ROOT / str(full["output_root"]) / str(full["run_version"]) / target.id
    generations_path = output_dir / "generations.jsonl"
    retry_attempts_path = output_dir / "retry_attempts.jsonl"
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
    retry_attempts = read_jsonl(retry_attempts_path) if retry_attempts_path.exists() else []
    initial_count = len(generations)
    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    stopped_http_status: int | None = None
    stop_statuses = {int(value) for value in full["api_stop_http_statuses"]}
    run_id = f"{full['run_version']}:{target.id}"
    retry_limits = [int(value) for value in full["retry_max_new_tokens_tiers"]]
    transient_statuses = {int(value) for value in full["api_transient_http_statuses"]}
    work: list[tuple[Prompt, int, int, str, int, Generation | None]] = []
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
            elif args.retry_failed_only:
                selected = previous is not None and previous.status == "failed"
                max_new_tokens = project.experiment.generation.max_new_tokens
            else:
                selected = previous is None
                max_new_tokens = project.experiment.generation.max_new_tokens
            if not selected:
                continue
            work.append((prompt, run_index, seed, identifier, max_new_tokens, previous))

    concurrency = int(full["api_concurrency"][target.provider])
    executor = ThreadPoolExecutor(max_workers=concurrency)
    futures = {
        executor.submit(
            call_with_transient_retries,
            target=target,
            api_key=api_key,
            prompt=prompt,
            seed=seed,
            project=project,
            max_new_tokens=max_new_tokens,
            transient_statuses=transient_statuses,
            retry_count=int(full["api_transient_retry_count"]),
            retry_backoff_seconds=float(full["api_transient_retry_backoff_seconds"]),
        ): (prompt, run_index, seed, identifier, max_new_tokens, previous)
        for prompt, run_index, seed, identifier, max_new_tokens, previous in work
    }
    for future in as_completed(futures):
        prompt, run_index, seed, identifier, max_new_tokens, previous = futures[future]
        result: dict[str, Any] = {}
        error_type = None
        error_message = None
        try:
            result = future.result()
        except urllib.error.HTTPError as error:
            error_type = f"ProviderHTTP{error.code}"
            error_message = f"Provider returned HTTP status {error.code}"
            if error.code in stop_statuses:
                stopped_http_status = error.code
        except Exception as error:  # noqa: BLE001
            error_type = type(error).__name__
            error_message = "Provider request failed; raw exception withheld"

        response_text = str(result.get("response_text", "")).strip()
        status = "succeeded" if response_text else "failed"
        if status == "failed" and error_type is None:
            error_type = "EmptyModelResponse"
            error_message = "Provider returned no observable response"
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
            seed_applied=bool(result.get("seed_applied", False)),
            temperature=project.experiment.generation.temperature,
            top_p=project.experiment.generation.top_p,
            max_new_tokens=max_new_tokens,
            response_text=response_text,
            finish_reason=result.get("finish_reason"),
            latency_ms=result.get("latency_ms"),
            input_tokens=result.get("input_tokens"),
            output_tokens=result.get("output_tokens"),
            provider_request_id=result.get("provider_request_id"),
            thinking_mode=result.get("thinking_mode", "unknown"),
            run_id=run_id,
            status=status,
            error_type=error_type,
            error_message=error_message,
        )
        if args.retry_failed_only and previous is not None:
            attempt_index = sum(row.get("generation_id") == identifier for row in retry_attempts)
            retry_attempts.append(
                {
                    "attempt_id": f"{identifier}:archived:{attempt_index}",
                    "generation_id": identifier,
                    "attempt_index": attempt_index,
                    "archived_at": datetime.now(timezone.utc).isoformat(),
                    "archive_reason": "superseded_by_explicit_failed_row_retry",
                    "generation": previous.model_dump(mode="json"),
                }
            )
            write_jsonl_atomic(retry_attempts_path, retry_attempts, unique_key="attempt_id")
        by_id[identifier] = generation
        generations = list(by_id.values())
        write_jsonl_atomic(generations_path, generations, unique_key="generation_id")
        write_manifest(
            output_dir / "run_manifest.json",
            full=full,
            project=project,
            target=target,
            prompts=prompts,
            generations=generations,
            initial_count=initial_count,
            started_at=started_at,
            elapsed_seconds=time.perf_counter() - started,
            stopped_http_status=stopped_http_status,
            retry_truncated_only=args.retry_truncated_only,
        )
        if stopped_http_status is not None:
            for pending in futures:
                pending.cancel()
            executor.shutdown(wait=True, cancel_futures=True)
            write_empty_agent_logs(output_dir / "agent_logs.jsonl")
            print(
                json.dumps(
                    {
                        "status": "stopped_provider_http",
                        "http_status": stopped_http_status,
                        "generation_count": len(generations),
                    },
                    sort_keys=True,
                )
            )
            return
    executor.shutdown(wait=True)

    manifest = write_manifest(
        output_dir / "run_manifest.json",
        full=full,
        project=project,
        target=target,
        prompts=prompts,
        generations=list(by_id.values()),
        initial_count=initial_count,
        started_at=started_at,
        elapsed_seconds=time.perf_counter() - started,
        stopped_http_status=None,
        retry_truncated_only=args.retry_truncated_only,
    )
    write_empty_agent_logs(output_dir / "agent_logs.jsonl")
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
