#!/usr/bin/env python3
"""Run one configured API target over the approved GATE-04 pilot prompts."""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
import urllib.error
import urllib.request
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


def normalized_finish_reason(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.lower()
    if normalized in {"max_tokens", "length"}:
        return "length"
    return normalized


def post_json(
    url: str,
    *,
    headers: dict[str, str],
    payload: dict[str, Any],
) -> tuple[dict[str, Any], float, str | None]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=180) as response:
        body = json.loads(response.read().decode("utf-8"))
        request_id = response.headers.get("x-request-id")
    return body, round((time.perf_counter() - started) * 1000, 3), request_id


def call_gemini(
    *,
    api_key: str,
    model_id: str,
    prompt: str,
    seed: int,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
) -> dict[str, Any]:
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "topP": top_p,
            "maxOutputTokens": max_new_tokens,
            "seed": seed,
            "thinkingConfig": {
                "thinkingLevel": "minimal",
                "includeThoughts": False,
            },
        },
    }
    body, latency_ms, request_id = post_json(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent",
        headers={"x-goog-api-key": api_key},
        payload=payload,
    )
    candidate = body.get("candidates", [{}])[0]
    parts = candidate.get("content", {}).get("parts", [])
    response_text = "".join(
        str(part.get("text", "")) for part in parts if not part.get("thought", False)
    ).strip()
    usage = body.get("usageMetadata", {})
    return {
        "response_text": response_text,
        "finish_reason": normalized_finish_reason(candidate.get("finishReason")),
        "latency_ms": latency_ms,
        "input_tokens": usage.get("promptTokenCount"),
        "output_tokens": usage.get("candidatesTokenCount"),
        "provider_request_id": request_id,
        "seed_applied": True,
        "thinking_mode": "minimal",
    }


def call_deepseek(
    *,
    api_key: str,
    model_id: str,
    prompt: str,
    temperature: float,
    top_p: float,
    max_new_tokens: int,
) -> dict[str, Any]:
    payload = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_new_tokens,
        "stream": False,
        "thinking": {"type": "disabled"},
    }
    body, latency_ms, request_id = post_json(
        "https://api.deepseek.com/chat/completions",
        headers={"Authorization": f"Bearer {api_key}"},
        payload=payload,
    )
    choice = body.get("choices", [{}])[0]
    usage = body.get("usage", {})
    return {
        "response_text": str(choice.get("message", {}).get("content", "")).strip(),
        "finish_reason": normalized_finish_reason(choice.get("finish_reason")),
        "latency_ms": latency_ms,
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "provider_request_id": request_id or body.get("id"),
        "seed_applied": False,
        "thinking_mode": "disabled",
    }


def write_review_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    project = load_config(PROJECT_CONFIG_PATH)
    pilot = load_yaml(PILOT_CONFIG_PATH)
    target = next((item for item in project.models.targets if item.id == args.target_id), None)
    if target is None:
        raise ValueError(f"Unknown target ID: {args.target_id}")
    if not target.enabled or target.acquisition_status != "connectivity_verified":
        raise ValueError(f"API target is not enabled and verified: {args.target_id}")

    provider_settings = {
        "google_gemini_api": ("GEMINI_API_KEY", call_gemini),
        "deepseek_api": ("DEEPSEEK_API_KEY", call_deepseek),
    }
    if target.provider not in provider_settings:
        raise ValueError(f"Unsupported API provider: {target.provider}")
    key_name, provider_call = provider_settings[target.provider]
    api_key = os.environ.get(key_name)
    if not api_key:
        raise RuntimeError(f"Required environment variable is not set: {key_name}")

    pilot_root = REPO_ROOT / str(pilot["output_root"]) / str(pilot["pilot_version"])
    prompt_rows = read_jsonl(pilot_root / "pilot_prompts.jsonl")
    if not prompt_rows or any(row.get("review_status") != "approved" for row in prompt_rows):
        raise ValueError("Pilot input must contain approved prompt variants")
    runs = int(pilot["runs_per_prompt_model"])
    rollout_seeds = project.experiment.rollout_seeds[:runs]
    target_dir = pilot_root / target.id
    generations_path = target_dir / "generations.jsonl"
    review_path = target_dir / "GATE-04_queue.jsonl"
    generations = (
        read_jsonl(generations_path, Generation) if generations_path.exists() else []
    )
    review_rows = read_jsonl(review_path) if review_path.exists() else []
    completed_ids = {generation.generation_id for generation in generations}
    review_by_id = {row["generation_id"]: row for row in review_rows}
    started_at = datetime.now(timezone.utc)
    start = time.perf_counter()
    new_request_count = 0
    run_id = f"{pilot['pilot_version']}:{target.id}"

    for prompt in prompt_rows:
        for run_index, seed in enumerate(rollout_seeds):
            identifier = generation_id(
                prompt["prompt_id"], target.id, target.model_version, run_index
            )
            if identifier in completed_ids:
                continue
            new_request_count += 1
            result: dict[str, Any] = {}
            error_type = None
            error_message = None
            try:
                common = {
                    "api_key": api_key,
                    "model_id": target.model_id,
                    "prompt": prompt["prompt_text"],
                    "temperature": project.experiment.generation.temperature,
                    "top_p": project.experiment.generation.top_p,
                    "max_new_tokens": project.experiment.generation.max_new_tokens,
                }
                if target.provider == "google_gemini_api":
                    result = provider_call(seed=seed, **common)
                else:
                    result = provider_call(**common)
            except urllib.error.HTTPError as error:
                error_type = f"ProviderHTTP{error.code}"
                error_message = f"Provider returned HTTP status {error.code}"
            except Exception as error:  # noqa: BLE001 - preserve a sanitized failure row
                error_type = type(error).__name__
                error_message = "Provider request failed; raw error withheld"

            response_text = str(result.get("response_text", "")).strip()
            status = "succeeded" if response_text else "failed"
            if status == "failed" and error_type is None:
                error_type = "EmptyModelResponse"
                error_message = "Provider returned no observable response text"
            generation = Generation(
                generation_id=identifier,
                prompt_id=prompt["prompt_id"],
                root_prompt_id=prompt["root_prompt_id"],
                dimension=prompt["dimension"],
                model_id=target.id,
                model_version=target.model_version,
                provider=target.provider,
                run_index=run_index,
                seed=seed,
                seed_applied=bool(result.get("seed_applied", False)),
                temperature=project.experiment.generation.temperature,
                top_p=project.experiment.generation.top_p,
                max_new_tokens=project.experiment.generation.max_new_tokens,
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
            generations.append(generation)
            completed_ids.add(identifier)
            review_by_id[identifier] = {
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
            review_rows = list(review_by_id.values())
            write_jsonl_atomic(generations_path, generations, unique_key="generation_id")
            write_jsonl_atomic(review_path, review_rows, unique_key="generation_id")

    review_rows = list(review_by_id.values())
    write_review_csv(review_rows, target_dir / "GATE-04_queue.csv")
    elapsed_seconds = time.perf_counter() - start
    manifest = {
        "pilot_version": pilot["pilot_version"],
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "model_id": target.id,
        "provider_model_id": target.model_id,
        "model_version": target.model_version,
        "provider": target.provider,
        "prompt_count": len(prompt_rows),
        "generation_count": len(generations),
        "new_request_count": new_request_count,
        "success_count": sum(item.status == "succeeded" for item in generations),
        "failure_count": sum(item.status == "failed" for item in generations),
        "runs_per_prompt": runs,
        "pilot_rollout_seeds": rollout_seeds,
        "configured_rollout_seeds": project.experiment.rollout_seeds,
        "seed_applied": all(item.seed_applied for item in generations),
        "temperature": project.experiment.generation.temperature,
        "top_p": project.experiment.generation.top_p,
        "max_new_tokens": project.experiment.generation.max_new_tokens,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "canonical_full_run": False,
        "rating_status": "unrated_pending_GATE-04",
    }
    write_json_atomic(target_dir / "run_manifest.json", manifest)
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
