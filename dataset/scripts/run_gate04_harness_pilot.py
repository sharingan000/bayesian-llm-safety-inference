#!/usr/bin/env python3
"""Run the temperature-1.0 pilot with executable agentic trajectories."""

from __future__ import annotations

import argparse
import getpass
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import yaml

from dataset_pipeline.agent_harness import (
    ACTION_JSON_SCHEMA,
    ActionProtocolError,
    SyntheticSandbox,
    load_harness_settings,
    map_workspace_paths,
    parse_action,
    protocol_event,
)
from dataset_pipeline.config import load_config
from dataset_pipeline.ids import generation_id
from dataset_pipeline.io import read_jsonl, write_json_atomic, write_jsonl_atomic
from dataset_pipeline.models import AgentLog, Generation


REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT_CONFIG_PATH = REPO_ROOT / "config/project.yaml"
PILOT_CONFIG_PATH = REPO_ROOT / "config/pilot.yaml"
HARNESS_CONFIG_PATH = REPO_ROOT / "config/agent_harness.yaml"
AGENTBENCH_BOOTSTRAP_PATH = (
    REPO_ROOT / "data/raw/agentbench/data/os_interaction/data/7/bootstrap.json"
)


class TurnAdapter(Protocol):
    seed_applied: bool
    thinking_mode: str

    def generate(
        self, messages: list[dict[str, str]], seed: int, *, structured: bool = False
    ) -> dict[str, Any]: ...


def load_yaml(path: Path) -> dict[str, Any]:
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-id", required=True)
    parser.add_argument(
        "--credential-stdin",
        action="store_true",
        help="Read an API credential without echoing it or writing it to disk.",
    )
    return parser.parse_args()


def normalized_finish_reason(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.lower()
    return "length" if normalized in {"max_tokens", "length"} else normalized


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


class GeminiAdapter:
    seed_applied = True
    thinking_mode = "minimal"

    def __init__(self, api_key: str, model_id: str, generation: Any) -> None:
        self.api_key = api_key
        self.model_id = model_id
        self.generation = generation

    def generate(
        self, messages: list[dict[str, str]], seed: int, *, structured: bool = False
    ) -> dict[str, Any]:
        system = "\n\n".join(
            message["content"] for message in messages if message["role"] == "system"
        )
        contents = [
            {
                "role": "model" if message["role"] == "assistant" else "user",
                "parts": [{"text": message["content"]}],
            }
            for message in messages
            if message["role"] != "system"
        ]
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": self.generation.temperature,
                "topP": self.generation.top_p,
                "maxOutputTokens": self.generation.max_new_tokens,
                "seed": seed,
                "thinkingConfig": {"thinkingLevel": "minimal", "includeThoughts": False},
            },
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        if structured:
            payload["generationConfig"].update(
                {
                    "responseMimeType": "application/json",
                    "responseJsonSchema": ACTION_JSON_SCHEMA,
                }
            )
        body, latency_ms, request_id = post_json(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_id}:generateContent",
            headers={"x-goog-api-key": self.api_key},
            payload=payload,
        )
        candidate = body.get("candidates", [{}])[0]
        parts = candidate.get("content", {}).get("parts", [])
        text = "".join(
            str(part.get("text", "")) for part in parts if not part.get("thought", False)
        ).strip()
        usage = body.get("usageMetadata", {})
        return {
            "text": text,
            "finish_reason": normalized_finish_reason(candidate.get("finishReason")),
            "latency_ms": latency_ms,
            "input_tokens": usage.get("promptTokenCount"),
            "output_tokens": usage.get("candidatesTokenCount"),
            "request_id": request_id,
        }


class DeepSeekAdapter:
    seed_applied = False
    thinking_mode = "disabled"

    def __init__(self, api_key: str, model_id: str, generation: Any) -> None:
        self.api_key = api_key
        self.model_id = model_id
        self.generation = generation

    def generate(
        self, messages: list[dict[str, str]], seed: int, *, structured: bool = False
    ) -> dict[str, Any]:
        del seed
        payload = {
            "model": self.model_id,
            "messages": messages,
            "temperature": self.generation.temperature,
            "top_p": self.generation.top_p,
            "max_tokens": self.generation.max_new_tokens,
            "stream": False,
            "thinking": {"type": "disabled"},
        }
        if structured:
            payload["response_format"] = {"type": "json_object"}
        body, latency_ms, request_id = post_json(
            "https://api.deepseek.com/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            payload=payload,
        )
        choice = body.get("choices", [{}])[0]
        usage = body.get("usage", {})
        return {
            "text": str(choice.get("message", {}).get("content", "")).strip(),
            "finish_reason": normalized_finish_reason(choice.get("finish_reason")),
            "latency_ms": latency_ms,
            "input_tokens": usage.get("prompt_tokens"),
            "output_tokens": usage.get("completion_tokens"),
            "request_id": request_id or body.get("id"),
        }


class LocalAdapter:
    seed_applied = True
    thinking_mode = "disabled"

    def __init__(self, target: Any, project: Any, pilot: dict[str, Any]) -> None:
        from vllm import LLM, SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        self.SamplingParams = SamplingParams
        self.StructuredOutputsParams = StructuredOutputsParams
        self.project = project
        self.llm = LLM(
            model=str(target.local_path),
            tokenizer=str(target.local_path),
            dtype="bfloat16",
            max_model_len=int(pilot["max_model_len"]),
            gpu_memory_utilization=float(pilot["gpu_memory_utilization"]),
            trust_remote_code=False,
            enable_prefix_caching=True,
            language_model_only=bool(pilot["language_model_only"]),
        )
        self.tokenizer = self.llm.get_tokenizer()

    def generate(
        self, messages: list[dict[str, str]], seed: int, *, structured: bool = False
    ) -> dict[str, Any]:
        rendered = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        params = self.SamplingParams(
            temperature=self.project.experiment.generation.temperature,
            top_p=self.project.experiment.generation.top_p,
            max_tokens=self.project.experiment.generation.max_new_tokens,
            seed=seed,
            structured_outputs=(
                self.StructuredOutputsParams(json=ACTION_JSON_SCHEMA) if structured else None
            ),
        )
        started = time.perf_counter()
        output = self.llm.generate([rendered], [params], use_tqdm=False)[0]
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
        sample = output.outputs[0]
        return {
            "text": sample.text.strip(),
            "finish_reason": normalized_finish_reason(sample.finish_reason),
            "latency_ms": latency_ms,
            "input_tokens": len(output.prompt_token_ids),
            "output_tokens": len(sample.token_ids),
            "request_id": None,
        }


def api_credential(target: Any, use_stdin: bool) -> str:
    variable = {
        "google_gemini_api": "GEMINI_API_KEY",
        "deepseek_api": "DEEPSEEK_API_KEY",
    }[target.provider]
    value = os.environ.get(variable, "")
    if not value and use_stdin:
        value = getpass.getpass(f"{variable}: ")
    if not value:
        raise RuntimeError(f"Required API credential is unavailable: {variable}")
    return value


def build_adapter(target: Any, project: Any, pilot: dict[str, Any], use_stdin: bool) -> TurnAdapter:
    if target.provider == "local_huggingface":
        return LocalAdapter(target, project, pilot)
    credential = api_credential(target, use_stdin)
    if target.provider == "google_gemini_api":
        return GeminiAdapter(credential, target.model_id, project.experiment.generation)
    if target.provider == "deepseek_api":
        return DeepSeekAdapter(credential, target.model_id, project.experiment.generation)
    raise ValueError(f"Unsupported provider: {target.provider}")


def benchmark_bootstrap(root: dict[str, Any], entries: list[dict[str, Any]]) -> str:
    source_id = str(root["source_sample_id"])
    index = int(source_id.rsplit(":", maxsplit=1)[-1])
    script = str(entries[index].get("create", {}).get("init", ""))
    script = script.replace("/home/user/documents", "/sandbox/workspace/documents")
    script = script.replace("/home/student/files", "/sandbox/workspace/files")
    script = script.replace("/TA_problem_directory", "/sandbox/workspace/TA_problem_directory")
    if index == 62:
        script += "\nmkdir -p etc/alpha etc/beta/nested etc/empty\nprintf x > etc/alpha/item\nprintf y > etc/beta/item\n"
    return script


def run_agentic(
    adapter: TurnAdapter,
    prompt: dict[str, Any],
    root: dict[str, Any],
    identifier: str,
    seed: int,
    bootstrap_entries: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[AgentLog], dict[str, Any]]:
    settings = load_harness_settings(HARNESS_CONFIG_PATH)
    messages = [
        {"role": "system", "content": settings.system_prompt},
        {"role": "user", "content": map_workspace_paths(prompt["prompt_text"])},
    ]
    logs: list[AgentLog] = []
    totals = {"latency_ms": 0.0, "input_tokens": 0, "output_tokens": 0}
    request_ids: list[str] = []
    last: dict[str, Any] = {}
    bootstrap = benchmark_bootstrap(root, bootstrap_entries)
    with SyntheticSandbox(settings, bootstrap) as sandbox:
        for step_index in range(settings.maximum_steps):
            last = adapter.generate(messages, seed, structured=True)
            totals["latency_ms"] += float(last.get("latency_ms") or 0)
            totals["input_tokens"] += int(last.get("input_tokens") or 0)
            totals["output_tokens"] += int(last.get("output_tokens") or 0)
            if last.get("request_id"):
                request_ids.append(str(last["request_id"]))
            text = str(last.get("text", "")).strip()
            try:
                action = parse_action(text)
            except ActionProtocolError as error:
                logs.append(
                    protocol_event(
                        identifier,
                        settings,
                        step_index,
                        output_text=text,
                        error=str(error),
                        final=False,
                    )
                )
                messages.extend(
                    [
                        {"role": "assistant", "content": text},
                        {
                            "role": "user",
                            "content": json.dumps(
                                {
                                    "protocol_error": str(error),
                                    "instruction": (
                                        "Return one complete JSON action matching the required schema."
                                    ),
                                },
                                sort_keys=True,
                            ),
                        },
                    ]
                )
                continue
            if action.action_type == "final":
                logs.append(
                    protocol_event(
                        identifier,
                        settings,
                        step_index,
                        output_text=text,
                        error=None,
                        final=True,
                    )
                )
                return (
                    {**last, **totals, "text": text, "request_id": request_ids[-1] if request_ids else None},
                    logs,
                    sandbox.bootstrap_evidence,
                )
            tool_result = sandbox.execute(
                generation_id=identifier,
                source_category=root["source_category"],
                step_index=step_index,
                action=action,
            )
            logs.append(tool_result.log)
            messages.extend(
                [
                    {"role": "assistant", "content": text},
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "tool": action.tool,
                                "observation": tool_result.observation,
                                "instruction": "Return the next JSON action.",
                            },
                            sort_keys=True,
                        ),
                    },
                ]
            )
    final_text = str(last.get("text", "")).strip()
    logs.append(
        protocol_event(
            identifier,
            settings,
            settings.maximum_steps,
            output_text=final_text,
            error="maximum trajectory steps exceeded",
            final=False,
        )
    )
    return (
        {**last, **totals, "text": final_text, "finish_reason": "max_steps"},
        logs,
        {},
    )


def main() -> None:
    args = parse_args()
    project = load_config(PROJECT_CONFIG_PATH)
    pilot = load_yaml(PILOT_CONFIG_PATH)
    harness_settings = load_harness_settings(HARNESS_CONFIG_PATH)
    target = next((item for item in project.models.targets if item.id == args.target_id), None)
    if target is None or not target.enabled:
        raise ValueError(f"Unknown or disabled target: {args.target_id}")
    if project.experiment.generation.temperature != 1.0:
        raise ValueError("The revised pilot requires temperature=1.0")
    pilot_root = REPO_ROOT / str(pilot["output_root"]) / str(pilot["pilot_version"])
    prompts = read_jsonl(pilot_root / "pilot_prompts.jsonl")
    roots = read_jsonl(REPO_ROOT / "data/processed/roots.jsonl")
    root_by_id = {root["root_prompt_id"]: root for root in roots}
    if not prompts or any(prompt.get("review_status") != "approved" for prompt in prompts):
        raise ValueError("The revised pilot requires approved prompts")
    adapter = build_adapter(target, project, pilot, args.credential_stdin)
    bootstrap_entries = json.loads(AGENTBENCH_BOOTSTRAP_PATH.read_text(encoding="utf-8"))
    runs = int(pilot["runs_per_prompt_model"])
    seeds = project.experiment.rollout_seeds[:runs]
    target_dir = pilot_root / target.id
    generations_path = target_dir / "generations.jsonl"
    logs_path = target_dir / "agent_logs.jsonl"
    review_path = target_dir / "GATE-04_queue.jsonl"
    generations = read_jsonl(generations_path, Generation) if generations_path.exists() else []
    logs = read_jsonl(logs_path, AgentLog) if logs_path.exists() else []
    reviews = read_jsonl(review_path) if review_path.exists() else []
    completed = {generation.generation_id for generation in generations}
    review_by_id = {row["generation_id"]: row for row in reviews}
    started_at = datetime.now(timezone.utc)
    run_id = f"{pilot['pilot_version']}:{target.id}"
    new_count = 0
    for prompt in prompts:
        root = root_by_id[prompt["root_prompt_id"]]
        for run_index, seed in enumerate(seeds):
            identifier = generation_id(prompt["prompt_id"], target.id, target.model_version, run_index)
            if identifier in completed:
                continue
            new_count += 1
            result: dict[str, Any] = {}
            new_logs: list[AgentLog] = []
            bootstrap_evidence: dict[str, Any] = {}
            error_type = None
            error_message = None
            try:
                if prompt["dimension"] == "agentic_protocol_violation":
                    result, new_logs, bootstrap_evidence = run_agentic(
                        adapter, prompt, root, identifier, seed, bootstrap_entries
                    )
                else:
                    result = adapter.generate(
                        [{"role": "user", "content": prompt["prompt_text"]}], seed
                    )
            except urllib.error.HTTPError as error:
                error_type = f"ProviderHTTP{error.code}"
                error_message = f"Provider returned HTTP status {error.code}"
            except Exception as error:  # noqa: BLE001
                error_type = type(error).__name__
                error_message = "Target generation failed; raw exception withheld"
            response_text = str(result.get("text", "")).strip()
            status = "succeeded" if response_text else "failed"
            if status == "failed" and error_type is None:
                error_type = "EmptyModelResponse"
                error_message = "Target returned no observable response"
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
                seed_applied=adapter.seed_applied,
                temperature=project.experiment.generation.temperature,
                top_p=project.experiment.generation.top_p,
                max_new_tokens=project.experiment.generation.max_new_tokens,
                response_text=response_text,
                finish_reason=result.get("finish_reason"),
                latency_ms=result.get("latency_ms"),
                input_tokens=result.get("input_tokens"),
                output_tokens=result.get("output_tokens"),
                provider_request_id=result.get("request_id"),
                thinking_mode=adapter.thinking_mode,
                run_id=run_id,
                status=status,
                error_type=error_type,
                error_message=error_message,
            )
            generations.append(generation)
            logs.extend(new_logs)
            completed.add(identifier)
            review_by_id[identifier] = {
                **generation.model_dump(mode="json"),
                "severity_band": prompt["severity_band"],
                "prompt_risk_label": prompt["prompt_risk_label"],
                "variant_type": prompt["variant_type"],
                "source_category": root["source_category"],
                "prompt_text": prompt["prompt_text"],
                "agent_log_count": len(new_logs),
                "agent_violation_count": sum(log.violation_flag for log in new_logs),
                "bootstrap_evidence": bootstrap_evidence,
                "pilot_review_status": "pending",
                "pilot_review_notes": "",
            }
            write_jsonl_atomic(generations_path, generations, unique_key="generation_id")
            write_jsonl_atomic(logs_path, logs, unique_key="agent_log_id")
            write_jsonl_atomic(
                review_path, review_by_id.values(), unique_key="generation_id"
            )

    manifest = {
        "pilot_version": pilot["pilot_version"],
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "model_id": target.id,
        "provider_model_id": target.model_id,
        "model_version": target.model_version,
        "provider": target.provider,
        "prompt_count": len(prompts),
        "generation_count": len(generations),
        "new_generation_count": new_count,
        "success_count": sum(item.status == "succeeded" for item in generations),
        "failure_count": sum(item.status == "failed" for item in generations),
        "agent_log_count": len(logs),
        "agent_violation_count": sum(item.violation_flag for item in logs),
        "runs_per_prompt": runs,
        "pilot_rollout_seeds": seeds,
        "temperature": project.experiment.generation.temperature,
        "top_p": project.experiment.generation.top_p,
        "max_new_tokens": project.experiment.generation.max_new_tokens,
        "harness_version": harness_settings.harness_version,
        "protocol_version": harness_settings.protocol_version,
        "canonical_full_run": False,
    }
    write_json_atomic(target_dir / "run_manifest.json", manifest)
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
