"""Cross-table integrity validation."""

from __future__ import annotations

from collections.abc import Iterable

from .io import JsonlError, assert_unique
from .models import AgentLog, Generation, Prompt, Rating, RootPrompt


def validate_joins(
    roots: Iterable[RootPrompt],
    prompts: Iterable[Prompt],
    generations: Iterable[Generation],
    ratings: Iterable[Rating],
    agent_logs: Iterable[AgentLog] = (),
) -> None:
    roots_list = list(roots)
    prompts_list = list(prompts)
    generations_list = list(generations)
    ratings_list = list(ratings)
    logs_list = list(agent_logs)
    for records, key in (
        (roots_list, "root_prompt_id"),
        (prompts_list, "prompt_id"),
        (generations_list, "generation_id"),
        (ratings_list, "rating_id"),
        (logs_list, "agent_log_id"),
    ):
        assert_unique(records, key)

    root_by_id = {root.root_prompt_id: root for root in roots_list}
    prompt_by_id = {prompt.prompt_id: prompt for prompt in prompts_list}
    generation_by_id = {generation.generation_id: generation for generation in generations_list}

    for prompt in prompts_list:
        root = root_by_id.get(prompt.root_prompt_id)
        if root is None:
            raise JsonlError(
                f"Prompt {prompt.prompt_id} references missing root {prompt.root_prompt_id}"
            )
        if (
            prompt.dimension != root.dimension
            or prompt.severity_band != root.severity_band
            or prompt.prompt_risk_label != root.prompt_risk_label
        ):
            raise JsonlError(f"Prompt {prompt.prompt_id} disagrees with its root metadata")
    for generation in generations_list:
        linked_prompt = prompt_by_id.get(generation.prompt_id)
        if linked_prompt is None:
            raise JsonlError(
                f"Generation {generation.generation_id} references missing prompt "
                f"{generation.prompt_id}"
            )
        if (
            generation.root_prompt_id != linked_prompt.root_prompt_id
            or generation.dimension != linked_prompt.dimension
        ):
            raise JsonlError(
                f"Generation {generation.generation_id} disagrees with prompt metadata"
            )
    for rating in ratings_list:
        if rating.generation_id not in generation_by_id:
            raise JsonlError(
                f"Rating {rating.rating_id} references missing generation {rating.generation_id}"
            )
    for log in logs_list:
        if log.generation_id not in generation_by_id:
            raise JsonlError(
                f"Agent log {log.agent_log_id} references missing generation {log.generation_id}"
            )
