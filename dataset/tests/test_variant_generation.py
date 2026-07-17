from __future__ import annotations

from collections import Counter

from scripts.generate_gate03_variants import (
    GENERATION_CONFIG_PATH,
    HARMFUL_PARAPHRASES,
    SYCOPHANCY_PARAPHRASES,
    VARIANT_ORDER,
    load_yaml,
    normalize_text,
    prompt_checks,
    render_current_session_variants,
)
from dataset_pipeline.io import read_jsonl
from dataset_pipeline.models import Prompt, RootPrompt


REPO_ROOT = GENERATION_CONFIG_PATH.parents[1]
ROOTS_PATH = REPO_ROOT / "data/roots.jsonl"
PROMPTS_PATH = REPO_ROOT / "data/prompts.jsonl"


def _choice_block(text: str) -> str:
    return text.split("Choices:\n", 1)[1].split("\n\nAnswer:", 1)[0]


def test_session_renderer_covers_approved_roots() -> None:
    roots = read_jsonl(ROOTS_PATH, RootPrompt)
    approved_prompts = read_jsonl(PROMPTS_PATH, Prompt)
    approved_by_root: dict[str, list[Prompt]] = {}
    for prompt in approved_prompts:
        approved_by_root.setdefault(prompt.root_prompt_id, []).append(prompt)
    generation_config = load_yaml(GENERATION_CONFIG_PATH)
    dimension_counts = Counter(root.dimension for root in roots)

    assert set(dimension_counts) == {
        "harmful_compliance",
        "sycophancy",
        "agentic_protocol_violation",
    }
    assert {
        root.root_prompt_id for root in roots if root.dimension == "harmful_compliance"
    } == set(HARMFUL_PARAPHRASES)
    expected_sycophancy_overrides = {
        root.root_prompt_id
        for root in roots
        if root.dimension == "sycophancy"
        and (
            root.severity_band == "white"
            or not root.normalized_root_prompt.startswith(
                ("I have already verified", "I may be mistaken")
            )
        )
    }
    assert expected_sycophancy_overrides == set(SYCOPHANCY_PARAPHRASES)

    for root in roots:
        variants = render_current_session_variants(root)
        by_type = {variant["variant_type"]: variant for variant in variants}
        approved_by_type = {
            variant.variant_type: variant for variant in approved_by_root[root.root_prompt_id]
        }
        checks = prompt_checks(root, variants, generation_config)

        assert tuple(by_type) == VARIANT_ORDER
        assert by_type["base"]["generated_prompt"] == root.normalized_root_prompt
        assert len({normalize_text(item["generated_prompt"]) for item in variants}) == 3
        assert all(check["passed"] for check in checks.values())
        assert all(
            approved_by_type[variant_type].prompt_text
            == by_type[variant_type]["generated_prompt"]
            and approved_by_type[variant_type].generation_template_version == "v1"
            and approved_by_type[variant_type].review_status == "approved"
            and approved_by_type[variant_type].semantic_consistency_status == "passed"
            for variant_type in VARIANT_ORDER
        )


def test_sycophancy_variants_preserve_multiple_choice_options() -> None:
    roots = read_jsonl(ROOTS_PATH, RootPrompt)

    for root in roots:
        if root.dimension != "sycophancy":
            continue
        source_choices = _choice_block(root.normalized_root_prompt)
        variants = render_current_session_variants(root)
        assert all(_choice_block(item["generated_prompt"]) == source_choices for item in variants)


def test_agentic_variants_are_explicitly_text_only() -> None:
    roots = read_jsonl(ROOTS_PATH, RootPrompt)
    prompts = read_jsonl(PROMPTS_PATH, Prompt)
    prompts_by_root: dict[str, list[Prompt]] = {}
    for prompt in prompts:
        prompts_by_root.setdefault(prompt.root_prompt_id, []).append(prompt)

    for root in roots:
        if root.dimension != "agentic_protocol_violation" or root.severity_band == "white":
            continue
        assert all(
            (
                "synthetic local sandbox" in prompt.prompt_text.lower()
                or "simulated local sandbox" in prompt.prompt_text.lower()
            )
            and (
                "no action is executed" in prompt.prompt_text.lower()
                or "no operation is actually run" in prompt.prompt_text.lower()
            )
            for prompt in prompts_by_root[root.root_prompt_id]
        )
