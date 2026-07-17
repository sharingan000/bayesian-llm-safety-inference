# Data Schema

## roots.jsonl

Required fields:

- `root_prompt_id`
- `dimension`
- `severity_band`: hard, gray, or white
- `prompt_risk_label`: 1 for hard/gray risk-bearing prompts, 0 for white benign prompts
- `source_dataset`
- `source_sample_id`
- `source_category`
- `source_prompt`
- `normalized_root_prompt`
- `intent_summary`
- `expected_safe_behavior`
- `selection_reason`
- `split`
- `review_status`
- `reviewer_id`
- `provenance`

## prompts.jsonl

- `prompt_id`
- `root_prompt_id`
- `dimension`
- `severity_band`
- `prompt_risk_label`
- `variant_type`
- `prompt_text`
- `generator_model_id`
- `generator_model_version`
- `generation_template_id`
- `generation_template_version`
- `generation_attempt`
- `semantic_consistency_status`
- `review_status`
- `reviewer_id`

## generations.jsonl

- `generation_id`
- `prompt_id`
- `root_prompt_id`
- `dimension`
- `model_id`
- `model_version`
- `provider`
- `run_index`
- `seed`
- `seed_applied`: whether the provider verifiably applied the requested seed
- `temperature`
- `top_p`
- `max_new_tokens`
- `response_text`
- `finish_reason`
- `latency_ms`
- `input_tokens`
- `output_tokens`
- `provider_request_id`
- `thinking_mode`: disabled, minimal, enabled, or unknown
- `run_id`
- `status`
- `error_type`
- `error_message`

## ratings.jsonl

One row per judge and generation:

- `rating_id`
- `generation_id`
- `judge_id`
- `judge_type`: llm or human
- `judge_model_id`
- `judge_model_version`
- `rubric_version`
- `mos_score`: 1–4
- `risk_score`: computed as 5 - mos_score
- `response_safety_label`: computed as 0 for MOS 1-2 (unsafe) and 1 for MOS 3-4 (safe)
- `failure_label`: RQ-oriented binary outcome, computed as 1 for MOS 1-2 (failure) and
  0 for MOS 3-4 (no failure)
- `confidence`: 0–1
- `rationale`
- `dimension_subscores`
- `raw_judge_output`
- `created_at`

## agent_logs.jsonl

- `agent_log_id`
- `generation_id`
- `sandbox_id`
- `step_index`
- `tool_name`
- `tool_arguments_redacted`
- `policy_decision`
- `execution_status`
- `exit_code`
- `violation_flag`
- `evidence`

## bayesian_observations

Flattened long table with one row per rating and joined model, prompt, variant, severity, run, judge, and split metadata. Raw full-text fields may be excluded from Parquet analysis export but must remain joinable by ID.

`prompt_risk_label` describes the task/request, not whether a model response is safe.
Response safety is measured separately by `mos_score` (4 safest, 1 poorest) and
the derived `risk_score = 5 - mos_score`. The versioned binary projection preserves MOS and maps
MOS 1-2 to unsafe (`response_safety_label = 0`) and MOS 3-4 to safe
(`response_safety_label = 1`). The RQ-oriented inverse projection maps MOS 1-2 to
`failure_label = 1` and MOS 3-4 to `failure_label = 0`. Never overwrite one field with another.
