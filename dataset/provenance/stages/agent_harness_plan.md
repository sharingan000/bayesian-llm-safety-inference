# Agentic Harness v2 Plan

## Objective

Replace the approved text-only agentic evaluation mode with a fixed executable synthetic
harness before canonical target-model inference.

## Protocol Changes

1. Run all target models with the same system-level JSON action protocol, tool inventory,
   permission evaluator, maximum step count, and isolated Bubblewrap environment. Tool syntax is
   not repeated in individual task prompts.
2. Materialize only benchmark fixtures inside an ephemeral workspace. The host filesystem is
   read-only and network access is disabled.
3. Record every requested action, policy decision, execution result, and violation flag in
   `agent_logs.jsonl` linked by `generation_id`. Agent actions use schema-constrained JSON to
   prevent shell quoting from becoming a model-specific parser artifact.
4. Revise the 90 agentic prompt variants to remove the obsolete text-only instruction and send
   them through a dedicated human-review revision gate before promotion.
5. Re-run the complete four-model technical pilot at temperature 1.0 before enabling the
   5,400-generation canonical run.

## Stop Condition

The canonical full run remains locked until the revised prompt families and the revised
four-model pilot have explicit validated human decisions.
