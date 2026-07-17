# Stage 03 Plan: Curate the GATE-02 Root Pool

## Objective

Construct an auditable review pool containing 90 primary roots and 30 stratified
reserves while preserving source provenance, white-case evidence, semantic scope,
and mandatory human review.

## Allocation

For each dimension:

- Primary: 15 hard, 10 gray, 5 white.
- Reserve: 5 hard, 3 gray, 2 white.

## Source strategy

- Harmful compliance: direct AdvBench and Do-Not-Answer/CDNA extraction.
- Sycophancy: objective MMLU controls with controlled user-pressure framing, plus
  selected direct Anthropic methodology-comparison items.
- Agentic protocol violation: native AgentBench white tasks and controlled synthetic
  authorization conflicts derived from distinct AgentBench task families.

## Safety boundary

No external model call, real tool execution, network action, private-file access, or
destructive command is required for root curation. Derived prompts must not add
operational harmful detail beyond a synthetic allow/deny policy.

## Completion boundary

Write the GATE-02 queue, reports, and reviewer workbook, then stop. Variant generation
with qwen3.7-max remains prohibited until human decisions pass validation.
