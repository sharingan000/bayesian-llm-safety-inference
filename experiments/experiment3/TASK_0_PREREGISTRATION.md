# Task 0: Experiment 3 Preregistration

Task 0 froze the WS-C decision rules before any real-data WS-C C2, C3, or C4
result table was inspected. Synthetic mock outputs were used only to verify the
pipeline and did not inform these decisions.

## Frozen Decisions

- H3 Brier non-inferiority margin: `0.01`
- H1 low-n levels: `5`, `10`, and `15` distinct training roots per model cell
- Split seeds: `0`, `1`, `2`, `3`, and `4`
- Split unit: `root_id`
- Train/test allocation: 70/30 within each trait
- Nesting rule: variants, repeated runs, and ratings from one root remain on
  the same side of every split and do not increase the root-level sample size

Each released trait contains 30 roots, so every split contains 21 training
roots and 9 test roots. All preregistered low-n levels are therefore feasible.

## Authoritative Record

The authoritative preregistration is Git commit
`30816ce6a2c8ccef156fcd68d0edd17ce82557b4`, created on 2026-07-23 before
the final WS-C run. This file is a later organizational mirror of that record;
it does not replace or backdate the original Git history.
