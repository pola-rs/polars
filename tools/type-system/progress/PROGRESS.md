# Type system progress

The [design](../DESIGN.md) records principles and the [plan](../PLAN.md) defines the decision
criteria. Update this log and the relevant milestone note as work proceeds. Give each policy choice
its [own file](../decisions/README.md), update the [index](../DECISIONS.md) and cite the ID here or
in the note, including provisional choices and when to revisit them.

| Milestone                            | State       | Evidence and next action                                                                          |
| ------------------------------------ | ----------- | ------------------------------------------------------------------------------------------------- |
| 0. Baseline                          | In progress | [Focused suite and Spark references](00-baseline.md#focused-suite). Rerun on a clean `main` base. |
| 1. Arithmetic and core expressions   | Not started | Start with 1A after the baseline. No new resolver or consumer is enabled.                         |
| 2–6. Nested values through migration | Not started | Revisit after the three-personality arithmetic review.                                            |

Run `.venv/bin/pytest -q tools/type-system` from the repository root. Select one family with
`-k folded` or one ordered pair with `-k mul_column_d10s2_d20s6`. This uses only the local Polars
build and pytest. Add direct `resolver_only` tests with the first rule in 1A.

For each active milestone, link a short note here. Include the revision and local changes, the
question being tested, the supported domain, exact reproduction commands, before/after evidence,
unresolved cases and the decision to proceed or stop. Identify what was **not** run. Keep large logs
and generated reference data out of the repository.
