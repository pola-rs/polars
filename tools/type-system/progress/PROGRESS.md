# Type system progress

The [design](../DESIGN.md) records principles and the [plan](../PLAN.md) defines the decision
criteria. Update this log and the relevant milestone note as work proceeds. Give each policy choice
its [own file](../decisions/README.md), update the [index](../DECISIONS.md) and cite the ID here or
in the note, including provisional choices and when to revisit them.

| Milestone                            | State       | Evidence and next action                                                                                                  |
| ------------------------------------ | ----------- | ------------------------------------------------------------------------------------------------------------------------- |
| 0. Baseline                          | Reproduced  | [Clean build](00-baseline.md#clean-checkout): 682 focused tests passed per engine.                                        |
| 1. Arithmetic and core expressions   | In progress | [1A: shadow](01a-native-mul.md), [1B: native and SQL](01b-mul-consumer.md), [1C: three personalities](01c-arithmetic.md). |
| 2–6. Nested values through migration | Not started | Revisit after the three-personality arithmetic review.                                                                    |

From the repository root, build with
`CARGO_PRIMARY_PACKAGE=1 make build ARGS='--features polars-python/type-system'`, then run
`.venv/bin/pytest -q tools/type-system`. Use `-m resolver_only` for direct rule tests, `-k folded`
for one family or `-k mul_column_d10s2_d20s6` for one ordered pair. The original baseline files
still run on an ordinary build; the new checks require the private test bindings.

**Open for 1D (dancsi):** do we also need weak string literals? Compare `lit("x")`, an explicitly
typed `String` literal and a `String` column against `Enum` and `Categorical` in both orders. Check
equality, ordering and common results with both known and unknown labels. Record whether binding
depends on the target domain and where a cast or a published field ends that flexibility. No string
binding policy is decided by [LIT-001](../decisions/LIT-001.md).

For each active milestone, link a short note here. Include the revision and local changes, the
question being tested, the supported domain, exact reproduction commands, before/after evidence,
unresolved cases and the decision to proceed or stop. Identify what was **not** run. Keep large logs
and generated reference data out of the repository.
