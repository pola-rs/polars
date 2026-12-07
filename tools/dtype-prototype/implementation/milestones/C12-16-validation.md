# C12–16 validation — late static rejection

These queries reject an input dtype or static option at execution, even though the planner has
already returned a field. The independent resolver says `Invalid`; no result column exists. The
reviewed exceptions preserve that disagreement rather than accepting the planned field as the
answer.

| Area                       | Exact keys across both reports | Why execution rejects after planning                                                                                                                                                                                   |
| -------------------------- | -----------------------------: | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| C12 rolling-by             |                              7 | The field mapper does not check the index domain, count-vs-calendar window units, positive window size, or the right-closed edge required by rank. `RollingByWindows::new` and the rank dispatch enforce these checks. |
| C14 power and trigonometry |                              7 | Numeric execution does not accept a date/datetime operand, a `Null` exponent dtype, or string/date input for the selected trigonometric functions. The field mapper still widens or preserves the nominal dtype.       |
| C15 business days          |                              4 | An all-false week mask is rejected by the business kernels; `add_business_days` also rejects a duration start. The fields are independently fixed or propagated before those checks.                                   |
| C16 integer range          |                              2 | The declared `Int64` range field does not check `step=0`. Both integer-range execution paths reject it.                                                                                                                |

`area_rejections.entries()` is keyed by the exact original operand records, static options, root
scope and aliases, engine, and observed phase, field and error. It does not match pytest IDs, other
engine/scope combinations, or schema-only and successful queries. The computed range start and the
empty series name on the power probes are retained because they are part of the original signatures.
The truediv finding is tracked separately.

The permitted baseline artifacts had 19 matching findings in each lane. The streaming lane had 19
distinct keys; the in-memory lane had 18 (eager and lazy negative-window queries both used the
in-memory engine and produced one identical key). The union was 20 keys. A stdlib-only comparison
verified that both artifacts match the hand-authored entries exactly, including their source paths,
with no uncovered or extra keys. PCX and source inspection traced the business and rolling
restrictions; the zero-step and power guards were confirmed directly in the dispatch/runtime code.

The focused `check_shadow_area_rejections.py` probes trigger the corresponding runtime errors and
require an exact reviewed key. They also mutate keys to confirm that neighboring inputs, scopes,
controls and outcomes are not exempt. Run the focused tests after wiring the entries and building
the runtime with `polars-python/dtype-shadow`, once per `POLARS_ENGINE_AFFINITY` lane. The runtime
probes were not run in this isolated checkout.

Follow-up: share static domain/option checks between schema resolution and execution, without moving
value- or shape-dependent checks into planning. Once a case is rejected in planning, remove its
exact exception instead of extending it to the new phase. No production changes are included here.
