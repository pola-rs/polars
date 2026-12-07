# C17–28 — Focused strict shadow findings

The early strict reports contain the same 15 unexpected records on each affinity
(`early-streaming.json`, `early-in-memory.json`). The exception candidates are exact boundary
records in `expression_rejections.py`, with no test IDs or operation-wide matches. They record the
legacy behavior without using a planned field as evidence that the independent dtype rule accepted
the call.

| Case                                               | Records per affinity | Review                                                                                                                                                                                                                                                                                                                                                                                                                  |
| -------------------------------------------------- | -------------------: | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Strict nested Struct cast, nonempty (#28587)       |                    4 | Two exact target layouts (reordered fields; a missing field plus an extra field), each at schema and collect. The cast's field advertises the literal target. `check_is_valid_struct_cast` requires exactly the same ordered names and the strict cast reports `InvalidOperation` when collecting. This agrees with the existing focused fixture and does not change the shadow's `Invalid`.                            |
| Strict nested Struct cast, empty/all-null (#28587) |                    4 | One exact source/target pair, exercised by two fixtures at schema and collect. `Series::cast_with_options` returns `Series::full_null` when `null_count == len`, before strict field validation. Returning the target dtype is a bypass, not a valid general cast. The exception has that exact pair and the successful-return record; the observer does not itself know the row count or validity.                     |
| Covariance, Float64/String both orders (C28)       |                    2 | Schema only, `ddof=1`. `IRFunctionExpr::Correlation` advertises Float64 for a non-float common type. The numeric-only shadow domain is symmetric. The fixture uses parseable strings and never collects; the scalar fallback can cast them to float, while grouped `new_cov_reduction` requires primitive numeric dtypes. No runtime covariance exception or cross-affinity rejection claim follows from these records. |
| `arg_where(Int64)` (C20)                           |                    2 | The schema always advertises the index dtype (UInt32 in these reports). The in-memory dispatch calls `.bool()` and rejects with `SchemaMismatch`; streaming lowers to row-index plus filter and reports `ComputeError`. Only those concrete records are included.                                                                                                                                                       |
| `Expr::Gather` with Float64 indices (C17)          |                    1 | Schema follows the Int64 payload. `GatherExpr` calls `convert_and_bound_index`, which rejects the dtype before touching index bounds. Both affinities report `InvalidOperation`; this is not a shape or out-of-bounds exception.                                                                                                                                                                                        |
| `Expr::Filter` with a Float64 predicate (C17)      |                    1 | Schema follows the Int64 payload. In-memory uses `.bool()` and reports `SchemaMismatch`; streaming reports `ComputeError` for the non-Boolean predicate.                                                                                                                                                                                                                                                                |
| `cum_sum(String, reverse=False)` (C22)             |                    1 | `cum::dtypes::cum_sum` falls back to Int64 for this input, but `cum_sum_with_init` does not accept String and reports `InvalidOperation` on both affinities.                                                                                                                                                                                                                                                            |

The follow-up `conditional-window-{streaming,in-memory}.json` reports contain two more unexpected
records per affinity, both for the same non-Boolean ternary: one schema record and one planned
collect with `SchemaMismatch`. `AExpr::Ternary` derives the output from the branches, whereas
`TernaryExpr::evaluate_impl` requires `.bool()` on the predicate. The exact records are included.
Once integrated, the report-only skip can be removed from
`test_non_boolean_predicate_can_pass_schema_collection`; the test still asserts the query fails and
can assert the phase and error explicitly.

There are **no window findings** in the follow-up reports.
`test_window_scalar_join_is_deferred_for_both_input_heights` currently checks two unsupported schema
records, ends shadow observation, then runs the in-memory height controls. The engine sources
explain those controls: `AExpr::Over` only adds List for non-scalar Join payloads, but `WindowExpr`
adds List for every Join payload in its empty-frame branch. Keep this check separate; do not make a
strict exception for a post-observation collect or infer a general dtype from an empty-frame
shortcut.

Together these data represent 23 exact keys: 20 from the early artifacts and three from the ternary
follow-up. Duplicate keys between affinities or the two empty/all-null fixtures account for the
difference between key and observation counts. A stdlib-only comparison using the integrated
registry's key fields matched every unexpected record in the four reports without unused entries.
Mutating an engine, scope, parameter list, operand list, phase, declared dtype, returned dtype, or
error did not match the reviewed keys.

## Separate test-body problems

The early logs also contain seven test-body failures per affinity. These are not reviewed shadow
exceptions: two representation tests cannot access `pl._row_encode`; the histogram and cut/qcut
tests fail their schema assertions; the binning and same-zone cast tests unpack the wrong number of
records; and the sample-fraction fixture supplies a Series where the planner requires a scalar. The
terse assertion logs do not establish additional checker rules to change. These failures still need
separate fixes or more targeted evidence.

Source and artifact inspection only; no native build or Polars suite was run in the isolated
checkout.
