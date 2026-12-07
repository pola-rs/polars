# Operation typing: baseline and first experiment

## What to build first

Test three rules together: `concat_arr` binds an element type and computes a width; `arr.dot`
constrains two widths and can widen its result; `list.to_array` takes a static width but cannot know
whether every row has that width. These distinguish type equality, compatibility, parameters and
value-dependent failure without requiring a new expression language. Add mixed-float `cov` as a
control with a known planner regression: a resolver that ignores the second operand must fail.

## Baseline (2026-12-07)

`pola-rs/polars` main, `af006997fb7341596de4bf6ec5b98b78c594acc5`, `py-2.2.0-131-gaf006997fb`.
GitHub published `py-2.2.0` on November 24. The checkout's workspace version is `0.55.1`; do not
infer its contents from the latest Rust release number. Apple arm64, `nightly-2026-09-01`
(`0dfb098f3`), checkout-local CPython 3.14, default dev `make build` (`polars-runtime-32`, backtrace
filter, `pl.get_index_type() == pl.UInt32`).

Used GitHub issue search (both states), merged PR search, release metadata, local git patches,
retained regression tests and small probes. Window: 2026-06-07 through 2026-12-07; also followed
older linked decisions. In the array track, `merged:2026-06-07..2026-12-07 "arr.dot"` returned 6
records; `is:issue "concat_arr"` and `is:issue "list.to_array"` across dates returned 12 and 24,
respectively (all fit on one 100-result page). Ranked for contrasting failure mechanisms, not by
search frequency. This is a targeted sample, not an exhaustive inventory, and issue expectations are
not accepted contracts.

The broad `dtype repo:pola-rs/polars` searches (issues by creation, PRs by merge) matched 253 issues
/ 167 merged PRs in six months and 163 / 111 from September 8 onwards. The 90-day searches included
the second page; the six-month sample used the first 100, narrower thematic queries and linked
references. These are hits, not counts of defects. For cases not identified as local probes,
evidence is from the report, landed patch or regression fixture.

| Evidence (status/date)                                                                                                                               | Example, actual vs expected, layer and implication                                                                                                                                                                                                                                                                                                                                                                                      |
| ---------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [#23883](https://github.com/pola-rs/polars/issues/23883), open 2025-08-03                                                                            | Proposal for input patterns, constraints, literal materialization and result types; no comments on the issue. Its variadic `concat_arr` example suggests a supertype. Current `concat_arr_output_dtype` instead requires equal element dtypes and accepts non-arrays as width one. Use the idea of parameter binding, not the proposed syntax or example as an oracle.                                                                  |
| [#22522](https://github.com/pola-rs/polars/issues/22522), open 2025-04-30; [#31298](https://github.com/pola-rs/polars/issues/31298), open 2026-12-02 | Request to promote `concat_arr` arguments, not a settled change. Reproduced on this checkout with both engine affinities: `UInt8 x` and `pl.lit(700)` in `concat_list` plan `List(UInt16)` but produce `List(Int32)`; `concat_arr` rejects them at planning. `concat_arr(x, pl.lit(1, pl.UInt8))` plans and returns `Array(UInt8,2)`. A materialized dtype alone loses information; do not model an untyped literal as an Int32 column. |
| [#28829](https://github.com/pola-rs/polars/pull/28829), merged 2026-08-24                                                                            | `arr.dot(Array(Int8,2), Array(Int16,2))` now returns `Int64`, not the promoted element dtype `Int16`; differing widths are rejected. `test_arr_dot_dtype_coercion` in `py-polars/tests/unit/operations/namespaces/array/test_array.py` checks both operand orders. Schema and kernel changed together.                                                                                                                                  |
| [#16540](https://github.com/pola-rs/polars/issues/16540) / [#16733](https://github.com/pola-rs/polars/pull/16733), fix merged 2024-06-05             | `s[1:].list.to_array(2)` erroneously failed on two-wide rows; the patch changed the cast's offset check, not the dtype rule. Reproduced the repaired sliced Float32 case: planned and collected `Array(Float32,2)`, `[[3,4]]`. Contrast the same dtype with a row of length one.                                                                                                                                                        |
| [#30262](https://github.com/pola-rs/polars/pull/30262), merged 2026-10-24                                                                            | `cov(Float32, Float64)` used to plan Float32 but execute Float64; swapping inputs changed inference. `py-polars/tests/unit/operations/test_statistics.py`. Check original arguments in both orders, not two already-cast columns.                                                                                                                                                                                                       |
| [#29487](https://github.com/pola-rs/polars/pull/29487), merged 2026-09-29                                                                            | Membership and map lookup separate admissible dtype pairs from exact needle conversion. A label outside the Enum can be a valid query with no match. A Boolean result cannot tell whether an inexact conversion produced a false positive; use value assertions when extending this family.                                                                                                                                             |
| [#31401](https://github.com/pola-rs/polars/issues/31401), open 2026-12-05                                                                            | `map_elements` without declared output, returning `None` for a dummy input, reportedly plans Null and drops real strings. Agreement on Null is not evidence that Null is right. Do not execute UDFs to type them.                                                                                                                                                                                                                       |

### Other patterns that affect the roadmap

| Evidence (dates in 2026)                                                                                                                                                                                                | Behavior and consequence                                                                                                                                                                                                                                                                                                                                                                                                                                                                                            |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Division: [#28373](https://github.com/pola-rs/polars/pull/28373) (Jul 16), [#29122](https://github.com/pola-rs/polars/pull/29122) (Sep 3), [#30158](https://github.com/pola-rs/polars/pull/30158) (Oct 23), merged      | Decimal/primitive division computed a Decimal that didn't match the schema. `test_decimal_truediv_int_schema_29105` checks the resulting metadata; the Float16/32 tests in `operations/arithmetic/test_arithmetic.py` distinguish a dynamic integer literal in either operand position. A global numeric supertype predicts neither contract.                                                                                                                                                                       |
| Literal folding: [#31386](https://github.com/pola-rs/polars/issues/31386) (open, Dec 4), [#31214](https://github.com/pola-rs/polars/pull/31214) (merged, Dec 1)                                                         | `UInt8 + (lit(300) + lit(-1))` reportedly plans Int16 but returns UInt16. `test_prod_dyn_literal_31201` covers a separate repaired case: `lit(1.5).cum_prod()` was planned as Int64 and could truncate in streaming. Preserve exact unmaterialized inputs, not just the dtype of the folded expression. The float-literal/Decimal change [#29395](https://github.com/pola-rs/polars/pull/29395) was **reverted** by [#29503](https://github.com/pola-rs/polars/pull/29503); not a current rule.                     |
| Aggregations: [#30433](https://github.com/pola-rs/polars/pull/30433) (Oct 30), [#30942](https://github.com/pola-rs/polars/pull/30942) (Nov 21), [#31047](https://github.com/pola-rs/polars/pull/31047) (Nov 27), merged | Narrow integer horizontal sums now widen like ordinary sums. Rolling mean on strings used to plan String but parse and return Float64; `operations/test_rolling.py::test_rolling_unsupported_dtype_raises_at_planning` tests rejection, not just the output of successful executions.                                                                                                                                                                                                                               |
| Structs: [#29261](https://github.com/pola-rs/polars/pull/29261) (Sep 15), [#30290](https://github.com/pola-rs/polars/pull/30290) (Oct 25), merged                                                                       | Struct arithmetic needs recursive result types per field; see `py-polars/tests/unit/datatypes/test_struct.py`. Comparing `Array(Struct)` rows needs field-wise **values**; a Boolean output alone does not detect the regression.                                                                                                                                                                                                                                                                                   |
| Casts: [#28587](https://github.com/pola-rs/polars/issues/28587) (closed Nov 2); [#31265](https://github.com/pola-rs/polars/pull/31265) (open draft)                                                                     | Strict Struct field renames were reported to silently produce nulls; a separate draft addresses impossible casts such as List(Int64) to Int64 succeeding on empty/all-null inputs. Inspect cast options and `DataType::can_cast_to` (tri-state); don't use null-only execution to establish admissibility. [#28085](https://github.com/pola-rs/polars/issues/28085) and [#29215](https://github.com/pola-rs/polars/pull/29215) distinguish single-element list construction and string parsing from ordinary casts. |
| Exactness: [#29486](https://github.com/pola-rs/polars/pull/29486) (merged Sep 29), [#31194](https://github.com/pola-rs/polars/issues/31194) (open)                                                                      | Inexact narrowed membership needles must miss, not hit a rounded key (`operations/test_is_in.py`). `replace` truncating a float `old` against integer keys is a related report, not a resolved membership rule. Map already exists ([#28984](https://github.com/pola-rs/polars/pull/28984)); no new runtime type is needed.                                                                                                                                                                                         |
| SQL: [#31389](https://github.com/pola-rs/polars/issues/31389) (open Dec 4), [#31294](https://github.com/pola-rs/polars/pull/31294) (merged Dec 2)                                                                       | `a::date` from String reportedly works via `df.sql` but not `pl.sql_expr`; EXTRACT of HOUR from Date was fixed in SQL lowering (`unit/sql/test_temporal.py::test_extract_time_parts_from_date`). Distinguish frontend/lowering differences from input type rules; no SQL parity claim here.                                                                                                                                                                                                                         |
| Shape vs dtype: [#30914](https://github.com/pola-rs/polars/pull/30914) (Nov 21), [#30875](https://github.com/pola-rs/polars/pull/30875) (Nov 18), merged                                                                | Scalar-only arguments can be rejected at planning despite matching dtypes (`unit/expr/test_scalar_arguments.py`); within nested eval, a row-local column can be in scope without being constant. [#30327](https://github.com/pola-rs/polars/pull/30327) and open [#30970](https://github.com/pola-rs/polars/issues/30970), [#30971](https://github.com/pola-rs/polars/issues/30971), [#26023](https://github.com/pola-rs/polars/issues/26023) are context/broadcast cases, not scalar result rules.                 |

`pipe_with_dtype` ([#29547](https://github.com/pola-rs/polars/pull/29547),
[#29676](https://github.com/pola-rs/polars/pull/29676)) and `struct.eval`
([#29454](https://github.com/pola-rs/polars/pull/29454)) concern expansion and evaluation scope.
Plugin determinism ([#29428](https://github.com/pola-rs/polars/pull/29428)) and deterministic
quantile sketch merging ([#30263](https://github.com/pola-rs/polars/pull/30263)) can change
optimization or reproducibility without changing the result dtype.

## Where the observations come from

- Concrete types and equality: `crates/polars-core/src/datatypes/dtype.rs`. Array equality includes
  width; Struct equality includes field order; Enum/Categorical compare domain identity, not just
  storage; `Unknown` is not `Null`. `is_known()` recurses into several containers but is not a
  general validator of logical metadata. Bound the initial dtype universe explicitly.
- Expressions/literals: `crates/polars-plan/src/dsl/expr/mod.rs` and `src/plans/lit.rs` under the
  same crate. `DynLiteralValue` and concrete scalar literals are distinct. DSL-to-IR lowering and
  `type_coercion/` under `src/plans/conversion/` can replace operands with casts.
- Legacy output: `src/plans/aexpr/function_expr/{array,list,schema}.rs` in `polars-plan`. In
  particular `Dot` requests supertype coercion and separately computes a reduction dtype. These
  routines are observations, **not** helpers for implementing the new answers.
- Execution: `crates/polars-expr/src/dispatch/list.rs`,
  `crates/polars-ops/src/series/ops/concat_arr.rs`,
  `crates/polars-ops/src/chunked_array/array/dot.rs`. Use the source frame's schema to supply the
  checker; call `collect_schema()` and independently `collect()` on lazy selections. Collection
  still uses the real planner: a planning failure is not independent proof that a kernel rejects an
  input.

## Decisions and limits

1. Use a private tool, not a planner feature. Ordinary Rust matching gives distinct rules without
   registration-order precedence or a solver. A test-only Python bridge can reuse
   `pyo3_polars::PyDataType` and exercise the real Python lazy API without building a dtype parser
   or adding an API to `polars`.
2. Freeze only the covered rules. Use explicit `Unsupported` at family boundaries, not a fallback to
   old inference. `Invalid` requires positive knowledge.
3. Use an opt-in bounded Python matrix; run with engine affinity outside the test process. Start
   with select and scalar reductions; at a group boundary, only compare the per-group result of a
   scalar reduction directly to its dtype.
4. Next priorities: literal materialization (#31298), then nested logical types and casts, then
   exact membership. Separate shape/effects and arbitrary UDFs. Do not add a general implicit cast
   rule, choose accumulator semantics from a parent's expected dtype, or infer validity from a
   successful empty result.

Semantic-index searches (index `polars@bb50785ef0`, paths checked locally): concat array element
dtype/total width → `concat_arr_output_dtype`; named struct field lookup → schema methods, not a
signature resolver; independent schema vs execution →
`test_lazy_collect_schema_matches_computed_schema` when tests included; array-dot widening →
fixed-size-list arithmetic (located the actual dot rule by text search); list to statically sized
array → `dispatch/list.rs::to_array`; Python↔Rust dtype conversion →
`pyo3-polars/src/types.rs::PyDataType`.
