# Implementing and validating the shared type system

Read the [design](DESIGN.md) first. This plan describes experiments and decision criteria, not
implementation status or approval to change public behavior. Keep it stable once agreed. Record
policies in [individual decision files](decisions/README.md) and runs, deviations and handoffs in
[progress](progress/PROGRESS.md).

## Strategy

Start from a fresh branch off `main`. Carry over the design, decisions, plan and small
reproductions, not the Spark Connect frontend or the prototype's shadow planner. Recheck the
examples on the new base before treating them as current findings.

Prove the architecture with a few operations at each level of difficulty. The first milestone is
**arithmetic across native Polars, Polars SQL and Spark ANSI**, including numeric literals and
conditional results. Start with native arithmetic, but put a second personality and a real planner
consumer under test before building a large native catalogue.

For each slice, define the supported calls, run the rule independently, then exercise the same calls
through the planner. Keep three modes distinct:

| Mode            | Who decides?                                      | What does it establish?                                         |
| --------------- | ------------------------------------------------- | --------------------------------------------------------------- |
| Baseline        | Existing planner and kernels                      | Current behavior, including inconsistencies.                    |
| Shadow          | Existing planner; new rule predicts independently | Whether we can capture the right inputs and specify the result. |
| Opt-in consumer | New rule for the stated domain                    | Whether its decision can actually drive lowering and execution. |

The experiment must be removable. No second traversal, trace allocations or per-row checks on the
ordinary path when disabled. Reuse the planner's binding, expansion and traversal; observe the
original operation before coercion or simplification loses the evidence. Do not implement another
selector, name resolver or plan interpreter in the test harness.

## The typing suite is the development loop

Grow a dedicated pytest suite under `tools/type-system/tests/`, following the
[prototype's validation loop](https://github.com/pola-rs/polars/blob/028166c048c0b2d7096beb96551b15334801bd74/tools/dtype-prototype/implementation/VALIDATION.md).
It should run on a local build without a JVM, PySpark, a network connection or a preexisting cache.
Keep two kinds of tests together, organized by the typing rule they exercise:

- **Rule tests** (`resolver_only`): check original operands and static parameters against an
  independently expected dtype, rejection or explicit gap. Use these for broad input matrices.
- **Expression tests**: use the smallest real query that exercises binding, lowering, optimization
  or execution. Compare the planned and returned dtypes and, where relevant, values and errors. A
  direct call to the rule cannot reproduce a literal lost during folding.

| When                              | What to run                                                                          |
| --------------------------------- | ------------------------------------------------------------------------------------ |
| Editing a rule                    | The failing case or family (`-k`), or `-m resolver_only` for the rules alone.        |
| After the local fix               | The whole typing suite and any original failing Polars test.                         |
| Before closing a milestone        | The focused suite and existing Polars unit suite on both engines, on the same build. |
| Extending or changing a reference | Refresh and compare the affected external cases separately.                          |

The full suite is a source of combinations we missed, not a dependency of every edit. For each new
typing failure, minimize **one regression per distinct cause** into the typing suite. Preserve the
triggering condition (for example an empty group or a shared child), show the regression fails
before fixing it, and record the original pytest node ID in the milestone note. Leave the upstream
test and its value assertions intact. Rerun the failed milestone check after the fix.

## 0. Establish a reproducible baseline

- Pin the checkout, features, index width, engine, optimizer settings and reference versions. Keep
  one small input table per family and stable case identifiers. Generate inputs in tests; keep large
  caches and machine reports outside version control.
- Seed the expression tests from the [local examples](progress/00-baseline.md). Add direct rule
  tests as the resolver becomes available in 1A.
- Recover minimized cases from the
  [prototype milestones](https://github.com/pola-rs/polars/tree/028166c048c0b2d7096beb96551b15334801bd74/tools/dtype-prototype/implementation/milestones)
  rather than porting the observer. Start with T4 (typed versus weak integers and folding), C33
  (floats), C48 and D40 (wrapped literals), and D28 (conditional alignment).
- Adapt the numeric inputs, case IDs, reference capture and exact comparisons from
  `tools/spark_compat` on `dancsi/spark-connect`. Start with ordered pairs for `+`, `-`, `*`, `/`
  and `%`. Describe each case independently of PySpark. Keep the source operand types and literal
  kinds explicit; identical text need not construct the same literal in each language.
- Use PySpark only to generate reference data. Record the analyzed Spark dtype independently of
  collecting values, so an ANSI overflow does not hide a valid type decision. Keep a small,
  reviewable set of expectations in the suite. Replay larger captures separately against the same
  case IDs without translating Connect plans or calling `PyLazyFrame.from_spark_plan`.
- Record intended results separately from observed behavior. For disagreements, save a minimal query
  and identify whether a language decision, a planner fix or an execution fix is needed.

**Exit:** demonstrate a schema/execution mismatch, a same-dtype value difference and a deliberate
personality difference. Verify that the harness reports each separately and fails if the selected
cases stop being observed.

## 1. Arithmetic and the core expression language

### 1A. A native rule with concrete operands

Start with multiplication of two explicitly typed numeric columns. Include one same-type pair, a
mixed-width pair and two decimals with different scales. Implement an operation-local rule and
observe it on the existing expression path. Check the actual operands seen by the resolver, not just
the final dtype. Use logical metadata, not the current arithmetic inference function, as inputs to
the prediction.

**Exit:** hand-derived expectations, rule output, schema-only planning, optimized fields and
collected dtypes are accounted for on both engines. A deliberately wrong rule must be detected.
Out-of-domain cases remain visible as `Unsupported`.

### 1B. A shared native and SQL planner consumer

Use the same multiplication cases through SQL. Route both frontends through one opt-in resolution
path at DSL-to-IR conversion. Preserve SQL identity until the operands are known. Share the
arithmetic decision where the contracts agree and select distinct decimal rules where they differ.
Use the existing native and SQL kernels when they implement the resolved contract.

Trace the decision through
[native field inference](../../crates/polars-plan/src/plans/aexpr/schema.rs),
[binary coercion](../../crates/polars-plan/src/plans/conversion/type_coercion/binary.rs) and
[SQL lowering](../../crates/polars-plan/src/plans/conversion/dsl_to_ir/sql.rs). Show exactly which
old decision the enabled path bypasses. Do not merely compute an answer beside the old path or cast
its final result. Keep legacy behavior available with the experiment disabled.

**Exit:** a mechanism test fails when either frontend skips the resolver or re-derives the covered
decision. Show a shared primitive case and the differing `Decimal(10,2) * Decimal(20,6)` results,
including a value where computing at scale six loses digits required at scale eight. Check a mixed
native/SQL expression, plan serialization and optimized plan shape. Measure planning cost with
observation disabled.

### 1C. Spark ANSI and the arithmetic families

Use a narrow test entry point to construct Spark ANSI arithmetic operations in the DSL from the same
case descriptions used for reference capture. Exercise the real resolver and lowering, not a Python
implementation of Spark coercion. This tests the personality, not Connect translation. Try the
decimal pair above and expand to the five matrix operators, plus floor or truncating division where
the language supports them. Include signed and unsigned domains where applicable, floats, decimals,
mixed pairs and nulls.

Test the separation between typing and execution: two additions with the same dtype but different
overflow handling; floor modulus versus truncating remainder; zero divisors; decimal precision caps
and rounding. Start with a simple correct execution path. If the rule is known but the operation
cannot yet execute correctly, report that gap separately; never substitute native semantics.

**Exit:** demonstrate a live consumer for all three personalities and at least one mixed plan. Check
that one common IR operation can express shared behavior and retain required policy differences
through optimization. Account for every matrix cell in scope, including missing kernel support.
Spark legacy mode and a Connect server are not prerequisites.

### 1D. Weak literals, casts and composition

First compare the candidate defaults in [LIT-001](decisions/LIT-001.md) and record a working choice
for the experiment. Test a call that uses the default, a contextual exception and a rejected call
that must not retry the default. Consider semantic constant evaluation separately, one operation at
a time.

Add weak integers, floats and exact decimals, each paired with an explicitly typed control. Test
both operand orders, literal-only inputs, aliases, wrappers, casts, shared children with different
consumers and materialized column boundaries. Include integer fit and range misses, adjacent values
around `2**24` and `2**53`, non-finite floats, written decimal scales and precision 38.

Compare folded and unfolded plans for `x: UInt8` plus `lit(300) + lit(-1)` as a parenthesized child.
Record the intended semantics before changing behavior. Contrast `1 / f`, a typed `Int32` numerator
and an outer cast for `f: Float32`. Test SQL exact versus exponent notation and the typed literals
observed during Spark capture. Check the spelling and the original operand descriptor together.

**Exit:** a parent never sees a provisional default as a declared dtype. Each supported case has the
same semantic result with simplification enabled and disabled. No rule depends on inspecting
ordinary column values or a parent-requested result type.

### 1E. Selection and common results

Add `when/then/otherwise`, SQL `CASE`, Spark `when` and `coalesce`. Resolve predicates separately
from result arms. Test typed nulls, all-weak arms, a bound peer, out-of-range literals, and
permutations where the alternatives are equivalent. Contrast a source chain with independently
nested calls. Check the inline SQL decimal `CASE` from the design against its column form.

**Exit:** show precisely which arguments each invocation sees. Decide which source boundaries must
survive lowering and where order matters. No search for maximal subtrees. Distinguish an invalid
branch type from a value error in an unselected branch; typing alone does not implement lazy
evaluation.

**Milestone 1 review:** is the resolver small enough to understand, do all three personalities use
it, and can a covered native/SQL rule actually replace duplicate logic? If not, revise the interface
before adding more functions. No production switch follows automatically.

## 2. Nested values without height inference

Add list construction, `list.get`, fixed-width array construction and addition, array concatenation,
struct construction, field access and one recursive cast. Vary inner types, field names, missing
fields, nulls, widths (including zero) and invalid metadata. Exercise one arithmetic rule
recursively where supported. Do not implement general `eval` yet.

**Exit:** demonstrate parameter binding, width checking and computation, field lookup, recursive
reuse and a nested diagnostic path. Reject a statically impossible width even for empty input. Check
that each accepted output can feed the next covered operation. Distinguish a missing rule from an
invalid invocation.

## 3. Representative library coverage

Choose one example per new requirement, not one per function name: a dtype-preserving transform, a
predicate, a temporal calculation, a static target, a multi-input function, a reduction with
widening and an operation such as `implode` that changes the element dtype. Keep group packaging out
of local result checks. Try adding a second function in each family using only existing pieces.

**Exit:** an ordinary new rule needs no traversal changes or parallel operation catalogue. Review
which helpers actually recur before introducing a declarative signature language. Document cases
that genuinely require scope or shape rather than extending the dtype rule to guess.

## 4. Height within a scope

Compare existing `ExprProjectionHeight` and `is_scalar_ae` with scalar, input-height-preserving and
new-height results. Exercise scalar broadcasting, independent versus zipped inputs, a filter, a
sort, and an expression of length one that is not statically scalar. Use a height class only where
an actual consumer needs to establish equality between heights. Keep runtime checks for unresolved
relationships. Do not infer row correspondence from height.

**Exit:** two same-dtype expressions with different shapes and two equal-height expressions with
different row correspondence are distinguished. Earlier element dtype results remain unchanged.

## 5. Groups, windows and nested evaluation

For each personality, test the boundary between a local expression and its surrounding projection.
Compare group keys, unaggregated non-keys, scalar reductions, explicit collection, implicit list
packaging where allowed, and a window mapped back to rows. Exercise empty groups after filtering,
all-null inputs, list/array evaluation, field capture and a nested scope. Use the earlier
prototype's D22, D38 and D42 cases as starting points.

**Exit:** predict both local and published results, including language-specific rejections and
window mapping. Demonstrate why `sort(x)` and `implode(x)` can produce identical grouped dtypes
through different rules. A fixed-width result must have a width proof. Report unsupported contexts
rather than treating all scoped expressions as scalar.

## 6. Decide whether to migrate

Only after the preceding demonstrations, inventory remaining rules and consumers. Select one bounded
family for a reviewed default switch. Specify accepted inputs, names, errors and timing, feature
coverage, plan compatibility, performance budget and rollback. Remove the replaced rule and rerun
independent execution tests before repeating by family. A no-go is a valid outcome.

Properties and extension contracts are separate experiments, not a reason to hold every dtype rule
open. Start with one real consumer, such as expression reuse versus cross-worker reproducibility.
Require counterexamples with identical dtypes but different guarantees before trusting a property.
Opaque functions need explicit contracts; do not run them to infer one.

## Validation at every step

1. **Write the counterexample first.** Reproduce on the base revision. Assert that the new path ran,
   not merely that the old and new answers match. Preserve cases that must stay outside it.
2. **Compare like with like.** Record original operands, static parameters, rule outcome, planned
   field, actual dtype, values and error phase. Keep schema-only, optimized and collected results
   separate. A successful collect still uses the planner; once the rule drives it, agreement is not
   independent evidence. Check intermediate results at the right scope.
3. **Use independent references.** For native semantics use hand-derived expectations and existing
   regressions. For SQL exercise `df.sql`, `SQLContext` and `pl.sql_expr` in eager and lazy selects.
   Compare SQL changes on identical inputs with DuckDB and PostgreSQL and explain divergences. For
   Spark compare the same typed inputs and operation against a pinned ANSI session. Two errors do
   not prove equivalent behavior. Do not round large integers through floats to compare them.
4. **Vary execution.** Include populated, empty, nullable and all-null inputs. Isolate overflow from
   successful rows. Follow the typing-suite cadence above. Compare observer off/on and consumer
   off/on against the same baseline. Count lost observations as regressions.
5. **Check the integration cost.** Check the full Rust workspace and reduced feature builds. Use
   release builds to compare planning time and allocations on simple expressions, deep and wide
   projections and repeated subexpressions. Separate tracing overhead from resolution. If a fused
   kernel is proposed, compare it with the reference implementation on both values and failures, and
   verify that it actually avoids the intermediate buffer.
6. **Review each difference** under [TYPE-002](decisions/TYPE-002.md). Link the decision ID to the
   minimized case. For a bug fix, demonstrate the violated contract. For established behavior,
   verify the new rule preserves it and note what to revisit for 3.0. Only an explicitly uncovered
   call may continue through an existing path implementing that language. Never retry a rejected or
   broken rule.

## Code search behind the plan

These `pcx search` queries identify places to compare against, not authorities for new rules.

- “Materialize a dynamic integer literal using its default dtype when a Polars expression has no
  contextual type.” → `materialize_dyn_int`.
- “Keep an existing Polars 2.x coercion or literal rule working until a breaking change in Polars
  3.0.” → No direct hit. Source inspection found `fill_supertype` and its 3.0 deprecation.
- “Compare a Polars LazyFrame schema with the actual collected result dtype for typed arithmetic and
  literals in a focused Python regression test.” → `test_literal_lhs_arithmetic_schema` checks both
  against an explicit expectation.
- “Check the output schema and values of SQL expressions against explicit expectations using the SQL
  frontend and native Polars expressions in Python tests.” → `assert_sql_matches`; dtype checking is
  opt-in there and essential for this suite.
- “Resolve a SQL arithmetic operator using the original operands and decimal literal provenance
  during DSL to IR lowering.” → `decimal_arith` and `trunc_arith` in SQL lowering.
- “Derive the result dtype of a binary arithmetic expression from its operand fields, accounting for
  decimal precision and scale.” → `get_arithmetic_field` and `get_struct_numeric_dtype`.
- “Sum integer values into a floating point accumulator without materializing a cast column.” →
  `float_sum`; following its callers led to `ChunkAgg::_sum_as_f64`.
- “Coerce operands to a common dtype for a ternary expression while preserving dynamic literal
  information.” → Execution-side `TernaryExpr`; source inspection located the `AExpr::Ternary`
  coercion rule.
- “Determine if a Polars expression is deterministic or order sensitive for optimizer rewrites.” →
  `is_inherently_nondeterministic_top_level`.
- “Classify the height of a Polars expression in its evaluation scope to tell scalar group
  reductions from row-preserving or variable-length expressions.” → Polars Cloud height classes;
  height estimates are a separate concern.
- “Determine whether the result of a Polars expression is deterministic when partitions, order, or
  evaluation strategy change.” → Polars Cloud's cross-worker purity check is stronger than absence
  of inherent randomness.
- “Infer properties of an operation that allow an optimizer to move it through a filter, across
  partitions, or into partial aggregates.” → Statistics and individual lowerings, not a general
  rule; source inspection distinguished alignment from equal heights.
