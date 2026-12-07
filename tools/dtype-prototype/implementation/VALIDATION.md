# Milestone validation loop

The focused typing suite is the development loop. The existing Polars unit suite is the source of
combinations we didn't think to test. Do not copy the full suite, annotate existing unit tests to
opt in, or replace their value assertions with dtype assertions.

1. **Start a milestone with a failing typing case.** Add a `test_…` function to a `check_*.py` file
   under `tools/dtype-prototype`. Give it an independent expected dtype, rejection or coverage gap.
   Mark it `resolver_only` if checking the original operands and static parameters is sufficient.
   For a lowering, execution or context bug, keep the smallest real expression that reaches that
   path. Show it fails for the intended reason before changing the implementation.
2. **Iterate locally.** After the [build steps](../README.md#run-it), use `-k` for the new case,
   then run `.venv/bin/pytest -q -rx tools/dtype-prototype`. Green means no _unexpected_ failures;
   the existing narrowly documented discrepancies remain visible. A new blanket `xfail` is not a
   fix.
3. **Run the big suite on the same build** once the focused suite is green, before marking the
   milestone complete. Use the existing `py-polars/tests/unit` runs on both engine affinities.
   Record the build, marker selections, skipped shards and any unavailable dependencies; a targeted
   selection is not a full run. For an environment provisioned for all unit-test markers, the
   commands from the repository root are:

   ```sh
   POLARS_TIMEOUT_MS=60000 POLARS_ENGINE_AFFINITY=streaming .venv/bin/pytest -n auto -m "" py-polars/tests/unit
   POLARS_TIMEOUT_MS=60000 POLARS_ENGINE_AFFINITY=in-memory .venv/bin/pytest -n auto -m "" py-polars/tests/unit
   ```

   On a shared development machine, run **one broad suite at a time across worktrees**. Xdist
   workers each have a Polars thread pool; limiting xdist alone is not enough. For a bounded local
   run, set `PYTEST_XDIST_AUTO_NUM_WORKERS=4`, `POLARS_MAX_THREADS=2`, `OMP_NUM_THREADS=1` and
   `OPENBLAS_NUM_THREADS=1` before launching pytest. Record the limits alongside the results: they
   can affect timing and scheduling tests. Keep release benchmarks out of this window. A stopped or
   timed-out run is not a completed gate.

4. **Bring failures back to the small suite.** For each new typing discrepancy, capture the
   originating pytest node ID, operation, original operands/parameters, context, engine, and
   oracle/planned/actual outcomes. Minimize to one failing focused regression per distinct cause.
   Preserve the triggering condition (for example an outer null or a group boundary); don't replace
   an execution-only failure with a direct resolver call that passes. Fix it, rerun the focused
   suite and original node, **then rerun the big suite**. Repeat until there are no unexplained
   typing failures. Triage infrastructure failures separately. If policy rather than code is at
   issue, record the exact discrepancy and decision needed in the milestone recap.

## What “shadow-enabled big suite” means

**Today** the big-suite commands run ordinary Polars tests; they do not enable the new resolver. The
existing `_check_lazy_collect_schema` fixture in `py-polars/tests/conftest.py` already compares
legacy frame schemas on successful local collects. That is useful but cannot see original literal
operands or diagnose a mismatched intermediate expression.

- **T1–T2:** prove that an unchanged existing covariance test produces a nonzero number of shadow
  comparisons. Deliberately substituting a first-input-only dtype rule must report Float32 versus
  Float64 for the mixed pair. Run the same test with observation disabled as a control.
- **T3–T5:** enable observation once per worker in the opted-in build and document the activation
  command here. Use the ordinary tests' own planning/execution: don't execute a schema-only query or
  add an extra collect. Attribute observations to the test and query; separate three-way
  comparisons, plan-only checks, unsupported rules and paths with no observation. A schema mismatch
  must be reported outside the Polars exception path, so `pytest.raises` cannot swallow it. Report
  discrepancies for triage from the first milestone with working instrumentation.
- **T6:** gate CI on unexpected disagreements and lost instrumentation for covered paths. Known
  exceptions are specific to the operation, inputs, context and outcomes, not a whole test or file.
  Keep direct/eager paths that bypass the hooks visible as gaps. Measure suite cost before requiring
  the lane by default.

### Running the T2 covariance probe

Use the checkout's [feature build](../README.md#run-it). Load `dtype_shadow` as an external pytest
plugin; it is not installed with Polars. No change to a unit test or its `conftest.py` is needed.

```sh
node=py-polars/tests/unit/operations/test_statistics.py::test_cov_corr_mixed_float_schema
# Same runtime, observation off:
.venv/bin/pytest -q "$node"
# All parameters, both engines, including the correlation coverage gaps:
PYTHONPATH=tools/dtype-prototype .venv/bin/pytest -q -p dtype_shadow "$node"
# Require BOTH selects and grouped aggregates for each covariance parameter:
PYTHONPATH=tools/dtype-prototype .venv/bin/pytest -q -p dtype_shadow "$node" \
  -k 'expr0 or expr1' --dtype-shadow-min-per-test=2
```

For the big suite, prefix each engine command above with `PYTHONPATH=tools/dtype-prototype` and add
`-p dtype_shadow` to pytest. Do not set a per-test minimum for unrelated tests. Teardown (outside
`pytest.raises`) reports discrepancies with pytest node ID, query number within the test, engine,
output name, scope, `ddof`, original column names and dtypes, and the three observations. The
summary counts complete comparisons, partial records, unsupported resolutions and local collects
without records. Xdist workers send the counts through the ordinary pytest report.

**Boundary:** T2 recognizes only direct (optionally aliased) `cov(column, column)` roots in a select
or group aggregation over a `DataFrameScan`. The original DSL survives `collect_schema()` in the
cached IR's `dsl`; the scan already owns the input schema. `ConversionOptimizer` does not have to
reverse a cast, and cached IR need not be reconverted. The same `collect_with_engine` call reads the
optimized IR root's named field before execution and the named column of the returned `DataFrame`
afterward. The planned and actual types are **output field** types: covariance at a group root is a
scalar per group. A nested covariance inside a list-producing aggregation is not compared to the
resulting List column. No group wrapper is stripped.

This hook is alongside the `QueryObserver` lifecycle, not another registered factory: that interface
receives a plan description and an execution guard, not the original DSL or returned frame. No row
work, replanning, schema-only query or second execution is added. Ordinary builds omit the
dependency and hooks. With the feature compiled but off there is one thread-local check per local
collect. With it on, each supported collect scans root expressions and keeps diagnostic metadata
until test teardown.

Schema/explain calls, intermediate expressions, casts/literals as arguments, non-frame-scan sources,
post-opt/GPU callbacks, multi-sinks and paths bypassing synchronous local collect are not covered.
Test attribution is local to the pytest thread, not inherited by user or engine worker threads. A
test doing no observed collect is not evidence that all its operations agreed. Planning failures and
execution failures never supply an actual dtype.

**Mutation evidence** (local `rt32`, `test_cov_corr_mixed_float_schema` unchanged):

| Native covariance rule | Plugin      | Outcome                                                                             |
| ---------------------- | ----------- | ----------------------------------------------------------------------------------- |
| Both operands          | Off         | 12 passed                                                                           |
| Both operands          | On (`-n 2`) | 12 passed; 8 three-way comparisons, 16 unobserved correlation collects              |
| First operand only     | Off         | 12 passed                                                                           |
| First operand only     | On          | 12 test bodies passed; 2 teardown errors, 4 discrepant records out of 8 comparisons |

For the control, temporarily replace just the `Operation::Covariance` arm of `infer` in
`crates/polars-dtype-spec/src/lib.rs` with
`(Operation::Covariance, [a, _]) => Ok(a.dtype(0)?.clone()),` and rebuild the feature runtime. Both
`in-memory-expr0` and `streaming-expr0` reported query 1 (`select`) and query 2 (`group_by`): inputs
`[Float32, Float64]`, oracle `Float32`, planned `Float64`, actual `Float64`. The reverse order still
agreed. Restore the original arm and rebuild before any subsequent run. There is no mutation switch
in the checker or in the shipped rule.

The focused `check_shadow.py` first failed on the ordinary runtime because it had no observer. It
checks attribution between two differently typed aliases in one group, a list-packaged covariance
not returned directly, an intermediate covariance with a reused name in another query, and failures
before/after planning. None of those latter paths supply a fictitious actual dtype.
