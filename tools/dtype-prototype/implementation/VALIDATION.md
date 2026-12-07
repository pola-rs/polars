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

**Without `-p dtype_shadow`** the big-suite commands run ordinary Polars tests; they do not enable
the new resolver. The existing `_check_lazy_collect_schema` fixture in `py-polars/tests/conftest.py`
already compares legacy frame schemas on successful local collects. That is useful but cannot see
original literal operands or diagnose a mismatched intermediate expression.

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

### T6: activate, gate and reproduce

Build both the [feature runtime and private adapter](../README.md#run-it). The module is an external
pytest plugin; importing Polars does not activate it. Run from the repository root:

```sh
export PYTHONPATH=tools/dtype-prototype POLARS_TIMEOUT_MS=60000
for engine in streaming in-memory; do
  POLARS_ENGINE_AFFINITY=$engine .venv/bin/pytest -n 2 -q -rx -p dtype_shadow \
    --dtype-shadow-require-comparisons \
    --dtype-shadow-require-family covariance --dtype-shadow-require-family literal \
    --dtype-shadow-require-family structural --dtype-shadow-require-family arithmetic \
    --dtype-shadow-require-family domain --dtype-shadow-report target/focused-$engine.json \
    tools/dtype-prototype
  POLARS_ENGINE_AFFINITY=$engine .venv/bin/pytest -n auto -m "" -p dtype_shadow \
    --dtype-shadow-require-comparisons --dtype-shadow-report target/unit-$engine.json \
    py-polars/tests/unit
done
```

Keep the per-test covariance minimum in the
[unchanged unit probe](#running-the-t2-covariance-probe); unrelated tests need not issue any covered
query. `--dtype-shadow-require-family NAME` checks an aggregate of **agreeing, complete
comparisons**, so schema-only work cannot satisfy it. Use `--dtype-shadow-report-only` for an
exploratory run, not a gate: it reports disagreements without failing for them. It does not erase
original test/teardown failures, observer defects or failed coverage minima. Default mode fails
outside the query's exception path.

**Outputs.** `--dtype-shadow-report PATH` writes a versioned JSON summary (`counts`, `operations`,
`families`, `findings`, `coverage_errors`) and `PATH.jsonl` (one teardown payload per observed
test). Both are written by the controller, including with xdist or `-p no:terminal`. A detailed
record's identity is `(worker, nodeid, source, query, root_index)`. `output` is a diagnostic name,
not an identity: failing projections can contain duplicate names. `source` is `collect` or `schema`;
each has its own 1-based call ordinals. `engine` is the collect's resolved engine or `schema` for an
engine-independent `collect_schema()`. Reproduce the reported node with the same affinity and flags.
Use these counts as **record counts**, not numbers of tests or estimates of expressions in Polars.

| Counter                                                                                                     | Meaning                                                                                                                                  |
| ----------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `typed`, `Invalid`, `Unsupported`                                                                           | Independent root decision, regardless of what the engine did. `Malformed`/`Internal` are checker failures.                               |
| `three-way`                                                                                                 | Root oracle, optimized field and returned column all agree under logical dtype equality.                                                 |
| `plan-only`, `no-plan`, `no-result`                                                                         | Schema call with a plan; no plan observed; collect planned but no frame returned.                                                        |
| `planning-error`, `execution-error`                                                                         | Query failed before/after plan observation. A sibling can cause either; neither proves a static rejection.                               |
| `query-value-error`, `io-error`                                                                             | Identified query-level data error (currently the list-index OOB kernel) or I/O error. Unidentified errors stay unclassified.             |
| `plan-mismatch`, `actual-mismatch`, `plan-actual-mismatch`                                                  | Independently failed comparisons, including a planned field despite a positive rejection and a plan/actual difference without an oracle. |
| `known`, `unexpected`                                                                                       | Disagreeing records with/without an [exact reviewed exception](../shadow_exceptions.py). Both stay in the report.                        |
| `collects-without-records`, `schemas-without-records`, `tests-without-local-collect`, `tests-without-query` | Unobserved sites, not passes. A schema-only test can have plan records and zero local collects.                                          |

The raw native session (`_dtype_shadow_start()`, `_dtype_shadow_finish()`) returns `collects`,
`records`, `schemas`, `schema_records`, `auto_streaming_bypasses`. If `POLARS_AUTO_STREAMING=1`
short-circuits the requested engine, count that collect as a bypass; its speculative plan is never
attached as the requested engine's plan. A test skipped before setup is not a lost report; a test
that ran but lost its teardown payload fails the session gate even if other workers met the minimum.
After transport, retained pytest properties keep counters and findings, not the full trees for
successful comparisons. The schema hook observes the Python caller's actual `collect_schema()`
return; it does not initiate planning or collection. If an existing pytest fixture itself requests a
schema after a collect, both calls are recorded but only the collect can contribute a three-way
comparison. Only the synchronous calling thread participates. Explain, async/background workers,
unhandled selectors, IO plans and arbitrary intermediate fields remain outside this boundary. See
[T6](milestones/T6.md) for the mapped source operations.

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
