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
