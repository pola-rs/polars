# 1A. Native multiplication in shadow

**Question:** can a rule predict a product from the original two columns, before coercion, without
using the planner's answer? Base `b828adfec4` plus the local `polars-plan`, `polars-python` and
`tools/type-system` changes. CPython 3.14.11, Polars 2.2.0, local `rt32`, default optimizations.

## What is observed

- The [rule](../../../crates/polars-plan/src/type_system.rs) preserves the wider of two signed
  integer types. `get_numeric_upcast_supertype_lossless` handles different widths, not identical
  inputs. Two decimals give precision 38 and the larger scale. Other pairs are `Unsupported`, not
  rejected or retried through native arithmetic inference ([TYPE-001](../decisions/TYPE-001.md)).
- The [probe](../../../crates/polars-plan/src/type_system/shadow.rs) sees top-level products in
  `select` after expansion and lowering, before `run_conversion`. The DSL distinguishes a native
  product from SQL lowered to the same IR. Only immediate column nodes supply fields from the input
  schema. A scalar or computed operand records `Unsupported`, not a missing observation.
- The [tests](../tests/test_native_mul.py) run `collect_schema()` on a clone and compare an ordinary
  `collect()` with and without tracing. At the end of optimization, the probe reads the root
  `Select` expressions against their optimized input schema, bypassing cached dtypes. No second
  query for the optimized field and no GPU callback.
- The feature is off by default. When built in, inactive hooks check thread-local state once per
  `Select` conversion and optimizer exit. Tracing allocates records and recomputes output fields,
  never per row. The scope is synchronous on the calling thread, not a query ID or an async trace.
  These tests require a fresh projection, not a cached conversion, and a root `Select`.

## Evidence

| Original operands                            | Predicted, schema-only, optimized and collected | Value check                                          |
| -------------------------------------------- | ----------------------------------------------- | ---------------------------------------------------- |
| `Int32`, `Int32`                             | `Int32`                                         | `-5 * 2 = -10`                                       |
| `Int16`, `Int32` and reverse                 | `Int32`                                         | `300 * 400 = 120000`                                 |
| `Decimal(10,2)`, `Decimal(20,6)` and reverse | `Decimal(38,6)`                                 | `1.23 * 1.234567` gives `1.518517`, not `1.51851741` |

Each case includes all four null combinations, empty input and all-null input. The direct tests also
cover all 25 ordered signed pairs, decimal scales 0 and 38 and uncovered logical types.

Separately tracing all 64 native `mul_column_*` queries from the [matrix](../numeric_matrix.py) on
each engine gave 20 matching predictions (16 signed, 4 decimal), 44 explicit `Unsupported` results
and no missing calls. All 64 retained both original fields in order.

Negative controls:

- Before implementation the new direct and expression checks failed on the missing bindings.
- Replacing `max` by `min` for the two scales failed **3 direct and 6 expression tests per engine**.
  The wrong prediction was `Decimal(38,2)` for the example; planning and execution stayed at
  `Decimal(38,6)`. Restored `max`.
- For `a: UInt8` containing `2`, `a * (lit(300) + lit(-1))` plans as `Int16` but optimizes and
  collects as `UInt16(598)`. The probe reports the computed operand as unsupported. This checks the
  observation points, not a proposed literal policy.

## Reproduction

```sh
CARGO_PRIMARY_PACKAGE=1 make build ARGS='--features polars-python/type-system'
POLARS_TIMEOUT_MS=60000 .venv/bin/pytest -q tools/type-system -m resolver_only
CARGO_PRIMARY_PACKAGE=1 make build-polars-iceberg build-polars-database
for engine in streaming in-memory; do
  POLARS_ENGINE_AFFINITY=$engine POLARS_TIMEOUT_MS=60000 .venv/bin/pytest -q tools/type-system
  POLARS_ENGINE_AFFINITY=$engine POLARS_TIMEOUT_MS=60000 PYTEST_XDIST_AUTO_NUM_WORKERS=4 \
    .venv/bin/pytest -q -n auto py-polars/tests/unit
done
cargo check --workspace --all-targets --all-features --target-dir target/rust-analyzer
cargo check -p polars-plan --no-default-features --features type-system --target-dir target/rust-analyzer
```

## Results and handoff

| Affinity    | Typing suite | Upstream unit suite (default markers)            |
| ----------- | ------------ | ------------------------------------------------ |
| `streaming` | 736 passed   | 33015 passed, 17 failed, 3314 skipped, 7 xfailed |
| `in-memory` | 736 passed   | 33031 passed, 1 failed, 3314 skipped, 7 xfailed  |

The 736 include 36 `resolver_only` and 18 new expression checks. A plain
`CARGO_PRIMARY_PACKAGE=1 make build` removed both private bindings. All 682 baseline tests passed
per engine on that build (`--ignore=tools/type-system/tests/test_native_mul.py`).

All upstream failures reproduced with the experiment compiled out:

- Both engines: `dataframe/test_serde.py::test_df_serialize_from_multiple_python_threads_22364`
  fails constructing the thread pool. Even
  `.venv/bin/python -c 'import multiprocessing as m; m.Lock()'` fails with `PermissionError` in this
  sandbox before importing Polars.
- Explicit `streaming`: six cases in `functions/test_when_then.py` and ten in
  `lazyframe/test_cse.py` assert plan text or cache counts. `explain()` uses the selected planning
  engine. The [optimizer](../../../crates/polars-plan/src/plans/optimizer/mod.rs) restricts common
  subexpressions and disables caching plain scans for streaming. All 16 passed with affinity unset,
  both with and without the feature.

The workspace and reduced checks, Clippy for `polars-plan` and `polars-python` with all features and
`make fmt` passed. No release benchmarks, Spark replay, external SQL comparisons or change to public
behavior. The evidence supports moving to **1B**: test a real native/SQL consumer, not a second
prediction. No lowering decision has been replaced yet.
