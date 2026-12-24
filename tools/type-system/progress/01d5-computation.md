# 1D.5. Resolved arithmetic computations

**Question:** can a rule specify what gets converted, in what order, without selecting a physical
kernel? Added between 1D and 1E on `365021612c` at dancsi's request. Local `rt32`, Polars 2.2.0,
CPython 3.14.11. [CAST-001](../decisions/CAST-001.md) is experimental.

## What changed

1. [Bind](../../../crates/polars-plan/src/type_system/literals.rs) the two immediate operands. A
   weak result stays weak. A concrete pair goes to the same resolver as typed columns. A weak
   integer binding directly to `Float32` is not a cast of an existing `Int32` column.
2. [Resolve](../../../crates/polars-plan/src/type_system.rs) a
   [computation](../../../crates/polars-plan/src/type_system/computation.rs): two conversions, an
   operation with its own options, the computed dtype and a final conversion. The schema-only rule
   returns the dtype after that conversion. The descriptor lives only during planning.
3. [Lower](../../../crates/polars-plan/src/type_system/consumer.rs) the same steps to existing casts
   and arithmetic IR for all three personalities. This stage no longer picks a supertype, decides
   whether division widens its inputs, or selects overflow policy by language. It can still
   represent wrapping products as ordinary binary expressions for fusion.

For Polars SQL `a // b`, all four rows below publish `Int64`:

| Inputs               | Before     | Compute truncating quotient in | After       |
| -------------------- | ---------- | ------------------------------ | ----------- |
| `Int8`, `Int8`       | Widen both | `Int64`                        | Identity    |
| `Int64`, `Int64`     | Identity   | `Int64`                        | Identity    |
| `UInt64`, `UInt64`   | Identity   | `UInt64`                       | Strict cast |
| `Float32`, `Float64` | Widen left | `Float64`                      | Strict cast |

`-128 // -1` needs the first widening; `2**63 // 2` must not narrow the numerator. The last row
needs both stages. The [tests](../tests/test_computation.py) inspect the resolver and the actual IR
with simplification and legacy type coercion disabled. They also check schema, execution, and a
serialized mixed query using the quotient in a native addition.

Mixed integer-decimal operations explicitly convert the integer to a scale-zero decimal. Native and
SQL use precision 38; Spark uses 3, 5, 10 or 20 from the original signed width. Decimal inputs keep
their own precision and scale. For example Spark `Decimal(10,2) * Int32` computes a `Decimal(21,2)`,
not a product of two inputs first cast to the output type.

## Compatibility

The opt-in consumer now uses strict casts unless a primitive widening is proven lossless. The proof
is shared with the existing first-argument coercion check. A strict conversion can still round. For
`x = 2**53 + 1` and `y = -(2**53)`, converting both to `Float64` before adding gives `0.0`;
converting the integer sum gives `1.0`.

For `a: UInt128 = 2**127`, `b: Int8 = 1`, **the cast of `a` fails, not the arithmetic**:

| Expression                         | Default planner | 1D opt-in | 1D.5 opt-in |
| ---------------------------------- | --------------- | --------- | ----------- |
| `a + b`                            | null            | raises    | raises      |
| `a * b`, `a % b`                   | null            | null      | raises      |
| `a.cast(Int128, strict=False) * b` | null            | null      | null        |

The input dtypes remain legal. Values that do not fit raise during execution, not schema resolution.
In 1D the binary path inserted non-strict casts while the wrapping function path inserted strict
ones. This was not a documented language distinction. The opt-in change needs
[TYPE-002](../decisions/TYPE-002.md) review, not a change to public behavior in this milestone.

The generic path supports `Float64 → Int8` on both inputs, wrapping addition, then `Int32`. For
`127.75` and `1.4` the result is `-128`, not `128`. An explicit `Float16` cast on the `Float64` sum
instead stores `129.125`. Those explicit casts remain separate source operations. The output
conversion **inside** the arithmetic rule is exercised by SQL division. No new fused kernel,
reduction or accumulator option. A kernel could convert on store; current tests do not require an
intermediate buffer or decide what happens to cast errors on null-masked rows.

## Validation

```sh
CARGO_PRIMARY_PACKAGE=1 make build ARGS='--features polars-python/type-system'
for engine in streaming in-memory; do
  export POLARS_ENGINE_AFFINITY=$engine POLARS_TIMEOUT_MS=60000
  .venv/bin/pytest -q tools/type-system
  .venv/bin/python tools/type-system/spark_reference.py verify target/type-system-spark-4.3.0-ansi.json
  PYTEST_XDIST_AUTO_NUM_WORKERS=4 .venv/bin/pytest -q -n auto py-polars/tests/unit
done
```

- On 1D, 24 of the first 33 tests failed, including missing explicit decimal conversions, redundant
  SQL result casts and the inconsistent `UInt128` conversion. The 34th checks a wrapping integer
  product even when the optimizer sees a plain binary expression.
- On each engine, 1850 focused passes including 79 direct rules. Spark 4.3.0 ANSI reference: 322
  matching schemas and values plus two matching runtime errors. No fresh capture.
- Additional checks per engine: 968 outputs (eight operations over 11 × 11 numeric pairs) matched
  the default planner on small values and nulls. 108 decimal cases included groups, windows, empty
  input, `Decimal(1,1)`, `Decimal(38,38)` and `Decimal(38,0)` with full Arrow validation. Another 32
  precision-38 products and divisions checked results or errors with the consumer off and on.
- SQL: all four Polars entry points agreed off/on for `a // b`, `a % b`, `i * d`, `d * i`, `d % i`,
  `u // i` with `a,b: Int16`, `i: Int32`, `d: Decimal(10,2)`, `u: Decimal(20,0)`. The rows included
  `-128 / -1`, negative, zero and null dividends and `u = 2**63`. DuckDB 2.0.1 and PostgreSQL 19 via
  PGlite 0.6.4 agreed on the values (integer `/` and decimal `div` in PostgreSQL). Polars widens the
  small quotient to `Int64` and decimal precision to 38 as before. DuckDB uses `DOUBLE` for decimal
  `//`; PostgreSQL uses `numeric`.
- The [1D opt-in upstream subset](01d-literals.md#validation) passed 2433 tests in-memory and with
  affinity unset, 2427 plus the six known `test_when_then.py` plan assertions under explicit
  streaming. The full unit runs use the normal planner, not the private consumer.
- Full upstream: 33007 passed, 25 failed with explicit streaming; 33031 passed, one failed
  in-memory. Rebuilding with `CARGO_PRIMARY_PACKAGE=1 make build` and rerunning those exact node IDs
  reproduced all 25 without the feature. The 24 CSE, ordering and join plan assertions passed
  in-memory and with affinity unset. The other failure was Python `SemLock` creation
  (`PermissionError`), as in 1D. All 682 original baseline tests passed per engine on that build.
- Workspace all-feature and reduced planner/expression checks and `make pre-commit` passed.

## Planning cost and handoff

Reran the [release benchmark](01b-mul-consumer.md#planning-cost) with the loaded binary verified and
tracing disabled. Medians in µs per optimized `explain()`, including formatting, interleaved within
the same release build. The raw samples are under ignored `target/mul-1d5-{engine}.json`.

| Projection                   | Streaming off → on | In-memory off → on |
| ---------------------------- | -----------------: | -----------------: |
| Signed product               |        8.92 → 9.21 |        8.54 → 9.21 |
| Native decimal               |        8.16 → 8.71 |        7.85 → 8.83 |
| SQL decimal                  |        8.58 → 8.78 |        8.36 → 8.96 |
| 64 products                  |    112.33 → 127.17 |    102.74 → 117.62 |
| Left-deep sum of 64 products |  1042.39 → 1076.03 |  1039.80 → 1070.79 |
| Same product, 64 aliases     |     96.54 → 112.07 |     93.40 → 109.15 |

This measures the **entire** opt-in path, including 1D's per-scope dtype map, not the incremental
cost of the descriptor. The descriptor uses a fixed pair of input conversions, not a vector or boxed
plan. Allocation counts and execution throughput were not measured. Profile wide/repeated planning
before expanding the consumer to the full catalogue. The verified development runtime was restored
and both focused suites rerun.

**Stop before 1E.** Review [CAST-001](../decisions/CAST-001.md), especially fallible mixed-width
conversions. No decision on null masking, output fusion or structural casts.
