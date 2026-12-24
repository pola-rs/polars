# 1D. Weak literals, casts and composition

**Question:** what can an arithmetic child supply to a parent without committing to its standalone
dtype? Local 1C and 1D changes on `66d4006bec`, CPython 3.14.11, Polars 2.2.0 `rt32`. Only the
private arithmetic consumer opts in; no change to the public defaults.

## Choosing a default

Before implementing binding, compare `pl.select(pl.lit(v)).dtypes[0]` with `pl.Series([v]).dtype`.
For the nested controls, explicitly type **both** literals with the candidate rule and turn off
simplification to isolate the choice from folding. Here `x: UInt8` contains 255.

| Expression                 | Standalone defaults           | Series defaults     | Opt-in                        |
| -------------------------- | ----------------------------- | ------------------- | ----------------------------- |
| `lit(5) // lit(2)`         | `Int32(2)`                    | `Int64(2)`          | `Int32(2)`                    |
| `x + lit(1)`               | `Int32(256)`                  | `Int64(256)`        | `UInt8(0)`                    |
| `x + (lit(300) + lit(-1))` | `Int32(554)`                  | `Int64(554)`        | `UInt16(554)`                 |
| `lit(2**31 - 1) + lit(1)`  | `Int32(-2147483648)`          | `Int64(2147483648)` | `Int64(2147483648)`           |
| `lit(2**63 - 1) + lit(1)`  | `Int64(-9223372036854775808)` | same                | `UInt64(9223372036854775808)` |

The candidates agreed outside `Int32` at the signed 32/64-bit boundaries and at `2**64`, as well as
on `1.5` and Python `Decimal("1.20")`. [LIT-001](../decisions/LIT-001.md) keeps the standalone
default where there is no stronger rule. Neither candidate replaces contextual binding or
[semantic evaluation](../decisions/LIT-002.md).

## What the planner consumes

- The [binding rule](../../../crates/polars-plan/src/type_system/literals.rs) gets the two original
  operands. It returns a new weak value or the bound left, right and result types. The latter reuse
  the concrete resolver. Binding a scalar is distinct from aligning computation inputs. No general
  constant evaluator, parent-requested result type or sampling of a Series.
- [Lowering](../../../crates/polars-plan/src/type_system/consumer.rs) uses fresh literals at each
  use. The exact result of weak `+`, `-`, `*` or `abs` is available even when folding is off. A
  scalar sort without a limit is transparent. Typed inputs, explicit casts and published columns
  remain concrete. For a typed child whose IR does not carry its dtype, keep the resolved dtype by
  node within this conversion scope. This costs map entries in the experiment but no second walk.
  Uncovered children such as `coalesce` still go through the old planner.
- The first version broke `operations/arithmetic/test_arithmetic.py::test_fused_arithm` for both
  engine parameters. Lowering a product followed by addition as `wrapping_add` hid the pattern from
  fusion. Keep ordinary binary forms for those compositions and column/literal rewrites. Keep the 1C
  policy node for integer column-pair addition/subtraction and potentially foldable integer scalar
  pairs, whose unchecked folding can panic in debug builds. Never fuse a checked Spark operation as
  ordinary arithmetic. Revisit the IR partition and kernel layout together later.
- Initially the arithmetic parent saw the magnitude of `lit(-2**31).abs()` but publishing or casting
  the same child still produced a negative value. Lower the weak wrapper itself, not just the
  parent's copy. [Regression tests](../tests/test_binding.py) include both signed minima.

## Compatibility questions

Observed without and with the consumer, `x` as above, `f: Float32 = 3`, `d: Decimal(10,2) = 1.23`.
The experiment agrees across schema inference and both simplification settings for these cases.
These are not approvals to change 2.x behavior ([TYPE-002](../decisions/TYPE-002.md)).

| Expression                   | Legacy                                    | Opt-in                                                     |
| ---------------------------- | ----------------------------------------- | ---------------------------------------------------------- |
| `x + (lit(300) + lit(-1))`   | `Int16` planned/unfolded, `UInt16` folded | `UInt16(554)`                                              |
| `x + (lit(-300) + lit(301))` | `Int16(256)` unfolded, `UInt8(0)` folded  | `UInt8(0)`                                                 |
| `lit(2**31 - 1) + lit(1)`    | `Int32` wrap unfolded, `Int64` folded     | `Int64(2147483648)`                                        |
| `1.5 / f`                    | plans `Float64`, collects `Float32`       | `Float32(0.5)`                                             |
| `x + lit(-1).abs()`          | `Int16(256)`                              | `UInt8(0)`                                                 |
| `lit(-2**31).abs()`          | `Int32(-2147483648)`                      | `Int64(2147483648)`                                        |
| `d + 10**38`                 | null at execution                         | invalid at binding: the integer cannot fit precision 38    |
| `lit(2**127 - 1) + lit(1)`   | debug panic during simplification         | invalid at binding: exceeds the signed weak integer domain |

The division mismatch is a schema bug candidate; `1 / f`, `lit(1, Int32) / f` and the widened
quotient keep the [existing values](../DESIGN.md#4-unknown-literals-are-not-unknown-runtime-types).
The magnitude, overflow and rejection choices need separate review. Existing tests for #28539
support preserving weak float adaptation through wrappers, not a particular sign policy for `abs`.

## Literal origin

`1.20` in SQL is an exact scalar `(120, 3, 2)`; `1.20e0` is a weak float. `d * 1.20` uses scale 4,
`d * 1.2` scale 3 and `d * 1.20e0` gives `Float64`. `f * 1.20` binds to `Float32`, but
`f * CAST(1.20 AS DECIMAL(3,2))` gives `Float64`. Preserve the original decimal scalar until needed.
Python `Decimal("1.20")` already arrives as `Decimal(38,2)`; native arithmetic does not infer
weakness from its precision. Spark's captured `lit(2).cast("int")` is a concrete `Int32` on both
sides, and a native weak `2` is still rejected by the Spark operation.

SQL controls: `f REAL, d DECIMAL(10,2), x SMALLINT` with `(3,1.23,255)`, `(-3,-1.23,-128)`, zeros
and nulls. All four Polars entry points agreed off/on for the decimal products above, both orders of
`f * 1.20`, `x + 1` and `x * 2`. DuckDB 2.0.1 also uses `FLOAT` for the uncast literal, `DOUBLE` for
exponent notation and `SMALLINT` for the integer operations. PostgreSQL 19 via PGlite 0.6.4 uses
`double precision` for both float products, `numeric` for the exponent product and `integer` for the
integer operations. Polars widens decimal precision to 38 as before.

## String evidence

The [controls](../tests/test_string_literals.py) compare both orders with `Enum(["b","a"])` and
`Categorical`, using `"a"` and `"z"`. Both `lit("a")` and `lit("a", String)` arrive as the **same**
scalar. No numeric rule can recover whether the user supplied that dtype.

- Equality with `"z"` is false for non-null enum values. Ordering raises, even for a `String`
  column. Enum ordering follows the declared domain; categorical ordering is lexical.
- In `when`, both scalar spellings retain the peer's enum or categorical dtype; `"z"` fails for
  enum. A `String` column yields `String` and accepts `"z"`. A written `.cast(String)` on the known
  scalar plans `String` but collects the peer dtype even with simplification disabled.

For 1E, test a literal-valued result fact separately from weak numeric values. A distinction between
the two scalar spellings would need frontend evidence the current DSL does not retain. No new string
binding or conditional rule in 1D.

## Validation

```sh
CARGO_PRIMARY_PACKAGE=1 make build ARGS='--features polars-python/type-system'
for engine in streaming in-memory; do
  export POLARS_ENGINE_AFFINITY=$engine POLARS_TIMEOUT_MS=60000
  .venv/bin/pytest -q tools/type-system
  .venv/bin/python tools/type-system/spark_reference.py verify target/type-system-spark-4.3.0-ansi.json
  PYTEST_XDIST_AUTO_NUM_WORKERS=4 .venv/bin/pytest -q -n auto py-polars/tests/unit
  .venv/bin/python - <<'PY'
import polars as pl
import pytest

paths = [
    "operations/arithmetic", "datatypes/test_decimal.py", "functions/test_when_then.py",
    "sql/test_numeric.py", "sql/test_serialization.py", "datatypes/test_datatypes.py",
    "expr/test_literal.py", "operations/test_cast.py",
]
args = ["-q", "-n", "0", "--tb=short", *("py-polars/tests/unit/" + p for p in paths)]
status, _ = pl._plr._with_arithmetic_consumer(lambda: pytest.main(args))
raise SystemExit(status)
PY
done
```

- On each engine: **1816 focused passes**, including 67 direct rule checks, and 324/324 matching
  Spark reference cases including the two expected errors. No fresh Spark capture; the input set and
  reference semantics did not change. An additional 84 shared-child projections agreed with
  simplification off/on. A separate 588 ordered literal/column cases agreed with legacy execution,
  and decimal projections, groups, windows and empty frames passed full Arrow validation at
  `Decimal(1,1)` and `Decimal(38,38)`.
- With the feature compiled out, the original 682 tests passed on each engine. Forcing all 682
  through `_with_arithmetic_consumer` gave 675 passes and exactly seven differences in the original
  [literal observations](../tests/test_literals.py): one division schema, four folded-child cases
  and two overflow cases. Those controls remain unchanged. The new tests assert the new answers.
- The opt-in upstream subset above passed 2433 tests in-memory and with affinity unset. Explicit
  streaming passed 2427 with the same six `test_when_then.py` plan assertions as 1C. The full
  upstream suite uses the normal planner, not the thread-local opt-in.
- Full upstream: 33031 passed and one failed in-memory (Python `SemLock` permission error before
  serialization); 33013 passed and 19 failed with explicit streaming. This is two more streaming
  failures than recorded in 1C. Across the two runs, 16 CSE assertions were consistent, but the
  other two varied: `test_scalar_window_order_by_key_removed` and `test_join_on_strings`, then
  `test_nested_loop_join` and `test_join_filter_pushdown_cross_join`. Running the union of those 20
  plan assertions together reproduced all 20 under explicit streaming; all passed with unset
  affinity and in-memory. The results were identical with the feature compiled out, including the
  `SemLock` failure on every affinity. Restored the feature build and reran both focused suites.
- `make pre-commit`, workspace all-feature and reduced-feature checks passed. No release timings or
  change to the 1C arithmetic kernels. Review the provisional rules before 1E.
