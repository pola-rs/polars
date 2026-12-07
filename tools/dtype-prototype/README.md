# Dtype resolver prototype

This is an experimental Rust dtype specification and an opt-in checker for Polars queries. It does
not control planner or kernel behavior. An ordinary build has no shadow hooks. The
[prototype milestones](PROGRESS.md) and [research baseline](RESEARCH.md) record the initial
hand-built comparisons.

For the follow-on type system work, start with the [design](polars-type-system-design.md),
[assessment against the design](implementation/ASSESSMENT.md),
[implementation plan](implementation/PLAN.md) and [live tracker](implementation/PROGRESS.md). These
are separate from the completed prototype milestones.

## Run it

From the repository root with this checkout's own environment:

```sh
# For a fresh checkout only:
make requirements PYTHON=python3.14
CARGO_PRIMARY_PACKAGE=1 make build ARGS='--features polars-python/dtype-trace,polars-python/dtype-shadow'

VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop -m tools/dtype-prototype/Cargo.toml --uv
.venv/bin/pytest -q -rx tools/dtype-prototype
```

The private module lives in `.venv`, not in Python Polars. The crate is a non-default workspace
member; `--workspace` checks compile it. The comparison suite is opt-in.

For the [source inventory](implementation/milestones/C0.md), install
`tools/dtype-prototype/c0-requirements.txt` in the same environment and run
`.venv/bin/python tools/dtype-prototype/c0_inventory.py` (`--detail` for source paths and gates).
This checks drift against Rust declarations, not whether all those operations are independently
typed. New [family rules](implementation/milestones/C6.md) match the original DSL variants in
`polars-plan` and run on real expressions; they do not need a duplicate enum or private Python
operation name.

To find built-in expression paths without a successful independent comparison, join the focused and
unit reports from **one** engine affinity (repeat for the other):

```sh
export PYTHONPATH=tools/dtype-prototype POLARS_FORCE_PKG=32 POLARS_ENGINE_AFFINITY=streaming
.venv/bin/pytest -n 2 -q -p dtype_shadow --dtype-shadow-report focused.json tools/dtype-prototype
.venv/bin/pytest -n 2 -q -m '' -p dtype_shadow --dtype-shadow-report unit.json @tools/dtype-prototype/unit-witnesses.txt
.venv/bin/python tools/dtype-prototype/c42_coverage.py --missing focused.json unit.json
```

`missing_count: 0` means every in-scope original operation had a witness. It does not mean all
operand domains are typed or all observations agreed. For the latter, run `shadow_triage.py` on the
unit report and see the [current validation and outstanding domains](implementation/PROGRESS.md).

The lowering tests require the `dtype-trace` feature above. They run their queries in isolated
processes with `POLARS_DTYPE_TRACE=1` and `0`. Set it to `1` before starting a process to see the
select trace on stderr yourself. Ordinary `make build` omits the instrumentation.

`dtype-shadow` observes supported expressions in the unit tests' own schema and collect calls.
Building the feature alone does not activate it. To try the pytest plugin against an unchanged test
and fail if it makes zero comparisons:

```sh
PYTHONPATH=tools/dtype-prototype .venv/bin/pytest -q -p dtype_shadow \
  --dtype-shadow-require-comparisons \
  py-polars/tests/unit/operations/test_statistics.py::test_cov_corr_mixed_float_schema
```

See the
[full-suite commands and report format](implementation/VALIDATION.md#t6-activate-gate-and-reproduce),
the [coverage ledger](implementation/COVERAGE-v1.md) and the
[manual CI lane](implementation/T6-validation-tooling.md). An unsupported operation or an unobserved
collect is not an agreement.

This directory is the focused typing suite. Pytest discovers `check_*.py` here, separately from
`py-polars/tests/unit`. Pass `-k <case>` while iterating, or `-m resolver_only` to run only contract
checks that don't plan or execute a query. Run the whole directory before switching to the big
suite. For an engine-specific reproduction, prefix the pytest command with
`POLARS_ENGINE_AFFINITY=streaming` or `POLARS_ENGINE_AFFINITY=in-memory`. Reinstall the private
module after changing its Rust rules.

See the [milestone validation loop](implementation/VALIDATION.md) for when to run each suite and how
to turn a full-suite failure into a focused regression.

## Try a rule

```python
import polars as pl
from _dtype_prototype import resolve

resolve("concat_list", [pl.UInt8, 700])       # ("typed", List(UInt16), None)
resolve("concat_list", [pl.UInt8, pl.Int32])  # ("typed", List(Int32), None)
resolve("struct.field", [pl.Struct({"v": pl.Int16})], field="v")
```

A dtype stands for a column or explicitly typed literal. An `int` operand is an exact **untyped
integer literal**, not a sampled column value. Field names, cast targets, strictness and array
widths are keyword arguments. Malformed requests raise an exception; `invalid` means a rule rejects
the supplied type combination and `unsupported` means the checker cannot decide.

The private module adapts these calls to `polars_dtype_spec::resolve(Operation, &[Operand])`. Run
its native consumer tests with `cargo test -p polars-dtype-spec`. The library depends on
`polars-core` for logical `DataType` and `polars-compute` for decimal metadata; it has no Python or
planner dependency.

The native contract checks operand, cast target and result metadata recursively. Unknown metadata is
a coverage gap, not `Null`; `Int128` is concrete, including inside containers. Diagnostic paths
identify operands by zero-based index and descend through elements and named fields. Compared with
the standalone prototype, wrong arity, duplicate fields and invalid decimal metadata now mean a
malformed request (`ValueError`), not a type rejection or missing coverage. An absent dot kernel
alone is not proof of invalidity. A rule producing an unvalidated dtype is a specification defect
(`RuntimeError`), never an `invalid` observation about the query.

The adapter distinguishes a bare dtype class such as `pl.Decimal` (unsupported) from an instantiated
decimal with malformed precision or scale. If conversion to a Rust dtype fails, it can still report
the path to a malformed decimal or array width inside Python lists, arrays and structs. It does not
infer a concrete target from unrepresentable metadata.

`harness.py` obtains original input types from the source frame, resolves the operation, then
inspects `collect_schema()` and independently calls `collect()` on a clone. Each result is checked
against a handwritten expectation. Collection still invokes the real planner: a collection error
does not, by itself, prove a kernel rejected the operation.
