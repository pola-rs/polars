# Dtype resolver prototype

This is an executable experiment, not the dtype specification of Polars. No production query path
calls it. See [progress and milestone recaps](PROGRESS.md), the [research baseline](RESEARCH.md),
and the [evaluation and next steps](milestones/M6.md).

For the follow-on type system work, start with the [design](polars-type-system-design.md),
[assessment against the design](implementation/ASSESSMENT.md),
[implementation plan](implementation/PLAN.md) and [live tracker](implementation/PROGRESS.md). These
are separate from the completed prototype milestones.

## Run it

From the repository root with this checkout's own environment:

```sh
# For a fresh checkout only:
make requirements PYTHON=python3.14
CARGO_PRIMARY_PACKAGE=1 make build

VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop -m tools/dtype-prototype/Cargo.toml --uv
POLARS_ENGINE_AFFINITY=streaming .venv/bin/pytest -q -rx tools/dtype-prototype/check_*.py
POLARS_ENGINE_AFFINITY=in-memory .venv/bin/pytest -q -rx tools/dtype-prototype/check_*.py
```

The private module lives in `.venv`, not in Python Polars. The crate is a non-default workspace
member; `--workspace` checks compile it. The comparison suite is opt-in.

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

`harness.py` obtains original input types from the source frame, resolves the operation, then
inspects `collect_schema()` and independently calls `collect()` on a clone. Each result is checked
against a handwritten expectation. Collection still invokes the real planner: a collection error
does not, by itself, prove a kernel rejected the operation.
