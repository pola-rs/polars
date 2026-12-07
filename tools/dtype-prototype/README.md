# Dtype resolver prototype

This is an experiment, not the dtype specification of Polars. Nothing in the planner or the
execution engines depends on it. Start with [the research and decision log](RESEARCH.md) for the
baseline, motivating bugs and open questions. See [implementation progress](PROGRESS.md) for the
active milestone and checkpoint reports.

## Run it

From the repository root, with the checkout's own Python development environment:

```sh
# For a fresh checkout only:
make requirements PYTHON=python3.14
CARGO_PRIMARY_PACKAGE=1 make build

VIRTUAL_ENV="$PWD/.venv" .venv/bin/maturin develop -m tools/dtype-prototype/Cargo.toml --uv
POLARS_ENGINE_AFFINITY=streaming .venv/bin/pytest -q -rx tools/dtype-prototype/check_resolver.py
POLARS_ENGINE_AFFINITY=in-memory .venv/bin/pytest -q -rx tools/dtype-prototype/check_resolver.py
```

The private module is installed into `.venv`; it is not part of Python Polars. The crate is a
non-default workspace member so it shares the lockfile. It is compiled by `--workspace` checks. The
comparisons are opt-in.

## M1: what the rules mean

`src/resolver.rs` takes an operation (with its static parameters) and a slice of original Polars
`DataType`s. It returns a concrete `DataType`, an `Invalid` reason, or an `Unsupported` reason. It
doesn't call legacy inference, promotion, or kernels. Binding a parameter is a Rust pattern;
equality, width arithmetic, and float-result selection are explicit in the rule. There is no
signature registry: no two registrations can silently claim the same call.

| Operation              | Typed cases                                                                                                                                                                        | Boundary                                                                                                                                       |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `concat_arr`           | One or more operands. An outer array contributes its width and element dtype; every other operand contributes one item of its own dtype. Return `Array<T, checked sum of widths>`. | Within covered families, element dtypes must be equal, including nested metadata. No supertype cast.                                           |
| `arr.dot`              | Equal-width arrays. Pairs of small signed integers (or small unsigned integers) give Int64; equal 32/64-bit integers keep their dtype; Float32/64 pairs give the wider float.      | Wrong width, non-arrays, two Boolean or two Float16 elements are invalid. Other element combinations are unsupported, not necessarily invalid. |
| `list.to_array(width)` | `List<T>` gives `Array<T,width>`; `width` is a static `usize`, not a column.                                                                                                       | Wrong input dtype is invalid. Wrong row length can fail **during execution** even though the dtype is valid.                                   |
| `cov`                  | Float32/32 gives Float32, otherwise Float64 for pairs of 32/64-bit floats.                                                                                                         | No claim about non-float covariance, accumulation precision or numerical stability.                                                            |

`covered()` bounds the concrete universe: selected primitive types, naive temporal types, Null, and
recursively List/Array. Other families and unmaterialized inputs are gaps. The private Python
adapter uses the existing `PyDataType` conversions and checks exact round-trip equality so a bare
`List` cannot become `List(Null)`. Malformed calls (e.g. missing `width`) raise a Python exception
rather than return a dtype decision. No selector expansion or dynamic literal evaluation takes
place. All conversion, traversal and allocation costs are in this tool; production queries do no
additional work.

## M2: how to read a result

Each comparison supplies source column names to the resolver **before** building any expectations
from the query plan. It obtains the planned dtype from `collect_schema()` and the actual series from
a separately collected lazy frame. It checks each observation against a hand-written expectation,
not against a majority vote. For invalid inputs it checks the type of planning and collection
errors; collection can itself reject the plan before any kernel runs. For a known data-dependent
failure it instead checks that planning **succeeds**. For grouped covariance it checks the scalar
reduction at the group output, not a collected list of row values.

The matrix includes unequal widths, mixed float and integer widths in both operand orders, nested
lists, a zero-width input, empty/typed all-null/sliced columns, and static width overflow without
allocating an array. A valid `UInt64`/`Int64` dot product explicitly tests the prototype's
_unsupported_ path against successful legacy computation. Unsupported is never counted as a dtype
agreement.

On the baseline, both engines have the same known discrepancy:
[#31298](https://github.com/pola-rs/polars/issues/31298). The suite reports `xfail` only for
`concat_list(UInt8 column, untyped 700)` in select with the exact `List(UInt16)` plan /
`List(Int32)` result. No exception or other mismatched pair is suppressed. The resolver does not
claim to know the answer for that literal.

At `af006997fb`, each engine run reported 20 passed and one expected failure. As a sensitivity
check, replacing the resolver's covariance answer in the test process with the first input dtype
made exactly the mixed Float32-left/Float64-right cases fail, in both select and grouped contexts.

**Next decision:** try a literal-aware frontend on #31298 and #31386 before expanding numeric
coverage. Keep the concrete resolver; don't disguise a literal as an ordinary typed column. General
recursive casts, exact membership, UDFs, shape checking and production integration are not
implemented here.
