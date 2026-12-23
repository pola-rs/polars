from __future__ import annotations

import io
import pickle
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl
from polars.testing import assert_frame_equal, assert_series_equal

if TYPE_CHECKING:
    from collections.abc import Callable

    from polars._typing import JoinStrategy, PolarsDataType

TestExtension = pl.Extension(
    name="testing.test_extension",
    storage=pl.Int8,
    metadata="A test extension type",
)

pl.register_extension_type("testing.test_extension", pl.Extension)


class PythonTestExtension(pl.datatypes.BaseExtension):
    """A test extension type defined in Python."""

    def __init__(self, storage: PolarsDataType) -> None:
        super().__init__(name="testing.python_test_extension", storage=storage)

    def __repr__(self) -> str:
        return "PythonTestExtension"

    def _string_repr(self) -> str:
        return "pythontestext"


pl.register_extension_type("testing.python_test_extension", PythonTestExtension)

pl.register_extension_type("testing.test_storage_extension", as_storage=True)


def test_extension_df_constructor() -> None:
    df = pl.DataFrame(
        {"a": [1, 2, 3], "b": ["a", "b", "c"]},
        schema={"a": TestExtension, "b": PythonTestExtension(pl.String)},
    )

    assert_frame_equal(
        df.select(pl.all().ext.storage()),
        pl.DataFrame(
            {"a": [1, 2, 3], "b": ["a", "b", "c"]},
            schema={"a": pl.Int8, "b": pl.String},
        ),
    )


ROUNDTRIP_DF = pl.DataFrame(
    {
        "a": [1, 2, 3],
        "b": ["x", "y", "z"],
        "c": [0.1, 0.2, float("nan")],
        "d": [True, False, True],
        "e": ["foo", "bar", "foo"],
        "f": [b"foo", b"bar", b"foo"],
        "g": [[1, 2, 3], [4, 5], [6, 7, 2**100]],
        "h": [[1, 2, 3], [4, 5, 6], [100, 1200, -1230]],
        "i": [{"a": 1, "b": ["foo"]}, {"a": 1, "b": ["bar"]}, {"a": 1, "b": ["foo"]}],
    },
    schema={
        "a": TestExtension,
        "b": PythonTestExtension(pl.String),
        "c": PythonTestExtension(pl.Float64),
        "d": PythonTestExtension(pl.Boolean),
        "e": PythonTestExtension(pl.Categorical),
        "f": PythonTestExtension(pl.Binary),
        "g": PythonTestExtension(pl.List(pl.UInt128)),
        "h": PythonTestExtension(pl.Array(pl.Int64, 3)),
        "i": PythonTestExtension(
            pl.Struct(
                {
                    "a": pl.Int8,
                    "b": PythonTestExtension(pl.List(pl.Categorical)),
                }
            )
        ),
    },
)


def test_extension_parquet_roundtrip() -> None:
    df = ROUNDTRIP_DF
    buffer = io.BytesIO()
    df.write_parquet(buffer)
    buffer.seek(0)
    df_read = pl.read_parquet(buffer)
    assert_frame_equal(df, df_read)


def test_extension_pickle_roundtrip() -> None:
    df = ROUNDTRIP_DF
    df_pickled = pickle.loads(pickle.dumps(df))
    assert_frame_equal(df, df_pickled)


def test_extension_ipc_roundtrip() -> None:
    df = ROUNDTRIP_DF
    buffer = io.BytesIO()
    df.write_ipc(buffer)
    buffer.seek(0)
    df_read = pl.read_ipc(buffer)
    assert_frame_equal(df, df_read)


def test_to_from_storage_roundtrip() -> None:
    df = ROUNDTRIP_DF
    df_storage = df.select(pl.all().ext.storage())
    df_ext = df_storage.select([pl.col(c).ext.to(df.schema[c]) for c in df.columns])
    assert_frame_equal(df, df_ext)


def test_extension_gather() -> None:
    df = ROUNDTRIP_DF
    df_storage = df.select(pl.all().ext.storage())
    result = df.select(pl.all().gather([2, 0]))
    expected = df_storage.select(pl.all().gather([2, 0])).select(
        [pl.col(c).ext.to(df.schema[c]) for c in df.columns]
    )
    assert_frame_equal(result, expected)


def test_extension_when_then_otherwise() -> None:
    df = ROUNDTRIP_DF.with_columns(pl.Series("mask", [True, False, None]))
    df_storage = df.select(pl.all().ext.storage())
    result = df.select(
        pl.when(pl.col("mask")).then(c).otherwise(pl.col(c).reverse())
        for c in df.columns
        if c != "mask"
    )
    expected = df_storage.select(
        pl.when(pl.col("mask")).then(c).otherwise(pl.col(c).reverse())
        for c in df.columns
        if c != "mask"
    ).select([pl.col(c).ext.to(df.schema[c]) for c in df.columns if c != "mask"])
    assert_frame_equal(result, expected)


@pytest.mark.parametrize("how", ["inner", "left", "right", "full", "semi", "anti"])
def test_extension_join_payload(how: JoinStrategy) -> None:
    df = ROUNDTRIP_DF.with_columns(pl.Series("key", [1, 2, 3]))
    df_storage = df.select(pl.all().ext.storage())
    print(df)
    print(df_storage)
    other = pl.DataFrame({"key": [1, 3, 1, 1, 2, 3, 1, 4, 1]})

    result = df.join(other, on="key", how=how)
    expected = df_storage.join(other, on="key", how=how).with_columns(
        [pl.col(c).ext.to(df.schema[c]) for c in df.columns if c != "key"]
    )
    print(result, expected)
    assert_frame_equal(result, expected, check_row_order=False)


def test_extension_native_to_extension_cast_27193() -> None:
    native = pl.Series("inner", [[1, 2], [3, 4]], pl.Array(pl.Int8, 2))
    casted = native.arr.eval(pl.element().ext.to(PythonTestExtension(storage=pl.Int8)))
    expected = pl.Series(
        "inner", [[1, 2], [3, 4]], pl.Array(PythonTestExtension(storage=pl.Int8), 2)
    )
    assert_series_equal(casted, expected)


def test_extension_cast_schema_28542() -> None:
    dtype = PythonTestExtension(storage=pl.Int64)
    lf = pl.LazyFrame({"a": [1, 2, 3]}).with_columns(pl.col("a").cast(dtype))

    result = lf.collect()

    assert result.collect_schema() == lf.collect_schema() == {"a": dtype}
    assert result["a"].ext.storage().to_list() == [1, 2, 3]


def test_extension_to_extension_raises_27519() -> None:
    AExtension = pl.Extension(name="a.ext", storage=pl.Int64)
    BExtension = pl.Extension(name="b.ext", storage=pl.Int64)

    s = pl.Series("x", [0], dtype=AExtension)

    with pytest.raises(
        pl.exceptions.InvalidOperationError,
        match=r"cannot call `\.ext\.to` on a column that is already an Extension type",
    ):
        s.to_frame().select(pl.col("x").ext.to(BExtension))


def test_ext_to_mismatched_storage_raises_27519() -> None:
    Ext = pl.Extension(name="a.ext", storage=pl.Int64)
    s = pl.Series("x", [1.0], dtype=pl.Float64)
    with pytest.raises(
        pl.exceptions.SchemaError,
        match=r"column dtype must match",
    ):
        s.to_frame().select(pl.col("x").ext.to(Ext))


def test_ext_concat_27512() -> None:
    ExtensionA = pl.Extension(name="extension.a", storage=pl.Int64)
    ExtensionAFloat = pl.Extension(name="extension.a", storage=pl.Float64)
    ExtensionB = pl.Extension(name="extension.b", storage=pl.Int64)

    with pytest.raises(pl.exceptions.SchemaError):
        pl.concat(
            [
                pl.DataFrame(range(2), schema={"col": ExtensionA}),
                pl.DataFrame(range(2), schema={"col": ExtensionB}),
            ]
        )

    with pytest.raises(pl.exceptions.SchemaError):
        pl.concat(
            [
                pl.DataFrame(range(2), schema={"col": ExtensionA}),
                pl.DataFrame(range(2), schema={"col": ExtensionAFloat}),
            ]
        )


class LengthExtension(pl.datatypes.BaseExtension):
    """A length with a unit; "m", "metre" and "meter" mean the same."""

    def __init__(self, unit: str | None) -> None:
        super().__init__(name="testing.length", storage=pl.Float64, metadata=unit)

    @classmethod
    def ext_from_params(
        cls, name: str, storage: PolarsDataType, metadata: str | None
    ) -> LengthExtension:
        return cls(metadata)

    def ext_canonicalize(self) -> LengthExtension:
        return M if self.ext_metadata() in ("metre", "meter") else self


pl.register_extension_type("testing.length", LengthExtension)

M = LengthExtension("m")
METRE = LengthExtension("metre")
METER = LengthExtension("meter")
KM = LengthExtension("km")


def _coalesce(a: pl.Series, b: pl.Series) -> pl.Series:
    # Columns, because a list literal is cast to the type of the other side.
    df = pl.DataFrame({"a": a, "b": b})
    return df.select(pl.coalesce("a", "b")).to_series()


def _when_then(a: pl.Series, b: pl.Series) -> pl.Series:
    df = pl.DataFrame({"a": a, "b": b, "mask": [True, False]})
    return df.select(pl.when("mask").then("a").otherwise("b")).to_series()


def _concat_relaxed(a: pl.Series, b: pl.Series) -> pl.Series:
    return pl.concat([a.to_frame(), b.to_frame()], how="vertical_relaxed").to_series()


def _concat_relaxed_streaming(a: pl.Series, b: pl.Series) -> pl.Series:
    lf = pl.concat([a.to_frame().lazy(), b.to_frame().lazy()], how="vertical_relaxed")
    return lf.collect(engine="streaming").to_series()


def _full_join(a: pl.Series, b: pl.Series) -> pl.Series:
    df = a.to_frame().join(b.to_frame(), on="x", how="full", coalesce=True)
    return df.to_series()


COMBINE_OPS = pytest.mark.parametrize(
    ("op", "expected"),
    [
        (_coalesce, [1.0, 2.0]),
        (_when_then, [1.0, 2.0]),
        (_concat_relaxed, [1.0, None, 1.0, 2.0]),
        (_concat_relaxed_streaming, [1.0, None, 1.0, 2.0]),
        (_full_join, [1.0, 2.0, None]),
    ],
)


@COMBINE_OPS
@pytest.mark.parametrize(
    ("left", "right", "result_dtype"),
    [
        (METRE, METER, M),
        (METER, METRE, M),
        (M, METRE, M),
        (METRE, M, M),
        (METRE, METRE, METRE),
    ],
)
def test_extension_canonical_supertype(
    op: Callable[[pl.Series, pl.Series], pl.Series],
    expected: list[float | None],
    left: LengthExtension,
    right: LengthExtension,
    result_dtype: LengthExtension,
) -> None:
    a = pl.Series("x", [1.0, None], left)
    b = pl.Series("x", [1.0, 2.0], right)

    result = op(a, b)

    assert result.dtype == result_dtype
    values = result.ext.storage()
    if op is _full_join:  # Does not guarantee an order.
        values = values.sort(nulls_last=True)
    assert values.to_list() == expected


@pytest.mark.parametrize("how", ["inner", "left", "right", "full"])
def test_extension_canonical_join_keeps_key_dtypes(how: JoinStrategy) -> None:
    left = pl.DataFrame({"x": [1.0, 2.0], "l": [10, 20]}, schema_overrides={"x": METRE})
    right = pl.DataFrame({"y": [2.0, 1.0], "r": [2, 1]}, schema_overrides={"y": METER})

    result = left.join(right, left_on="x", right_on="y", how=how, coalesce=False)

    assert result.schema == {"x": METRE, "l": pl.Int64, "y": METER, "r": pl.Int64}
    assert result.select("l", "r").sort("l").rows() == [(10, 1), (20, 2)]


def test_extension_canonical_fill_null() -> None:
    a = pl.Series("x", [1.0, None], METRE)
    b = pl.Series("x", [1.0, 2.0], METER)

    with pytest.warns(DeprecationWarning, match="supertype"):
        result = a.fill_null(b)

    assert result.dtype == M
    assert result.ext.storage().to_list() == [1.0, 2.0]


def test_extension_canonical_strict_paths_raise() -> None:
    a = pl.Series("x", [1.0], METRE)
    b = pl.Series("x", [1.0], METER)

    with pytest.raises(pl.exceptions.SchemaError):
        pl.concat([a, b])
    with pytest.raises(pl.exceptions.SchemaError):
        pl.concat([a.to_frame(), b.to_frame()])
    with pytest.raises(pl.exceptions.SchemaError):
        a.append(b)
    with pytest.raises(pl.exceptions.SchemaError):
        a.extend(b)
    with pytest.raises(pl.exceptions.InvalidOperationError):
        a.to_frame("a").select(pl.col("a").index_of(pl.lit(b).first()))


@pytest.mark.parametrize("strict", [True, False])
def test_extension_canonical_cast(strict: bool) -> None:
    s = pl.Series("x", [1.0, None], METRE)

    result = s.cast(M, strict=strict)
    assert result.dtype == M
    assert result.ext.storage().to_list() == [1.0, None]

    with pytest.raises(pl.exceptions.ComputeError, match="cannot cast extension"):
        s.cast(METER, strict=strict)
    with pytest.raises(pl.exceptions.ComputeError, match="cannot cast extension"):
        result.cast(METRE, strict=strict)


def test_extension_different_canonical_raises() -> None:
    a = pl.Series("x", [1.0], M)
    b = pl.Series("x", [1.0], KM)

    for how in ("vertical", "vertical_relaxed"):
        with pytest.raises(pl.exceptions.SchemaError):
            pl.concat([a.to_frame(), b.to_frame()], how=how)  # type: ignore[arg-type]
    with pytest.raises(pl.exceptions.SchemaError):
        a.to_frame().join(b.to_frame(), on="x")
    with pytest.raises(pl.exceptions.SchemaError):
        _coalesce(a, b)


def test_extension_canonical_different_storage_raises() -> None:
    class AnyStorage(pl.datatypes.BaseExtension):
        def ext_canonicalize(self) -> AnyStorage:
            return AnyStorage(self.ext_name(), self.ext_storage(), "canonical")

    name = "testing.any_storage"
    pl.register_extension_type(name, AnyStorage)
    try:
        a = pl.Series("x", [1.0], AnyStorage(name, pl.Float64, "a"))
        b = pl.Series("x", [1], AnyStorage(name, pl.Int64, "b"))

        with pytest.raises(pl.exceptions.SchemaError):
            _coalesce(a, b)
        with pytest.raises(pl.exceptions.ComputeError, match="cannot cast extension"):
            a.cast(AnyStorage(name, pl.Int64, "canonical"))
        a.cast(AnyStorage(name, pl.Float64, "canonical"))
    finally:
        pl.unregister_extension_type(name)


@pytest.mark.parametrize(
    ("nest", "value"),
    [
        (pl.List, [1.0, None]),
        (lambda dtype: pl.Array(dtype, 2), [1.0, None]),
        (lambda dtype: pl.Struct({"f": dtype}), {"f": 1.0}),
    ],
)
def test_extension_canonical_nested(
    nest: Callable[[PolarsDataType], PolarsDataType], value: Any
) -> None:
    a = pl.Series("x", [value, None], nest(METRE))
    b = pl.Series("x", [None, value], nest(METER))

    for result in (_coalesce(a, b), _coalesce(b, a)):
        assert result.dtype == nest(M)
        assert result.to_list() == [value, value]
