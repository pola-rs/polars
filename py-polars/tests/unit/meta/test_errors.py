from __future__ import annotations

import io
import re
from datetime import date, datetime, time, tzinfo
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

import polars as pl
from polars._plr import PyLazyFrame
from polars._utils.wrap import wrap_ldf
from polars.datatypes.convert import dtype_to_py_type
from polars.exceptions import (
    ArgumentRemovedError,
    AttributeRemovedError,
    ColumnNotFoundError,
    ComputeError,
    InvalidOperationError,
    OutOfBoundsError,
    SchemaError,
    SchemaFieldNotFoundError,
    ShapeError,
    StructFieldNotFoundError,
)
from polars.testing import assert_frame_equal
from tests.unit.conftest import TEMPORAL_DTYPES

if TYPE_CHECKING:
    from collections.abc import Callable

    from polars._typing import ConcatMethod


@pytest.mark.filterwarnings("ignore::DeprecationWarning")  # cut
def test_error_on_reducing_map() -> None:
    df = pl.DataFrame(
        {"id": [0, 0, 0, 1, 1, 1], "t": [2, 4, 5, 10, 11, 14], "y": [0, 1, 1, 2, 3, 4]}
    )
    with pytest.raises(
        TypeError,
        match=r"`map` with `returns_scalar=False`",
    ):
        df.group_by("id").agg(
            pl.map_batches(["t", "y"], np.mean, return_dtype=pl.Float64)
        )

    enum = pl.Enum(
        [
            "(-inf, 1]",
            "(1, 2]",
            "(2, 3]",
            "(3, inf]",
        ]
    )
    df = pl.DataFrame({"x": [1, 2, 3, 4], "group": [1, 2, 1, 2]})
    with pytest.raises(TypeError, match=r"`map` with `returns_scalar=False`"):
        df.select(
            pl.col("x")
            .map_batches(
                lambda x: x.cut(breaks=[1, 2, 3], include_breaks=True).struct.unnest(),
                is_elementwise=True,
                return_dtype=pl.Struct(
                    {
                        "breakpoint": pl.Int64,
                        "category": enum,
                    }
                ),
            )
            .over("group")
        )

    assert_frame_equal(
        df.select(
            pl.col("x")
            .map_batches(
                lambda x: x.cut(breaks=[1, 2, 3], include_breaks=True),
                is_elementwise=True,
            )
            .struct.unnest()
            .over("group")
        ),
        pl.DataFrame(
            {
                "breakpoint": [1.0, 2.0, 3.0, float("inf")],
                "category": ["(-inf, 1]", "(1, 2]", "(2, 3]", "(3, inf]"],
            },
            schema_overrides={"category": enum},
        ),
    )


def test_error_on_invalid_by_in_asof_join() -> None:
    df1 = pl.DataFrame(
        {
            "a": ["a", "b", "a"],
            "b": [1, 2, 3],
            "c": ["a", "b", "a"],
        }
    ).set_sorted("b")

    df2 = df1.with_columns(pl.col("a").cast(pl.Categorical))
    with pytest.raises(ComputeError):
        df1.join_asof(df2, on="b", by=["a", "c"])


@pytest.mark.parametrize("dtype", TEMPORAL_DTYPES)
def test_error_on_invalid_series_init(dtype: pl.DataType) -> None:
    py_type = dtype_to_py_type(dtype)
    with pytest.raises(
        TypeError,
        match=f"'float' object cannot be interpreted as a {py_type.__name__!r}",
    ):
        pl.Series([1.5, 2.0, 3.75], dtype=dtype)


def test_error_on_invalid_series_init2() -> None:
    with pytest.raises(TypeError, match="unexpected value"):
        pl.Series([1.5, 2.0, 3.75], dtype=pl.Int32)


def test_error_on_invalid_struct_field() -> None:
    with pytest.raises(StructFieldNotFoundError):
        pl.struct(
            [pl.Series("a", [1, 2]), pl.Series("b", ["a", "b"])], eager=True
        ).struct.field("z")


def test_not_found_error() -> None:
    csv = "a,b,c\n2,1,1"
    df = pl.read_csv(io.StringIO(csv))
    with pytest.raises(ColumnNotFoundError):
        df.select("d")


def test_string_numeric_comp_err() -> None:
    with pytest.raises(ComputeError, match="cannot compare string with numeric type"):
        pl.DataFrame({"a": [1.1, 21, 31, 21, 51, 61, 71, 81]}).select(pl.col("a") < "9")


def test_panic_error() -> None:
    with pytest.raises(
        InvalidOperationError,
        match="unit: 'k' not supported",
    ):
        pl.datetime_range(
            start=datetime(2021, 12, 16),
            end=datetime(2021, 12, 16, 3),
            interval="99k",
            eager=True,
        )


def test_join_lazy_on_df() -> None:
    df_left = pl.DataFrame(
        {
            "Id": [1, 2, 3, 4],
            "Names": ["A", "B", "C", "D"],
        }
    )
    df_right = pl.DataFrame({"Id": [1, 3], "Tags": ["xxx", "yyy"]})

    with pytest.raises(
        TypeError,
        match=r"expected `other` .*to be a 'LazyFrame'.* not 'DataFrame'",
    ):
        df_left.lazy().join(df_right, on="Id")  # type: ignore[arg-type]

    with pytest.raises(
        TypeError,
        match=r"expected `other` .*to be a 'LazyFrame'.* not 'DataFrame'",
    ):
        df_left.lazy().join_asof(df_right, on="Id")  # type: ignore[arg-type]

    with pytest.raises(
        TypeError,
        match=r"expected `other` .*to be a 'LazyFrame'.* not 'pandas.*DataFrame'",
    ):
        df_left.lazy().join_asof(df_right.to_pandas(), on="Id")  # type: ignore[arg-type]


def test_projection_update_schema_missing_column() -> None:
    with pytest.raises(
        ColumnNotFoundError,
        match='unable to find column "colC"',
    ):
        (
            pl.DataFrame({"colA": ["a", "b", "c"], "colB": [1, 2, 3]})
            .lazy()
            .filter(~pl.col("colC").is_null())
            .group_by(["colA"])
            .agg([pl.col("colB").sum().alias("result")])
            .collect()
        )


def test_not_found_on_rename() -> None:
    df = pl.DataFrame({"exists": [1, 2, 3]})

    err_type = (SchemaFieldNotFoundError, ColumnNotFoundError)
    with pytest.raises(err_type):
        df.rename({"does_not_exist": "exists"})  # pyrefly: ignore[unknown-column]

    with pytest.raises(err_type):
        df.select(pl.col("does_not_exist").alias("new_name"))  # pyrefly: ignore[unknown-column]


def test_getitem_errs() -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})

    with pytest.raises(
        TypeError,
        match=r"cannot select columns using key of type 'set': {'some'}",
    ):
        df[{"some"}]  # type: ignore[call-overload]

    with pytest.raises(
        TypeError,
        match=r"cannot select elements using key of type 'set': {'strange'}",
    ):
        df["a"][{"strange"}]  # type: ignore[call-overload]

    with pytest.raises(
        TypeError,
        match=r"cannot use `__setitem__` on DataFrame with key {'some'} of type 'set' and value 'foo' of type 'str'",
    ):
        df[{"some"}] = "foo"  # type: ignore[index]


def test_err_bubbling_up_to_lit() -> None:
    df = pl.DataFrame({"date": [date(2020, 1, 1)], "value": [42]})

    with pytest.raises(TypeError):
        df.filter(pl.col("date") == pl.Date("2020-01-01"))  # type: ignore[call-arg,operator]


def test_filter_not_of_type_bool() -> None:
    df = pl.DataFrame({"json_val": ['{"a":"hello"}', None, '{"a":"world"}']})
    with pytest.raises(
        InvalidOperationError, match="filter predicate must be of type `Boolean`, got"
    ):
        df.filter(pl.col("json_val").str.json_path_match("$.a"))


def test_is_nan_on_non_boolean() -> None:
    with pytest.raises(InvalidOperationError):
        pl.Series(["1", "2", "3"]).fill_nan("2")  # type: ignore[arg-type]


@pytest.mark.may_fail_cloud  # reason: eager - return_dtype must be set
def test_window_expression_different_group_length() -> None:
    try:
        pl.DataFrame({"groups": ["a", "a", "b", "a", "b"]}).select(
            pl.col("groups").map_elements(lambda _: pl.Series([1, 2])).over("groups")
        )
    except ShapeError as exc:
        msg = str(exc)
        assert (
            "the length of the window expression did not match that of the group" in msg
        )
        assert "group:" in msg
        assert "group length:" in msg
        assert "output: 'shape:" in msg


def test_invalid_concat_type_err() -> None:
    df = pl.DataFrame(
        {
            "foo": [1, 2],
            "bar": [6, 7],
            "ham": ["a", "b"],
        }
    )
    with pytest.raises(
        ValueError,
        match=r"DataFrame `how` must be one of {'vertical', '.+', 'align_right'}, got 'sausage'",
    ):
        pl.concat([df, df], how="sausage")  # type: ignore[arg-type]


@pytest.mark.parametrize("how", ["horizontal", "diagonal"])
def test_series_concat_err(how: ConcatMethod) -> None:
    s = pl.Series([1, 2, 3])
    with pytest.raises(
        ValueError,
        match="Series only supports 'vertical' concat strategy",
    ):
        pl.concat([s, s], how=how)


def test_invalid_sort_by() -> None:
    df = pl.DataFrame(
        {
            "a": ["bill", "bob", "jen", "allie", "george"],
            "b": ["M", "M", "F", "F", "M"],
            "c": [32, 40, 20, 19, 39],
        }
    )

    # `select a where b order by c desc`
    with pytest.raises(ShapeError):
        df.select(pl.col("a").filter(pl.col("b") == "M").sort_by("c", descending=True))


def test_epoch_time_type() -> None:
    with pytest.raises(
        InvalidOperationError,
        match="`timestamp` operation not supported for dtype `time`",
    ):
        pl.Series([time(0, 0, 1)]).dt.epoch("s")


def test_duplicate_columns_arg_csv() -> None:
    f = io.BytesIO()
    pl.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "c"]}).write_csv(f)
    f.seek(0)
    with pytest.raises(
        ValueError, match=r"`columns` arg should only have unique values"
    ):
        pl.read_csv(f, columns=["x", "x", "y"])


def test_datetime_time_add_err() -> None:
    with pytest.raises(SchemaError, match="failed to determine supertype"):
        pl.Series([datetime(1970, 1, 1, 0, 0, 1)]) + pl.Series([time(0, 0, 2)])


def test_invalid_dtype() -> None:
    with pytest.raises(
        TypeError,
        match=r"cannot parse input of type 'str' into Polars data type \(given: 'mayonnaise'\)",
    ):
        pl.Series([1, 2], dtype="mayonnaise")  # type: ignore[arg-type]

    with pytest.raises(
        TypeError,
        match=r"cannot parse input <class 'datetime\.tzinfo'> into Polars data type",
    ):
        pl.Series([None], dtype=tzinfo)  # type: ignore[arg-type]


def test_alias_in_join_keys() -> None:
    df = pl.DataFrame({"A": ["a", "b"], "B": [["a", "b"], ["c", "d"]]})
    with pytest.raises(
        InvalidOperationError,
        match=r"'alias' is not allowed in a join key, use 'with_columns' first",
    ):
        df.join(df, on=pl.col("A").alias("foo"))


def test_sort_by_different_lengths() -> None:
    df = pl.DataFrame(
        {
            "group": ["a"] * 3 + ["b"] * 3,
            "col1": [1, 2, 3, 300, 200, 100],
            "col2": [1, 2, 3, 300, 1, 1],
        }
    )
    with pytest.raises(
        ShapeError,
        match=r"expressions in 'sort_by' must have matching group lengths",
    ):
        df.group_by("group").agg(
            [
                pl.col("col1").sort_by(pl.col("col2").unique()),
            ]
        )

    with pytest.raises(
        ShapeError,
        match=r"expressions in 'sort_by' must have matching group lengths",
    ):
        df.group_by("group").agg(
            [
                pl.col("col1").sort_by(pl.col("col2").arg_unique()),
            ]
        )


def test_err_filter_no_expansion() -> None:
    # df contains floats
    df = pl.DataFrame(
        {
            "a": [0.1, 0.2],
        }
    )

    with pytest.raises(
        ComputeError, match=r"The predicate expanded to zero expressions"
    ):
        # we filter by ints
        df.filter(pl.col(pl.Int16).min() < 0.1)


@pytest.mark.parametrize(
    ("e"),
    [
        pl.col("date") > "2021-11-10",
        pl.col("date") < "2021-11-10",
    ],
)
def test_date_string_comparison(e: pl.Expr) -> None:
    df = pl.DataFrame(
        {
            "date": [
                "2022-11-01",
                "2022-11-02",
                "2022-11-05",
            ],
        }
    ).with_columns(pl.col("date").str.strptime(pl.Date, "%Y-%m-%d"))

    with pytest.raises(
        InvalidOperationError,
        match=r"cannot compare 'date/datetime/time' to a string value",
    ):
        df.select(e)


def test_compare_different_len() -> None:
    df = pl.DataFrame(
        {
            "idx": list(range(5)),
        }
    )

    s = pl.Series([2, 5, 8])
    with pytest.raises(ShapeError):
        df.filter(pl.col("idx") == s)


def test_take_negative_index_is_oob() -> None:
    df = pl.DataFrame({"value": [1, 2, 3]})
    with pytest.raises(OutOfBoundsError):
        df["value"].gather(-4)


def test_string_numeric_arithmetic_err() -> None:
    df = pl.DataFrame({"s": ["x"]})
    with pytest.raises(
        InvalidOperationError,
        match=r"arithmetic on dtypes str and dyn int is not allowed \(lhs: column 's'",
    ):
        df.select(pl.col("s") + 1)


def test_ambiguous_filter_err() -> None:
    df = pl.DataFrame({"a": [None, "2", "3"], "b": [None, None, "z"]})
    with pytest.raises(
        ComputeError,
        match=r"The predicate passed to 'LazyFrame.filter' expanded to multiple expressions",
    ):
        df.filter(pl.col(["a", "b"]).is_null())


def test_with_column_duplicates() -> None:
    df = pl.DataFrame({"a": [0, None, 2, 3, None], "b": [None, 1, 2, 3, None]})
    with pytest.raises(
        ComputeError,
        match=r"the name 'same' passed to `LazyFrame.with_columns` is duplicate.*",
    ):
        assert df.with_columns([pl.all().alias("same")]).columns == ["a", "b", "same"]


@pytest.mark.may_fail_cloud  # reason: eager - return_dtype must be set
def test_skip_nulls_err() -> None:
    df = pl.DataFrame({"foo": [None, None]})
    with pytest.raises(
        pl.exceptions.InvalidOperationError,
        match=r"UDF called without return type, but was not able to infer the output type",
    ):
        df.with_columns(pl.col("foo").map_elements(lambda x: x, skip_nulls=True))


@pytest.mark.parametrize(
    ("test_df", "type", "expected_message"),
    [
        pytest.param(
            pl.DataFrame({"A": [1, 2, 3], "B": ["1", "2", "help"]}),
            pl.UInt32,
            "conversion .* failed",
            id="Unsigned integer",
        )
    ],
)
def test_cast_err_column_value_highlighting(
    test_df: pl.DataFrame, type: pl.DataType, expected_message: str
) -> None:
    with pytest.raises(InvalidOperationError, match=expected_message):
        test_df.with_columns(pl.all().cast(type))


def test_invalid_group_by_arg() -> None:
    df = pl.DataFrame({"a": [1]})
    with pytest.raises(
        TypeError, match="specifying aggregations as a dictionary is not supported"
    ):
        df.group_by(1).agg({"a": "sum"})


def test_overflow_msg() -> None:
    with pytest.raises(
        ComputeError,
        match=r"could not append value: 2147483648 of type: i64 to the builder",
    ):
        pl.DataFrame([[2**31]], [("a", pl.Int32)], orient="row")


def test_sort_by_err_9259() -> None:
    df = pl.DataFrame(
        {"a": [1, 1, 1], "b": [3, 2, 1], "c": [1, 1, 2]},
        schema={"a": pl.Float32, "b": pl.Float32, "c": pl.Float32},
    )
    with pytest.raises(ShapeError):
        df.lazy().group_by("c").agg(
            [pl.col("a").sort_by(pl.col("b").filter(pl.col("b") > 100)).sum()]
        ).collect()


def test_empty_inputs_error() -> None:
    df = pl.DataFrame({"col1": [1]})
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="expected at least 1 input"
    ):
        df.select(pl.sum_horizontal(pl.exclude("col1")))


@pytest.mark.parametrize(
    ("colname", "values", "expected"),
    [
        ("a", [2], [False, True, False]),
        ("a", [True, False], None),
        ("a", ["2", "3", "4"], None),
        ("b", [Decimal("3.14")], None),
        ("c", [-2, -1, 0, 1, 2], None),
        (
            "d",
            pl.datetime_range(
                datetime.now(),
                datetime.now(),
                interval="2345ns",
                time_unit="ns",
                eager=True,
            ),
            # The needle is cast to the values' unit.
            [False, None, False],
        ),
        ("d", [time(10, 30)], None),
        ("e", [datetime(1999, 12, 31, 10, 30)], None),
        ("f", ["xx", "zz"], None),
    ],
)
def test_invalid_is_in_dtypes(
    colname: str, values: list[Any], expected: list[Any] | None
) -> None:
    df = pl.DataFrame(
        {
            "a": [1, 2, 3],
            "b": [-2.5, 0.0, 2.5],
            "c": [True, None, False],
            "d": [datetime(2001, 10, 30), None, datetime(2009, 7, 5)],
            "e": [date(2029, 12, 31), date(1999, 12, 31), None],
            "f": [b"xx", b"yy", b"zz"],
        }
    )
    if expected is None:
        with pytest.raises(
            InvalidOperationError,
            match=r"'is_in' cannot check for .*? values in .*? data",
        ):
            df.select(pl.col(colname).is_in(values))
    else:
        assert df.select(pl.col(colname).is_in(values))[colname].to_list() == expected


def test_sort_by_error() -> None:
    df = pl.DataFrame(
        {
            "id": [1, 1, 1, 2, 2, 3, 3, 3],
            "number": [1, 3, 2, 1, 2, 2, 1, 3],
            "type": ["A", "B", "A", "B", "B", "A", "B", "C"],
            "cost": [10, 25, 20, 25, 30, 30, 50, 100],
        }
    )

    with pytest.raises(
        ShapeError,
        match="expressions in 'sort_by' must have matching group lengths",
    ):
        df.group_by("id", maintain_order=True).agg(
            pl.col("cost").filter(pl.col("type") == "A").sort_by("number")
        )


def test_non_existent_expr_inputs_in_lazy() -> None:
    with pytest.raises(ColumnNotFoundError):
        pl.LazyFrame().filter(pl.col("x") == 1).explain()  # tests: 12074

    lf = pl.LazyFrame({"foo": [1, 1, -2, 3]})

    with pytest.raises(ColumnNotFoundError):
        (
            lf.select(pl.col("foo").cum_sum().alias("bar"))
            .filter(pl.col("bar") == pl.col("foo"))
            .explain()
        )


def test_error_list_to_array() -> None:
    with pytest.raises(ComputeError, match="not all elements have the specified width"):
        pl.DataFrame(
            data={"a": [[1, 2], [3, 4, 5]]}, schema={"a": pl.List(pl.Int8)}
        ).with_columns(array=pl.col("a").list.to_array(2))


def test_raise_not_found_in_simplify_14974() -> None:
    df = pl.DataFrame()
    with pytest.raises(ColumnNotFoundError):
        df.select(1 / (1 + pl.col("a")))


def test_invalid_product_type() -> None:
    with pytest.raises(
        InvalidOperationError,
        match="`product` operation not supported for dtype",
    ):
        pl.Series([[1, 2, 3]]).product()


def test_fill_null_invalid_supertype() -> None:
    df = pl.DataFrame({"date": [date(2022, 1, 1), None]})
    with pytest.raises(InvalidOperationError, match="got invalid or ambiguous"):
        df.select(pl.col("date").fill_null(1.0))


@pytest.mark.may_fail_cloud  # reason: Object type not supported
def test_raise_invalid_arithmetic() -> None:
    df = pl.Series("a", [object()]).to_frame()

    with pytest.raises(InvalidOperationError):
        df.select(pl.col("a") - pl.col("a"))


def test_err_invalid_comparison() -> None:
    with pytest.raises(
        SchemaError,
        match="could not evaluate comparison between series 'a' of dtype: Date and series 'b' of dtype: Boolean",
    ):
        _ = pl.Series("a", [date(2020, 1, 1)]) == pl.Series("b", [True])

    with pytest.raises(
        InvalidOperationError,
        match="could not apply comparison on series of dtype 'object; operand names: 'a', 'b'",
    ):
        _ = pl.Series("a", [object()]) == pl.Series("b", [object])


def test_no_panic_pandas_nat() -> None:
    # we don't want to support pd.nat, but don't want to panic.
    with pytest.raises(Exception):  # noqa: B017
        pl.DataFrame({"x": [pd.NaT]})


def test_list_to_struct_invalid_type() -> None:
    with pytest.raises(pl.exceptions.InvalidOperationError):
        pl.DataFrame({"a": 1}).to_series().list.to_struct(["a", "b"])


def test_raise_invalid_agg() -> None:
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        (
            pl.LazyFrame({"foo": [1]})
            .with_row_index()
            .group_by("index")
            .agg(pl.col("foo").filter(pl.col("i_do_not_exist")))
        ).collect()


def test_err_mean_horizontal_lists() -> None:
    df = pl.DataFrame(
        {
            "experiment_id": [1, 2],
            "sensor1": [[1, 2, 3], [7, 8, 9]],
            "sensor2": [[4, 5, 6], [10, 11, 12]],
        }
    )
    with pytest.raises(pl.exceptions.InvalidOperationError):
        df.with_columns(pl.mean_horizontal("sensor1", "sensor2").alias("avg_sensor"))


def test_raise_column_not_found_in_join_arg() -> None:
    a = pl.DataFrame({"x": [1, 2, 3]})
    b = pl.DataFrame({"y": [1, 2, 3]})
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        a.join(b, on="y")  # pyrefly: ignore[unknown-column]


def test_raise_on_different_results_20104() -> None:
    df = pl.DataFrame({"x": [1, 2]})

    with pytest.raises(TypeError):
        df.rolling("x", period="3i").agg(
            result=pl.col("x")
            .gather_every(2, offset=1)
            .map_batches(pl.Series.min, return_dtype=pl.Float64)
        )


@pytest.mark.parametrize("fill_value", [None, -1])
def test_shift_with_null_raises(fill_value: Any) -> None:
    df = pl.DataFrame({"x": [1, 2, 3]})
    with pytest.raises(
        ComputeError, match=re.escape("shift value 'n' must not be null.")
    ):
        df.select(
            pl.col.x.shift(pl.col.x.filter(pl.col.x > 3).first(), fill_value=fill_value)
        )


def test_raise_on_mismatch_column_length_24500() -> None:
    df = pl.DataFrame(
        {
            "a": [10, 10, 10, 20, 20, 20],
            "b": [2, 2, 99, 3, 3, 3],
            "c": [3, 3, 3, 2, 2, 99],
        }
    )
    with pytest.raises(
        ShapeError,
        match="expressions must have matching group lengths",
    ):
        df.group_by("a").agg(
            pl.struct(
                pl.col("b").head(pl.col("b").first()),
                pl.col("c").head(pl.col("c").first()),
            )
        )


def test_raise_on_mismatch_column_length_binary_expr() -> None:
    df = pl.DataFrame(
        {
            "a": [10, 10, 10, 20, 20, 20],
            "b": [2, 0, 99, 0, 0, 0],
            "c": [3, 0, 0, 2, 0, 99],
        }
    )

    with pytest.raises(
        ShapeError,
        match="expressions must have matching group lengths",
    ):
        df.group_by("a").agg(
            pl.Expr.add(
                pl.col("b").head(pl.col("b").first()),
                pl.col("c").head(pl.col("c").first()),
            )
        )


def test_column_not_found_lists_available() -> None:
    df = pl.DataFrame({"foo": [1, 2], "bar": [3, 4], "baz": [5, 6]})
    with pytest.raises(ColumnNotFoundError, match=r"(?s).*foo.*bar.*baz.*"):
        df.select("missing")  # pyrefly: ignore[unknown-column]


def test_column_not_found_suggests_similar() -> None:
    df = pl.DataFrame({"alpha": [1, 2], "beta": [3, 4]})
    with pytest.raises(ColumnNotFoundError, match=r"Did you mean \"alpha\""):
        df.select("alphe")  # pyrefly: ignore[unknown-column]


def test_str_namespace_typo_suggests() -> None:
    with pytest.raises(AttributeError, match="Did you mean: 'split'"):
        pl.col("a").str.spliit("x")  # type: ignore[attr-defined]


def test_dt_namespace_typo_suggests() -> None:
    with pytest.raises(AttributeError, match="Did you mean: 'hour'"):
        pl.col("a").dt.houur()  # type: ignore[attr-defined]


def test_series_dt_namespace_typo_suggests() -> None:
    s = pl.Series([date(2022, 1, 1)])
    with pytest.raises(AttributeError, match="Did you mean: 'hour'"):
        s.dt.houur()  # type: ignore[attr-defined]


def test_series_dt_namespace_removed_item() -> None:
    s = pl.Series([date(2022, 1, 1)])
    with pytest.raises(
        AttributeRemovedError, match=r"use `dt\.replace_time_zone\(None\)` instead"
    ):
        s.dt.datetime()  # type: ignore[attr-defined]


def test_list_namespace_typo_suggests() -> None:
    with pytest.raises(AttributeError, match="Did you mean: 'shift'"):
        pl.col("a").list.shiift()  # type: ignore[attr-defined]


def test_struct_namespace_typo_suggests() -> None:
    with pytest.raises(AttributeError, match="Did you mean: 'rename_fields'"):
        pl.col("a").struct.renam_fields([])  # type: ignore[attr-defined]


def test_dtype_mismatch_names_column_and_dtypes() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    with pytest.raises(
        InvalidOperationError,
        match=r"arithmetic on dtypes i64 and str is not allowed \(lhs: column 'a', rhs: column 'b'\)",
    ):
        df.select(pl.col("a") + pl.col("b"))


def test_join_nulls_argument_removed() -> None:
    df = pl.DataFrame({"a": [1, None]})
    with pytest.raises(
        ArgumentRemovedError,
        match=re.escape(
            "the argument 'join_nulls' for 'DataFrame.join' was deprecated in version 1.24 "
            "and has been removed in version 2.0. It was renamed to 'nulls_equal'."
        ),
    ):
        df.join(df, on="a", join_nulls=True)  # type: ignore[call-arg]


def test_invalid_classmethod_error() -> None:
    match = "'Series' object has no attribute 'nonexistent'"
    with pytest.raises(AttributeError, match=re.escape(match)):
        pl.Series.nonexistent()  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("query", "error", "inner", "outer"),
    [
        # Raised while resolving the output schema.
        (
            lambda lf: lf.select(x=(pl.col("a").list.len() * 2).sum()),
            InvalidOperationError,
            'col("a").list.length()',
            '(col("a").list.length() * dyn int: 2).sum().alias("x")',
        ),
        # Raised by type coercion.
        (
            lambda lf: lf.filter(
                pl.col("a").str.starts_with("x") | pl.col("b").is_null()
            ),
            InvalidOperationError,
            'col("a").str.starts_with(["x"])',
            'col("a").str.starts_with(["x"]) | col("b").is_null()',
        ),
        # Raised while converting the expression.
        (
            lambda lf: lf.select(
                c=(pl.col("a").cumulative_eval(pl.element()) * 2).sum()
            ),
            InvalidOperationError,
            'col("a").cumulative_eval(element(), min_samples=1)',
            '[(col("a").cumulative_eval(element(), min_samples=1)) * (dyn int: 2)]'
            '.sum().alias("c")',
        ),
        # Raised by the scalar argument check after type coercion.
        (
            lambda lf: lf.select(c=(pl.col("a").shift(pl.col("b")) * 2).sum()),
            ShapeError,
            'col("a").shift([col("b")])',
            '(col("a").shift([col("b")]) * 2).sum()',
        ),
    ],
)
def test_planning_error_names_expression(
    query: Callable[[pl.LazyFrame], pl.LazyFrame],
    error: type[Exception],
    inner: str,
    outer: str,
) -> None:
    lf = pl.LazyFrame({"a": [1, 2], "b": [1, 2]})
    with pytest.raises(error) as exc:
        query(lf).collect_schema()
    msg = str(exc.value)
    assert f"This error occurred in the following expression:\n\t{inner}\n" in msg
    assert f"while evaluating this larger expression:\n\t{outer}\n" in msg


def test_planning_error_shows_the_plan_until_the_failure() -> None:
    lf = pl.LazyFrame({"a": [1, 2]}).select(pl.col("nope"))
    with pytest.raises(ColumnNotFoundError) as exc:
        lf.collect()
    msg = str(exc.value)
    assert msg.startswith('unable to find column "nope"; valid columns: ["a"]\n\n')

    plan = msg.index("Resolved plan until failure:\n\n\t---> FAILED HERE RESOLVING ")
    expr = msg.index(
        'This error occurred in the following expression:\n\tcol("nope")\n'
    )
    stack = msg.index("This error occurred with the following context stack:\n")
    assert plan < expr < stack


class _KeywordOnlyError(Exception):
    # Like botocore's `BotoCoreError`: `cls(msg)` raises `TypeError`.
    def __init__(self, *, endpoint_url: str) -> None:
        super().__init__(f"Could not connect to the endpoint URL: {endpoint_url!r}")


class _TwoArgumentError(Exception):
    # Like botocore's `ClientError`: `cls(msg)` raises `TypeError`.
    def __init__(self, error_response: dict[str, str], operation_name: str) -> None:
        super().__init__(
            f"An error occurred ({error_response['Code']}) when calling the "
            f"{operation_name} operation"
        )


def _scan_dataset_raising(error: Exception) -> pl.LazyFrame:
    # Like `scan_iceberg`, which loads the table from the catalog in `schema()`.
    class Dataset:
        def schema(self) -> None:
            raise error

    return wrap_ldf(PyLazyFrame.new_from_dataset_object(Dataset()))


@pytest.mark.parametrize(
    "make_error",
    [
        lambda: _KeywordOnlyError(endpoint_url="https://glue.invalid/"),
        lambda: _TwoArgumentError({"Code": "AccessDenied"}, "GetTable"),
    ],
)
def test_python_error_that_cannot_be_rebuilt_keeps_type_and_message(
    make_error: Callable[[], Exception],
) -> None:
    error = make_error()
    msg = str(error)
    lf = _scan_dataset_raising(error)
    for _ in range(2):
        with pytest.raises(type(error)) as exc:
            lf.collect()
        # A copy is raised: the note of one query must not show up in the next.
        assert exc.value is not error
        assert not hasattr(error, "__notes__")
        assert exc.value.args == error.args
        assert str(exc.value) == msg
        assert any(entry.name == "schema" for entry in exc.traceback)
        (note,) = exc.value.__notes__
        assert note.startswith("This error occurred")
        assert msg not in note


def test_python_error_is_rebuilt_with_context() -> None:
    with pytest.raises(ValueError) as exc:
        _scan_dataset_raising(ValueError("boom")).collect()
    assert type(exc.value) is ValueError
    assert str(exc.value).startswith("boom\n\nThis error occurred")
    assert any(entry.name == "schema" for entry in exc.traceback)
    assert not hasattr(exc.value, "__notes__")


def test_python_error_is_rebuilt_with_context_and_notes() -> None:
    context = OSError("disk")
    error = ValueError("boom")
    error.__context__ = context
    error.add_note("row 17")
    with pytest.raises(ValueError) as exc:
        _scan_dataset_raising(error).collect()
    assert exc.value is not error
    assert str(exc.value).startswith("boom\n\nThis error occurred")
    assert exc.value.__context__ is context
    assert exc.value.__notes__ == ["row 17"]
    # `schema()` runs in a thread pool that does `raise e from e`.
    assert error.__cause__ is error
    assert exc.value.__cause__ is None


def test_python_error_whose_message_is_not_its_argument() -> None:
    # `KeyError(msg)` shows the repr of `msg`, so it is not rebuilt.
    with pytest.raises(KeyError) as exc:
        _scan_dataset_raising(KeyError("a")).collect()
    assert str(exc.value) == "'a'"
    (note,) = exc.value.__notes__
    assert note.startswith("This error occurred")


def test_python_error_that_cannot_be_copied_keeps_context() -> None:
    error = _TwoArgumentError({"Code": "AccessDenied"}, "GetTable")
    # Not a list, so a note can't be added.
    vars(error)["__notes__"] = ()
    with pytest.raises(RuntimeError) as exc:
        _scan_dataset_raising(error).collect()
    assert str(exc.value).startswith(f"{error}\n\nThis error occurred")
    assert exc.value.__cause__ is error
