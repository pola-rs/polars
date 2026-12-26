from __future__ import annotations

import itertools
import random
from datetime import datetime
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl
import polars.selectors as cs
from polars.exceptions import InvalidOperationError, ShapeError
from polars.meta import get_index_type
from polars.testing import assert_frame_equal, assert_series_equal

if TYPE_CHECKING:
    from polars._typing import EngineType


def test_when_then() -> None:
    df = pl.DataFrame({"a": [1, 2, 3, 4, 5]})

    expr = pl.when(pl.col("a") < 3).then(pl.lit("x"))

    result = df.select(
        expr.otherwise(pl.lit("y")).alias("a"),
        expr.alias("b"),
    )

    expected = pl.DataFrame(
        {
            "a": ["x", "x", "y", "y", "y"],
            "b": ["x", "x", None, None, None],
        }
    )
    assert_frame_equal(result, expected)


def test_when_then_chained() -> None:
    df = pl.DataFrame({"a": [1, 2, 3, 4, 5]})

    expr = (
        pl.when(pl.col("a") < 3)
        .then(pl.lit("x"))
        .when(pl.col("a") > 4)
        .then(pl.lit("z"))
    )

    result = df.select(
        expr.otherwise(pl.lit("y")).alias("a"),
        expr.alias("b"),
    )

    expected = pl.DataFrame(
        {
            "a": ["x", "x", "y", "y", "z"],
            "b": ["x", "x", None, None, "z"],
        }
    )
    assert_frame_equal(result, expected)


def test_when_then_invalid_chains() -> None:
    with pytest.raises(AttributeError):
        pl.when("a").when("b")  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        pl.when("a").otherwise(2)  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        pl.when("a").then(1).then(2)  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        pl.when("a").then(1).otherwise(2).otherwise(3)  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        pl.when("a").then(1).when("b").when("c")  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        pl.when("a").then(1).when("b").otherwise("2")  # type: ignore[attr-defined]
    with pytest.raises(AttributeError):
        pl.when("a").then(1).when("b").then(2).when("c").when("d")  # type: ignore[attr-defined]


def test_when_then_implicit_none() -> None:
    df = pl.DataFrame(
        {
            "team": ["A", "A", "A", "B", "B", "C"],
            "points": [11, 8, 10, 6, 6, 5],
        }
    )

    result = df.select(
        pl.when(pl.col("points") > 7).then(pl.lit("Foo")),
        pl.when(pl.col("points") > 7).then(pl.lit("Foo")).alias("bar"),
    )

    expected = pl.DataFrame(
        {
            "literal": ["Foo", "Foo", "Foo", None, None, None],
            "bar": ["Foo", "Foo", "Foo", None, None, None],
        }
    )
    assert_frame_equal(result, expected)


def test_when_then_empty_list_5547() -> None:
    out = pl.DataFrame({"a": []}).select([pl.when(pl.col("a") > 1).then([1])])
    assert out.shape == (0, 1)
    assert out.dtypes == [pl.List(pl.Int64)]


def test_nested_when_then_and_wildcard_expansion_6284() -> None:
    df = pl.DataFrame(
        {
            "1": ["a", "b"],
            "2": ["c", "d"],
        }
    )

    out0 = df.with_columns(
        pl.when(pl.any_horizontal(pl.all() == "a"))
        .then(pl.lit("a"))
        .otherwise(
            pl.when(pl.any_horizontal(pl.all() == "d"))
            .then(pl.lit("d"))
            .otherwise(None)
        )
        .alias("result")
    )

    out1 = df.with_columns(
        pl.when(pl.any_horizontal(pl.all() == "a"))
        .then(pl.lit("a"))
        .when(pl.any_horizontal(pl.all() == "d"))
        .then(pl.lit("d"))
        .otherwise(None)
        .alias("result")
    )

    assert_frame_equal(out0, out1)
    assert out0.to_dict(as_series=False) == {
        "1": ["a", "b"],
        "2": ["c", "d"],
        "result": ["a", "d"],
    }


def test_list_zip_with_logical_type() -> None:
    df = pl.DataFrame(
        {
            "start": [datetime(2023, 1, 1, 1, 1, 1), datetime(2023, 1, 1, 1, 1, 1)],
            "stop": [datetime(2023, 1, 1, 1, 3, 1), datetime(2023, 1, 1, 1, 4, 1)],
            "use": [1, 0],
        }
    )

    df = df.with_columns(
        pl.datetime_ranges(
            pl.col("start"), pl.col("stop"), interval="1h", eager=False, closed="left"
        ).alias("interval_1"),
        pl.datetime_ranges(
            pl.col("start"), pl.col("stop"), interval="1h", eager=False, closed="left"
        ).alias("interval_2"),
    )

    out = df.select(
        pl.when(pl.col("use") == 1)
        .then(pl.col("interval_2"))
        .otherwise(pl.col("interval_1"))
        .alias("interval_new")
    )
    assert out.dtypes == [pl.List(pl.Datetime(time_unit="us", time_zone=None))]


def test_type_coercion_when_then_otherwise_2806() -> None:
    out = (
        pl.DataFrame({"names": ["foo", "spam", "spam"], "nrs": [1, 2, 3]})
        .select(
            pl.when(pl.col("names") == "spam")
            .then(pl.col("nrs") * 2)
            .otherwise(pl.lit("other"))
            .alias("new_col"),
        )
        .to_series()
    )
    expected = pl.Series("new_col", ["other", "4", "6"])
    assert out.to_list() == expected.to_list()

    # test it remains float32
    assert (
        pl.Series("a", [1.0, 2.0, 3.0], dtype=pl.Float32)
        .to_frame()
        .select(pl.when(pl.col("a") > 2.0).then(pl.col("a")).otherwise(0.0))
    ).to_series().dtype == pl.Float32


def test_when_then_edge_cases_3994() -> None:
    df = pl.DataFrame(data={"id": [1, 1], "type": [2, 2]})

    # this tests if lazy correctly assigns the list schema to the column aggregation
    assert (
        df.lazy()
        .group_by(["id"])
        .agg(pl.col("type"))
        .with_columns(
            pl.when(pl.col("type").list.len() == 0)
            .then(pl.lit(None))
            .otherwise(pl.col("type"))
            .name.keep()
        )
        .collect()
    ).to_dict(as_series=False) == {"id": [1], "type": [[2, 2]]}

    # this tests ternary with an empty argument
    assert (
        df.filter(pl.col("id") == 42)
        .group_by(["id"])
        .agg(pl.col("type"))
        .with_columns(
            pl.when(pl.col("type").list.len() == 0)
            .then(pl.lit(None))
            .otherwise(pl.col("type"))
            .name.keep()
        )
    ).to_dict(as_series=False) == {"id": [], "type": []}


@pytest.mark.may_fail_cloud  # reason: object
def test_object_when_then_4702() -> None:
    # please don't ever do this
    x = pl.DataFrame({"Row": [1, 2], "Type": [pl.Date, pl.UInt8]})

    assert x.with_columns(
        pl.when(pl.col("Row") == 1)
        .then(pl.lit(pl.UInt16, allow_object=True))
        .otherwise(pl.lit(pl.UInt8, allow_object=True))
        .alias("New_Type")
    ).to_dict(as_series=False) == {
        "Row": [1, 2],
        "Type": [pl.Date, pl.UInt8],
        "New_Type": [pl.UInt16, pl.UInt8],
    }


def test_comp_categorical_lit_dtype() -> None:
    df = pl.DataFrame(
        data={"column": ["a", "b", "e"], "values": [1, 5, 9]},
        schema=[("column", pl.Categorical), ("more", pl.Int32)],
    )

    assert df.with_columns(
        pl.when(pl.col("column") == "e")
        .then(pl.lit("d"))
        .otherwise(pl.col("column"))
        .alias("column")
    ).dtypes == [pl.Categorical, pl.Int32]


def test_comp_incompatible_enum_dtype() -> None:
    df = pl.DataFrame({"a": pl.Series(["a", "b"], dtype=pl.Enum(["a", "b"]))})

    with pytest.raises(
        InvalidOperationError,
        match="conversion from `str` to `enum` failed in column 'scalar'",
    ):
        df.with_columns(
            pl.when(pl.col("a") == "a").then(pl.col("a")).otherwise(pl.lit("c"))
        )


def test_predicate_broadcast() -> None:
    df = pl.DataFrame(
        {
            "key": ["a", "a", "b", "b", "c", "c"],
            "val": [1, 2, 3, 4, 5, 6],
        }
    )
    out = df.group_by("key", maintain_order=True).agg(
        agg=pl.when(pl.col("val").min() >= 3).then(pl.col("val")),
    )
    assert out.to_dict(as_series=False) == {
        "key": ["a", "b", "c"],
        "agg": [[None, None], [3, 4], [5, 6]],
    }


@pytest.mark.parametrize(
    "mask_expr",
    [
        pl.lit(True),
        pl.first("true"),
        pl.lit(False),
        pl.first("false"),
        pl.lit(None, dtype=pl.Boolean),
        pl.col("null_bool"),
        pl.col("true"),
        pl.col("false"),
    ],
)
@pytest.mark.parametrize(
    "truthy_expr",
    [
        pl.lit(1),
        pl.first("x"),
        pl.col("x"),
    ],
)
@pytest.mark.parametrize(
    "falsy_expr",
    [
        pl.lit(1),
        pl.first("x"),
        pl.col("x"),
    ],
)
@pytest.mark.parametrize("maintain_order", [False, True])
def test_single_element_broadcast(
    mask_expr: pl.Expr,
    truthy_expr: pl.Expr,
    falsy_expr: pl.Expr,
    maintain_order: bool,
) -> None:
    df = (
        pl.Series("x", 5 * [1], dtype=pl.Int32)
        .to_frame()
        .with_columns(true=True, false=False, null_bool=pl.lit(None, dtype=pl.Boolean))
    )

    # Given that the lengths of the mask, truthy and falsy are all either:
    # - Length 1
    # - Equal length to the maximum length of the 3.
    # This test checks that all length-1 exprs are broadcast to the max length.
    result = df.select(
        pl.when(mask_expr).then(truthy_expr.alias("x")).otherwise(falsy_expr)
    )
    expected = df.select("x").head(
        df.select(
            pl.max_horizontal(mask_expr.len(), truthy_expr.len(), falsy_expr.len())
        ).item()
    )
    assert_frame_equal(result, expected)

    result = (
        df.group_by(pl.lit(True).alias("key"), maintain_order=maintain_order)
        .agg(pl.when(mask_expr).then(truthy_expr.alias("x")).otherwise(falsy_expr))
        .drop("key")
    )
    if expected.height > 1:
        result = result.explode(cs.all(), empty_as_null=True)
    assert_frame_equal(result, expected, check_row_order=maintain_order)


@pytest.mark.parametrize("maintain_order", [False, True])
def test_when_then_output_name_12380(maintain_order: bool) -> None:
    df = pl.DataFrame(
        {"x": range(5), "y": range(5, 10)}, schema={"x": pl.Int8, "y": pl.Int64}
    ).with_columns(true=True, false=False, null_bool=pl.lit(None, dtype=pl.Boolean))

    expect = df.select(pl.col("x").cast(pl.Int64))
    for true_expr in (pl.first("true"), pl.col("true"), pl.lit(True)):
        ternary_expr = pl.when(true_expr).then(pl.col("x")).otherwise(pl.col("y"))

        actual = df.select(ternary_expr)
        assert_frame_equal(
            expect,
            actual,
        )
        actual = (
            df.group_by(pl.lit(True).alias("key"), maintain_order=maintain_order)
            .agg(ternary_expr)
            .drop("key")
            .explode(cs.all(), empty_as_null=True)
        )
        assert_frame_equal(expect, actual, check_row_order=maintain_order)

    expect = df.select(pl.col("y").alias("x"))
    for false_expr in (
        pl.first("false"),
        pl.col("false"),
        pl.lit(False),
        pl.first("null_bool"),
        pl.col("null_bool"),
        pl.lit(None, dtype=pl.Boolean),
    ):
        ternary_expr = pl.when(false_expr).then(pl.col("x")).otherwise(pl.col("y"))

        actual = df.select(ternary_expr)
        assert_frame_equal(
            expect,
            actual,
        )
        actual = (
            df.group_by(pl.lit(True).alias("key"))
            .agg(ternary_expr)
            .drop("key")
            .explode(cs.all(), empty_as_null=True)
        )
        assert_frame_equal(
            expect,
            actual,
        )


def test_when_then_nested_non_unit_literal_predicate_agg_broadcast_12242() -> None:
    df = pl.DataFrame(
        {
            "array_name": ["A", "A", "A", "B", "B"],
            "array_idx": [5, 0, 3, 7, 2],
            "array_val": [1, 2, 3, 4, 5],
        }
    )

    int_range = pl.int_range(pl.min("array_idx"), pl.max("array_idx") + 1)

    is_valid_idx = int_range.is_in("array_idx")

    idxs = is_valid_idx.cum_sum() - 1

    ternary_expr = pl.when(is_valid_idx).then(pl.col("array_val").gather(idxs))

    expect = pl.DataFrame(
        [
            pl.Series("array_name", ["A", "B"], dtype=pl.String),
            pl.Series(
                "array_val",
                [[1, None, None, 2, None, 3], [4, None, None, None, None, 5]],
                dtype=pl.List(pl.Int64),
            ),
        ]
    )

    assert_frame_equal(
        expect, df.group_by("array_name").agg(ternary_expr).sort("array_name")
    )


def test_when_then_non_unit_literal_predicate_agg_broadcast_12382() -> None:
    df = pl.DataFrame({"id": [1, 1], "value": [0, 3]})

    expect = pl.DataFrame({"id": [1], "literal": [["yes", None, None, "yes", None]]})
    actual = df.group_by("id").agg(
        pl.when(pl.int_range(0, 5).is_in("value")).then(pl.lit("yes"))
    )

    assert_frame_equal(expect, actual)


def test_when_then_binary_op_predicate_agg_12526() -> None:
    df = pl.DataFrame(
        {
            "a": [1, 1, 1],
            "b": [1, 2, 5],
        }
    )

    expect = pl.DataFrame(
        {"a": [1], "col": [None]}, schema={"a": pl.Int64, "col": pl.String}
    )

    actual = df.group_by("a").agg(
        col=(
            pl.when(
                pl.col("a").shift(1) > 2,
                pl.col("b").is_not_null(),
            )
            .then(pl.lit("abc"))
            .when(
                pl.col("a").shift(1) > 1,
                pl.col("b").is_not_null(),
            )
            .then(pl.lit("def"))
            .otherwise(pl.lit(None))
            .first()
        )
    )

    assert_frame_equal(expect, actual)


def test_when_predicates_kwargs() -> None:
    df = pl.DataFrame(
        {
            "x": [10, 20, 30, 40],
            "y": [15, -20, None, 1],
            "z": ["a", "b", "c", "d"],
        }
    )
    assert_frame_equal(  # kwargs only
        df.select(matched=pl.when(x=30, z="c").then(True).otherwise(False)),
        pl.DataFrame({"matched": [False, False, True, False]}),
    )
    assert_frame_equal(  # mixed predicates & kwargs
        df.select(matched=pl.when(pl.col("x") < 30, z="b").then(True).otherwise(False)),
        pl.DataFrame({"matched": [False, True, False, False]}),
    )
    assert_frame_equal(  # chained when/then with mixed predicates/kwargs
        df.select(
            misc=pl.when(pl.col("x") > 50)
            .then(pl.lit("x>50"))
            .when(y=1)
            .then(pl.lit("y=1"))
            .when(pl.col("z").is_in(["a", "b"]), pl.col("y") < 0)
            .then(pl.lit("z in (a|b), y<0"))
            .otherwise(pl.lit("?"))
        ),
        pl.DataFrame({"misc": ["?", "z in (a|b), y<0", "?", "y=1"]}),
    )


def test_when_then_null_broadcast() -> None:
    assert (
        pl.select(
            pl.when(pl.repeat(True, 2, dtype=pl.Boolean)).then(
                pl.repeat(None, 1, dtype=pl.Null)
            )
        ).height
        == 2
    )


@pytest.mark.slow
@pytest.mark.parametrize("len", [1, 10, 100, 500])
@pytest.mark.parametrize(
    ("dtype", "vals"),
    [
        pytest.param(pl.Boolean, [False, True], id="Boolean"),
        pytest.param(pl.UInt8, [0, 1], id="UInt8"),
        pytest.param(pl.UInt16, [0, 1], id="UInt16"),
        pytest.param(pl.UInt32, [0, 1], id="UInt32"),
        pytest.param(pl.UInt64, [0, 1], id="UInt64"),
        pytest.param(pl.Float32, [0.0, 1.0], id="Float32"),
        pytest.param(pl.Float64, [0.0, 1.0], id="Float64"),
        pytest.param(pl.String, ["0", "12"], id="String"),
        pytest.param(pl.Array(pl.String, 2), [["0", "1"], ["3", "4"]], id="StrArray"),
        pytest.param(pl.Array(pl.Int64, 2), [[0, 1], [3, 4]], id="IntArray"),
        pytest.param(pl.List(pl.String), [["0"], ["1", "2"]], id="List"),
        pytest.param(
            pl.Struct({"foo": pl.Int32, "bar": pl.String}),
            [{"foo": 0, "bar": "1"}, {"foo": 1, "bar": "2"}],
            id="Struct",
        ),
        pytest.param(
            pl.Object,
            ["x", "y"],
            id="Object",
            marks=pytest.mark.may_fail_cloud,
            # reason: objects are not allowed in cloud
        ),
    ],
)
@pytest.mark.parametrize("broadcast", list(itertools.product([False, True], repeat=3)))
def test_when_then_parametric(
    len: int, dtype: pl.DataType, vals: list[Any], broadcast: list[bool]
) -> None:
    # Makes no sense to broadcast all columns.
    if all(broadcast):
        return

    rng = random.Random(42)

    for _ in range(10):
        mask = rng.choices([False, True, None], k=len)
        if_true = rng.choices(vals + [None], k=len)
        if_false = rng.choices(vals + [None], k=len)

        py_mask, py_true, py_false = (
            [c[0]] * len if b else c
            for b, c in zip(broadcast, [mask, if_true, if_false], strict=True)
        )
        pl_mask, pl_true, pl_false = (
            c.first() if b else c
            for b, c in zip(
                broadcast, [pl.col.mask, pl.col.if_true, pl.col.if_false], strict=True
            )
        )

        ref = pl.DataFrame(
            {
                "if_true": [
                    t if m else f
                    for m, t, f in zip(py_mask, py_true, py_false, strict=True)
                ]
            },
            schema={"if_true": dtype},
        )
        df = pl.DataFrame(
            {
                "mask": mask,
                "if_true": if_true,
                "if_false": if_false,
            },
            schema={"mask": pl.Boolean, "if_true": dtype, "if_false": dtype},
        )

        ans = df.select(pl.when(pl_mask).then(pl_true).otherwise(pl_false))
        if dtype != pl.Object:
            assert_frame_equal(ref, ans)
        else:
            assert ref["if_true"].to_list() == ans["if_true"].to_list()


def test_when_then_else_struct_18961() -> None:
    v1 = [None, {"foo": 0, "bar": "1"}]
    v2 = [{"foo": 0, "bar": "1"}, {"foo": 0, "bar": "1"}]

    df = pl.DataFrame({"left": v1, "right": v2, "mask": [False, True]})

    expected = [{"foo": 0, "bar": "1"}, {"foo": 0, "bar": "1"}]
    ans = (
        df.select(
            pl.when(pl.col.mask).then(pl.col.left).otherwise(pl.col.right.first())
        )
        .get_column("left")
        .to_list()
    )
    assert expected == ans

    df = pl.DataFrame({"left": v2, "right": v1, "mask": [True, False]})

    expected = [{"foo": 0, "bar": "1"}, {"foo": 0, "bar": "1"}]
    ans = (
        df.select(
            pl.when(pl.col.mask).then(pl.col.left.first()).otherwise(pl.col.right)
        )
        .get_column("left")
        .to_list()
    )
    assert expected == ans

    df = pl.DataFrame({"left": v1, "right": v2, "mask": [True, False]})

    expected2 = [None, {"foo": 0, "bar": "1"}]
    ans = (
        df.select(
            pl.when(pl.col.mask)
            .then(pl.col.left.first())
            .otherwise(pl.col.right.first())
        )
        .get_column("left")
        .to_list()
    )
    assert expected2 == ans


def test_when_then_supertype_15975() -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})

    assert df.with_columns(
        pl.when(True).then(1 ** pl.col("a") + 1.0 * pl.col("a"))
    ).to_dict(as_series=False) == {"a": [1, 2, 3], "literal": [2.0, 3.0, 4.0]}


def test_when_then_supertype_15975_comment() -> None:
    df = pl.LazyFrame({"foo": [1, 3, 4], "bar": [3, 4, 0]})

    q = df.with_columns(
        pl.when(pl.col("foo") == 1)
        .then(1)
        .when(pl.col("foo") == 2)
        .then(4)
        .when(pl.col("foo") == 3)
        .then(1.5)
        .when(pl.col("foo") == 4)
        .then(16)
        .otherwise(0)
        .alias("val")
    )

    assert q.collect()["val"].to_list() == [1.0, 1.5, 16.0]


def test_when_then_supertype_dyn_int_unsigned_30674() -> None:
    df = pl.DataFrame(
        {"side": ["buy", "sell"], "qty": pl.Series([10, 4], dtype=pl.UInt32)}
    )
    is_buy = pl.col("side") == "buy"
    out = df.select(
        a=pl.when(is_buy).then(1).otherwise(-1) * pl.col("qty"),
        b=pl.when(is_buy).then(200).otherwise(-1) * pl.col("qty").cast(pl.UInt8),
        c=pl.when(is_buy).then(-1).otherwise(200) * pl.col("qty").cast(pl.UInt8),
        d=pl.when(is_buy).then(1).otherwise(300) * pl.col("qty").cast(pl.UInt8),
        e=pl.when(is_buy).then(1).otherwise(-1) < pl.len(),
    )
    expected = pl.DataFrame(
        {
            "a": pl.Series([10, -4], dtype=pl.Int64),
            "b": pl.Series([2000, -4], dtype=pl.Int16),
            "c": pl.Series([-10, 800], dtype=pl.Int16),
            "d": pl.Series([10, 1200], dtype=pl.UInt16),
            "e": [True, True],
        }
    )
    assert_frame_equal(out, expected)


def test_chained_when_no_subclass_17142() -> None:
    # https://github.com/pola-rs/polars/pull/17142
    when = pl.when(True).then(1).when(True)

    assert not isinstance(when, pl.Expr)
    assert "<polars.expr.whenthen.ChainedWhen object at" in str(when)


def test_when_then_chunked_structs_18673() -> None:
    df = pl.DataFrame(
        [
            pl.Series("x", [{"a": 1}]),
            pl.Series("b", [False]),
        ]
    )

    df = df.vstack(df)

    # This used to panic
    assert_frame_equal(
        df.select(pl.when(pl.col.b).then(pl.first("x")).otherwise(pl.first("x"))),
        pl.DataFrame({"x": [{"a": 1}, {"a": 1}]}),
    )


some_scalar = pl.Series("a", [{"x": 2}], pl.Struct)
none_scalar = pl.Series("a", [None], pl.Struct({"x": pl.Int64}))
column = pl.Series("a", [{"x": 2}, {"x": 2}], pl.Struct)


@pytest.mark.parametrize(
    "values",
    [
        (some_scalar, some_scalar),
        (some_scalar, pl.col.a),
        (some_scalar, none_scalar),
        (some_scalar, column),
        (none_scalar, pl.col.a),
        (none_scalar, none_scalar),
        (none_scalar, column),
        (pl.col.a, pl.col.a),
        (pl.col.a, column),
        (column, column),
    ],
)
def test_struct_when_then_broadcasting_combinations_19122(
    values: tuple[Any, Any],
) -> None:
    lv, rv = values

    df = pl.Series("a", [{"x": 1}, {"x": 1}], pl.Struct).to_frame()

    assert_frame_equal(
        df.select(
            pl.when(pl.col.a.struct.field("x") == 0).then(lv).otherwise(rv).alias("a")
        ),
        df.select(
            pl.when(pl.col.a.struct.field("x") == 0).then(None).otherwise(rv).alias("a")
        ),
    )

    assert_frame_equal(
        df.select(
            pl.when(pl.col.a.struct.field("x") != 0).then(rv).otherwise(lv).alias("a")
        ),
        df.select(
            pl.when(pl.col.a.struct.field("x") != 0).then(rv).otherwise(None).alias("a")
        ),
    )


@pytest.mark.may_fail_cloud  # reason str.to_decimal is an eager construct
def test_when_then_to_decimal_18375() -> None:
    df = pl.DataFrame({"a": ["1.23", "4.56"]})

    result = df.with_columns(
        b=pl.when(False).then(None).otherwise(pl.col("a").str.to_decimal(scale=2)),
        c=pl.when(True).then(pl.col("a").str.to_decimal(scale=2)),
    )
    expected = pl.DataFrame(
        {
            "a": ["1.23", "4.56"],
            "b": ["1.23", "4.56"],
            "c": ["1.23", "4.56"],
        },
        schema={"a": pl.String, "b": pl.Decimal(scale=2), "c": pl.Decimal(scale=2)},
    )
    assert_frame_equal(result, expected)


def test_when_then_chunked_fill_null_22794() -> None:
    df = pl.DataFrame(
        {
            "node": [{"x": "a", "y": "a"}, {"x": "b", "y": "b"}, {"x": "c", "y": "c"}],
            "level": [0, 1, 2],
        }
    )

    out = pl.concat([df.slice(0, 1), df.slice(1, 1), df.slice(2, 1)]).with_columns(
        pl.when(level=1).then("node").forward_fill()
    )
    expected = pl.DataFrame(
        {
            "node": [None, {"x": "b", "y": "b"}, {"x": "b", "y": "b"}],
            "level": [0, 1, 2],
        }
    )

    assert_frame_equal(out, expected)


def test_when_then_complex_conditional_22959() -> None:
    df = pl.DataFrame(
        {"B": [None, "T1", "T2"], "C": [None, None, [1.0]], "E": [None, 2.0, None]}
    )

    res = df.with_columns(
        Result=(
            pl.when(B="T1")
            .then(pl.struct(X="C", Y="C"))
            .when(B="T2")
            .then(pl.struct(X=pl.concat_list([3.0, "E"])))
        )
    )

    assert_series_equal(
        res["Result"],
        pl.Series(
            "Result",
            [None, {"X": None, "Y": None}, {"X": [3.0, None], "Y": None}],
            pl.Struct({"X": pl.List(pl.Float64), "Y": pl.List(pl.Float64)}),
        ),
    )


def test_when_then_simplification() -> None:
    lf = pl.LazyFrame({"a": [12]})
    assert (
        """[col("a")]"""
        in (
            lf.select(pl.when(True).then(pl.col("a")).otherwise(pl.col("a") * 2))
        ).explain()
    )
    assert (
        """col("a") * 2"""
        in (
            lf.select(pl.when(False).then(pl.col("a")).otherwise(pl.col("a") * 2))
        ).explain()
    )


def test_when_then_simplification_scalar_branches() -> None:
    lf = pl.LazyFrame({"g": [1, 1, 2], "a": [1, 2, 3]})
    q = lf.group_by("g", maintain_order=True).agg(
        pl.when(True).then(pl.col("a").max()).otherwise(pl.col("a").min())
    )
    assert "when" not in q.explain()
    assert_frame_equal(q.collect(), pl.DataFrame({"g": [1, 2], "a": [2, 3]}))

    # A scalar branch next to a column branch is not folded, as it would change the
    # height.
    q = lf.select(pl.when(True).then(pl.col("a").max()).otherwise(pl.col("a")))
    assert "when" in q.explain()
    assert_frame_equal(q.collect(), pl.DataFrame({"a": [3, 3, 3]}))

    # A scalar branch that is not taken is broadcast to the taken branch, so it can go.
    q = lf.select(pl.when(False).then(pl.col("a").max()).otherwise(pl.col("a")))
    assert "when" not in q.explain()
    assert_frame_equal(q.collect(), pl.DataFrame({"a": [1, 2, 3]}))


def test_when_then_in_group_by_aggregated_22922() -> None:
    df = pl.DataFrame({"group": ["x", "y", "x", "y"], "value": [1, 2, 3, 4]})
    out = df.group_by("group", maintain_order=True).agg(
        expr=pl.when(group="x").then(pl.col.value.max()).first()
    )
    expected = pl.DataFrame({"group": ["x", "y"], "expr": [3, None]})
    assert_frame_equal(out, expected)


def test_when_then_nested_null_28941() -> None:
    df = pl.DataFrame({"a": [None, 1.0], "b": [True, True]})
    out = df.select(
        pl.when(pl.col("a") >= 0)
        .then(pl.col("a"))
        .otherwise(pl.when(pl.col("b")).then(-2.0).otherwise(-1.0))
    )
    expected = pl.DataFrame({"a": [-2.0, 1.0]})
    assert_frame_equal(out, expected)


@pytest.mark.parametrize("true_len", [0, 1, 8])
@pytest.mark.parametrize("false_len", [0, 1, 8])
@pytest.mark.parametrize("null_len", [0, 1, 8])
@pytest.mark.parametrize("broadcast_then", [True, False])
@pytest.mark.parametrize("broadcast_otherwise", [True, False])
def test_when_otherwise_broadcast_28969(
    true_len: int,
    false_len: int,
    null_len: int,
    broadcast_then: bool,
    broadcast_otherwise: bool,
) -> None:
    input = [True] * true_len + [False] * false_len + [None] * null_len
    df = pl.DataFrame(
        {
            "x": input,
            "t": [1] * len(input),
            "o": [2] * len(input),
        },
        schema={"x": pl.Boolean, "t": pl.Int64, "o": pl.Int64},
    )
    out = df.select(
        pl.when("x")
        .then(pl.lit(1, dtype=pl.Int64).alias("t") if broadcast_then else pl.col.t)
        .otherwise(
            pl.lit(2, dtype=pl.Int64).alias("o") if broadcast_otherwise else pl.col.o
        )
    )
    expected = pl.DataFrame(
        {"t": [1 if x else 2 for x in input]}, schema={"t": pl.Int64}
    )
    assert_frame_equal(out, expected)


def test_when_then_scalar_condition_on_empty_frame_with_cse() -> None:
    n = pl.len().cast(pl.Int64)
    running = pl.col("x").cum_sum()
    q = pl.LazyFrame({"x": []}, schema={"x": pl.Int64}).with_columns(
        pl.when(n > 1).then((running - 1) / (n - 1)).otherwise(0.0).alias("y"),
        (running * n).alias("z"),
    )
    expected = pl.DataFrame(
        schema={"x": pl.Int64, "y": pl.Float64, "z": pl.Int64},
    )
    assert_frame_equal(q.collect(engine="in-memory"), expected)


@pytest.mark.parametrize("height", [0, 3])
def test_when_then_scalar_condition_with_cse_scalar_branch(height: int) -> None:
    n = (pl.col("x") > 5).sum()
    q = pl.LazyFrame({"x": range(height)}, schema={"x": pl.Int64}).select(
        pl.when(n > 0).then(n * 2)
    )
    expected = pl.DataFrame({"x": [None]}, schema={"x": get_index_type()})
    assert_frame_equal(q.collect(engine="in-memory"), expected)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_when_then_scalar_condition_skips_unselected_branch(engine: EngineType) -> None:
    q = pl.LazyFrame({"x": ["bad", "worse"]}).select(
        pl.when(pl.lit(False)).then(pl.col("x").cast(pl.Int64)).otherwise(0)
    )
    assert q.collect(engine=engine).to_series().to_list() == [0, 0]


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_when_then_filtered_list_item_struct_30252(engine: EngineType) -> None:
    schema = {
        "params": pl.List(
            pl.Struct({"key": pl.String, "value": pl.Struct({"int_value": pl.Int64})})
        )
    }
    # The `then` arm selects few enough rows to be evaluated on only those rows.
    lf = pl.LazyFrame(
        {"params": [[{"key": "foo", "value": {"int_value": 42}}], [], [], []]},
        schema=schema,
    )
    filtered = pl.col.params.list.filter(pl.element().struct.field("key") == "foo")
    q = lf.select(
        pl.when(filtered.list.len() > 0).then(
            filtered.list.item(allow_empty=True)
            .struct.field("value")
            .struct.field("int_value")
        )
    )
    assert q.collect(engine=engine).to_series().to_list() == [42, None, None, None]


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_when_then_filters_multichunk_struct_29799(engine: EngineType) -> None:
    df = pl.DataFrame(
        {
            "v": [1.0, 0.0, None, 2.0, 0.0],
            "s": [{"a": 1}, {"a": 2}, None, {"a": 4}, {"a": 5}],
        }
    )
    df = pl.concat([df[:1], df[1:]], rechunk=False)
    assert df["s"].n_chunks() == 2

    q = df.lazy().select(
        then=pl.when(pl.col.v > 0).then(pl.col.s.struct.field("a") + 1),
        otherwise=pl.when(pl.col.v > 0).then(0).otherwise(pl.col.s.struct.field("a")),
        struct=pl.when(pl.col.v > 0).then(pl.col.s),
    )
    expected = pl.DataFrame(
        {
            "then": [2, None, None, 5, None],
            "otherwise": [0, 2, None, 0, 5],
            "struct": [{"a": 1}, None, None, {"a": 4}, None],
        }
    )
    assert_frame_equal(q.collect(engine=engine), expected)

    # The strict cast only succeeds if the unselected rows are never evaluated.
    df = pl.concat(
        [
            pl.DataFrame({"m": [True], "s": [{"a": "1"}]}),
            pl.DataFrame({"m": [False], "s": [{"a": "bad"}]}),
        ],
        rechunk=False,
    )
    out = (
        df.lazy()
        .select(pl.when("m").then(pl.col.s.struct.field("a").cast(pl.Int64)))
        .collect(engine=engine)
    )
    assert out.to_series().to_list() == [1, None]

    # Three uneven chunks, unselected only inside the middle one. Uses vstack, not
    # concat: concat can leave a stale null-propagation flag (#29815).
    df = (
        pl.DataFrame({"m": [True, True], "s": [{"a": "0"}, {"a": "1"}]})
        .vstack(
            pl.DataFrame(
                {"m": [True, False, True], "s": [{"a": "2"}, {"a": "bad"}, {"a": "4"}]}
            )
        )
        .vstack(pl.DataFrame({"m": [True], "s": [{"a": "5"}]}))
    )
    assert [len(c) for c in df["s"].get_chunks()] == [2, 3, 1]
    out = (
        df.lazy()
        .select(pl.when("m").then(pl.col.s.struct.field("a").cast(pl.Int64)))
        .collect(engine=engine)
    )
    assert out.to_series().to_list() == [0, 1, 2, None, 4, 5]

    # Original reproducer.
    df = pl.DataFrame({"v": [1.0] + [0.0] * 16}).with_columns(
        pl.struct(pl.col("v").alias("ma")).alias("symbol"),
    )
    df = pl.concat([df[:1], df[1:]], rechunk=False)
    s = pl.col("symbol").struct.field("ma")
    out = (
        df.lazy()
        .select(pl.when(s > 0).then(1).when(s > 0).then(1).forward_fill().alias("x"))
        .collect(engine=engine)
    )
    assert out["x"].to_list() == [1] * 17


def test_when_then_string_literal_categorical_join_29816() -> None:
    lf = pl.LazyFrame(
        {"k": [0, 1], "c": ["a", "b"]}, schema_overrides={"c": pl.Categorical}
    )
    q = lf.with_columns(
        pl.when(pl.col("c") == "a").then(pl.lit("z")).otherwise(pl.col("c")).alias("c")
    ).join(pl.LazyFrame({"k": [0, 1]}), on="k")
    assert q.collect_schema()["c"] == pl.Categorical
    expected = pl.DataFrame(
        {"k": [0, 1], "c": ["z", "b"]}, schema_overrides={"c": pl.Categorical}
    )
    assert_frame_equal(q.collect(), expected, check_row_order=False)


@pytest.mark.parametrize(
    ("predicate", "then", "expected"),
    [
        (pl.int_range(0, 4) % 3 == 0, None, [None, 2, 4, None]),
        (pl.int_range(0, 4) != 0, None, [0, None, None, None]),
        (pl.int_range(0, 4).sum() > 0, 7, [7, 7, 7, 7]),
    ],
)
def test_when_then_filtered_cse_column_on_empty_frame(
    predicate: pl.Expr, then: int | None, expected: list[int | None]
) -> None:
    # The common `int_range` becomes a CSE column longer than the empty frame.
    q = pl.LazyFrame().select(
        a=pl.when(predicate).then(then).otherwise(pl.int_range(0, 4) * 2)
    )
    assert "__POLARS_CSER" in q.explain()
    assert_series_equal(q.collect().to_series(), pl.Series("a", expected))


# The last case selects as many rows for `otherwise` as the CSE column is long.
@pytest.mark.parametrize("a", [[1, 2, 3], [1, 2, 3, 4], [0] * 5 + [5] * 15])
def test_when_then_filtered_cse_column_height_mismatch(a: list[int]) -> None:
    r = pl.int_range(0, 5)
    q = pl.LazyFrame({"a": a}).select(
        x=pl.when(pl.col("a") > 1).then(None).otherwise(r * 2), y=r.sum()
    )
    assert "__POLARS_CSER" in q.explain()
    with pytest.raises(ShapeError):
        q.collect()


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("n_true", [1, 2, 7, 8])
def test_when_then_strict_cast_after_fill_null_30663(
    engine: EngineType, n_true: int
) -> None:
    lf = pl.LazyFrame({"a": [True] * n_true + [False] * (8 - n_true), "v": range(8)})
    q = lf.select(
        pl.when("a").then(0).otherwise(pl.col("v").fill_null(-1).cast(pl.UInt8))
    )
    expected = pl.DataFrame(
        {"literal": [0] * n_true + list(range(n_true, 8))},
        schema={"literal": pl.UInt8},
    )
    assert_frame_equal(q.collect(engine=engine), expected)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_when_then_nested_strict_enum_cast_30663(engine: EngineType) -> None:
    lf = pl.LazyFrame({"ts": [5, 5, 5, 5], "v": [1, 9, 2, 8]})
    v = pl.col("v")
    flag = (
        pl.when(v.is_not_null())
        .then(pl.lit("ok"))
        .otherwise(pl.lit("BAD"))
        .cast(pl.Enum(["ok"]))
    )
    guarded = pl.when(flag.is_not_null()).then(v)
    q = lf.select(pl.when(pl.col("ts") < v).then(pl.col("ts")).otherwise(guarded))
    expected = pl.DataFrame({"ts": [1, 5, 2, 5]})
    assert_frame_equal(q.collect(engine=engine), expected)


@pytest.mark.parametrize("n_true", [1, 2, 7])
def test_when_then_elementwise_udf_gets_no_made_up_nulls_29005(n_true: int) -> None:
    def strict(s: pl.Series) -> pl.Series:
        assert s.null_count() == 0
        return s * 10

    df = pl.DataFrame({"x": range(8)})
    selected = pl.col("x") < n_true
    udf = pl.col("x").map_batches(strict, return_dtype=pl.Int64, is_elementwise=True)
    out = df.select(
        then=pl.when(selected).then(udf).otherwise(0),
        otherwise=pl.when(selected).then(0).otherwise(udf),
    )
    expected = pl.DataFrame(
        {
            "then": [x * 10 if x < n_true else 0 for x in range(8)],
            "otherwise": [0 if x < n_true else x * 10 for x in range(8)],
        }
    )
    assert_frame_equal(out, expected)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("n_true", [1, 2, 5])
def test_when_then_struct_field_and_column_in_with_fields(
    engine: EngineType, n_true: int
) -> None:
    lf = pl.LazyFrame(
        {
            "s": [{"a": i} for i in range(8)],
            "b": range(8),
            "m": [True] * n_true + [False] * (8 - n_true),
        }
    )
    q = lf.select(
        pl.col("s").struct.with_fields(
            c=pl.when(pl.col("m")).then(pl.field("a") + pl.col("b")).otherwise(0)
        )
    )
    expected = pl.DataFrame(
        {"s": [{"a": i, "c": 2 * i if i < n_true else 0} for i in range(8)]}
    )
    assert_frame_equal(q.collect(engine=engine), expected)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_when_then_guards_fallible_arm_on_dense_condition(engine: EngineType) -> None:
    lf = pl.LazyFrame({"m": [True, False] * 4, "s": ["1", "bad"] * 4})
    q = lf.select(pl.when("m").then(pl.col("s").cast(pl.Int64)))
    expected = pl.DataFrame({"s": [1, None] * 4})
    assert_frame_equal(q.collect(engine=engine), expected)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_when_then_guards_json_decode_arm_31239(engine: EngineType) -> None:
    lf = pl.LazyFrame({"m": [True, False] * 4, "s": ["1", "bad"] * 4})
    q = lf.select(pl.when("m").then(pl.col("s").str.json_decode(pl.Int64)))
    expected = pl.DataFrame({"s": [1, None] * 4})
    assert_frame_equal(q.collect(engine=engine), expected)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_when_then_fallible_arm_in_group_keeps_shape(engine: EngineType) -> None:
    lf = pl.LazyFrame({"g": [1, 1], "x": [1, 2], "s": ["3", "4"]})
    expr = pl.when(pl.col("x").sum() > 0).then(7).otherwise(pl.col("s").cast(pl.Int64))
    out = lf.group_by("g").agg(expr.sum()).collect(engine=engine)
    assert out.rows() == [(1, 14)]

    lf = pl.LazyFrame({"m": [], "s": []}, schema={"m": pl.Boolean, "s": pl.String})
    expr = pl.when("m").then(pl.col("s").cast(pl.Int64)).otherwise(pl.int_range(0, 3))
    with pytest.raises(ShapeError):
        lf.select(expr).collect(engine=engine)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_when_then_struct_field_strict_cast_in_group(engine: EngineType) -> None:
    lf = pl.LazyFrame({"x": [1.0, -1.0]})

    def make_expr(strict: bool) -> pl.Expr:
        return (
            pl.struct(a=pl.col("x"))
            .struct.with_fields(
                r=pl.when(pl.col("x") > 0)
                .then(pl.field("a").cast(pl.Int64, strict=strict))
                .otherwise(None)
            )
            .struct.field("r")
        )

    assert_frame_equal(
        lf.group_by("x").agg(make_expr(True)).collect(engine=engine).sort("x"),
        lf.group_by("x").agg(make_expr(False)).collect(engine=engine).sort("x"),
    )
    assert_frame_equal(
        lf.select(make_expr(True).over("x")).collect(engine=engine),
        lf.select(make_expr(False).over("x")).collect(engine=engine),
    )


def test_when_then_binary_offset_aggregated_lists() -> None:
    df = pl.DataFrame(
        {"g": [1, 1, 2, 2], "a": [1, 2, 3, 4], "m": [True, False, True, False]}
    )
    enc = pl.col("a")._row_encode()
    bin = enc.cast(pl.Binary)
    m = pl.col("m").head(2)

    out = df.group_by("g", maintain_order=True).agg(
        pl.when(m).then(enc.head(2)).otherwise(enc.tail(2)).cast(pl.Binary)
    )
    expected = df.group_by("g", maintain_order=True).agg(
        pl.when(m).then(bin.head(2)).otherwise(bin.tail(2))
    )
    assert_frame_equal(out, expected)
