from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl
from polars.exceptions import (
    StructFieldNotFoundError,
)
from polars.testing import assert_frame_equal, assert_series_equal

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from polars._typing import EngineType


def test_list_eval_dtype_inference() -> None:
    grades = pl.DataFrame(
        {
            "student": ["bas", "laura", "tim", "jenny"],
            "arithmetic": [10, 5, 6, 8],
            "biology": [4, 6, 2, 7],
            "geography": [8, 4, 9, 7],
        }
    )

    rank_pct = pl.col("").rank(descending=True) / pl.col("").count().cast(pl.UInt16)

    # the .list.first() would fail if .list.eval did not correctly infer the output type
    assert grades.with_columns(
        pl.concat_list(pl.all().exclude("student")).alias("all_grades")
    ).select(
        pl.col("all_grades")
        .list.eval(rank_pct, parallel=True)
        .alias("grades_rank")
        .list.first()
    ).to_series().to_list() == [
        0.3333333333333333,
        0.6666666666666666,
        0.6666666666666666,
        0.3333333333333333,
    ]


def test_list_eval_categorical() -> None:
    df = pl.DataFrame({"test": [["a", None]]}, schema={"test": pl.List(pl.Categorical)})
    df = df.select(
        pl.col("test").list.eval(pl.element().filter(pl.element().is_not_null()))
    )
    assert_series_equal(
        df.get_column("test"), pl.Series("test", [["a"]], dtype=pl.List(pl.Categorical))
    )


def test_list_eval_cast_categorical() -> None:
    df = pl.DataFrame({"test": [["a", None], ["c"], [], ["a", "b", "c"]]})
    expected = pl.DataFrame(
        {"test": [["a", None], ["c"], [], ["a", "b", "c"]]},
        schema={"test": pl.List(pl.Categorical)},
    )
    result = df.select(pl.col("test").list.eval(pl.element().cast(pl.Categorical)))
    assert_frame_equal(result, expected)


def test_list_eval_type_coercion() -> None:
    last_non_null_value = pl.element().fill_null(3).last()
    df = pl.DataFrame({"array_cols": [[1, None]]})

    assert df.select(
        pl.col("array_cols")
        .list.eval(last_non_null_value, parallel=False)
        .alias("col_last")
    ).to_dict(as_series=False) == {"col_last": [[3]]}


def test_list_eval_all_null() -> None:
    df = pl.DataFrame({"foo": [1, 2, 3], "bar": [None, None, None]}).with_columns(
        pl.col("bar").cast(pl.List(pl.String))
    )

    assert df.select(pl.col("bar").list.eval(pl.element())).to_dict(
        as_series=False
    ) == {"bar": [None, None, None]}


def test_empty_eval_dtype_5546() -> None:
    # https://github.com/pola-rs/polars/issues/5546
    df = pl.DataFrame([{"a": [{"name": 1}, {"name": 2}]}])

    dtype = df.dtypes[0]

    assert (
        df.limit(0).with_columns(
            pl.col("a")
            .list.eval(pl.element().filter(pl.element().struct.field("name") == 1))
            .alias("a_filtered")
        )
    ).dtypes == [dtype, dtype]


def test_list_eval_gather_every_13410() -> None:
    df = pl.DataFrame({"a": [[1, 2, 3], [4, 5, 6]]})
    out = df.with_columns(result=pl.col("a").list.eval(pl.element().gather_every(2)))
    expected = pl.DataFrame({"a": [[1, 2, 3], [4, 5, 6]], "result": [[1, 3], [4, 6]]})
    assert_frame_equal(out, expected)


def test_list_eval_err_raise_15653() -> None:
    df = pl.DataFrame({"foo": [[]]})
    with pytest.raises(StructFieldNotFoundError):
        df.with_columns(bar=pl.col("foo").list.eval(pl.element().struct.field("baz")))


def test_list_eval_type_cast_11188() -> None:
    df = pl.DataFrame(
        [
            {"a": None},
        ],
        schema={"a": pl.List(pl.Int64)},
    )
    assert df.select(
        pl.col("a").list.eval(pl.element().cast(pl.String)).alias("a_str")
    ).schema == {"a_str": pl.List(pl.String)}


@pytest.mark.parametrize(
    "data",
    [
        {"a": [["0"], ["1"]]},
        {"a": [["0", "1"], ["2", "3"]]},
        {"a": [["0", "1"]]},
        {"a": [["0"]]},
    ],
)
@pytest.mark.parametrize(
    "expr",
    [
        pl.lit(""),
        pl.format("test: {}", pl.element()),
    ],
)
def test_list_eval_list_output_18510(data: dict[str, Any], expr: pl.Expr) -> None:
    df = pl.DataFrame(data)
    result = df.select(pl.col("a").list.eval(expr))
    assert result.to_series().dtype == pl.List(pl.String)


def test_list_eval_when_then_23089() -> None:
    assert_series_equal(
        pl.Series([[1, 2]]).list.eval(pl.when(pl.int_range(pl.len()) > 0).then(42)),
        pl.Series([[None, 42]]),
        check_dtypes=False,
    )


def test_list_eval_selectors_23187() -> None:
    df = pl.DataFrame({"x": [[{"id": "foo"}]]})
    assert_frame_equal(
        df.with_columns(pl.col("x").list.eval(pl.element().struct[0])),
        pl.DataFrame({"x": [["foo"]]}),
    )


def test_list_eval_in_filter_23300() -> None:
    df = pl.DataFrame({"a": [[{"r": "n"}], [{"r": "ab"}]]})
    assert (
        df.filter(
            pl.col("a").list.eval(pl.element().struct.field("r") == "n").list.any()
        ).height
        == 1
    )


@pytest.mark.parametrize(
    "ldf",
    [
        pl.LazyFrame(
            {"a": [[1, 2, 3], [6, 4, 5], [7, 9, 8]], "id": [1, 1, 2]},
        ),
        pl.LazyFrame(
            {"a": [[{"b": 5}, {"b": 6}], [{"c": 7}]], "id": [1, 2]},
        ),
        pl.LazyFrame(
            {"a": [[]], "id": [1]},
        ),
        pl.LazyFrame(
            {"a": [[{}]], "id": [1]},
        ),
    ],
)
@pytest.mark.parametrize(
    "expr",
    [
        pl.lit(""),
        pl.element(),
        pl.element().is_not_null(),
        pl.element().first(),
        pl.element().sum(),
        pl.element().min(),
        pl.element().rank(),
        pl.element().get(0),
        pl.element().gather([0]),
    ],
)
def test_list_eval_in_group_by_schema(ldf: pl.LazyFrame, expr: pl.Expr) -> None:
    q_select = ldf.select(x=pl.col("a").list.eval(expr))
    q_group_by = ldf.group_by("id").agg(x=pl.col("a").list.eval(expr))
    q_over = ldf.select(x=pl.col("a").list.eval(expr).over("id"))

    # skip index 0 on the empty list
    skip = ("get" in str(expr) or "gather" in str(expr)) and ldf.select(
        pl.col("a").first().list.len()
    ).collect().to_series()[0] == 0

    # skip sum on struct types
    dtype = ldf.collect_schema()["a"]
    assert isinstance(dtype, pl.List)
    skip = skip or ("sum" in str(expr) and isinstance(dtype.inner, pl.Struct))

    for q in [q_select, q_group_by, q_over]:
        if not skip:
            assert q.collect_schema() == q.collect().schema


def test_list_eval_in_group_by_value() -> None:
    ldf = pl.LazyFrame(
        {"a": [[1, 2, 3], [6, 4, 5], [7, 9, 8]], "id": [1, 1, 2]},
    )

    expr = pl.element().first()

    # select
    q = ldf.select(x=pl.col("a").list.eval(expr))
    expected = pl.Series("x", [[1], [6], [7]])
    assert_series_equal(q.collect().to_series(), expected)

    # group_by
    q = ldf.group_by("id").agg(x=pl.col("a").list.eval(expr)).select("x")
    expected = pl.Series("x", [[[1], [6]], [[7]]])
    assert_series_equal(q.collect().to_series().sort(), expected.sort())

    # over
    q = ldf.select(x=pl.col("a").list.eval(expr).over("id"))
    expected = pl.Series("x", [[1], [6], [7]])
    assert_series_equal(q.collect().to_series().sort(), expected.sort())


def test_list_eval_struct_in_group_by_23846() -> None:
    dict = {"b": 5}
    ldf = pl.LazyFrame(
        {"a": [[dict, dict], [dict]], "id": [1, 2]},
    )

    expr = pl.element().struct.field("b")

    # select
    q = ldf.select(x=pl.col("a").list.eval(expr))
    expected = pl.Series("x", [[5, 5], [5]])
    assert_series_equal(q.collect().to_series(), expected)
    assert q.collect_schema() == q.collect().schema

    # group_by
    q = ldf.group_by("id").agg(x=pl.col("a").list.eval(expr)).select("x")
    expected = pl.Series("x", [[[5, 5]], [[5]]])
    assert_series_equal(q.collect().to_series().sort(), expected.sort())
    assert q.collect_schema() == q.collect().schema

    # over
    q = ldf.select(x=pl.col("a").list.eval(expr).over("id"))
    expected = pl.Series("x", [[5, 5], [5]])
    assert_series_equal(q.collect().to_series().sort(), expected.sort())
    assert q.collect_schema() == q.collect().schema


@pytest.mark.parametrize("filter_flag", [True, False])
@pytest.mark.parametrize(
    "col",
    [
        [],
        [1, 2, 3],
        [[1, 2], [3]],
    ],
)
def test_cumulative_eval_on_empty_list_schema_24635(
    col: list[Any], filter_flag: bool
) -> None:
    df = pl.DataFrame({"n": col})

    # over
    q = (
        df.lazy()
        # Force empty with a filter that removes everything
        .filter(pl.lit(filter_flag))
        .select(pl.col("n").cumulative_eval(pl.element().last()).over(1))
    )
    expected = df.head(df.height if filter_flag else 0)
    assert_frame_equal(q.collect(), expected)
    assert q.collect_schema() == q.collect().schema

    # group_by
    q = (
        df.lazy()
        # Force empty with a filter that removes everything
        .filter(pl.lit(filter_flag))
        .group_by([1])
        .agg(pl.col("n").cumulative_eval(pl.element().last()))
    )
    assert q.collect_schema() == q.collect().schema


def set_validity(s: pl.Series, validity: list[bool]) -> pl.Series:
    return s.zip_with(pl.Series(validity), pl.Series([None], dtype=s.dtype))


@pytest.mark.parametrize(
    "sum_expr",
    [pl.element().sum(), pl.element().unique().sum(), pl.element().fill_null(1).sum()],
)
def test_list_agg_sum(sum_expr: pl.Expr) -> None:
    assert_series_equal(
        pl.Series("a", [], pl.List(pl.Int64)).list.agg(sum_expr),
        pl.Series("a", [], pl.Int64),
    )

    assert_series_equal(
        pl.Series("a", [[0, 1, 2], [1, 3, 5]]).list.agg(sum_expr),
        pl.Series("a", [3, 9]),
    )

    assert_series_equal(
        pl.Series("a", [[], []], pl.List(pl.Int64)).list.agg(sum_expr),
        pl.Series("a", [0, 0]),
    )

    assert_series_equal(
        pl.Series("a", [None, [1, 3, 5]]).list.agg(sum_expr),
        pl.Series("a", [None, 9]),
    )

    assert_series_equal(
        set_validity(
            pl.Series("a", [[1, 2, 3], [3], [1, 3, 5]]), [True, False, True]
        ).list.agg(sum_expr),
        pl.Series("a", [6, None, 9]),
    )


@pytest.mark.parametrize(
    ("expr", "is_scalar"),
    [
        (pl.Expr.null_count, True),
        (lambda e: e.rank().null_count(), True),
        (pl.Expr.rank, False),
        (lambda e: e + pl.lit(1), False),
        (lambda e: e.filter(e != 0), False),
        (pl.Expr.drop_nulls, False),
        (pl.Expr.n_unique, True),
    ],
)
def test_list_agg_parametric(
    expr: Callable[[pl.Expr], pl.Expr], is_scalar: bool
) -> None:
    def test_case(s: pl.Series) -> None:
        out = s.list.agg(expr(pl.element()))

        for i, v in enumerate(s):
            if v is None:
                assert out[i] is None
                continue

            assert isinstance(v, pl.Series)

            v = v.to_frame().select(expr(pl.col(""))).to_series()

            if not is_scalar:
                v = v.implode()

            assert_series_equal(out.rename("").slice(i, 1), v)

    test_case(pl.Series("a", [], pl.List(pl.Int64)))
    test_case(pl.Series("a", [[]], pl.List(pl.Int64)))
    test_case(pl.Series("a", [[], [0]]))
    test_case(pl.Series("a", [[], [0], None]))
    test_case(pl.Series("a", [None, [0], None]))
    test_case(pl.Series("a", [[1, 2, 3], [4, 5]]))


def test_list_eval_matching_slice_lengths() -> None:
    df = pl.DataFrame({"a": [[1, 2], [3, 4]]})
    out = df.select(
        pl.col.a.list.eval(
            (pl.element().slice(0, 1) * (pl.element().slice(1, 1))).sum()
        )
    )
    expected = pl.DataFrame({"a": [[2], [12]]})
    assert_frame_equal(out, expected)


def test_unique_in_list_agg() -> None:
    df = pl.DataFrame({"a": [[1, 2, 3]]}).select(
        uniq=pl.col.a.list.agg(pl.element().first().unique()),
        drop_nulls=pl.col.a.list.agg(pl.element().first().drop_nulls()),
    )

    assert_frame_equal(
        df,
        pl.DataFrame({"uniq": [[1]], "drop_nulls": [[1]]}),
    )


@pytest.mark.parametrize(
    ("df"),
    [
        pl.DataFrame({"a": [[1, 2, 3], [4], [5]]}),
        pl.DataFrame({"a": [[1, 2, 3], None, [5]]}),
        pl.DataFrame({"a": [[1, 2, 3], [None], [5]]}),
        pl.DataFrame({"a": [[1, 2, 3], [], [5]]}),
        pl.DataFrame({"a": [[None, None, 3], [4], [5]]}),
    ],
)
@pytest.mark.parametrize("expr", [pl.element(), 2 * pl.element() - pl.element()])
def test_list_eval_parametric_element(df: pl.DataFrame, expr: pl.Expr) -> None:
    out = df.select(pl.col.a.list.eval(expr))
    assert_frame_equal(out, df)

    out = df.select(pl.col.a.list.eval(expr).over(42))
    assert_frame_equal(out, df)


@pytest.mark.parametrize(
    ("df"),
    [
        pl.DataFrame({"a": [[1, 2, 3], [1], [1]]}),
        pl.DataFrame({"a": [[1, 2, 3], None, [1]]}),
        pl.DataFrame({"a": [[1, 2, 3], [None], [1]]}),
        pl.DataFrame({"a": [[1, 2, 3], [], [1]]}),
        pl.DataFrame({"a": [[None, None, 1], [1], [1]]}),
    ],
)
@pytest.mark.parametrize("expr", [pl.element().rank()])
def test_list_eval_parametric_rank(df: pl.DataFrame, expr: pl.Expr) -> None:
    out = df.select(pl.col.a.list.eval(expr))
    expected = df.cast(pl.List(pl.Float64))
    assert_frame_equal(out, expected)

    out = df.select(pl.col.a.list.eval(expr).over(42))
    assert_frame_equal(out, expected)


@pytest.mark.parametrize(
    ("df", "expected"),
    [
        (
            pl.DataFrame({"a": [[1, 2, 3], [1], [1]]}),
            pl.DataFrame({"a": [[1], [1], [1]]}),
        ),
        (
            pl.DataFrame({"a": [[1, 2, 3], None, [1]]}),
            pl.DataFrame({"a": [[1], None, [1]]}),
        ),
        (
            pl.DataFrame({"a": [[1, 2, 3], [None], [1]]}),
            pl.DataFrame({"a": [[1], [None], [1]]}),
        ),
        (
            pl.DataFrame({"a": [[1, 2, 3], [], [1]]}),
            pl.DataFrame({"a": [[1], [None], [1]]}),
        ),
        (
            pl.DataFrame({"a": [[None, None, 1], [1], [1]]}),
            pl.DataFrame({"a": [[None], [1], [1]]}),
        ),
    ],
)
@pytest.mark.parametrize(
    "expr",
    [
        pl.element().first(),
        pl.element().get(0, null_on_oob=True),
        pl.element().reverse().last(),
    ],
)
def test_list_eval_parametric_first_scalar(
    df: pl.DataFrame, expected: pl.DataFrame, expr: pl.Expr
) -> None:
    out = df.select(pl.col.a.list.eval(expr))
    assert_frame_equal(out, expected)

    out = df.select(pl.col.a.list.eval(expr).over(42))
    assert_frame_equal(out, expected)


@pytest.mark.parametrize(
    ("df", "expected"),
    [
        (
            pl.DataFrame({"a": [[1, 2, 3], [1], [1]]}),
            pl.DataFrame({"a": [[1], [1], [1]]}),
        ),
        (
            pl.DataFrame({"a": [[1, 2, 3], None, [1]]}),
            pl.DataFrame({"a": [[1], None, [1]]}),
        ),
        (
            pl.DataFrame({"a": [[1, 2, 3], [None], [1]]}),
            pl.DataFrame({"a": [[1], [None], [1]]}),
        ),
        (
            pl.DataFrame({"a": [[1, 2, 3], [], [1]]}),
            pl.DataFrame({"a": [[1], [], [1]]}),
        ),
        (
            pl.DataFrame({"a": [[None, None, 1], [1], [1]]}),
            pl.DataFrame({"a": [[None], [1], [1]]}),
        ),
    ],
)
@pytest.mark.parametrize(
    "expr", [pl.element().head(1), pl.element().reverse().slice(-1)]
)
def test_list_eval_parametric_first_slice(
    df: pl.DataFrame, expected: pl.DataFrame, expr: pl.Expr
) -> None:
    out = df.select(pl.col.a.list.eval(expr))
    assert_frame_equal(out, expected)

    out = df.select(pl.col.a.list.eval(expr).over(42))
    assert_frame_equal(out, expected)


def test_list_eval_ternary() -> None:
    df = pl.DataFrame({"a": [[1, 2, 3], [4], [5]]})
    expr = pl.col.a.list.eval(
        pl.when(pl.element() % 2 == 0)
        .then(pl.element() // 2)
        .otherwise(pl.element() + pl.element() + pl.element() + 1)
    )
    expected = pl.DataFrame({"a": [[4, 1, 10], [2], [16]]})
    q = df.lazy().select(expr)
    assert_frame_equal(q.collect(), expected)

    q = df.lazy().select(expr.over([1]))
    assert_frame_equal(q.collect(), expected)

    q = df.lazy().select(expr.filter(pl.lit(True)).over([1]))
    assert_frame_equal(q.collect(), expected)

    expected = pl.DataFrame({"a": [[2, 4, 5], [1], [8]]})
    q = df.lazy().select(expr).lazy().select(expr)
    assert_frame_equal(q.collect(), expected)


@pytest.mark.parametrize(
    "series_a",
    [
        pl.Series("a", [[1, 2, 3], [4, 5], [6]]),
        pl.Series("a", [[1, 2, 3], None, [6]]),
    ],
)
@pytest.mark.parametrize("keys", [pl.col.g, pl.lit(42)])
@pytest.mark.parametrize("predicate", [pl.col.b, pl.lit(True)])
@pytest.mark.parametrize("maintain_order", [True, False])
def test_list_eval_after_filter_in_agg_25361(
    series_a: pl.Series, keys: pl.Expr, predicate: pl.Expr, maintain_order: bool
) -> None:
    df = pl.DataFrame({"a": series_a, "b": [True, True, True], "g": [10, 10, 10]})

    # group_by
    expected = df.select(pl.col.a.implode())
    q = (
        df.lazy()
        .group_by(keys, maintain_order=maintain_order)
        .agg(pl.col.a.filter(predicate).list.eval(pl.element()))
        .select(pl.col.a)
    )
    out = q.collect()
    assert_frame_equal(out, expected, check_row_order=maintain_order)
    assert out.item().len() == df.height

    # over
    q = df.lazy().select(pl.col.a.filter(predicate).list.eval(pl.element()).over(keys))
    assert_frame_equal(q.collect(), df.select(pl.col.a))
    assert q.collect().height == df.height


@pytest.mark.parametrize(
    "series_a",
    [
        [[1, 2, 3], [4, 5], [6]],
        [[1, 2, 3], None, [6]],
        [None, None, None],
    ],
)
def test_list_eval_after_arange_in_agg_25361(series_a: list[list[int]]) -> None:
    df = pl.DataFrame({"a": series_a})
    inner = pl.list(pl.arange(pl.len()))
    expected = df.select(inner)
    q = df.lazy().select(inner.list.eval(pl.element()).over([True]))
    assert_frame_equal(q.collect(), expected)


@pytest.mark.parametrize(
    "series_a",
    [
        pl.Series("a", [[1, 2, 3], [4, 5], [6]]),
        pl.Series("a", [[1, 2, 3], None, [6]]),
    ],
)
@pytest.mark.parametrize("keys", [pl.col.g, pl.lit(42)])
@pytest.mark.parametrize("predicate", [pl.col.b, pl.lit(True)])
def test_list_agg_after_filter_in_agg_25361(
    series_a: pl.Series, keys: pl.Expr, predicate: pl.Expr
) -> None:
    df = pl.DataFrame({"a": series_a, "b": [True, True, True], "g": [10, 10, 10]})
    q = df.lazy().select(
        pl.col.a.filter(pl.lit(True)).list.agg(pl.element().sum()).over([True])
    )
    out = q.collect()
    expected = (
        df.lazy().select(pl.col.a.list.agg(pl.element().sum()).over([True])).collect()
    )
    assert_frame_equal(out, expected)
    assert out.select(pl.col.a.count()).item() == df.select(pl.col.a.count()).item()


def test_array_eval_after_slice() -> None:
    df = pl.DataFrame({"array": [[0], [1]]}, schema={"array": pl.Array(pl.Int64, 1)})
    df = pl.concat([df, df.slice(1)], rechunk=False)

    assert_frame_equal(
        df.select(pl.col("array").arr.eval(pl.element().first(), as_list=True)),
        pl.DataFrame({"array": [[0], [1], [1]]}),
    )


def test_list_eval_after_slice() -> None:
    df = pl.DataFrame({"list": [[1], range(1, 10), range(1, 10)]})
    df_concat = pl.concat([df, df.slice(1)])
    grouped_result = df_concat.select_seq(
        has_no_duplicates=(
            ~pl.col("list").list.eval(pl.element().is_duplicated()).list.any()
        )
    )
    assert all(grouped_result.to_series().to_list())

    df = pl.DataFrame({"list": [[0], [1]]})
    df = pl.concat([df, df.slice(1)], rechunk=False)

    assert_frame_equal(
        df.select(pl.col("list").list.eval(pl.element().first())),
        pl.DataFrame({"list": [[0], [1], [1]]}),
    )


def test_list_agg_after_slice() -> None:
    df = pl.DataFrame({"list": [[1], range(1, 10), range(1, 10)]})
    df_concat = pl.concat([df, df.slice(1)])
    grouped_result = df_concat.select_seq(
        has_no_duplicates=~pl.col("list").list.agg(pl.element().is_duplicated().any())
    )
    assert all(grouped_result.to_series().to_list())


def test_list_eval_categorical_min_max_25906() -> None:
    s = pl.Series(
        "a",
        [["c", "a", "b"], ["z", None, "m"], [None, None]],
        dtype=pl.List(pl.Categorical),
    )
    assert_series_equal(
        s.list.agg(pl.element().min()),
        pl.Series("a", ["a", "m", None], dtype=pl.Categorical),
    )
    assert_series_equal(
        s.list.agg(pl.element().max()),
        pl.Series("a", ["c", "z", None], dtype=pl.Categorical),
    )
    assert_series_equal(
        s.list.agg(pl.element().arg_min()),
        pl.Series("a", [1, 2, None], dtype=pl.get_index_type()),
    )
    assert_series_equal(
        s.list.agg(pl.element().arg_max()),
        pl.Series("a", [0, 0, None], dtype=pl.get_index_type()),
    )


def test_list_eval_groupby_sample_25796() -> None:
    df = pl.DataFrame({"g": [10, 10], "x": [[1, 1], [1, 1]]})
    out = df.group_by("g").agg(pl.col("x").sample(n=2).list.eval(pl.element()))
    expected = pl.DataFrame({"g": [10], "x": [[[1, 1], [1, 1]]]})
    assert_frame_equal(out, expected)


def test_list_eval_returns_scalar_groups_update_26850() -> None:
    s = pl.Series([[1, 2], [], [3]])

    assert_series_equal(
        s.list.eval(pl.element().first()),
        pl.Series([[1], [None], [3]]),
    )


def test_list_agg_nulls_panic_26237() -> None:
    df = pl.DataFrame({"a": [[1], None, [], None, []]})

    assert_frame_equal(
        df.with_columns(
            first=pl.col("a").list.agg(pl.element().first()),
            sum=pl.col("a").list.agg(pl.element().sum()),
        ),
        pl.DataFrame(
            {
                "a": [[1], None, [], None, []],
                "first": [1, None, None, None, None],
                "sum": [1, None, 0, None, 0],
            }
        ),
    )


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (
            pl.lit([1], dtype=pl.List(pl.Int64)).list.eval(pl.element() * 2),
            pl.Series([[2], [2]], dtype=pl.List(pl.Int64)),
        ),
        (
            pl.lit([3, 1, 2], dtype=pl.List(pl.Int64)).list.eval(pl.element().sort()),
            pl.Series([[1, 2, 3], [1, 2, 3]], dtype=pl.List(pl.Int64)),
        ),
        (
            pl.lit([3, 1, 2], dtype=pl.List(pl.Int64)).list.agg(pl.element().sum()),
            pl.Series([6, 6], dtype=pl.Int64),
        ),
        (
            pl.lit([1, 2], dtype=pl.Array(pl.Int64, 2)).arr.eval(pl.element() * 2),
            pl.Series([[2, 4], [2, 4]], dtype=pl.Array(pl.Int64, 2)),
        ),
        (
            pl.lit([1, 2], dtype=pl.Array(pl.Int64, 2)).arr.agg(pl.element().sum()),
            pl.Series([3, 3], dtype=pl.Int64),
        ),
    ],
)
def test_eval_on_literal_in_group_by_29554(expr: pl.Expr, expected: pl.Series) -> None:
    df = pl.DataFrame({"l": [[1, 2, 3, 4], [5, 6], None, [7]], "g": [1, 1, 2, 2]})

    out = df.group_by("g", maintain_order=True).agg(r=expr)
    assert_series_equal(out.get_column("r"), expected.alias("r"))

    out = df.select(r=expr.over("g"))
    expected_over = expected.gather([0, 0, 1, 1]).alias("r")
    assert_series_equal(out.get_column("r"), expected_over)


def test_list_agg_null_rows_30252() -> None:
    dtype = pl.Struct({"a": pl.Int64, "b": pl.Struct({"c": pl.Int64})})
    x = {"a": 1, "b": {"c": 2}}
    y = {"a": 3, "b": {"c": 4}}
    s = pl.Series(
        "s", [None, [x], None, None, [], [None], [y], None], dtype=pl.List(dtype)
    )
    expected = pl.Series("s", [None, x, None, None, None, None, y, None], dtype=dtype)
    item = s.to_frame().select(pl.col.s.list.item(allow_empty=True)).to_series()
    for out in [s.list.agg(pl.element().first()), item]:
        assert_series_equal(out, expected)
        # The null rows must also be null in the fields.
        c = out.struct.field("b").struct.field("c")
        assert c.to_list() == [None, 2, None, None, None, None, 4, None]

    # `list.item()` on a null row (#28932).
    assert_series_equal(s.gather([1, 2, 6]).list.item(), expected.gather([1, 2, 6]))

    out = s.list.agg(pl.struct(pl.element().struct.field("a").first()))
    a = [None, 1, None, None, None, None, 3, None]
    assert out.struct.field("a").to_list() == a
    assert_series_equal(out.is_null(), s.is_null())

    s = pl.Series("s", [None, [None], None], dtype=pl.List(pl.Null))
    assert_series_equal(
        s.list.agg(pl.element().first()), pl.Series("s", [None, None, None])
    )


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_list_eval_columns(engine: EngineType) -> None:
    lf = pl.LazyFrame(
        {
            "l": [[1, 2], [3], [], None],
            "x": [10, 20, 30, 40],
            "n": [1, 0, 1, 1],
        }
    )
    # A column is the value of the row, as a literal would be.
    out = lf.select(
        add=pl.col("l").list.eval(pl.element() + pl.col("x")),
        filter=pl.col("l").list.eval(pl.element().filter(pl.element() > pl.col("n"))),
        append=pl.col("l").list.eval(pl.element().append(pl.col("x"))),
        sum=pl.col("l").list.eval(pl.col("x").sum()),
        when=pl.col("l").list.eval(
            pl.when(pl.element() > 1).then(pl.element() + pl.col("x")).otherwise(0)
        ),
        agg=pl.col("l").list.agg(pl.element().sum() + pl.col("x")),
        agg_col=pl.col("l").list.agg(pl.col("x")),
        head=pl.col("l").list.eval(pl.element().head(pl.col("n"))),
        shift=pl.col("l").list.eval(pl.element().shift(pl.col("n"))),
        lit=pl.lit([1, 2]).list.eval(pl.element() * pl.col("x")),
    ).collect(engine=engine)
    expected = pl.DataFrame(
        {
            "add": [[11, 12], [23], [], None],
            "filter": [[2], [3], [], None],
            "append": [[1, 2, 10], [3, 20], [30], None],
            "sum": [[10], [20], [30], None],
            "when": [[0, 12], [23], [], None],
            "agg": [13, 23, 30, None],
            "agg_col": [10, 20, 30, None],
            "head": [[1], [], [], None],
            "shift": [[None, 1], [3], [], None],
            "lit": [[10, 20], [20, 40], [30, 60], [40, 80]],
        }
    )
    assert_frame_equal(out, expected)

    # A window inside the evaluation.
    lf = pl.LazyFrame({"l": [[1, 1, 2], [0]], "x": [10, 20]})
    out = lf.select(
        over=pl.col("l").list.eval(
            (pl.element() * pl.col("x")).sum().over(pl.element())
        ),
        over_col=pl.col("l").list.eval(pl.col("x").over(pl.element())),
    ).collect(engine=engine)
    assert out.to_dict(as_series=False) == {
        "over": [[20, 20, 20], [0]],
        "over_col": [[10, 10, 10], [20]],
    }

    # Null rows don't run fallible expressions on their columns.
    lf = pl.LazyFrame({"l": [[1, 2], [3, 4]], "x": ["10", "bad"]}).with_columns(
        pl.when(pl.col("x") == "10").then("l")
    )
    out = lf.select(
        pl.col("l").list.eval(pl.element() + pl.col("x").cast(pl.Int64))
    ).collect(engine=engine)
    assert out["l"].to_list() == [[11, 12], None]

    lf = pl.LazyFrame({"l": [[1], [0]], "keep": [True, False]}).with_columns(
        pl.when("keep").then("l"), x=pl.lit("x1")
    )
    out = lf.select(
        pl.col("l").list.eval(pl.col("x").str.slice(pl.element()).cast(pl.Int64))
    ).collect(engine=engine)
    assert out["l"].to_list() == [[1], None]

    # Inferring the date format does not read across rows.
    lf = pl.LazyFrame({"l": [[0], [0]], "x": ["2024-01-02", "13/04/2024"]})
    out = lf.select(
        pl.col("l").list.eval(pl.col("x").str.to_date(strict=False))
    ).collect(engine=engine)
    assert out["l"].to_list() == [[date(2024, 1, 2)], [date(2024, 4, 13)]]

    # Nested, where the column is the value of the outer row.
    lf = pl.LazyFrame({"n": [[[1, 2], [3]], [[4]]], "x": [10, 100]})
    out = lf.select(
        a=pl.col("n").list.eval(pl.element().list.eval(pl.element() + pl.col("x"))),
        b=pl.col("n").list.eval(
            pl.element().list.agg(pl.element().sum() * pl.col("x"))
        ),
    ).collect(engine=engine)
    assert out.to_dict(as_series=False) == {
        "a": [[[11, 12], [13]], [[104]]],
        "b": [[30, 30], [400]],
    }

    # A nested `eval` on a value per list is a value per list.
    lf = pl.LazyFrame({"l": [[1, 2], []], "x": [10, 20]})
    q = lf.select(
        a=pl.col("l").list.agg(pl.lit([0]).list.agg(pl.col("x"))),
        b=pl.col("l").list.eval(pl.col("l").list.eval(pl.element() + pl.col("x"))),
    )
    assert q.collect_schema() == {"a": pl.Int64, "b": pl.List(pl.List(pl.Int64))}
    assert q.collect(engine=engine).to_dict(as_series=False) == {
        "a": [10, 20],
        "b": [[[11, 12]], [[]]],
    }

    # A value per list read in a nested `eval` on the rows of each list.
    lf = pl.LazyFrame({"n": [[[1], [2]]], "x": [10]})
    out = lf.select(
        pl.col("n").list.eval(
            pl.element().reverse().list.eval(pl.element() + pl.col("x"))
        )
    ).collect(engine=engine)
    assert out["n"].to_list() == [[[12], [11]]]

    # A value per list read in a nested `eval` inside a rolling window.
    lf = pl.LazyFrame({"l": [[[1], [2], [3]], [[4]]], "x": [10, 20]})
    out = lf.select(
        pl.col("l").list.eval(
            pl.element()
            .list.agg(pl.col("x") + pl.element().first())
            .sum()
            .rolling(pl.element().list.first(), period="2i")
        )
    ).collect(engine=engine)
    assert out["l"].to_list() == [[11, 23, 25], [24]]

    # Reductions on the value of an empty list or a null value.
    lf = pl.LazyFrame({"l": [[], [1, 2]], "x": [10, 20], "b": [None, True]})
    out = lf.select(
        unique=pl.col("l").list.agg(pl.col("x").unique()),
        drop_nulls=pl.col("l").list.agg(pl.col("x").drop_nulls()),
        is_empty=pl.col("l").list.agg(pl.col("x").is_empty()),
        all=pl.col("l").list.agg(pl.col("b").all()),
    ).collect(engine=engine)
    assert out.to_dict(as_series=False) == {
        "unique": [[10], [20]],
        "drop_nulls": [[10], [20]],
        "is_empty": [False, False],
        "all": [True, True],
    }

    with pytest.raises(pl.exceptions.InvalidOperationError, match="index column"):
        lf.select(
            pl.col("l").list.eval(pl.element().sum().rolling(pl.col("x"), period="1i"))
        ).collect(engine=engine)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_list_eval_columns_optimizations(engine: EngineType) -> None:
    # Predicate pushdown renames the columns read in the evaluation.
    lf = pl.LazyFrame({"l": [[1, 2], [3]], "x": [1, 3], "y": [99, 0]})
    out = (
        lf.select("l", pl.col("x").alias("y"), pl.col("y").alias("z"))
        .filter(pl.col("l").list.eval(pl.element() > pl.col("y")).list.any())
        .collect(engine=engine)
    )
    assert out["y"].to_list() == [1]

    # Slice pushdown slices the columns together with the list.
    lf = pl.LazyFrame({"l": [[1], [2], [3], [4]], "x": [10, 20, 30, 40]})
    out = lf.select(
        a=pl.col("l").list.eval(pl.element() + pl.col("x")).slice(1, 2),
        b=pl.col("x").head(2),
    ).collect(engine=engine)
    assert out["a"].to_list() == [[22], [33]]

    # A literal list that reads a column has the height of the frame.
    lf = pl.LazyFrame({"x": [30, 10, 20]})
    out = lf.sort(pl.lit([0]).list.agg(pl.col("x").first())).collect(engine=engine)
    assert out["x"].to_list() == [10, 20, 30]


def test_list_eval_columns_io_plugin_predicate() -> None:
    from polars.io.plugins import register_io_source

    df = pl.DataFrame({"l": [[1], [2]], "x": [1, 2]})

    def read(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        n_rows: int | None,
        batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        out = df if predicate is None else df.filter(predicate)
        yield out.select(with_columns or df.columns)

    # The predicate passed to the source keeps the name the evaluation reads.
    out = (
        register_io_source(read, schema=df.schema)
        .rename({"x": "y"})
        .filter(
            pl.col("l").list.eval(pl.struct("y")).list.first().struct.field("y") > 1
        )
        .collect()
    )
    assert out.to_dicts() == [{"l": [2], "y": 2}]


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_list_eval_columns_sum_in_when(engine: EngineType) -> None:
    df = pl.DataFrame({"a": [[1, 2], [3], None], "keep": [True, False, True]})
    column = pl.col("a")
    for arm in (column.list.sum(), column.list.agg(pl.element().sum())):
        expr = pl.when("keep").then(arm).otherwise(0)
        q = df.lazy().select(
            agg=column.list.agg(expr),
            eval=column.list.eval(expr),
            window=column.list.eval(expr.over(pl.element())),
            rolling=column.list.eval(
                expr.rolling(pl.element(), period="1i", closed="left")
            ),
        )
        assert q.collect(engine=engine).rows() == [
            (3, [3], [3, 3], [0, 3]),
            (0, [0], [0], [0]),
            (None, None, None, None),
        ]


def test_list_eval_columns_length_mismatch() -> None:
    df = pl.DataFrame({"l": [[1], [2]], "x": [10, 20]})
    with pytest.raises(pl.exceptions.ShapeError):
        df.select(pl.col("l").append(pl.col("l")).list.eval(pl.element() + pl.col("x")))


def test_list_eval_columns_group_by() -> None:
    df = pl.DataFrame({"g": [1, 1, 2], "l": [[1, 2], [3], None], "x": [10, 20, 30]})
    out = df.group_by("g", maintain_order=True).agg(
        pl.col("l").list.eval(pl.element() + pl.col("x"))
    )
    assert out["l"].to_list() == [[[11, 12], [23]], [None]]

    with pytest.raises(pl.exceptions.InvalidOperationError, match="reads columns"):
        df.group_by("g").agg(pl.col("l").first().list.eval(pl.element() + pl.col("x")))

    # The rows of each group line up with the columns in group order.
    out = df.group_by("g", maintain_order=True).agg(
        rev=pl.col("l").reverse().list.eval(pl.element() + pl.col("x")),
        first=pl.col("l").list.eval(pl.element() + pl.col("x")).first(),
        last=pl.col("l").list.eval(pl.element() + pl.col("x")).last(),
    )
    assert out.to_dict(as_series=False) == {
        "g": [1, 2],
        "rev": [[[13], [21, 22]], [None]],
        "first": [[11, 12], None],
        "last": [[23], None],
    }

    # A literal input reading columns has no value in an empty window.
    lf = pl.LazyFrame({"i": [0], "x": [10]})
    q = lf.rolling("i", period="1i", offset="0i").agg(
        xs=pl.lit([1]).list.agg(pl.col("x"))
    )
    assert q.collect(engine="in-memory")["xs"].to_list() == [[]]
    assert q.collect(engine="streaming")["xs"].to_list() == [[]]

    # A literal input is the same for every row of the group.
    out = df.group_by("g", maintain_order=True).agg(
        lit=pl.lit([1, 2]).list.eval(pl.element() + pl.col("x")),
        lit_first=pl.lit([1, 2]).list.eval(pl.element() + pl.col("x")).first(),
    )
    assert out.to_dict(as_series=False) == {
        "g": [1, 2],
        "lit": [[[11, 12], [21, 22]], [[31, 32]]],
        "lit_first": [[11, 12], [31, 32]],
    }


def test_list_agg_unique_of_first() -> None:
    df = pl.DataFrame({"l": [[], [1, 2]]})
    out = df.select(pl.col("l").list.agg(pl.element().first().unique()))
    assert out["l"].to_list() == [[None], [1]]


def test_list_eval_after_with_columns_on_sliced_chunk_30881() -> None:
    # The second chunk is a slice whose values extend past its last offset.
    first = pl.DataFrame({"p": [["b"]]})
    other = pl.DataFrame({"p": [["a", ""], ["c"]]}).head(1)
    df = pl.concat([first, other], rechunk=False)
    df = df.with_columns(x=pl.col("p").list.eval(pl.element() == "a"))

    out = df.select(pl.col("p").list.eval(pl.element().filter(pl.element() != "")))
    assert out["p"].to_list() == [["b"], ["a"]]
