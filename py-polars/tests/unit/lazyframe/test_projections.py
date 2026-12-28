import io
import os
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

import polars as pl
from polars.exceptions import InvalidOperationError
from polars.testing import assert_frame_equal
from tests.conftest import PlMonkeyPatch


def test_projection_on_semi_join_4789() -> None:
    lfa = pl.DataFrame({"a": [1], "p": [1]}).lazy()

    lfb = pl.DataFrame({"seq": [1], "p": [1]}).lazy()

    ab = lfa.join(lfb, on="p", how="semi")

    intermediate_agg = (ab.group_by("a").agg([pl.col("a").alias("seq")])).select(
        ["a", "seq"]
    )

    q = ab.join(intermediate_agg, on="a")

    assert q.collect().to_dict(as_series=False) == {"a": [1], "p": [1], "seq": [[1]]}


def test_unpivot_projection_pd_block_4997() -> None:
    assert (
        pl.DataFrame({"col1": ["a"], "col2": ["b"]})
        .with_row_index()
        .lazy()
        .unpivot(index="index")
        .group_by("index")
        .agg(pl.col("variable").alias("result"))
        .collect()
    ).to_dict(as_series=False) == {"index": [0], "result": [["col1", "col2"]]}


def test_double_projection_pushdown() -> None:
    assert (
        "2/3 COLUMNS"
        in (
            pl.DataFrame({"c0": [], "c1": [], "c2": []})
            .lazy()
            .select(["c0", "c1", "c2"])
            .select(["c0", "c1"])
        ).explain()
    )


def test_group_by_projection_pushdown() -> None:
    assert (
        "2/3 COLUMNS"
        in (
            pl.DataFrame({"c0": [], "c1": [], "c2": []})
            .lazy()
            .group_by("c0")
            .agg(
                [
                    pl.col("c1").sum().alias("sum(c1)"),
                    pl.col("c2").mean().alias("mean(c2)"),
                ]
            )
            .select(["sum(c1)"])
        ).explain()
    )


def test_unnest_projection_pushdown() -> None:
    lf = pl.DataFrame({"x|y|z": [1, 2], "a|b|c": [2, 3]}).lazy()

    mlf = (
        lf.unpivot()
        .with_columns(pl.col("variable").str.split_exact("|", 2))
        .unnest("variable")
    )
    mlf = mlf.select(
        pl.col("field_1").cast(pl.Categorical).alias("row"),
        pl.col("field_2").cast(pl.Categorical).alias("col"),
        pl.col("value"),
    )

    out = (
        mlf.sort(
            [pl.col.row.cast(pl.String), pl.col.col.cast(pl.String)],
            maintain_order=True,
        )
        .collect()
        .to_dict(as_series=False)
    )
    assert out == {
        "row": ["b", "b", "y", "y"],
        "col": ["c", "c", "z", "z"],
        "value": [2, 3, 1, 2],
    }


def test_hconcat_projection_pushdown() -> None:
    lf1 = pl.LazyFrame({"a": [0, 1, 2], "b": [3, 4, 5]})
    lf2 = pl.LazyFrame({"c": [6, 7, 8], "d": [9, 10, 11]})
    query = pl.concat([lf1, lf2], how="horizontal").select(["a", "d"])

    explanation = query.explain()
    assert explanation.count("1/2 COLUMNS") == 2

    out = query.collect()
    expected = pl.DataFrame({"a": [0, 1, 2], "d": [9, 10, 11]})
    assert_frame_equal(out, expected)


def test_hconcat_projection_pushdown_length_maintained() -> None:
    # We can't eliminate the second input completely as this affects
    # the length of the result, even though no columns are used.
    lf1 = pl.LazyFrame({"a": [0, 1], "b": [2, 3]})
    lf2 = pl.LazyFrame({"c": [4, 5, 6, 7], "d": [8, 9, 10, 11]})
    query = pl.concat([lf1, lf2], how="horizontal_extend").select(["a"])

    explanation = query.explain()
    assert "1/2 COLUMNS" in explanation

    out = query.collect()
    expected = pl.DataFrame({"a": [0, 1, None, None]})
    assert_frame_equal(out, expected)


@pytest.mark.may_fail_cloud
def test_unnest_columns_available() -> None:
    df = pl.DataFrame(
        {
            "title": ["Avatar", "spectre", "King Kong"],
            "content_rating": ["PG-13"] * 3,
            "genres": [
                "Action|Adventure|Fantasy|Sci-Fi",
                "Action|Adventure|Thriller",
                "Action|Adventure|Drama|Romance",
            ],
        }
    ).lazy()

    q = df.with_columns(
        pl.col("genres")
        .str.split("|")
        .list.to_struct(["genre1", "genre2", "genre3", "genre4"])
    ).unnest("genres")

    out = q.collect()
    assert out.to_dict(as_series=False) == {
        "title": ["Avatar", "spectre", "King Kong"],
        "content_rating": ["PG-13", "PG-13", "PG-13"],
        "genre1": ["Action", "Action", "Action"],
        "genre2": ["Adventure", "Adventure", "Adventure"],
        "genre3": ["Fantasy", "Thriller", "Drama"],
        "genre4": ["Sci-Fi", None, "Romance"],
    }


def test_double_projection_union() -> None:
    lf1 = pl.DataFrame(
        {
            "a": [1, 2, 3, 4],
            "b": [2, 3, 4, 5],
            "c": [1, 1, 2, 2],
            "d": [1, 2, 2, 1],
        }
    ).lazy()

    lf2 = pl.DataFrame(
        {
            "a": [5, 6, 7, 8],
            "b": [6, 7, 8, 9],
            "c": [1, 2, 1, 3],
        }
    ).lazy()

    # in this query the group_by projects only 2 columns, that's one
    # less than the upstream projection so the union will fail if
    # the select node does not prune one column
    q = lf1.select(["a", "b", "c"])

    q = pl.concat([q, lf2])

    q = q.group_by("c", maintain_order=True).agg([pl.col("a")])
    assert q.collect().to_dict(as_series=False) == {
        "c": [1, 2, 3],
        "a": [[1, 2, 5, 7], [3, 4, 6], [8]],
    }


def test_asof_join_projection_() -> None:
    lf1 = (
        pl.DataFrame(
            {
                "m": np.linspace(0, 5, 7),
                "a": np.linspace(0, 5, 7),
                "b": np.linspace(0, 5, 7),
                "c": pl.Series(np.linspace(0, 5, 7)).cast(str),
                "d": np.linspace(0, 5, 7),
            }
        )
        .lazy()
        .set_sorted("b")
    )
    lf2 = (
        pl.DataFrame(
            {
                "group": [0, 2, 3, 0, 1, 2, 3],
                "val": [0.0, 2.5, 2.6, 2.7, 3.4, 4.0, 5.0],
                "c": ["x", "x", "x", "y", "y", "y", "y"],
            }
        )
        .with_columns(pl.col("val").alias("b"))
        .lazy()
        .set_sorted("b")
    )

    joined = lf1.join_asof(
        lf2,
        on="b",
        by=["c"],
        strategy="backward",
    )

    expressions = [
        "m",
        "a",
        "b",
        "c",
        "d",
        pl.lit(0, dtype=pl.Int64).alias("group"),
        pl.lit(0.1).alias("val"),
    ]
    dirty_lf1 = lf1.select(expressions)

    concatted = pl.concat([joined, dirty_lf1])
    assert_frame_equal(
        concatted.select(["b", "a"]).collect(),
        pl.DataFrame(
            {
                "b": [
                    0.0,
                    0.8333333333333334,
                    1.6666666666666667,
                    2.5,
                    3.3333333333333335,
                    4.166666666666667,
                    5.0,
                    0.0,
                    0.8333333333333334,
                    1.6666666666666667,
                    2.5,
                    3.3333333333333335,
                    4.166666666666667,
                    5.0,
                ],
                "a": [
                    0.0,
                    0.8333333333333334,
                    1.6666666666666667,
                    2.5,
                    3.3333333333333335,
                    4.166666666666667,
                    5.0,
                    0.0,
                    0.8333333333333334,
                    1.6666666666666667,
                    2.5,
                    3.3333333333333335,
                    4.166666666666667,
                    5.0,
                ],
            }
        ),
        check_row_order=False,
    )


def test_merge_sorted_projection_pd() -> None:
    lf = pl.LazyFrame(
        {
            "foo": [1, 2, 3, 4],
            "bar": ["patrick", "lukas", "onion", "afk"],
        }
    ).sort("foo")

    lf2 = pl.LazyFrame({"foo": [5, 6], "bar": ["nice", "false"]}).sort("foo")

    assert (
        lf.merge_sorted(lf2, key="foo").reverse().select(["bar"])
    ).collect().to_dict(as_series=False) == {
        "bar": ["false", "nice", "afk", "onion", "lukas", "patrick"]
    }


def test_distinct_projection_pd_7578() -> None:
    lf = pl.LazyFrame(
        {
            "foo": ["0", "1", "2", "1", "2"],
            "bar": ["a", "a", "a", "b", "b"],
        }
    )

    result = lf.unique().group_by("bar").agg(pl.len())
    expected = pl.LazyFrame(
        {
            "bar": ["a", "b"],
            "len": [3, 2],
        },
        schema_overrides={"len": pl.get_index_type()},
    )
    assert_frame_equal(result, expected, check_row_order=False)


def test_join_suffix_collision_9562() -> None:
    df = pl.DataFrame(
        {
            "foo": [1, 2, 3],
            "bar": [6.0, 7.0, 8.0],
            "ham": ["a", "b", "c"],
        }
    )
    other_df = pl.DataFrame(
        {
            "apple": ["x", "y", "z"],
            "ham": ["a", "b", "d"],
        }
    )
    df.join(other_df, on="ham")
    assert df.lazy().join(
        other_df.lazy(),
        how="inner",
        left_on="ham",
        right_on="ham",
        suffix="m",
        maintain_order="right",
    ).select("ham").collect().to_dict(as_series=False) == {"ham": ["a", "b"]}


def test_projection_join_names_9955() -> None:
    batting = pl.LazyFrame(
        {
            "playerID": ["abercda01"],
            "yearID": [1871],
            "lgID": ["NA"],
        }
    )

    awards_players = pl.LazyFrame(
        {
            "playerID": ["bondto01"],
            "yearID": [1877],
            "lgID": ["NL"],
        }
    )

    right = awards_players.filter(pl.col("lgID") == "NL").select("playerID")

    q = batting.join(
        right,
        left_on=[pl.col("playerID")],
        right_on=[pl.col("playerID")],
        how="inner",
    )

    q = q.select(*batting.collect_schema().keys())

    assert q.collect().schema == {
        "playerID": pl.String,
        "yearID": pl.Int64,
        "lgID": pl.String,
    }


def test_projection_rename_10595() -> None:
    lf = pl.LazyFrame(schema={"a": pl.Float32, "b": pl.Float32})

    result = lf.select("a", "b").rename({"b": "a", "a": "b"}).select("a")
    assert result.collect().schema == {"a": pl.Float32}

    result = (
        lf.select("a", "b")
        .rename({"c": "d", "b": "a", "d": "c", "a": "b"}, strict=False)
        .select("a")
    )
    assert result.collect().schema == {"a": pl.Float32}


def test_projection_count_11841() -> None:
    pl.LazyFrame({"x": 1}).select(records=pl.len()).select(
        pl.lit(1).alias("x"), pl.all()
    ).collect()


def test_schema_full_outer_join_projection_pd_13287() -> None:
    lf = pl.LazyFrame({"a": [1, 1], "b": [2, 3]})
    lf2 = pl.LazyFrame({"a": [1, 1], "c": [2, 3]})

    assert lf.join(
        lf2,
        how="full",
        left_on="a",
        right_on="c",
        maintain_order="right_left",
    ).with_columns(
        pl.col("a").fill_null(pl.col("c")),
    ).select("a").collect().to_dict(as_series=False) == {"a": [2, 3, 1, 1]}


def test_projection_pushdown_full_outer_join_duplicates() -> None:
    df1 = pl.DataFrame({"a": [1, 2, 3], "b": [10, 20, 30]}).lazy()
    df2 = pl.DataFrame({"a": [1, 2, 3], "b": [10, 20, 30]}).lazy()
    assert (
        df1.join(df2, on="a", how="full", maintain_order="right")
        .with_columns(c=0)
        .select("a", "c")
        .collect()
    ).to_dict(as_series=False) == {"a": [1, 2, 3], "c": [0, 0, 0]}


def test_rolling_key_projected_13617() -> None:
    df = pl.DataFrame({"idx": [1, 2], "value": ["a", "b"]}).set_sorted("idx")
    ldf = df.lazy().select(pl.col("value").rolling("idx", period="1i"))
    plan = ldf.explain(optimizations=pl.QueryOptFlags(projection_pushdown=True))
    assert r"*/2 COLUMNS" in plan
    out = ldf.collect(optimizations=pl.QueryOptFlags(projection_pushdown=True))
    assert out.to_dict(as_series=False) == {"value": [["a"], ["b"]]}


def test_projection_drop_with_series_lit_14382() -> None:
    df = pl.DataFrame({"b": [1, 6, 8, 7]})
    df2 = pl.DataFrame({"a": [1, 2, 4, 4], "b": [True, True, True, False]})

    q = (
        df2.lazy()
        .select(
            *["a", "b"], pl.lit("b").alias("b_name"), df.get_column("b").alias("b_old")
        )
        .filter(pl.col("b").not_())
        .drop("b")
    )
    assert q.collect().to_dict(as_series=False) == {
        "a": [4],
        "b_name": ["b"],
        "b_old": [7],
    }


def test_cached_schema_15651() -> None:
    q = pl.LazyFrame({"col1": [1], "col2": [2], "col3": [3]})
    q = q.with_row_index()
    q = q.filter(~pl.col("col1").is_null())
    # create a subplan diverging from q
    _ = q.select(pl.len()).collect(
        optimizations=pl.QueryOptFlags(projection_pushdown=True)
    )

    # ensure that q's "cached" columns are still correct
    assert q.collect_schema().names() == q.collect().columns


def test_double_projection_pushdown_15895() -> None:
    df = (
        pl.LazyFrame({"A": [0], "B": [1]})
        .select(C="A", A="B")
        .group_by(1)
        .all()
        .collect(optimizations=pl.QueryOptFlags(projection_pushdown=True))
    )
    assert df.to_dict(as_series=False) == {
        "literal": [1],
        "C": [[0]],
        "A": [[1]],
    }


@pytest.mark.parametrize("join_type", ["inner", "left", "full"])
def test_non_coalesce_join_projection_pushdown_16515(
    join_type: Literal["inner", "left", "full"],
) -> None:
    left = pl.LazyFrame({"x": 1})
    right = pl.LazyFrame({"y": 1})

    assert (
        left.join(right, how=join_type, left_on="x", right_on="y", coalesce=False)
        .select("y")
        .collect()
        .item()
        == 1
    )


@pytest.mark.parametrize("join_type", ["inner", "left", "full"])
def test_non_coalesce_multi_key_join_projection_pushdown_16554(
    join_type: Literal["inner", "left", "full"],
) -> None:
    lf1 = pl.LazyFrame(
        {
            "a": [1, 2, 3, 4, 5],
            "b": [1, 2, 3, 4, 5],
        }
    )
    lf2 = pl.LazyFrame(
        {
            "a": [0, 2, 3, 4, 5],
            "b": [1, 2, 3, 5, 6],
            "c": [7, 5, 3, 5, 7],
        }
    )

    expect = (
        lf1.with_columns(a2="a")
        .join(
            other=lf2,
            how=join_type,
            left_on=["a", "a2"],
            right_on=["b", "c"],
            coalesce=False,
        )
        .select("a", "b", "c")
        .collect()
    )

    out = (
        lf1.join(
            other=lf2,
            how=join_type,
            left_on=["a", "a"],
            right_on=["b", "c"],
            coalesce=False,
        )
        .select("a", "b", "c")
        .collect()
    )

    assert_frame_equal(out, expect, check_row_order=False)


@pytest.mark.parametrize("how", ["semi", "anti"])
def test_projection_pushdown_semi_anti_no_selection(
    how: Literal["semi", "anti"],
) -> None:
    q_a = pl.LazyFrame({"a": [1, 2, 3]})

    q_b = pl.LazyFrame({"b": [1, 2, 3], "c": [1, 2, 3]})

    assert "1/2 COLUMNS" in (
        q_a.join(q_b, left_on="a", right_on="b", how=how).explain()
    )


def test_projection_empty_frame_len_16904() -> None:
    df = pl.LazyFrame({})

    q = df.select(pl.len())

    assert "*/0 COLUMNS" in q.explain()

    expect = pl.DataFrame({"len": [0]}, schema_overrides={"len": pl.get_index_type()})
    assert_frame_equal(q.collect(), expect)


def test_projection_literal_no_alias_17739() -> None:
    df = pl.LazyFrame({})
    assert df.select(pl.lit(False)).select("literal").collect().to_dict(
        as_series=False
    ) == {"literal": [False]}


def test_projections_collapse_17781() -> None:
    frame1 = pl.LazyFrame(
        {
            "index": [0],
            "data1": [0],
            "data2": [0],
        }
    )
    frame2 = pl.LazyFrame(
        {
            "index": [0],
            "label1": [True],
            "label2": [False],
            "label3": [False],
        },
        schema=[
            ("index", pl.Int64),
            ("label1", pl.Boolean),
            ("label2", pl.Boolean),
            ("label3", pl.Boolean),
        ],
    )
    cols = ["index", "data1", "label1", "label2"]

    lf = None
    for lfj in [frame1, frame2]:
        use_columns = [c for c in cols if c in lfj.collect_schema().names()]
        lfj = lfj.select(use_columns)
        lfj = lfj.select(use_columns)
        if lf is None:
            lf = lfj
        else:
            lf = lf.join(lfj, on="index", how="left")
    assert "SELECT " not in lf.explain()  # type: ignore[union-attr]


def test_with_columns_projection_pushdown() -> None:
    # # Summary
    # `process_hstack` in projection PD incorrectly took a fast-path meant for
    # LP nodes that don't add new columns to the schema, which stops projection
    # PD if it sees that the schema lengths on the upper node matches.
    #
    # To trigger this, we drop the same number of columns before and after
    # the with_columns, and in the with_columns we also add the same number of
    # columns.
    lf = (
        pl.scan_csv(
            b"""\
a,b,c,d,e
1,1,1,1,1
""",
            include_file_paths="path",
        )
        .drop("a", "b")
        .with_columns(pl.lit(1).alias(x) for x in ["x", "y"])
        .drop("c", "d")
    )

    plan = lf.explain().strip()

    assert plan.startswith("WITH_COLUMNS:")
    # [dyn int: 1.alias("x"), dyn int: 1.alias("y")]
    # Csv SCAN [20 in-mem bytes]
    assert "1/6 COLUMNS" in plan


def test_projection_pushdown_height_20221() -> None:
    q = pl.LazyFrame({"a": range(5)}).select("a", b=pl.col("a").first()).select("b")
    assert_frame_equal(q.collect(), pl.DataFrame({"b": [0, 0, 0, 0, 0]}))


def test_select_len_20337() -> None:
    strs = [str(i) for i in range(3)]
    q = pl.LazyFrame({"a": strs, "b": strs, "c": strs, "d": range(3)})

    q = q.group_by(pl.col("c")).agg(
        (pl.col("d") * j).alias(f"mult {j}") for j in [1, 2]
    )

    q = q.with_row_index("foo")
    assert q.select(pl.len()).collect().item() == 3


def test_filter_count_projection_20902() -> None:
    lineitem_ldf = pl.LazyFrame(
        {
            "l_partkey": [1],
            "l_quantity": [1],
            "l_extendedprice": [1],
        }
    )
    assert (
        "1/3 COLUMNS"
        in lineitem_ldf.filter(pl.col("l_partkey").is_between(10, 20))
        .select(pl.len())
        .explain()
    )


def test_projection_count_21154() -> None:
    lf = pl.LazyFrame(
        {
            "a": [1, 2, 3],
            "b": [4, 5, 6],
        }
    )

    assert lf.unique("a").select(pl.len()).collect().to_dict(as_series=False) == {
        "len": [3]
    }


def test_join_projection_pushdown_drop_non_coalesced() -> None:
    q = pl.LazyFrame({"a": "L", "b": "L", "x": "K", "y": 0}).join(
        pl.LazyFrame({"a": "R", "b": "R", "x": "K", "y": 1}), on="x", coalesce=False
    )

    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {
                "a": "L",
                "b": "L",
                "x": "K",
                "y": 0,
                "a_right": "R",
                "b_right": "R",
                "x_right": "K",
                "y_right": 1,
            }
        ),
    )

    q = q.drop("b")

    plan = q.explain()

    assert (
        plan.index('col("b").alias("b_right")')
        < plan.index("LEFT PLAN")
        < plan.index('PROJECT["a", "x", "y"] 3/4 COLUMNS')
        < plan.index("RIGHT PLAN")
    )

    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {
                "a": "L",
                "x": "K",
                "y": 0,
                "a_right": "R",
                "b_right": "R",
                "x_right": "K",
                "y_right": 1,
            }
        ),
    )


def test_join_projection_pushdown_struct_field_as_key_24446() -> None:
    lhs = pl.LazyFrame(
        [
            pl.Series("key", ["A"], dtype=pl.String),
            pl.Series(
                "struct_val", [{"key": "A"}], dtype=pl.Struct({"key": pl.String})
            ),
        ]
    )

    rhs = pl.LazyFrame({"key": "A", "val": 1})

    q = lhs.join(
        rhs,
        left_on=pl.col("struct_val").struct.field("key"),
        right_on=pl.col("key"),
    ).drop("struct_val")

    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            [
                pl.Series("key", ["A"], dtype=pl.String),
                pl.Series("key_right", ["A"], dtype=pl.String),
                pl.Series("val", [1], dtype=pl.Int64),
            ]
        ),
    )

    q = lhs.join(
        rhs,
        left_on=pl.lit("") + pl.lit("") + pl.col("key"),
        right_on=pl.col("key"),
    ).drop("struct_val")

    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            [
                pl.Series("key", ["A"], dtype=pl.String),
                pl.Series("key_right", ["A"], dtype=pl.String),
                pl.Series("val", [1], dtype=pl.Int64),
            ]
        ),
    )


def test_projection_pushdown_set_sorted_25247() -> None:
    q = pl.LazyFrame({"a": [1, 2, 3], "b": [3, 2, 1]}).set_sorted("a").select("b")
    plan = q.explain()
    assert "set_sorted" not in plan


@pytest.mark.write_disk
def test_projection_pushdown_row_index_reorder(tmp_path: Path) -> None:
    csv = b"\na,b\n1,2"
    data = pl.scan_csv(csv)
    data.sink_parquet(tmp_path / "data.parquet")
    data.sink_ipc(tmp_path / "data.ipc")

    for q in [
        pl.scan_csv(csv, row_index_name="index"),
        pl.scan_parquet(tmp_path / "data.parquet", row_index_name="index"),
        pl.scan_ipc(tmp_path / "data.ipc", row_index_name="index"),
    ]:
        q = q.select(pl.col("a"), pl.col("b"), pl.col("index"))
        actual = q.collect(optimizations=pl.QueryOptFlags(projection_pushdown=True))
        expected = pl.DataFrame(
            {"a": [1], "b": [2], "index": [0]}, schema_overrides={"index": pl.UInt32}
        )
        assert_frame_equal(actual, expected)


def test_projection_pushdown_cspe() -> None:
    lf = pl.LazyFrame({"a": 1, "b": 10, "c": 100}).cache()
    q = pl.concat([lf.select("a"), lf.select(a="b")])

    plan = q.explain()
    assert 'DF ["a", "b", "c"]; PROJECT["a", "b"] 2/3 COLUMNS' in plan

    assert_frame_equal(q.collect(), pl.DataFrame({"a": [1, 10]}))


def test_projection_pushdown_with_columns_27388() -> None:
    q = pl.LazyFrame({"a": 1, "b": 1}).with_columns(pl.col("b").alias("a")).select("a")
    plan = q.explain()
    assert plan.index('PROJECT["b"] 1/2 COLUMNS') > plan.index("DF")


def test_projection_pushdown_removes_row_index() -> None:
    q = pl.LazyFrame({"a": 1}).with_row_index().drop("index")
    assert "ROW INDEX" not in q.explain()


def test_projection_pushdown_select_len() -> None:
    lf = pl.LazyFrame({"a": [0, 1, 2]})

    a_add1 = 'col("a") + 1'
    assert a_add1 in lf.select(pl.col("a") + 1).explain()
    q = lf.select(pl.col("a") + 1).select(pl.len())

    assert a_add1 not in q.explain()
    assert q.collect().item() == 3

    q = lf.select(pl.lit(1)).select(pl.len())
    assert q.collect().item() == 1


def test_projection_pushdown_len_keeps_narrow_column_28582() -> None:
    lf = pl.LazyFrame({"document": ["abc"], "id": [1]})
    lf = lf.with_columns(pl.col("id").cast(pl.Int64)).select("document", "id")
    q = pl.concat([lf, lf]).head(1).select(pl.len() != 0)

    plan = q.explain()
    assert 'PROJECT["id"] 1/2 COLUMNS' in plan
    assert q.collect().item() is True


def test_projection_pushdown_split_select_len_29393() -> None:
    # An expression that only references its input through `len()` is split into a
    # `select(len())` plus a residual, so that the `len()` optimizations still apply.
    # E.g. SQL's `COUNT(*)`, which lowers to `len().cast(Int64)`.
    lf = pl.LazyFrame({"a": [0, 1, 2]})

    q = lf.select(pl.len().cast(pl.Int64))
    assert "SELECT [len()]" in q.explain()

    q = lf.select(pl.col("a") + 1).select(pl.len().cast(pl.Int64))
    assert 'col("a") + 1' not in q.explain()
    assert_frame_equal(q.collect(), pl.DataFrame({"len": 3}, schema={"len": pl.Int64}))

    q = lf.filter(pl.col("a") < 2).select(pl.len().cast(pl.Int64))
    assert 'col("a") < 2).sum()' in q.explain()
    assert_frame_equal(q.collect(), pl.DataFrame({"len": 2}, schema={"len": pl.Int64}))

    q = pl.concat([lf, pl.LazyFrame({"a": [3, 4]})]).select(pl.len().cast(pl.Int64))
    plan = q.explain()
    assert plan.index("len()") > plan.index("UNION")
    assert_frame_equal(q.collect(), pl.DataFrame({"len": 5}, schema={"len": pl.Int64}))

    # `col(a).len()` is a `len()` too, also when there is a residual on top of it.
    q = lf.select(pl.col("a").len().cast(pl.Int64))
    plan = q.explain()
    assert "SELECT [len()]" in plan
    assert "PROJECT[] 0/1 COLUMNS" in plan
    assert_frame_equal(q.collect(), pl.DataFrame({"a": 3}, schema={"a": pl.Int64}))

    # Multiple expressions, all referencing the input only through `len()`.
    q = lf.select(pl.len().alias("x"), (pl.len() + 1).cast(pl.Int64).alias("y"))
    assert "SELECT [len()]" in q.explain()
    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {"x": 3, "y": 4}, schema={"x": pl.get_index_type(), "y": pl.Int64}
        ),
    )


def test_projection_pushdown_split_select_len_not_applied() -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3, 4, 5]})

    def n_selects(q: pl.LazyFrame) -> int:
        return q.explain().count("SELECT [")

    # `len()` in a nested context does not refer to the height of the input frame, so it
    # must not be rewritten into a reference to a split-off `select(len())`.
    q = lf.select(pl.len().over(pl.lit(1)).sum())
    assert n_selects(q) == 1
    assert q.collect().item() == 25

    q = lf.select(
        pl.lit(pl.Series("l", [[1, 2, 3]]))
        .list.eval(pl.element() + pl.len())
        .explode()
        .sum()
    )
    assert n_selects(q) == 1
    assert q.collect().item() == 15

    # The output height depends on the height of the input frame, so the residual cannot
    # be moved onto the 1-row output of a `select(len())`.
    q = lf.select(pl.len().over(pl.lit(1)))
    assert n_selects(q) == 1
    assert q.collect().height == 5

    q = lf.select(pl.int_range(0, pl.len()))
    assert n_selects(q) == 1
    assert q.collect().height == 5

    # References the input frame outside of `len()`.
    q = lf.select(pl.col("a") + pl.len())
    assert n_selects(q) == 1
    assert q.collect().to_series().to_list() == [6, 7, 8, 9, 10]


def test_projection_pushdown_horizontal_extend_select_len() -> None:
    q = pl.concat(
        [
            pl.LazyFrame({"a": [0, 1, 2]}),
            pl.LazyFrame({"b": [0, 1, 2, 3, 4]}),
        ],
        how="horizontal_extend",
    ).select(pl.len())
    plan = q.explain()

    assert plan.index("len()") > plan.index("HCONCAT")
    assert_frame_equal(
        q.collect(),
        pl.Series("len", [5], dtype=pl.get_index_type()).to_frame(),
    )


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_hconcat_zero_column_input_keeps_padding_height(
    engine: Literal["in-memory", "streaming"],
) -> None:
    lf = pl.concat(
        [pl.LazyFrame({"x": [1], "y": [2]}), pl.DataFrame(height=3).lazy()],
        how="horizontal_extend",
    )
    assert lf.collect(engine=engine).shape == (3, 2)
    assert_frame_equal(
        lf.select("x").collect(engine=engine), pl.DataFrame({"x": [1, None, None]})
    )
    assert_frame_equal(
        lf.head(2).select("x").collect(engine=engine), pl.DataFrame({"x": [1, None]})
    )
    assert lf.select(pl.len()).collect(engine=engine).item() == 3


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_hconcat_unit_height_zero_column_input_pads_empty_frame(
    engine: Literal["in-memory", "streaming"],
) -> None:
    lf = pl.concat(
        [
            pl.LazyFrame(schema={"x": pl.Int64, "y": pl.Int64}),
            pl.DataFrame(height=1).lazy(),
        ],
        how="horizontal_extend",
    )
    assert_frame_equal(
        lf.select("x").collect(engine=engine),
        pl.DataFrame({"x": [None]}, schema={"x": pl.Int64}),
    )


def test_projection_pushdown_non_projected_sort_column() -> None:
    lf = pl.LazyFrame({"a": [0, 1, 2], "b": [1, 2, 3]})
    q = lf.sort("a", descending=True).unique("b", maintain_order=True).drop("a")
    plan = q.explain()

    assert plan.index('simple π 1/1 ["b"]') > plan.index("UNIQUE")


def test_projection_pushdown_filter_len_to_sum() -> None:
    q = pl.LazyFrame({"a": [0, 1, 2]}).tail(2).filter(pl.col("a") < 2).select(pl.len())
    plan = q.explain()
    assert 'col("a") < 2).sum()' in plan

    assert_frame_equal(
        q.collect(),
        pl.DataFrame({"len": 1}, schema={"len": pl.get_index_type()}),
    )

    q = (
        pl.LazyFrame({"a": [0, 1, 2], "b": [1, 2, 3]})
        .tail(2)
        .filter(pl.col("a") < 2)
        .select(pl.col("b").len())
    )
    plan = q.explain()
    assert 'PROJECT["a"] 1/2 COLUMNS' in plan
    assert 'col("a") < 2).sum()' in plan

    assert_frame_equal(
        q.collect(),
        pl.DataFrame({"b": 1}, schema={"b": pl.get_index_type()}),
    )


@pytest.mark.parametrize("union_fn", [pl.concat, pl.union])
def test_projection_pushdown_union_len_pushdown_28657(
    union_fn: Callable[..., pl.LazyFrame],
) -> None:
    morsel_size = os.environ.get("POLARS_IDEAL_MORSEL_SIZE")
    if morsel_size is not None and int(morsel_size) < 1000:
        pytest.skip("test is too slow for small morsel sizes")

    lf = union_fn(
        [
            pl.LazyFrame({"a": [1, 2, 3], "b": [1, 2, 3]})
            .with_columns(pl.col("a").cast(pl.Float64))
            .lazy(),
            pl.LazyFrame({"a": [1.0, 2.0, 3.0], "b": [4, 5, 6]}),
        ],
    ).filter(pl.col("b") > 1)

    q = lf.select(pl.len())
    plan = q.explain()
    assert plan.count('(col("b") > 1).sum()') == 2
    assert "len()" not in plan
    assert "WITH_COLUMNS" not in plan

    assert q.collect().item() == 5

    lf = (
        pl.Series([{}], dtype=pl.Struct({}))
        .new_from_index(0, (1 << (64 if pl.get_index_type() == pl.UInt64 else 32)) - 2)
        .to_frame()
        .lazy()
    )

    q = union_fn([lf, lf]).select(pl.len())
    plan = q.explain()

    assert plan.index("len()") > plan.index("UNION")
    assert plan.count("len()") == 2

    with pytest.raises(InvalidOperationError, match=r"conversion.*failed"):
        q.collect()


@pytest.mark.parametrize("union_fn", [pl.concat, pl.union])
def test_projection_pushdown_sliced_union_len(
    union_fn: Callable[..., pl.LazyFrame],
) -> None:
    empty = pl.LazyFrame({"a": pl.Series([], dtype=pl.Int64)})
    one = pl.LazyFrame({"a": [1]})
    assert union_fn([empty, one, one]).head(2).select(pl.len()).collect().item() == 2
    assert union_fn([empty, one]).select(pl.len() > 0).collect().item()


@pytest.mark.parametrize("union_fn", [pl.concat, pl.union])
@pytest.mark.parametrize("offset", [-7, -3, -1, 0, 1, 2, 3, 5, 7, 100])
@pytest.mark.parametrize("length", [0, 1, 2, 3, 5, 100, None])
def test_projection_pushdown_sliced_union_len_offsets(
    union_fn: Callable[..., pl.LazyFrame],
    offset: int,
    length: int | None,
) -> None:
    empty = pl.LazyFrame({"a": pl.Series([], dtype=pl.Int64)})
    two = pl.LazyFrame({"a": [1, 2]})
    three = pl.LazyFrame({"a": [1, 2, 3]})
    inputs = [empty, two, empty, three]
    expected = pl.concat(inputs).collect().slice(offset, length).height
    q = union_fn(inputs).slice(offset, length).select(pl.len())
    assert q.collect().item() == expected
    assert q.collect(engine="in-memory").item() == expected


def test_projection_pushdown_sliced_union_len_reads_no_columns_30360(
    tmp_path: Path,
) -> None:
    paths = []
    for i in range(3):
        path = tmp_path / f"{i}.parquet"
        pl.DataFrame({"a": ["x", "y"], "b": ["z", "w"]}).write_parquet(path)
        paths.append(path)

    q = pl.concat([pl.scan_parquet(p) for p in paths], how="vertical_relaxed")
    for sliced, expected in [
        (q.head(1), 1),
        (q.head(5), 5),
        (q.slice(5), 1),
        (q.slice(2, 3), 3),
        (q.slice(10, 3), 0),
    ]:
        sliced_q = sliced.select(pl.len())
        plan = sliced_q.explain()
        assert "PROJECT 0/2 COLUMNS" in plan
        assert "PROJECT 1/2 COLUMNS" not in plan
        assert sliced_q.collect().item() == expected
        assert (sliced.select(pl.len() != 0)).collect().item() == (expected != 0)


@pytest.mark.parametrize(
    ("sink", "scan"),
    [
        (pl.DataFrame.write_csv, pl.scan_csv),
        (pl.DataFrame.write_parquet, pl.scan_parquet),
        (pl.DataFrame.write_ipc, pl.scan_ipc),
    ],
)
@pytest.mark.parametrize(
    "slice",
    [
        None,
        (0, 5),
        (-5, 5),
        (5, 10),  # overrun past the end
        (-15, 10),  # overrun before the start
        (-5, 10),  # overrun past the end
        (-15, 20),  # overrun before the start and past the end
    ],
)
@pytest.mark.parametrize("predicate", [None, pl.col("a") % 2 == 1])
def test_projection_pushdown_fastcount_27534(
    sink: Callable[[pl.DataFrame, io.BytesIO], None],
    scan: Callable[[bytes], pl.LazyFrame],
    slice: tuple[int, int] | None,
    predicate: pl.Expr | None,
) -> None:
    df = pl.DataFrame({"a": range(10)})
    buf = io.BytesIO()
    sink(df, buf)
    lf = scan(buf.getvalue())
    if slice is not None:
        df = df.slice(*slice)
        lf = lf.slice(*slice)
    if predicate is not None:
        df = df.filter(predicate)
        lf = lf.filter(predicate)

    assert_frame_equal(lf.select(pl.len()).collect(), df.select(pl.len()))
    assert_frame_equal(lf.collect(), df)


def test_projection_pushdown_select_non_column_height_27807() -> None:
    q = (
        pl.LazyFrame()
        .select(
            x=pl.Series([1, 2, 3]),
            y=pl.lit(10, dtype=pl.Int64),
        )
        .select("y")
    )

    assert_frame_equal(q.collect(), pl.Series("y", [10, 10, 10]).to_frame())


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("height", [1, 3])
def test_strict_hconcat_zero_column_input_keeps_height_check(
    engine: Literal["in-memory", "streaming"], height: int, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.delenv(
        "POLARS_PROJECTION_PUSHDOWN_PRUNE_STRICT_HCONCAT_INPUTS", raising=False
    )
    lf = pl.concat(
        [pl.LazyFrame({"x": [1, 2], "y": [3, 4]}), pl.DataFrame(height=height).lazy()],
        how="horizontal",
    )
    for q in (lf, lf.select("x"), lf.select(pl.len())):
        with pytest.raises(pl.exceptions.ShapeError):
            q.collect(engine=engine)

    plmonkeypatch.setenv("POLARS_PROJECTION_PUSHDOWN_PRUNE_STRICT_HCONCAT_INPUTS", "1")
    assert_frame_equal(
        lf.select("x").collect(engine=engine), pl.DataFrame({"x": [1, 2]})
    )
