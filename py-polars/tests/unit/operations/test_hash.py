import polars as pl
from polars.testing import assert_frame_equal, assert_series_equal


def test_hash_struct() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    df = df.select(pl.struct(pl.all()))
    assert df.select(pl.col("a").hash())["a"].to_list() == [
        10927827559373849730,
        12349729579748625942,
        6137700476001078876,
    ]


def test_hash_cat_stable() -> None:
    c1 = pl.Categories.random()
    c2 = pl.Categories.random()

    # Different insertion order.
    s1 = pl.Series(["cow", "cat", "moo"], dtype=pl.Categorical(c1))
    s2 = pl.Series(["cat", "moo", "cow"], dtype=pl.Categorical(c2))

    # Same data should have same hash.
    df1 = pl.DataFrame(
        {"cat": ["cow", "cat", "moo"]}, schema={"cat": pl.Categorical(c1)}
    )
    df2 = pl.DataFrame(
        {"cat": ["cow", "cat", "moo"]}, schema={"cat": pl.Categorical(c2)}
    )
    assert_frame_equal(
        df1.select(pl.col.cat.hash()),
        df2.select(pl.col.cat.hash()),
    )

    # Also stable in struct?
    df1_struct = df1.select(struct=pl.struct(c=pl.col.cat, x=1))
    df2_struct = df2.select(struct=pl.struct(c=pl.col.cat, x=1))
    assert_frame_equal(
        df1_struct.select(pl.col.struct.hash()),
        df2_struct.select(pl.col.struct.hash()),
    )


def test_hash_nested_cat_stable_31107() -> None:
    def nested(categories: pl.Categories) -> pl.DataFrame:
        df = pl.DataFrame(
            {"cat": ["cow", "cat", "moo"]},
            schema={"cat": pl.Categorical(categories)},
        )
        return df.select(
            list=pl.concat_list("cat"),
            array=pl.concat_arr("cat"),
            map=pl.concat_list(pl.struct(key=pl.lit("k"), value=pl.col.cat)).cast(
                pl.Map(pl.String, pl.Categorical(categories))
            ),
            list_in_struct=pl.struct(pl.concat_list("cat")),
        )

    # Different insertion order.
    c1 = pl.Categories.random()
    c2 = pl.Categories.random()
    s1 = pl.Series(["cow", "cat", "moo"], dtype=pl.Categorical(c1))
    s2 = pl.Series(["moo", "cat", "cow"], dtype=pl.Categorical(c2))

    df1 = nested(c1)
    df2 = nested(c2)

    hashes1 = df1.select(pl.all().hash(seed=0))
    assert all(h.n_unique() == 3 for h in hashes1.iter_columns())
    assert_frame_equal(hashes1, df2.select(pl.all().hash(seed=0)))

    # The nested column is not the first key, so its hash is combined.
    for name in df1.columns:
        rows1 = df1.select(pl.lit(1), name).hash_rows(seed=0)
        assert rows1.n_unique() == 3
        assert_series_equal(rows1, df2.select(pl.lit(1), name).hash_rows(seed=0))


def test_hash_nested_str() -> None:
    df = pl.DataFrame(
        {
            "list": [["a"], ["a"], [""], [None], None, [], ["ab", "c"], ["a", "bc"]],
            "struct": [
                {"x": "a", "y": "b"},
                {"x": "a", "y": "b"},
                {"x": "", "y": "b"},
                {"x": None, "y": "b"},
                None,
                {"x": "a", "y": None},
                {"x": "ab", "y": "c"},
                {"x": "a", "y": "bc"},
            ],
        }
    ).with_columns(binary=pl.col.list.cast(pl.List(pl.Binary)))

    expected = pl.Series([True, False, True, True, True, True, True, True])
    for name in df.columns:
        assert_series_equal(
            df[name].hash(seed=0).is_first_distinct(), expected, check_names=False
        )
