import pytest

import polars as pl
from polars.testing.asserts.frame import assert_frame_equal


def test_rle() -> None:
    values = [1, 1, 2, 1, None, 1, 3, 3]
    lf = pl.LazyFrame({"a": values})

    expected = pl.LazyFrame(
        {"len": [2, 1, 1, 1, 1, 2], "value": [1, 2, 1, None, 1, 3]},
        schema_overrides={"len": pl.get_index_type()},
    )

    result_expr = lf.select(pl.col("a").rle()).unnest("a")
    assert_frame_equal(result_expr, expected)

    result_series = lf.collect().to_series().rle().struct.unnest()
    assert_frame_equal(result_series, expected.collect())


def test_rle_id() -> None:
    values = [1, 1, 2, 1, None, 1, 3, 3]
    lf = pl.LazyFrame({"a": values})

    expected = pl.LazyFrame(
        {"a": [0, 0, 1, 2, 3, 4, 5, 5]}, schema={"a": pl.get_index_type()}
    )

    result_expr = lf.select(pl.col("a").rle_id())
    assert_frame_equal(result_expr, expected)

    result_series = lf.collect().to_series().rle_id()
    assert_frame_equal(result_series.to_frame(), expected.collect())


def test_empty_rle_21787() -> None:
    assert pl.Series("a", [], pl.Int64).rle().is_empty()
    assert pl.Series("a", [], pl.Int64).rle_id().is_empty()


def _struct_cases() -> dict[str, tuple[pl.Series, list[int]]]:
    """Struct series, with the lengths of their runs."""
    pa = pytest.importorskip("pyarrow")
    # Outer nulls whose fields are not null underneath.
    mask = pa.array([False, True, True, False, False, True])
    arr = pa.StructArray.from_arrays(
        [pa.array([1, 1, 1, 1, 1, 7]), pa.array(["x", "x", "x", "x", "y", "x"])],
        names=["a", "b"],
        mask=mask,
    )
    outer = pl.from_arrow(arr, schema=None)  # type: ignore[arg-type]
    assert isinstance(outer, pl.Series)
    return {
        "null_field_vs_outer_null": (pl.Series([{"a": None}, None]), [1, 1]),
        "outer_nulls": (
            pl.Series([None, None, {"a": 1}, {"a": 1}, None]),
            [2, 2, 1],
        ),
        "outer_null_over_fields": (outer, [1, 2, 1, 1, 1]),
        "no_fields": (pl.Series([None, None, None]).cast(pl.Struct([])), [3]),
        "plain": (pl.Series([{"a": 1}, {"a": 1}, {"a": 2}]), [2, 1]),
    }


@pytest.mark.parametrize("case", list(_struct_cases()))
def test_rle_struct_outer_nulls(case: str) -> None:
    s, lengths = _struct_cases()[case]
    n = len(lengths)
    expected_id = [i for i, ln in enumerate(lengths) for _ in range(ln)]

    assert s.rle().struct.field("len").to_list() == lengths
    assert s.rle_id().to_list() == expected_id
    q = s.to_frame("s").lazy()
    for engine in ("in-memory", "streaming"):
        out = q.select(pl.col("s").rle()).collect(engine=engine)
        assert out["s"].struct.field("len").to_list() == lengths
        out = q.select(pl.col("s").rle_id()).collect(engine=engine)
        assert out["s"].to_list() == expected_id
    assert n >= 1
