"""Observations for 1D, before selecting a string binding policy."""

import polars as pl
import pytest

from typing_checks import check_query


@pytest.mark.parametrize("dtype", [pl.Enum(["b", "a"]), pl.Categorical()])
@pytest.mark.parametrize("label", ["a", "z"], ids=["known", "unknown"])
@pytest.mark.parametrize("reverse", [False, True])
def test_string_domain(dtype, label, reverse):
    lf = pl.LazyFrame(
        {"c": ["b", "a", None], "s": [label] * 3, "take": [True, False, True]},
        schema_overrides={"c": dtype},
    )
    # Deliberately use enum order opposite to lexical order.
    is_enum = dtype != pl.Categorical
    unknown = label == "z"
    for s in (pl.lit(label), pl.lit(label, pl.String), pl.col("s")):
        a, b = (s, pl.col("c")) if reverse else (pl.col("c"), s)
        check_query(
            lf.select(out=a == b),
            schema={"out": pl.Boolean},
            rows=[(False,), (not unknown,), (None,)],
        )
        order = lf.select(out=a < b)
        if is_enum and unknown:
            with pytest.raises(pl.exceptions.InvalidOperationError, match="enum"):
                order.collect()
        else:
            check_query(
                order,
                schema={"out": pl.Boolean},
                rows=[
                    ((is_enum or unknown) != reverse,),
                    (unknown and not reverse,),
                    (None,),
                ],
            )

        common = lf.select(out=pl.when("take").then(a).otherwise(b))
        if is_enum and unknown and not s.meta.is_column():
            with pytest.raises(pl.exceptions.InvalidOperationError, match="enum"):
                common.collect()
        else:
            check_query(
                common,
                schema={"out": pl.String if s.meta.is_column() else dtype},
                rows=[(label,), ("a",), (label,)]
                if reverse
                else [("b",), (label,), (None,)],
            )


@pytest.mark.parametrize("dtype", [pl.Enum(["b", "a"]), pl.Categorical()])
def test_string_cast_boundary(dtype):
    lf = pl.LazyFrame(
        {"c": ["b", "a"], "take": [True, False]}, schema_overrides={"c": dtype}
    )
    s = pl.lit("a").cast(pl.String)
    query = lf.select(out=pl.when("take").then("c").otherwise(s))
    # A written cast plans as String but is removed before the common type is used.
    check_query(
        query, planned={"out": pl.String}, schema={"out": dtype}, rows=[("b",), ("a",)]
    )
