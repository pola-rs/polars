from __future__ import annotations

import itertools
import re
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl
from polars.exceptions import SQLInterfaceError, SQLSyntaxError
from polars.testing import assert_frame_equal
from tests.unit.sql import assert_sql_matches

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence
    from pathlib import Path

    from polars._typing import EngineType
    from tests.conftest import PlMonkeyPatch


def _frames() -> dict[str, pl.DataFrame]:
    return {
        "t1": pl.DataFrame({"a": [1, 2, 3], "b": [10, 20, 30]}),
        "t2": pl.DataFrame({"g": [10, 10, 20], "w": [1, 2, 3]}),
    }


def test_correlated_count_inequality() -> None:
    # COUNT over no matches is 0 (never NULL).
    assert_sql_matches(
        frames=_frames(),
        query=(
            "SELECT a, (SELECT COUNT(*) FROM t1 AS x WHERE x.b < t1.b) AS cnt "
            "FROM t1 ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": [1, 2, 3], "cnt": [0, 1, 2]},
    )


def test_correlated_sum_empty_match_is_null() -> None:
    # SUM over no matches is NULL.
    assert_sql_matches(
        frames=_frames(),
        query=(
            "SELECT a, (SELECT SUM(x.b) FROM t1 AS x WHERE x.b < t1.b) AS s "
            "FROM t1 ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": [1, 2, 3], "s": [None, 10, 30]},
    )


@pytest.mark.parametrize(
    ("agg", "expected"),
    [
        ("MIN(x.b)", [None, 10, 10]),
        ("MAX(x.b)", [None, 10, 20]),
        ("AVG(x.b)", [None, 10.0, 15.0]),
    ],
)
def test_correlated_min_max_avg(agg: str, expected: list[float | None]) -> None:
    assert_sql_matches(
        frames=_frames(),
        query=(
            f"SELECT a, (SELECT {agg} FROM t1 AS x WHERE x.b < t1.b) AS v "
            "FROM t1 ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": [1, 2, 3], "v": expected},
    )


def test_correlated_equality_across_tables() -> None:
    assert_sql_matches(
        frames=_frames(),
        query=(
            "SELECT a, (SELECT COUNT(*) FROM t2 WHERE t2.g = t1.b) AS c "
            "FROM t1 ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": [1, 2, 3], "c": [2, 1, 0]},
    )


def test_correlated_count_equality_self() -> None:
    # Self-correlated equality: count rows of the same table sharing `b`,
    # excluding the row itself via an inequality on `a`.
    assert_sql_matches(
        frames=_frames(),
        query=(
            "SELECT a, (SELECT COUNT(*) FROM t1 AS x "
            "WHERE x.b = t1.b AND x.a <> t1.a) AS c FROM t1 ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": [1, 2, 3], "c": [0, 0, 0]},
    )


def test_correlated_with_inner_only_filter() -> None:
    assert_sql_matches(
        frames=_frames(),
        query=(
            "SELECT a, (SELECT COUNT(*) FROM t2 WHERE t2.g = t1.b AND t2.w > 1) AS c "
            "FROM t1 ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": [1, 2, 3], "c": [1, 1, 0]},
    )


def test_correlated_subquery_in_where() -> None:
    assert_sql_matches(
        frames=_frames(),
        query=(
            "SELECT a FROM t1 "
            "WHERE (SELECT COUNT(*) FROM t1 AS x WHERE x.b < t1.b) > 0 "
            "ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": [2, 3]},
    )


def test_multiple_correlated_subqueries() -> None:
    assert_sql_matches(
        frames=_frames(),
        query=(
            "SELECT a, "
            "(SELECT COUNT(*) FROM t1 AS x WHERE x.b < t1.b) AS c, "
            "(SELECT SUM(x.b) FROM t1 AS x WHERE x.b < t1.b) AS s "
            "FROM t1 ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": [1, 2, 3], "c": [0, 1, 2], "s": [None, 10, 30]},
    )


def test_uncorrelated_scalar_subquery_still_works() -> None:
    # An uncorrelated scalar subquery must stay on the generic scalar path.
    assert_sql_matches(
        frames=_frames(),
        query="SELECT a, (SELECT MAX(b) FROM t1) AS mx FROM t1 ORDER BY a",
        compare_with="duckdb",
        expected={"a": [1, 2, 3], "mx": [30, 30, 30]},
    )


def _having_frames() -> dict[str, pl.DataFrame]:
    # Chosen so the correlated and uncorrelated readings of the same HAVING
    # subquery select different groups.
    return {
        "t": pl.DataFrame({"g": [1, 1, 2, 2, 3], "v": [10, 20, 30, 40, 50]}),
        "r": pl.DataFrame({"k": [1, 2, 3], "c": [25, 100, 10]}),
    }


def test_correlated_subquery_in_having() -> None:
    # Per-group thresholds are 25/100/10, so groups 1 and 3 pass. Resolving the
    # correlation against the inner relation instead would compare every group
    # against SUM(c) = 135 and select nothing.
    assert_sql_matches(
        frames=_having_frames(),
        query=(
            "SELECT g, SUM(v) AS s FROM t "
            "GROUP BY g "
            "HAVING SUM(v) > (SELECT SUM(c) FROM r WHERE r.k = t.g) "
            "ORDER BY g"
        ),
        compare_with="duckdb",
        expected={"g": [1, 3], "s": [30, 50]},
    )


def test_correlated_exists_in_having() -> None:
    assert_sql_matches(
        frames=_having_frames(),
        query=(
            "SELECT g, SUM(v) AS s FROM t "
            "GROUP BY g "
            "HAVING EXISTS (SELECT 1 FROM r WHERE r.k = t.g AND r.c > 50) "
            "ORDER BY g"
        ),
        compare_with="duckdb",
        expected={"g": [2], "s": [70]},
    )


def test_uncorrelated_subquery_in_having_still_works() -> None:
    # AVG(c) = 45, so groups 2 and 3 pass.
    assert_sql_matches(
        frames=_having_frames(),
        query=(
            "SELECT g, SUM(v) AS s FROM t "
            "GROUP BY g "
            "HAVING SUM(v) > (SELECT AVG(c) FROM r) "
            "ORDER BY g"
        ),
        compare_with="duckdb",
        expected={"g": [2, 3], "s": [70, 50]},
    )


def _decorrelation_count(ctx: pl.SQLContext[pl.LazyFrame], query: str) -> int:
    """Count decorrelation pipelines by their unique `__POLARS_CORR_*` id.

    Equality correlation lowers to a `GROUP BY` + join with no `_idx` column, so the
    pipeline id itself (not a strategy-specific column suffix) is what's counted.
    """
    plan = ctx.execute(query).explain()
    return len(set(re.findall(r"__POLARS_CORR.*?(POLARS_TMP_SQL_\d+)_", plan)))


def test_repeated_correlated_subquery_is_decorrelated_once() -> None:
    # Decorrelation is expensive, so the same subquery appearing in several places
    # must be lowered once rather than once per occurrence.
    frames = {
        "t1": pl.DataFrame({"k": [1, 2, 3]}),
        "t2": pl.DataFrame({"k": [1, 1, 2], "w": [5, 7, 9]}),
    }
    sub = "(SELECT SUM(w) FROM t2 WHERE t2.k = t1.k)"

    with pl.SQLContext(frames=frames) as ctx:
        # twice in the SELECT list
        assert (
            _decorrelation_count(ctx, f"SELECT {sub} AS a, {sub} + 1 AS b FROM t1") == 1
        )
        # in WHERE and in the SELECT list
        assert (
            _decorrelation_count(ctx, f"SELECT {sub} AS a FROM t1 WHERE {sub} > 9") == 1
        )
        # in the SELECT list and in HAVING
        assert (
            _decorrelation_count(
                ctx, f"SELECT k, {sub} AS a FROM t1 GROUP BY k HAVING {sub} > 9"
            )
            == 1
        )
        # genuinely different subqueries still get one each
        other = "(SELECT MAX(w) FROM t2 WHERE t2.k = t1.k)"
        assert (
            _decorrelation_count(ctx, f"SELECT {sub} AS a, {other} AS b FROM t1") == 2
        )
        # EXISTS and a scalar subquery over the same inner query must not share:
        # one yields a value column, the other a boolean flag
        rows = "(SELECT w FROM t2 WHERE t2.k = t1.k AND t2.w > 5)"
        assert (
            _decorrelation_count(
                ctx, f"SELECT k, EXISTS {rows} AS e, {rows} AS s FROM t1"
            )
            == 2
        )

    # ...and the values are still right
    assert_sql_matches(
        frames=frames,
        query=f"SELECT k, {sub} AS a, {sub} + 1 AS b FROM t1 ORDER BY k",
        compare_with="duckdb",
        expected={"k": [1, 2, 3], "a": [12, 9, None], "b": [13, 10, None]},
    )


def _sales_frames() -> dict[str, pl.DataFrame]:
    return {
        "cs": pl.DataFrame(
            {
                "cs_item_sk": [1, 1, 2, 2, 3, 3],
                "amt": [10.0, 20.0, 5.0, 100.0, 7.0, 8.0],
                "dsk": [1, 2, 1, 2, 1, 2],
            }
        ),
        "item": pl.DataFrame({"i_item_sk": [1, 2, 3], "i_manufact_id": [977, 977, 42]}),
        "dd": pl.DataFrame({"d_date_sk": [1, 2], "d_year": [2000, 2001]}),
    }


@pytest.mark.parametrize(
    "correlation",
    [
        # the outer relation named by the correlation may be qualified or not,
        # and need not be the first relation of the outer FROM
        "c2.cs_item_sk = item.i_item_sk",
        "c2.cs_item_sk = i_item_sk",
    ],
)
def test_correlated_scalar_subquery_multi_table_outer(correlation: str) -> None:
    # a correlated subquery inside a comparison, over a multi-relation outer FROM
    assert_sql_matches(
        frames=_sales_frames(),
        query=f"""
            SELECT sum(amt) AS s FROM cs, item
            WHERE i_item_sk = cs_item_sk
              AND amt > (SELECT avg(c2.amt) FROM cs c2 WHERE {correlation})
        """,
        compare_with="duckdb",
    )


def test_correlated_subquery_name_in_both_scopes() -> None:
    # `cs_item_sk` exists in the inner and the outer relation; an unqualified
    # name binds to the innermost scope that holds it
    assert_sql_matches(
        frames=_sales_frames(),
        query="""
            SELECT sum(amt) AS s FROM cs, item
            WHERE i_item_sk = cs_item_sk
              AND amt > (SELECT 1.3 * avg(amt) FROM cs WHERE cs_item_sk = i_item_sk)
        """,
        compare_with="duckdb",
    )


def test_correlated_subquery_multi_relation_inner_from() -> None:
    # the subquery's own FROM comma-joins two relations
    assert_sql_matches(
        frames=_sales_frames(),
        query="""
            SELECT sum(amt) AS s FROM cs, item, dd
            WHERE i_item_sk = cs_item_sk AND d_date_sk = dsk
              AND amt > (
                SELECT avg(amt) FROM cs, dd
                WHERE cs_item_sk = i_item_sk AND d_date_sk = dsk AND d_year = 2001
              )
        """,
        compare_with="duckdb",
    )


def test_correlated_subquery_predicate_shared_across_or_branches() -> None:
    # the correlation sits inside both branches of an OR rather than at the top
    # level of the subquery's WHERE
    assert_sql_matches(
        frames=_sales_frames(),
        query="""
            SELECT DISTINCT i_item_sk FROM item i1
            WHERE (
                SELECT count(*) FROM item
                WHERE (i_manufact_id = i1.i_manufact_id AND i_item_sk < 3)
                   OR (i_manufact_id = i1.i_manufact_id AND i_item_sk > 2)
            ) > 0
            ORDER BY i_item_sk
        """,
        compare_with="duckdb",
    )


# --- equality correlation restricted to the outer keys ---------------------------

ENGINES: list[EngineType] = ["in-memory", "streaming"]


def _key_frames() -> dict[str, pl.DataFrame]:
    # Outer keys repeat with different payloads, one is unmatched (2), one is
    # null. Inner rows repeat within a key (1), hold keys the outer frame lacks
    # (4, 9), a null key and an all-null value group (5). The inner frame is
    # over twice the outer one, so the aggregate is restricted to the outer keys.
    return {
        "o": pl.DataFrame(
            {
                "k": [1, 1, 2, 3, 5, None],
                "j": ["x", "y", "x", "x", "x", "x"],
                "p": ["a", "b", "c", "d", "e", "f"],
                "s": [5, 15, 0, 100, 1, 1],
            }
        ),
        "i": pl.DataFrame(
            {
                "k": [1, 1, 1, 3, 4, 5, None, 4, 9, 9, 4, 9],
                "j": ["x", "x", None, "x", "x", "x", "x", "x", "x", "x", "x", "x"],
                "v": [10, None, 7, 30, 40, None, 50, 41, 90, 91, 42, 92],
            },
            schema={"k": pl.Int32, "j": pl.String, "v": pl.Int64},
        ),
    }


@pytest.mark.parametrize(
    ("agg", "expected"),
    [
        ("COUNT(*)", [3, 3, 0, 1, 1, 0]),
        ("COUNT(v)", [2, 2, 0, 1, 0, 0]),
        ("SUM(v)", [17, 17, None, 30, None, None]),
        ("MIN(v)", [7, 7, None, 30, None, None]),
        ("MAX(v)", [10, 10, None, 30, None, None]),
        ("AVG(v)", [8.5, 8.5, None, 30.0, None, None]),
        ("0.5 * SUM(v)", [8.5, 8.5, None, 15.0, None, None]),
        ("SUM(v) FILTER (WHERE v > 8)", [10, 10, None, 30, None, None]),
        ("MAX(CAST(v AS VARCHAR))", ["7", "7", None, "30", None, None]),
    ],
)
def test_correlated_aggregate_single_key(agg: str, expected: list[Any]) -> None:
    assert_sql_matches(
        frames=_key_frames(),
        query=f"SELECT p, (SELECT {agg} FROM i WHERE i.k = o.k) AS r FROM o ORDER BY p",
        compare_with="duckdb",
        expected={"p": list("abcdef"), "r": expected},
        engines=ENGINES,
    )


def test_correlated_aggregate_result_dtypes() -> None:
    with pl.SQLContext(frames=_key_frames()) as ctx:
        schema = ctx.execute(
            "SELECT p, "
            "(SELECT COUNT(*) FROM i WHERE i.k = o.k) AS c, "
            "(SELECT SUM(v) FROM i WHERE i.k = o.k) AS s, "
            "(SELECT AVG(v) FROM i WHERE i.k = o.k) AS a FROM o"
        ).collect_schema()
    assert schema == pl.Schema(
        {"p": pl.String, "c": pl.Int64, "s": pl.Int64, "a": pl.Float64}
    )


@pytest.mark.parametrize(
    "correlation",
    [
        "i.k = o.k AND i.j = o.j",
        "o.k = i.k AND o.j = i.j",
        "i.j = o.j AND i.k = o.k",
        # the same key pair spelled twice
        "i.k = o.k AND i.j = o.j AND o.k = i.k",
    ],
)
def test_correlated_aggregate_composite_key(correlation: str) -> None:
    # a partially null composite key never matches
    assert_sql_matches(
        frames=_key_frames(),
        query=(
            f"SELECT p, (SELECT SUM(v) FROM i WHERE {correlation}) AS r "
            "FROM o ORDER BY p"
        ),
        compare_with="duckdb",
        expected={"p": list("abcdef"), "r": [10, None, None, 30, None, None]},
        engines=ENGINES,
    )


@pytest.mark.parametrize(
    ("outer", "inner", "expected"),
    [
        # empty outer
        ([], [1, 2], []),
        # empty inner
        ([1, 2], [], [0, 0]),
        # disjoint keys
        ([1, 2], [3, 4], [0, 0]),
        # both empty
        ([], [], []),
    ],
)
def test_correlated_aggregate_empty_or_disjoint_inputs(
    outer: list[int], inner: list[int], expected: list[int]
) -> None:
    frames = {
        "o": pl.DataFrame({"k": outer}, schema={"k": pl.Int64}),
        "i": pl.DataFrame({"k": inner}, schema={"k": pl.Int64}),
    }
    assert_sql_matches(
        frames=frames,
        query="SELECT k, (SELECT COUNT(*) FROM i WHERE i.k = o.k) AS c FROM o ORDER BY k",
        compare_with="duckdb",
        expected={"k": outer, "c": expected},
        engines=ENGINES,
    )


@pytest.mark.parametrize(
    "agg",
    [
        "COUNT(*) + 1",
        "COALESCE(SUM(v), 0)",
        "COALESCE(MAX(v), -1)",
        "COUNT(DISTINCT v)",
        "COUNT(*) FILTER (WHERE v > 8)",
        "COUNT(*) * 2 + COALESCE(SUM(v), 0)",
        "CASE WHEN COUNT(*) = 0 THEN 'none' ELSE 'some' END",
        "SUM(v) + 1",
    ],
)
@pytest.mark.parametrize(
    "correlation",
    [
        "i.k = o.k",
        # not an equality, so this takes the row-index path
        "i.k <= o.k AND i.k >= o.k",
    ],
)
def test_correlated_aggregate_expression_over_no_match(
    agg: str, correlation: str
) -> None:
    # An outer row without inner rows gets the projection's value over no rows.
    assert_sql_matches(
        frames=_key_frames(),
        query=(
            f"SELECT p, (SELECT {agg} FROM i WHERE {correlation}) AS r "
            "FROM o ORDER BY p"
        ),
        compare_with="duckdb",
        engines=ENGINES,
    )


def test_correlated_aggregate_expression_over_no_match_in_where() -> None:
    assert_sql_matches(
        frames=_key_frames(),
        query=(
            "SELECT p FROM o "
            "WHERE (SELECT COALESCE(MAX(v), 0) FROM i WHERE i.k = o.k) = 0 ORDER BY p"
        ),
        compare_with="duckdb",
        expected={"p": ["c", "e", "f"]},
        engines=ENGINES,
    )


def test_correlated_aggregate_fallible_expression_only_over_outer_rows() -> None:
    # The cast fails over no rows. That value is only computed for outer rows
    # without inner rows, so the query fails only when such a row exists.
    query = (
        "SELECT k, (SELECT CAST(CASE WHEN COUNT(*) = 0 THEN 'x' ELSE '1' END AS INT) "
        "FROM i WHERE i.k = o.k) AS r FROM o ORDER BY k"
    )
    inner = pl.DataFrame({"k": [1, 1, 2]})
    assert_sql_matches(
        frames={"o": pl.DataFrame({"k": [1, 2]}), "i": inner},
        query=query,
        compare_with="duckdb",
        expected={"k": [1, 2], "r": [1, 1]},
        engines=ENGINES,
    )
    with pytest.raises(pl.exceptions.InvalidOperationError):
        pl.SQLContext(o=pl.DataFrame({"k": [1, 3]}), i=inner).execute(query, eager=True)


@pytest.mark.parametrize(
    ("agg", "expected"),
    [
        # a matched group whose cast gives NULL keeps it
        ("TRY_CAST(COUNT(*) AS TINYINT)", [None, 0]),
        # the 0 is cast like any other count
        ("CAST(CAST(COUNT(*) AS DECIMAL(10, 2)) AS VARCHAR)", ["128.00", "0.00"]),
    ],
)
def test_correlated_aggregate_cast_count_over_no_match(
    agg: str, expected: list[Any]
) -> None:
    assert_sql_matches(
        frames={"o": pl.DataFrame({"k": [1, 2]}), "i": pl.DataFrame({"k": [1] * 128})},
        query=f"SELECT k, (SELECT {agg} FROM i WHERE i.k = o.k) AS r FROM o ORDER BY k",
        compare_with="duckdb",
        expected={"k": [1, 2], "r": expected},
        engines=ENGINES,
    )


@pytest.mark.parametrize("agg", ["COUNT(*) OVER ()", "COUNT(*) OVER () + 1"])
def test_correlated_window_is_not_an_aggregate(agg: str) -> None:
    # A window gives a value per inner row, so this is not lowered as an
    # aggregate, which would hide that a key has more than one row.
    with pytest.raises(pl.exceptions.SQLInterfaceError):
        pl.SQLContext(
            o=pl.DataFrame({"k": [1, 2]}), i=pl.DataFrame({"k": [1, 1]})
        ).execute(
            f"SELECT k, (SELECT {agg} FROM i WHERE i.k = o.k) AS r FROM o",
            eager=True,
        )


def test_correlated_aggregate_strict_cast_only_over_matched_rows() -> None:
    # The inner group no outer row asks for holds a value the aggregate can't
    # cast; the subquery is never evaluated for that group.
    frames = {
        "o": pl.DataFrame({"k": [1, 2]}),
        "i": pl.DataFrame({"k": [1, 1, 3, 3], "v": ["10", "20", "x", "30"]}),
    }
    assert_sql_matches(
        frames=frames,
        query=(
            "SELECT k, (SELECT SUM(CAST(v AS INT)) FROM i WHERE i.k = o.k) AS r "
            "FROM o ORDER BY k"
        ),
        compare_with=None,
        expected={"k": [1, 2], "r": [30, None]},
        engines=ENGINES,
    )


def test_correlated_aggregate_row_dependent_inner_source() -> None:
    # The inner relation is a lazy plan whose values depend on the rows around
    # them; restricting it to the outer keys must not change what it holds.
    inner = pl.LazyFrame({"k": [3, 1, 3, 1, 2], "v": [1, 1, 1, 1, 1]}).with_columns(
        pl.col("v").cum_sum().alias("v")
    )
    frames: dict[str, pl.DataFrame | pl.LazyFrame] = {
        "o": pl.DataFrame({"k": [1, 3]}),
        "i": inner,
    }
    assert_sql_matches(
        frames=frames,
        query=(
            "SELECT k, (SELECT SUM(v) FROM i WHERE i.k = o.k) AS r FROM o ORDER BY k"
        ),
        compare_with="duckdb",
        expected={"k": [1, 3], "r": [6, 4]},
        engines=ENGINES,
    )


def test_correlated_aggregate_reused_across_clauses() -> None:
    # One subquery in WHERE, SELECT and HAVING is lowered once, over one cached
    # outer input.
    frames = _key_frames()
    sub = "(SELECT SUM(v) FROM i WHERE i.k = o.k)"
    query = (
        f"SELECT k, {sub} AS a, MAX(s) AS m FROM o WHERE {sub} > 10 "
        f"GROUP BY k HAVING {sub} < 100 ORDER BY k"
    )
    with pl.SQLContext(frames=frames) as ctx:
        plan = ctx.execute(query).explain(optimized=False)
    assert _decorrelation_count(ctx, query) == 1
    assert len(set(re.findall(r"CACHE\[id: ([^\]]+)\]", plan))) == 1
    assert_sql_matches(
        frames=frames,
        query=query,
        compare_with="duckdb",
        expected={"k": [1, 3], "a": [17, 30], "m": [15, 100]},
        engines=ENGINES,
    )


def test_correlated_aggregates_several_over_one_outer() -> None:
    assert_sql_matches(
        frames=_key_frames(),
        query="""
            SELECT p,
              (SELECT SUM(v) FROM i WHERE i.k = o.k) AS a,
              (SELECT MAX(v) FROM i WHERE i.k = o.k) AS b,
              (SELECT COUNT(*) FROM i WHERE i.j = o.j) AS c,
              (SELECT COUNT(*) FROM o AS x WHERE x.k = o.k) AS d
            FROM o ORDER BY p
        """,
        compare_with="duckdb",
        expected={
            "p": list("abcdef"),
            "a": [17, 17, None, 30, None, None],
            "b": [10, 10, None, 30, None, None],
            "c": [11, 0, 11, 11, 11, 11],
            "d": [2, 2, 1, 1, 1, 0],
        },
        engines=ENGINES,
    )
    with pl.SQLContext(frames=_key_frames()) as ctx:
        out = ctx.execute("SELECT (SELECT SUM(v) FROM i WHERE i.k = o.k) AS a FROM o")
    assert out.collect_schema().names() == ["a"]


@pytest.mark.parametrize(
    "where",
    [
        # the selective conjuncts in either order around the scalar comparison
        "j = 'x' AND s > (SELECT SUM(v) FROM i WHERE i.k = o.k) AND k IN (SELECT k FROM i WHERE v > 20)",
        "k IN (SELECT k FROM i WHERE v > 20) AND s > (SELECT SUM(v) FROM i WHERE i.k = o.k) AND j = 'x'",
        "(j = 'x' AND (k IN (SELECT k FROM i WHERE v > 20))) AND s > (SELECT SUM(v) FROM i WHERE i.k = o.k)",
        # a disjunction and a negation aren't split
        "j = 'y' OR s > (SELECT SUM(v) FROM i WHERE i.k = o.k)",
        "NOT (j = 'x' AND s > (SELECT SUM(v) FROM i WHERE i.k = o.k))",
        # a conjunct reading the scalar result stays after it
        "s > (SELECT SUM(v) FROM i WHERE i.k = o.k) AND (SELECT SUM(v) FROM i WHERE i.k = o.k) < 100",
        "EXISTS (SELECT 1 FROM i WHERE i.k = o.k AND v > 8) AND s > (SELECT MIN(v) FROM i WHERE i.k = o.k)",
        "k NOT IN (SELECT k FROM i WHERE v > 35) AND s > (SELECT MIN(v) FROM i WHERE i.k = o.k)",
        "s = (SELECT MAX(s) FROM o) AND s > (SELECT MIN(v) FROM i WHERE i.k = o.k)",
        "1 = 1 AND s > (SELECT MIN(v) FROM i WHERE i.k = o.k)",
    ],
)
def test_correlated_aggregate_where_conjunct_scheduling(where: str) -> None:
    assert_sql_matches(
        frames=_key_frames(),
        query=f"SELECT p FROM o WHERE {where} ORDER BY p",
        compare_with="duckdb",
        engines=ENGINES,
    )


def _assert_restricted_to_outer_keys(plan: str) -> None:
    (result_col,) = set(re.findall(r"__POLARS_CORR__POLARS_TMP_SQL_\d+_res", plan))
    lines = plan.splitlines()
    agg_input = None
    for idx, line in enumerate(lines):
        if line.strip().startswith("AGGREGATE") and result_col in lines[idx + 1]:
            from_line = lines[idx + 2]
            assert from_line.strip() == "FROM"
            indent = len(from_line) - len(from_line.lstrip())
            body = []
            for below in lines[idx + 3 :]:
                if below.strip() and len(below) - len(below.lstrip()) < indent:
                    break
                body.append(below)
            agg_input = "\n".join(body)
            break
    assert agg_input is not None, plan
    # the aggregate reads a semi join against the cached outer input...
    assert agg_input.lstrip().startswith("SEMI JOIN:")
    cache_ids = re.findall(r"CACHE\[id: ([^\]]+)\]", agg_input)
    assert len(cache_ids) == 1
    # ...and that cache is the one the aggregate result is joined back onto
    assert plan.count(f"CACHE[id: {cache_ids[0]}]") == 2


def _tpch_q20_frames() -> dict[str, pl.LazyFrame]:
    return {
        "part": pl.LazyFrame(
            {"p_partkey": [1, 2, 3], "p_name": ["forest a", "b", "forest c"]}
        ),
        "partsupp": pl.LazyFrame(
            {
                "ps_partkey": [1, 1, 2, 3],
                "ps_suppkey": [10, 20, 10, 30],
                "ps_availqty": [100, 1, 100, 100],
            }
        ),
        "lineitem": pl.LazyFrame(
            {
                "l_partkey": [1, 1, 2, 3, 3, 2, 2, 3, 1],
                "l_suppkey": [10, 20, 10, 30, 30, 10, 10, 30, 20],
                "l_quantity": [10, 10, 1000, 300, 10, 5, 5, 1, 1],
                "l_shipdate": pl.Series(
                    [
                        "1994-06-01",
                        "1994-06-01",
                        "1994-06-01",
                        "1994-06-01",
                        "1995-06-01",
                        "1994-07-01",
                        "1994-08-01",
                        "1993-01-01",
                        "1996-01-01",
                    ]
                ).str.to_date(),
            }
        ),
        "supplier": pl.LazyFrame(
            {
                "s_suppkey": [10, 20, 30],
                "s_name": ["s10", "s20", "s30"],
                "s_address": ["a10", "a20", "a30"],
                "s_nationkey": [1, 1, 2],
            }
        ),
        "nation": pl.LazyFrame({"n_nationkey": [1, 2], "n_name": ["CANADA", "PERU"]}),
    }


TPCH_Q20 = """
    SELECT s_name, s_address FROM supplier, nation
    WHERE s_suppkey IN (
        SELECT ps_suppkey FROM partsupp
        WHERE ps_partkey IN (SELECT p_partkey FROM part WHERE p_name LIKE 'forest%')
          AND ps_availqty > (
            SELECT 0.5 * SUM(l_quantity) FROM lineitem
            WHERE l_partkey = ps_partkey AND l_suppkey = ps_suppkey
              AND l_shipdate >= DATE '1994-01-01'
              AND l_shipdate < DATE '1994-01-01' + INTERVAL '1' YEAR
          )
    )
    AND s_nationkey = n_nationkey AND n_name = 'CANADA'
    ORDER BY s_name
"""


def test_correlated_aggregate_restricted_by_filtered_outer_plan() -> None:
    # The lineitem aggregate reads only the part/supplier keys of the forest
    # parts, without the query being rewritten.
    with pl.SQLContext(frames=_tpch_q20_frames()) as ctx:
        lf = ctx.execute(TPCH_Q20)
    for plan in (
        lf.explain(optimized=False),
        lf.explain(),
        lf.explain(optimizations=pl.QueryOptFlags(join_order=False)),
    ):
        _assert_restricted_to_outer_keys(plan)
    # the forest-parts restriction sits below the cache the aggregate reads
    plan = lf.explain(optimized=False)
    cache_line = plan.index("CACHE[id:")
    assert "p_name" in plan[cache_line:]
    assert_sql_matches(
        frames=_tpch_q20_frames(),
        query=TPCH_Q20,
        compare_with="duckdb",
        expected={"s_name": ["s10"], "s_address": ["a10"]},
        engines=ENGINES,
    )


def test_correlated_aggregate_not_restricted_by_larger_outer() -> None:
    # The semi join only pays off when the inner frame is well over twice the
    # outer one; here the outer frame is the larger one.
    frames = {
        "o": pl.DataFrame({"k": list(range(10)), "s": list(range(10))}),
        "i": pl.DataFrame({"k": [1, 2, 3], "v": [10, 20, 30]}),
    }
    query = "SELECT k, (SELECT SUM(v) FROM i WHERE i.k = o.k) AS r FROM o ORDER BY k"
    with pl.SQLContext(frames=frames) as ctx:
        plan = ctx.execute(query).explain(optimized=False)
    assert "SEMI JOIN" not in plan
    assert "CACHE" not in plan
    assert_sql_matches(
        frames=frames,
        query=query,
        compare_with="duckdb",
        expected={"k": list(range(10)), "r": [None, 10, 20, 30] + [None] * 6},
        engines=ENGINES,
    )


def test_correlated_aggregate_inequality_per_distinct_key() -> None:
    with pl.SQLContext(frames=_key_frames()) as ctx:
        plan = ctx.execute(
            "SELECT p, (SELECT SUM(v) FROM i WHERE i.k < o.k) AS r FROM o"
        ).explain(optimized=False)
    assert "SEMI JOIN" not in plan
    assert "UNIQUE" in plan
    assert "_idx" not in plan


@pytest.mark.parametrize("predicate", ["i.k + 1 = o.k", "i.k = ABS(o.k)"])
def test_correlated_aggregate_computed_equality_per_row(predicate: str) -> None:
    with pl.SQLContext(frames=_key_frames()) as ctx:
        plan = ctx.execute(
            f"SELECT p, (SELECT SUM(v) FROM i WHERE {predicate}) AS r FROM o"
        ).explain(optimized=False)
    assert "UNIQUE" not in plan
    assert "_idx" in plan


def _counting_source(
    df: pl.DataFrame, on_batch: Callable[[pl.DataFrame], None]
) -> pl.LazyFrame:
    from polars.io.plugins import register_io_source

    def source(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        _n_rows: int | None,
        _batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        for offset in range(0, df.height, 10_000):
            batch = df.slice(offset, 10_000)
            if predicate is not None:
                batch = batch.filter(predicate)
            if with_columns is not None:
                batch = batch.select(with_columns)
            on_batch(batch)
            yield batch

    return register_io_source(source, schema=df.schema, is_pure=True)


def test_correlated_aggregate_unknown_outer_size_not_restricted(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    # A source without a row count could be arbitrarily large, so the aggregate
    # is not restricted to its keys: caching it would read it whole before a
    # LIMIT could stop it.
    # The join may sample this many rows of the outer before the LIMIT applies.
    plmonkeypatch.setenv("POLARS_JOIN_SAMPLE_LIMIT", "1000")
    outer = pl.DataFrame({"k": range(2_000_000), "s": range(2_000_000)})
    yielded = 0

    def count(batch: pl.DataFrame) -> None:
        nonlocal yielded
        yielded += batch.height

    frames = {
        "o": _counting_source(outer, count),
        "i": pl.DataFrame({"k": [0, 1, 2, 3], "v": [10, 20, 30, 40]}),
    }
    query = "SELECT k, (SELECT SUM(v) FROM i WHERE i.k = o.k) AS r FROM o LIMIT 1"
    with pl.SQLContext(frames=frames) as ctx:
        lf = ctx.execute(query)
    assert "CACHE" not in lf.explain(optimized=False)
    yielded = 0
    assert lf.collect(engine="streaming").height == 1
    assert 0 < yielded < outer.height


def test_correlated_aggregate_outer_read_once(tmp_path: Path) -> None:
    # Both consumers of the cached outer frame read one evaluation of it: the
    # outer scan is planned once and every result row is produced once.
    path = tmp_path / "o.parquet"
    pl.DataFrame({"k": [1, 2, 3], "s": [5, 50, 500]}).write_parquet(path)
    frames = {
        "o": pl.scan_parquet(path),
        "i": pl.DataFrame({"k": [1, 1, 3, 4, 5, 6, 7], "v": [10, 20, 30, 40, 1, 1, 1]}),
    }
    query = (
        "SELECT k, s FROM o WHERE s > (SELECT SUM(v) FROM i WHERE i.k = o.k) ORDER BY k"
    )
    with pl.SQLContext(frames=frames) as ctx:
        lf = ctx.execute(query)
    plan = lf.explain()
    assert plan.count("Parquet SCAN") == 1
    assert len(set(re.findall(r"CACHE\[id: ([^\]]+)\]", plan))) == 1
    for engine in ENGINES:
        # the unmatched key compares against NULL and is dropped
        assert lf.collect(engine=engine).to_dict(as_series=False) == {
            "k": [3],
            "s": [500],
        }


@pytest.mark.parametrize("reverse", [False, True])
def test_correlated_aggregate_fallible_predicate_stays_after_scalar_filter(
    reverse: bool,
) -> None:
    # The strict cast fails on the row the scalar comparison removes, so it is
    # not moved ahead of the scalar lowering.
    frames = {
        "o": pl.DataFrame({"k": [1, 2], "s": ["10", "bad"]}),
        "i": pl.DataFrame({"k": [1, 1, 2, 2, 3, 3], "v": [10, 10, -10, -10, 1, 1]}),
    }
    predicates = ["CAST(s AS INT) > 0", "(SELECT SUM(v) FROM i WHERE i.k = o.k) > 0"]
    if reverse:
        predicates.reverse()
    assert_sql_matches(
        frames=frames,
        query="SELECT k FROM o WHERE " + " AND ".join(predicates) + " ORDER BY k",
        compare_with=None,
        expected={"k": [1]},
        engines=ENGINES,
    )


def test_correlated_aggregate_fallible_membership_key_stays_residual() -> None:
    frames = {
        "o": pl.DataFrame({"k": [1, 2], "s": ["10", "bad"]}),
        "i": pl.DataFrame({"k": [1, 1, 2, 2, 3, 3], "v": [10, 10, -10, -10, 1, 1]}),
    }
    query = (
        "SELECT k FROM o WHERE CAST(s AS INT) IN (SELECT v FROM i) "
        "AND (SELECT SUM(v) FROM i WHERE i.k = o.k) > 0 ORDER BY k"
    )
    with pl.SQLContext(frames=frames) as ctx:
        plan = ctx.execute(query).explain(optimized=False)
    # the membership join sits above the scalar lowering's cache
    assert plan.index("SEMI JOIN") < plan.index("CACHE")


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        ("{sum} = {max}", [2, 3]),
        ("{sum} IN (SELECT v FROM i)", [2, 3]),
        ("k + {sum} = (SELECT MAX(v) FROM i)", []),
        ("CASE WHEN k > 1 THEN {sum} ELSE 0 END = (SELECT MAX(v) FROM i)", [3]),
    ],
)
def test_correlated_aggregate_inside_membership_key(
    condition: str, expected: list[int]
) -> None:
    # A membership key holding a correlated scalar subquery is lowered first.
    condition = condition.format(
        sum="(SELECT SUM(v) FROM i WHERE i.k = o.k)",
        max="(SELECT MAX(v) FROM i WHERE i.k = o.k)",
    )
    assert_sql_matches(
        frames={
            "o": pl.DataFrame({"k": [1, 2, 3]}),
            "i": pl.DataFrame({"k": [1, 1, 2, 2, 3, 3], "v": [1, 2, 4, 0, 5, 0]}),
        },
        query=f"SELECT k FROM o WHERE {condition} ORDER BY k",
        compare_with="duckdb",
        expected={"k": expected},
        engines=ENGINES,
    )


@pytest.mark.parametrize(
    "membership",
    [
        "k IN (SELECT k FROM i WHERE v < s)",
        "k NOT IN (SELECT k FROM i WHERE v < s)",
        "s = (SELECT MAX(v) FROM i WHERE v < s)",
    ],
)
@pytest.mark.parametrize("with_scalar", [False, True])
def test_membership_subquery_correlated_by_unqualified_outer_column(
    membership: str, with_scalar: bool
) -> None:
    # `s` is an outer column; only the decorrelation, not the uncorrelated
    # rewrite, can resolve it.
    where = membership
    if with_scalar:
        where += " AND (SELECT COUNT(*) FROM i WHERE i.k = o.k) > 0"
    assert_sql_matches(
        frames={
            "o": pl.DataFrame({"k": [1, 2, 3], "s": [15, 5, 100]}),
            "i": pl.DataFrame({"k": [1, 1, 2, 3, 3, 3], "v": [10, 20, 30, 40, 1, 2]}),
        },
        query=f"SELECT k FROM o WHERE {where} ORDER BY k",
        compare_with="duckdb",
        engines=ENGINES,
    )


def test_correlated_aggregate_one_outer_column_in_two_key_pairs() -> None:
    frames = {
        "o": pl.DataFrame({"k": [1, 2]}),
        "i": pl.DataFrame(
            {
                "a": [1, 1, 1, 2, 2, 9],
                "b": [1, 2, 1, 2, 1, 9],
                "v": [10, 20, 30, 40, 50, 60],
            }
        ),
    }
    assert_sql_matches(
        frames=frames,
        query=(
            "SELECT k, (SELECT SUM(v) FROM i WHERE i.a = o.k AND i.b = o.k) AS s "
            "FROM o ORDER BY k"
        ),
        compare_with="duckdb",
        expected={"k": [1, 2], "s": [40, 40]},
        engines=ENGINES,
    )


@pytest.mark.parametrize("engine", ENGINES)
def test_correlated_aggregate_limit_and_empty_results(engine: EngineType) -> None:
    # A shared outer input must not stall a query that stops early or yields nothing.
    frames = {
        "o": pl.DataFrame({"k": list(range(300)), "s": list(range(300))}),
        "i": pl.DataFrame({"k": list(range(0, 2000, 2)), "v": [1] * 1000}),
    }
    with pl.SQLContext(frames=frames) as ctx:
        limited = ctx.execute(
            "SELECT k, (SELECT SUM(v) FROM i WHERE i.k = o.k) AS r FROM o ORDER BY k LIMIT 2"
        ).collect(engine=engine)
        assert limited.to_dict(as_series=False) == {"k": [0, 1], "r": [1, None]}
        empty = ctx.execute(
            "SELECT k FROM o WHERE s < 0 AND s > (SELECT SUM(v) FROM i WHERE i.k = o.k)"
        ).collect(engine=engine)
        assert empty.height == 0
        none_match = ctx.execute(
            "SELECT k, (SELECT SUM(v) FROM i WHERE i.k = o.k) AS r FROM o WHERE k < 0"
        ).collect(engine=engine)
        assert none_match.height == 0


def _supply_frames() -> dict[str, pl.LazyFrame]:
    # part 2 is listed twice, so the outer join pairs each of its supplies with two
    # part rows
    return {
        "part": pl.LazyFrame(
            {"p_partkey": [1, 2, 2, 3, 4], "p_size": [15, 15, 15, 15, 1]}
        ),
        "partsupp": pl.LazyFrame(
            {
                "ps_partkey": [1, 1, 2, 2, 2, 3, 3, 4],
                "ps_suppkey": [10, 20, 10, 20, 30, 20, 30, 10],
                "ps_supplycost": [5.0, 3.0, 7.0, 7.0, 9.0, 4.0, 1.0, 2.0],
            }
        ),
        "supplier": pl.LazyFrame({"s_suppkey": [10, 20, 30], "s_nationkey": [1, 2, 1]}),
        "nation": pl.LazyFrame({"n_nationkey": [1, 2], "n_name": ["FRANCE", "PERU"]}),
    }


def _supply_query(subquery: str, op: str, extra: str = "") -> str:
    return f"""
        SELECT p_partkey, s_suppkey, ps_supplycost
        FROM part, partsupp, supplier, nation
        WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey
          AND p_size = 15 AND s_nationkey = n_nationkey AND n_name = 'FRANCE'
          AND ps_supplycost {op} ({subquery}) {extra}
        ORDER BY p_partkey, s_suppkey, ps_supplycost
    """


def _partsupp_scans(query: str) -> int:
    """Reads of partsupp: its scans, each read through a cache counted once."""
    with pl.SQLContext(frames=_supply_frames()) as ctx:
        lines = ctx.execute(query).explain().splitlines()
    scan = 'DF ["ps_partkey"'
    cache_ids = [re.search(r"CACHE\[id: ([^\]]+)\]", line) for line in lines]
    partsupp_caches = {
        cache.group(1)
        for cache, below in zip(cache_ids, [*lines[1:], ""], strict=True)
        if cache is not None and scan in below
    }
    direct = sum(
        scan in line and above is None
        for above, line in zip([None, *cache_ids], lines, strict=False)
    )
    cached = sum(
        cache is not None and cache.group(1) in partsupp_caches for cache in cache_ids
    )
    return direct + cached


SUPPLY_SUBQUERY = """
    SELECT {agg}(ps_supplycost) FROM partsupp, supplier, nation
    WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey
      AND s_nationkey = n_nationkey AND n_name = 'FRANCE'
"""


@pytest.mark.parametrize(
    ("subquery", "op"),
    [
        (SUPPLY_SUBQUERY.format(agg="MIN"), "="),
        (SUPPLY_SUBQUERY.format(agg="MAX"), "="),
        (SUPPLY_SUBQUERY.format(agg="2 * MIN"), "<"),
        # the same joins written with other aliases and qualified columns
        (
            """
            SELECT MIN(ps.ps_supplycost) FROM partsupp ps, supplier AS s, nation n
            WHERE n.n_name = 'FRANCE' AND s.s_nationkey = n.n_nationkey
              AND ps.ps_suppkey = s.s_suppkey AND ps.ps_partkey = part.p_partkey
            """,
            "=",
        ),
    ],
)
def test_correlated_aggregate_over_outer_join_tree(subquery: str, op: str) -> None:
    # The subquery repeats the outer joins of its relations, so its aggregate is
    # read from the outer join instead of joining its relations a second time.
    query = _supply_query(subquery, op)
    assert _partsupp_scans(query) == 1
    assert_sql_matches(
        frames=_supply_frames(),
        query=query,
        compare_with="duckdb",
        engines=ENGINES,
    )


@pytest.mark.parametrize(
    ("subquery", "extra"),
    [
        # a sum counts the supplies of part 2 twice over the outer join
        (SUPPLY_SUBQUERY.format(agg="SUM"), ""),
        # a filter the outer query doesn't apply
        (SUPPLY_SUBQUERY.format(agg="MIN") + " AND ps_supplycost > 4", ""),
        # the outer query's nation filter is missing
        (
            """
            SELECT MIN(ps_supplycost) FROM partsupp, supplier, nation
            WHERE p_partkey = ps_partkey AND s_suppkey = ps_suppkey
              AND s_nationkey = n_nationkey
            """,
            "",
        ),
        # the outer query links part to the supplier beyond the correlation
        (SUPPLY_SUBQUERY.format(agg="MIN"), "AND p_partkey * 10 < s_suppkey"),
        # correlated with the outer row's partsupp rather than its part
        (
            """
            SELECT MIN(ps2.ps_supplycost) FROM partsupp AS ps2
            WHERE ps2.ps_partkey = partsupp.ps_partkey
            """,
            "",
        ),
    ],
)
def test_correlated_aggregate_not_over_outer_join_tree(
    subquery: str, extra: str
) -> None:
    query = _supply_query(subquery, "<=", extra)
    assert _partsupp_scans(query) == 2
    assert_sql_matches(
        frames=_supply_frames(),
        query=query,
        compare_with="duckdb",
        engines=ENGINES,
    )


def test_correlated_avg_over_repeated_outer_rows() -> None:
    # The outer join repeats the row of `i` three times, and the mean of three
    # 0.1 values is not 0.1, so the average must come from `i` itself.
    frames = {
        "o": pl.DataFrame({"ok": [1, 1, 1]}),
        "i": pl.DataFrame({"ik": [1], "v": [0.1]}),
    }
    assert_sql_matches(
        frames=frames,
        query="""
            SELECT ok, v FROM o, i
            WHERE ok = ik AND v = (SELECT AVG(v) FROM i WHERE ik = ok)
        """,
        compare_with="duckdb",
        expected={"ok": [1, 1, 1], "v": [0.1, 0.1, 0.1]},
        engines=ENGINES,
    )


def _join_on_frames() -> dict[str, pl.DataFrame]:
    return {
        "a": pl.DataFrame({"id": [1, 2, 3, None], "v": [10, 20, 30, 40]}),
        "b": pl.DataFrame({"id": [1, 2, 3], "w": ["x", "y", "z"]}),
        # `b_id` 1 has one row, 2 has two rows, 3 has none.
        "c": pl.DataFrame(
            {"id": [1, 5, 6, 7], "b_id": [1, 2, 2, None], "name": ["p", "q", "r", "s"]}
        ),
        "d": pl.DataFrame({"x": [1, 5, 9], "y": [100, 200, 300]}),
    }


@pytest.mark.parametrize(
    "query",
    [
        "SELECT a.id, (SELECT c.id FROM c WHERE c.b_id = a.id AND c.id <> 6) AS x FROM a",
        "SELECT a.id, (SELECT upper(c.name) FROM c WHERE c.b_id = a.id AND c.id <> 6) AS x FROM a",
        "SELECT a.id, (SELECT 1 FROM c WHERE c.b_id = a.id AND c.id <> 6) AS x FROM a",
        "SELECT a.id, (SELECT DISTINCT c.b_id FROM c WHERE c.b_id = a.id) AS x FROM a",
        "SELECT a.id, (SELECT c.id FROM c WHERE c.b_id < a.id AND c.id = 1) AS x FROM a",
        "SELECT a.id FROM a WHERE a.v > (SELECT c.id FROM c WHERE c.b_id = a.id AND c.id <> 6)",
    ],
)
def test_correlated_scalar_subquery_without_aggregate(query: str) -> None:
    assert_sql_matches(
        frames=_join_on_frames(),
        query=query,
        compare_with="duckdb",
        check_row_order=False,
        engines=ENGINES,
    )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT a.id, (SELECT c.id FROM c WHERE c.b_id = a.id) AS x FROM a",
        "SELECT a.id, (SELECT 1 FROM c WHERE c.b_id = a.id) AS x FROM a",
        "SELECT a.id, (SELECT c.id FROM c WHERE c.b_id < a.id) AS x FROM a",
        "SELECT a.id FROM a LEFT JOIN b ON b.id = (SELECT c.id FROM c WHERE c.b_id = a.id)",
    ],
)
@pytest.mark.parametrize("engine", ENGINES)
def test_correlated_scalar_subquery_more_than_one_row(
    query: str, engine: EngineType
) -> None:
    ctx = pl.SQLContext(frames=_join_on_frames())
    with pytest.raises(pl.exceptions.ComputeError, match="single value"):
        ctx.execute(query).collect(engine=engine)


@pytest.mark.parametrize(
    "query",
    [
        # https://github.com/pola-rs/polars/issues/30117
        "SELECT a.id, b.w FROM a LEFT JOIN b ON b.id = (SELECT c.id FROM c WHERE c.b_id = a.id AND c.id <> 6)",
        "SELECT a.id, b.w FROM a JOIN b ON b.id = (SELECT COUNT(*) FROM c WHERE c.b_id = a.id)",
        "SELECT a.id, b.w FROM a RIGHT JOIN b ON b.id = (SELECT c.id FROM c WHERE c.b_id = a.id AND c.id <> 6)",
        "SELECT a.id, b.w FROM a FULL JOIN b ON b.id = (SELECT c.id FROM c WHERE c.b_id = a.id AND c.id <> 6)",
        # The subquery reads the right input.
        "SELECT a.id, b.w FROM a LEFT JOIN b ON a.id = (SELECT MAX(c.id) FROM c WHERE c.b_id = b.id)",
        # One conjunct is a join key, the other compares with a subquery.
        "SELECT a.id, b.w FROM a LEFT JOIN b ON a.id = b.id AND b.id <= (SELECT COUNT(*) FROM c WHERE c.b_id = a.id) + 1",
        # The right input is named in another case.
        "SELECT a.id, b.w FROM a LEFT JOIN b ON a.id = (SELECT MAX(c.id) FROM c WHERE c.b_id = B.id)",
        # Parentheses without an alias only group the joins.
        "SELECT a.id, d.y FROM (a JOIN b ON a.id = b.id) LEFT JOIN d ON d.x = (SELECT c.id FROM c WHERE c.b_id = b.id AND c.id <> 6)",
        # `b.id` has another name in the joined left input.
        "SELECT a.id, b.w, d.y FROM a JOIN b ON a.id = b.id LEFT JOIN d ON d.x = (SELECT c.id FROM c WHERE c.b_id = b.id AND c.id <> 6)",
    ],
)
def test_correlated_subquery_in_join_on(query: str) -> None:
    assert_sql_matches(
        frames=_join_on_frames(),
        query=query,
        compare_with="duckdb",
        check_row_order=False,
        engines=ENGINES,
    )


@pytest.mark.parametrize(
    "query",
    [
        # The `IN` operand reads one input and the subquery the other one.
        "SELECT a.id, d.y FROM a JOIN d ON d.x IN (SELECT c.id FROM c WHERE c.b_id = a.id)",
        "SELECT a.id, d.y FROM a LEFT JOIN d ON d.x IN (SELECT c.id FROM c WHERE c.b_id = a.id)",
        "SELECT a.id, d.y FROM a RIGHT JOIN d ON d.x IN (SELECT c.id FROM c WHERE c.b_id = a.id)",
        "SELECT a.id, d.y FROM a LEFT JOIN d ON a.id IN (SELECT c.b_id FROM c WHERE c.id = d.x)",
        "SELECT a.id, d.y FROM a LEFT JOIN d ON d.x + 1 IN (SELECT c.id + 1 FROM c WHERE c.b_id = a.id)",
        "SELECT a.id, d.y FROM a LEFT JOIN d ON d.y > 100 AND d.x IN (SELECT c.id FROM c WHERE c.b_id = a.id)",
        "SELECT * FROM a LEFT JOIN d ON d.x IN (SELECT DISTINCT c.id FROM c WHERE c.b_id = a.id)",
        # `EXISTS` reading both inputs.
        "SELECT a.id, d.y FROM a LEFT JOIN d ON EXISTS (SELECT 1 FROM c WHERE c.b_id = a.id AND c.id = d.x)",
        # The subquery reads a relation of the left input that is not its first.
        "SELECT a.id, b.w, d.y FROM a JOIN b ON a.id = b.id LEFT JOIN d ON d.x IN (SELECT c.id FROM c WHERE c.b_id = b.id)",
        # The rows of the subquery can't join onto an input that the join keeps.
        "SELECT a.id, d.x FROM a FULL JOIN d ON d.x IN (SELECT c.id FROM c WHERE c.b_id = a.id)",
        "SELECT a.id, d.x FROM a LEFT JOIN d ON d.x NOT IN (SELECT c.id FROM c WHERE c.b_id = a.id)",
        "SELECT a.id, d.x FROM a LEFT JOIN d ON d.x IN (SELECT c.id FROM c WHERE c.b_id > a.id)",
        # A window over the subquery's rows depends on the outer row.
        "SELECT a.id, d.x FROM a LEFT JOIN d ON d.x IN (SELECT ROW_NUMBER() OVER (ORDER BY c.id) FROM c WHERE c.b_id = a.id)",
    ],
)
def test_correlated_membership_in_join_on(query: str) -> None:
    assert_sql_matches(
        frames=_join_on_frames(),
        query=query,
        compare_with="sqlite",
        check_row_order=False,
        engines=ENGINES,
    )


@pytest.mark.slow
@pytest.mark.parametrize("join_type", ["JOIN", "LEFT JOIN", "RIGHT JOIN", "FULL JOIN"])
@pytest.mark.parametrize(
    "condition",
    [
        # The condition reads only the right input.
        "EXISTS (SELECT 1 FROM c WHERE c.b_id = b.id)",
        "NOT EXISTS (SELECT 1 FROM c WHERE c.b_id = b.id)",
        # The condition reads only the left input.
        "EXISTS (SELECT 1 FROM c WHERE c.b_id = a.id)",
        "a.id IN (SELECT c.b_id FROM c WHERE c.id > a.id)",
        "a.v = (SELECT MAX(c.id) * 10 FROM c WHERE c.b_id = a.id)",
        # Each conjunct reads one input.
        "EXISTS (SELECT 1 FROM c WHERE c.b_id = a.id) AND EXISTS (SELECT 1 FROM c WHERE c.b_id = b.id)",
        "b.id = a.id AND EXISTS (SELECT 1 FROM c WHERE c.b_id = a.id)",
        # The subquery's own `b` is not the joined `b`, so the condition reads only `a`.
        "a.id = (SELECT MAX(b.b_id) FROM c AS b WHERE b.b_id = a.id)",
    ],
)
@pytest.mark.parametrize("columns", ["a.id, b.w", "b.w"])
def test_correlated_one_input_condition_in_join_on(
    join_type: str, condition: str, columns: str
) -> None:
    assert_sql_matches(
        frames=_join_on_frames(),
        query=f"SELECT {columns} FROM a {join_type} b ON {condition}",
        compare_with="sqlite",
        check_row_order=False,
        engines=ENGINES,
    )


@pytest.mark.parametrize(
    "condition",
    [
        "a.v = (SELECT c.id * 10 FROM c WHERE c.b_id = a.id)",
        "a.id = (SELECT b.id FROM c AS b WHERE b.b_id = a.id)",
    ],
)
def test_correlated_one_input_condition_in_join_on_many_rows(condition: str) -> None:
    # `b_id` 2 has two rows of `c`.
    ctx = pl.SQLContext(frames=_join_on_frames())
    with pytest.raises(
        pl.exceptions.ComputeError, match="expected no or a single value"
    ):
        ctx.execute(f"SELECT a.id FROM a JOIN b ON {condition}").collect()


@pytest.mark.slow
@pytest.mark.parametrize("join_type", ["JOIN", "LEFT JOIN", "RIGHT JOIN", "FULL JOIN"])
@pytest.mark.parametrize(
    "condition",
    [
        # The subquery reads both inputs.
        "a.id = b.id AND b.id = (SELECT MIN(c.b_id) FROM c WHERE c.b_id = a.id AND c.name > b.w)",
        "b.id = (SELECT MAX(c.b_id) FROM c WHERE c.b_id <= a.id AND c.name > b.w)",
        "a.id = b.id AND EXISTS (SELECT 1 FROM c WHERE c.b_id = a.id AND c.id > b.id)",
        "a.id = b.id AND NOT EXISTS (SELECT 1 FROM c WHERE c.b_id = a.id AND c.id > b.id)",
        # An unqualified column of the right input.
        "b.id = (SELECT MIN(c.b_id) FROM c WHERE c.b_id >= a.id AND c.name > w)",
        # The subquery reads the input that the condition's own columns don't read.
        "b.id IN (SELECT c.b_id FROM c WHERE c.b_id < a.id + 1)",
        # The condition's own columns read both inputs.
        "a.id = b.id AND (a.v > 25 OR b.id = (SELECT MIN(c.b_id) FROM c WHERE c.id > a.id))",
        # Next to a condition that reads one input.
        "a.id = b.id AND EXISTS (SELECT 1 FROM c WHERE c.b_id = b.id) AND b.id IN (SELECT c.b_id FROM c WHERE c.id > a.id)",
        "a.id = b.id AND a.v IN (SELECT c.id * 10 FROM c) AND NOT EXISTS (SELECT 1 FROM c WHERE c.b_id = a.id AND c.id > b.id)",
        "a.id = b.id AND b.w IN (SELECT c.name FROM c) AND NOT EXISTS (SELECT 1 FROM c WHERE c.b_id = a.id AND c.id > b.id)",
    ],
)
@pytest.mark.parametrize("left", ["a", "a JOIN d ON a.id = d.x"])
def test_correlated_condition_reading_both_inputs_in_join_on(
    join_type: str, condition: str, left: str
) -> None:
    assert_sql_matches(
        frames=_join_on_frames(),
        query=f"SELECT a.id, a.v, b.id AS bid, b.w FROM {left} {join_type} b ON {condition}",
        compare_with="duckdb",
        check_row_order=False,
        engines=ENGINES,
    )


@pytest.mark.parametrize("join_type", ["JOIN", "LEFT JOIN"])
@pytest.mark.parametrize(
    "condition",
    [
        "a.k = b.k AND x IN (SELECT c.y FROM c WHERE c.k = a.k AND c.y > b.x)",
        "a.k = b.k AND EXISTS (SELECT 1 FROM c WHERE c.k = a.k AND c.y > b.x AND c.y > x)",
    ],
)
def test_correlated_condition_reading_both_inputs_in_join_on_ambiguous(
    join_type: str, condition: str
) -> None:
    frames = {
        "a": pl.DataFrame({"k": [1, 2], "x": [10, 20]}),
        "b": pl.DataFrame({"k": [1, 2], "x": [10, 21]}),
        "c": pl.DataFrame({"k": [1, 2], "y": [15, 25]}),
    }
    with pytest.raises(
        pl.exceptions.SQLInterfaceError, match='ambiguous reference to column "x"'
    ):
        pl.SQLContext(frames).execute(
            f"SELECT a.k FROM a {join_type} b ON {condition}"
        ).collect()


@pytest.mark.parametrize("join_type", ["JOIN", "LEFT JOIN", "RIGHT JOIN", "FULL JOIN"])
@pytest.mark.parametrize(
    "condition",
    [
        "id IN (SELECT c.b_id FROM c WHERE c.cid <= a.v + d.x)",
        "EXISTS (SELECT 1 FROM c WHERE c.b_id = id AND c.cid <= d.x + a.v)",
    ],
)
def test_correlated_condition_reading_both_inputs_in_join_on_after_using(
    join_type: str, condition: str
) -> None:
    # `id` is the merged key of the USING join, not ambiguous.
    assert_sql_matches(
        frames={
            "a": pl.DataFrame({"id": [1, 2, 3], "v": [1, 5, 9]}),
            "b": pl.DataFrame({"id": [1, 2, 3], "w": [1, 2, 3]}),
            "c": pl.DataFrame({"cid": [1, 5, 6, 7], "b_id": [1, 2, 2, 3]}),
            "d": pl.DataFrame({"x": [1, 5, 9]}),
        },
        query=f"SELECT a.id, d.x FROM a JOIN b USING (id) {join_type} d ON {condition}",
        compare_with="duckdb",
        check_row_order=False,
        engines=ENGINES,
    )


@pytest.mark.parametrize(
    "subquery",
    [
        "SELECT a.id FROM c",
        "WITH z AS (SELECT * FROM c) SELECT a.id FROM z",
        "SELECT a.id FROM c UNION ALL SELECT a.id FROM c",
        "SELECT x FROM (SELECT a.id AS x FROM c) AS t",
    ],
)
def test_join_on_subquery_struct_named_like_input_keeps_plan(subquery: str) -> None:
    # `a.id` is a field of the struct column `a` of `c`, not a column of the joined `a`.
    ctx = pl.SQLContext(
        frames={
            "a": pl.DataFrame({"k": [1, 2]}),
            "b": pl.DataFrame({"k": [1, 2], "x": [10, 20]}),
            "c": pl.DataFrame({"a": [{"id": 10}]}),
        }
    )
    plans = [
        re.sub(
            r"_POLARS_TMP_SQL_\d+|[0-9a-f]{8}-[0-9a-f-]{27}",
            "",
            ctx.execute(
                f"SELECT {alias}.k, b.x FROM a AS {alias} LEFT JOIN b "
                f"ON {alias}.k = b.k AND b.x IN ({subquery})"
            ).explain(),
        )
        for alias in ["a", "outer_a"]
    ]
    assert plans[0] == plans[1]


def test_join_on_subquery_alias_of_input_name_keeps_plan() -> None:
    # The `b` of the subquery is its own relation, not the joined `b`.
    ctx = pl.SQLContext(frames=_join_on_frames())
    plans = [
        re.sub(
            r"_POLARS_TMP_SQL_\d+|[0-9a-f]{8}-[0-9a-f-]{27}",
            "",
            ctx.execute(
                f"SELECT a.id FROM a LEFT JOIN b ON a.id = b.id AND a.v IN "
                f"(SELECT {alias}.id FROM c AS {alias} "
                f"WHERE EXISTS (SELECT 1 FROM d WHERE d.x = {alias}.id))"
            ).explain(),
        )
        for alias in ["b", "local_b"]
    ]
    assert plans[0] == plans[1]


def test_correlated_condition_reading_both_inputs_in_join_on_names() -> None:
    res = pl.SQLContext(frames=_join_on_frames()).execute(
        "SELECT * FROM a LEFT JOIN b ON a.id = b.id "
        "AND EXISTS (SELECT 1 FROM c WHERE c.b_id = a.id AND c.id >= b.id) ORDER BY a.v",
        eager=True,
    )
    assert res.columns == ["id", "v", "id:b", "w"]
    assert res.rows() == [
        (1, 10, 1, "x"),
        (2, 20, 2, "y"),
        (3, 30, None, None),
        (None, 40, None, None),
    ]


def _first_row_frames() -> dict[str, pl.DataFrame]:
    return {
        "a": pl.DataFrame({"id": [1, 2, 3, 4, 5], "k": [1, 2, 3, None, 1]}),
        "b": pl.DataFrame({"v": [10, 20, 30, None, 40], "w": [1, 2, 3, 4, 5]}),
        "c": pl.DataFrame(
            {
                "k": [1, 1, 1, 2, 2, None, 3],
                "x": [10, 30, 20, 40, None, 50, 30],
                "y": [3, None, 1, 2, 5, 1, None],
            }
        ),
    }


@pytest.mark.parametrize(
    "query",
    [
        "SELECT a.id, (SELECT c.x FROM c WHERE c.k = a.k ORDER BY c.y LIMIT 1) AS r FROM a",
        "SELECT a.id, (SELECT c.x FROM c WHERE c.k = a.k ORDER BY c.y DESC LIMIT 1) AS r FROM a",
        "SELECT a.id, (SELECT c.x FROM c WHERE c.k = a.k ORDER BY c.y NULLS FIRST LIMIT 1) AS r FROM a",
        "SELECT a.id, (SELECT c.x FROM c WHERE c.k = a.k ORDER BY c.y DESC, c.x LIMIT 1) AS r FROM a",
        "SELECT a.id, (SELECT c.x FROM c WHERE c.k = a.k ORDER BY 1 DESC NULLS LAST LIMIT 1) AS r FROM a",
        "SELECT a.id, (SELECT c.x AS xx FROM c WHERE c.k = a.k ORDER BY xx LIMIT 1) AS r FROM a",
        # `y` is the output alias, not the inner column `c.y`.
        "SELECT a.id, (SELECT c.x AS y FROM c WHERE c.k = a.k ORDER BY (y) LIMIT 1) AS r FROM a",
        "SELECT a.id, (SELECT c.y FROM c WHERE c.k = a.k ORDER BY c.x * 2 - c.y DESC NULLS LAST LIMIT 1) AS r FROM a",
        "SELECT a.id, (SELECT c.x FROM c WHERE c.k = a.k ORDER BY c.x FETCH FIRST 1 ROW ONLY) AS r FROM a",
        "SELECT a.id, (SELECT c.x FROM c WHERE c.k > a.k ORDER BY c.x DESC NULLS LAST LIMIT 1) AS r FROM a",
        "SELECT a.id, (SELECT DISTINCT c.x FROM c WHERE c.k = a.k ORDER BY c.x DESC NULLS LAST LIMIT 1) AS r FROM a",
        # An aggregate has one row, which `LIMIT 1` keeps.
        "SELECT a.id, (SELECT COUNT(*) FROM c WHERE c.k = a.k LIMIT 1) AS r FROM a",
        "SELECT a.id FROM a WHERE a.id * 10 = (SELECT c.x FROM c WHERE c.k = a.k ORDER BY c.x LIMIT 1)",
        "SELECT a.id, b.w FROM a LEFT JOIN b ON b.v = (SELECT c.x FROM c WHERE c.k = a.k ORDER BY c.y NULLS FIRST LIMIT 1)",
    ],
)
def test_correlated_scalar_subquery_first_row(query: str) -> None:
    assert_sql_matches(
        frames=_first_row_frames(),
        query=query,
        compare_with="duckdb",
        check_row_order=False,
        engines=ENGINES,
    )


@pytest.mark.parametrize("engine", ENGINES)
def test_correlated_scalar_subquery_first_row_unordered(engine: EngineType) -> None:
    # Without `ORDER BY`, any row of the outer row's group is right.
    frames = _first_row_frames()
    query = "SELECT a.id, a.k, (SELECT c.x FROM c WHERE c.k = a.k LIMIT 1) AS r FROM a"
    res = pl.SQLContext(frames).execute(query).collect(engine=engine)
    c_rows = frames["c"].select("k", "x").rows()
    for id, k, r in res.rows():
        values = [x for ck, x in c_rows if k is not None and ck == k]
        assert (r in values) if values else r is None, (id, r)


def test_correlated_scalar_subquery_ignores_unmatched_groups() -> None:
    # Key 2 and the NULL key have two rows each, but no outer row asks for them.
    assert_sql_matches(
        frames={
            "a": pl.DataFrame({"id": [1, 3]}),
            "c": pl.DataFrame({"k": [1, 2, 2, None, None], "v": [10, 20, 30, 1, 2]}),
        },
        query="SELECT a.id, (SELECT c.v FROM c WHERE c.k = a.id) AS v FROM a",
        compare_with="duckdb",
        check_row_order=False,
        expected={"id": [1, 3], "v": [10, None]},
        engines=ENGINES,
    )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT a.id FROM a WHERE a.id IN (SELECT b.id FROM b WHERE b.id IN (SELECT c.b_id FROM c WHERE c.b_id = a.id))",
        "SELECT a.id, d.x FROM a JOIN d ON d.x IN (SELECT c.id FROM c WHERE c.b_id IN (SELECT b.id FROM b WHERE b.id = a.id))",
        "SELECT a.id, d.x FROM a LEFT JOIN d ON EXISTS (SELECT 1 FROM c WHERE c.id = d.x AND c.b_id IN (SELECT b.id FROM b WHERE b.id = a.id))",
        # An aggregate is taken per value of the correlation key.
        "SELECT a.id, b.w FROM a LEFT JOIN b ON b.id = (SELECT c.b_id FROM c WHERE c.id = (SELECT MIN(d.x) FROM d WHERE d.x = a.id))",
        # The innermost subquery also reads the one around it, and counts each row once.
        "SELECT a.id, (SELECT COUNT(*) FROM c WHERE EXISTS (SELECT 1 FROM b WHERE b.id = c.b_id AND b.id = a.id)) AS n FROM a",
        "SELECT a.id, (SELECT c.id FROM c WHERE c.b_id IN (SELECT b.id FROM b WHERE b.id = a.id) ORDER BY c.id DESC LIMIT 1) AS x FROM a",
        "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.id >= (SELECT AVG(c.id) FROM c WHERE c.b_id = a.id))",
        # The first row of each key.
        "SELECT a.id, d.y FROM a LEFT JOIN d ON d.x IN (SELECT b.id FROM b WHERE b.id < (SELECT c.id FROM c WHERE c.b_id = a.id ORDER BY c.id DESC LIMIT 1))",
        "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM c WHERE c.id < (SELECT d.x FROM d WHERE d.y / 10 = a.v FETCH FIRST 1 ROW ONLY))",
        "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM c WHERE c.b_id IN (SELECT b.id FROM b WHERE b.id = a.id ORDER BY b.w DESC LIMIT 1))",
        # Three levels deep.
        "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.id IN (SELECT c.b_id FROM c WHERE c.id IN (SELECT d.x FROM d WHERE d.x * 10 = a.v)))",
        # A wildcard in the subquery around it.
        "SELECT a.id FROM a WHERE EXISTS (SELECT * FROM b WHERE b.id IN (SELECT c.b_id FROM c WHERE c.b_id = a.id))",
        # The outer column is compared with a subquery that reads the query around it.
        "SELECT a.id, d.y FROM a LEFT JOIN d ON d.x = (SELECT c.id FROM c WHERE a.id = (SELECT b.id FROM b WHERE b.id = c.b_id) ORDER BY c.id LIMIT 1)",
        "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a.id IN (SELECT c.b_id FROM c WHERE c.b_id = b.id))",
        # A subquery without FROM is its value.
        "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM c WHERE c.b_id = (SELECT a.id))",
        # An uncorrelated subquery next to an outer column.
        "SELECT a.id, d.y FROM a LEFT JOIN d ON d.x = (SELECT MIN(c.id) FROM c WHERE c.b_id = a.id % (SELECT COUNT(*) FROM b))",
        "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM c WHERE c.b_id = a.id - (SELECT MIN(b.id) FROM b) + 1)",
        # A filter other than an equality, where a repeated row of the query around it
        # doesn't change the result.
        "SELECT a.id FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE EXISTS (SELECT 1 FROM c WHERE c.b_id = b.id AND c.id > a.v / 5))",
        "SELECT a.id FROM a WHERE a.id IN (SELECT b.id FROM b WHERE b.id IN (SELECT c.b_id FROM c WHERE c.b_id > a.id))",
        "SELECT a.id, (SELECT b.w FROM b WHERE b.id IN (SELECT c.b_id FROM c WHERE c.id < a.v / 5) ORDER BY b.w DESC LIMIT 1) AS w FROM a",
        # A subquery in the condition of an inner join.
        "SELECT a.id, (SELECT MAX(d.y) FROM d JOIN b ON b.id = (SELECT MIN(c.b_id) FROM c WHERE c.id = a.id) WHERE d.x <= b.id * 4) AS m FROM a",
        "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM b JOIN c ON c.b_id = b.id AND c.id = (SELECT d.x FROM d WHERE d.x = a.id))",
        # Not moved into the query around them, but joined to the outer rows.
        "SELECT a.id FROM a WHERE a.id IN (SELECT b.id FROM b WHERE b.id NOT IN (SELECT c.b_id FROM c WHERE c.b_id = a.id))",
        "SELECT a.id FROM a WHERE a.id IN (SELECT b.id FROM b WHERE b.id = (SELECT COUNT(*) FROM c WHERE c.b_id = a.id))",
        "SELECT a.id, (SELECT c.id FROM c WHERE c.b_id = a.id ORDER BY c.id LIMIT 1 OFFSET 1) AS x FROM a",
        "SELECT a.id, (SELECT c.id FROM c WHERE c.b_id = a.id ORDER BY c.id * a.v LIMIT 1) AS x FROM a",
    ],
)
def test_correlated_subquery_reading_query_further_out(query: str) -> None:
    assert_sql_matches(
        frames=_join_on_frames(),
        query=query,
        compare_with="duckdb",
        check_row_order=False,
        engines=ENGINES,
    )


@pytest.mark.parametrize(
    "query",
    [
        # `a.b.id` is a struct field of `a`, not a column of the joined `b`.
        "SELECT a.id FROM a JOIN b ON a.id < (SELECT c.id FROM c WHERE c.b_id = a.b.id)",
        # The relations inside an aliased nested join are not resolved by name.
        "SELECT a.id FROM a JOIN (b JOIN d ON b.id = d.x) AS r ON a.id = (SELECT c.id FROM c WHERE c.b_id = b.id)",
        "SELECT d.x FROM (a JOIN b ON a.id = b.id) AS r JOIN d ON d.x = (SELECT c.id FROM c WHERE c.b_id = b.id)",
        "SELECT d.x FROM (a JOIN b ON a.id = b.id) AS r JOIN d ON d.x = (SELECT MIN(c.id) FROM c WHERE c.b_id = b.id AND c.id <= r.id + d.x)",
        "SELECT d.x FROM (a JOIN b ON a.id = b.id) AS r JOIN d ON b.id = (SELECT MIN(c.b_id) FROM c WHERE c.id <= r.id + d.x)",
        # A `b` declared deeper does not make the `b` of the subquery around it visible.
        "SELECT d.x FROM (a JOIN b ON a.id = b.id) AS r JOIN d ON d.x = (SELECT MIN(c.id) FROM c WHERE c.b_id = b.id AND c.id <= r.id + d.x AND EXISTS (SELECT 1 FROM c AS b WHERE b.id > 0))",
        # An aggregate that is unnested gives several rows.
        "SELECT a.id, (SELECT UNNEST(ARRAY_AGG(c.id)) FROM c WHERE c.b_id = a.id) FROM a",
        "SELECT a.id, (SELECT UNNEST(ARRAY_AGG(c.id)) FROM c WHERE c.b_id = a.id LIMIT 1) FROM a",
        # A correlated `ANY` is not supported, also not in parentheses.
        "SELECT a.id, a.id > ANY (((SELECT c.id FROM c WHERE c.b_id = a.id))) FROM a",
    ],
)
def test_correlated_subquery_unsupported(query: str) -> None:
    ctx = pl.SQLContext(frames=_join_on_frames())
    with pytest.raises(pl.exceptions.SQLInterfaceError):
        ctx.execute(query).collect()


def _nested_frames() -> dict[str, pl.DataFrame]:
    return {
        "a": pl.DataFrame({"id": [1, 2]}),
        "b": pl.DataFrame({"v": [10]}),
        "c": pl.DataFrame(
            {
                "k": [1, 1, 2],
                "v": [10, 20, 5],
                "p": ["x", "y", "x"],
                "s": [{"x": 7}, {"x": 8}, {"x": 9}],
            }
        ),
        "d": pl.DataFrame({"k": [1, 2], "v": [10, 20]}),
        # `a` is a struct column here, named like the relation `a`.
        "e": pl.DataFrame(
            {"k": [1, 1, 2], "v": [10, 20, 5], "a": [{"id": 1}, {"id": 1}, {"id": 2}]}
        ),
        "f": pl.DataFrame({"a": [{"id": 10}, {"id": 5}]}),
    }


@pytest.mark.parametrize(
    "query",
    [
        # `a.id` is a struct field of `e`, so the innermost subquery isn't correlated.
        "SELECT a.id, (SELECT COUNT(*) FROM b WHERE b.v IN (SELECT e.v FROM e WHERE a.id = e.k)) AS n FROM a",
        # The projection of EXISTS is ignored, also the struct field it reads.
        "SELECT a.id, d.k FROM a JOIN d ON EXISTS (SELECT 1 FROM b WHERE EXISTS (SELECT s.x FROM c WHERE c.k = a.id))",
        "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM b WHERE EXISTS (SELECT a.id FROM c WHERE c.k = a.id ORDER BY a.id LIMIT 1))",
        # The query around the subquery has a CTE, or no FROM.
        "SELECT a.id, (WITH t AS (SELECT * FROM d) SELECT COUNT(*) FROM t WHERE EXISTS (SELECT 1 FROM c WHERE c.k = t.k)) AS n FROM a",
        "SELECT a.id, (SELECT 1 WHERE EXISTS (SELECT 1 FROM c WHERE c.k = a.id AND c.v > 5)) AS x FROM a",
        # The moved subquery has subqueries of its own.
        "SELECT a.id, (SELECT COUNT(*) FROM b WHERE b.v IN (SELECT (SELECT MAX(d.v) FROM d WHERE d.k = c.k) FROM c WHERE c.k = a.id)) AS n FROM a",
        "SELECT a.id, (SELECT COUNT(*) FROM b WHERE b.v IN (SELECT c.v + (SELECT 5) FROM c WHERE c.k = a.id)) AS n FROM a",
        # `a.id` inside the moved subquery is the struct field of `f`.
        "SELECT a.id, (SELECT COUNT(*) FROM b WHERE b.v IN (SELECT (SELECT MIN(a.id) FROM (SELECT * FROM f)) FROM c WHERE c.k = a.id)) AS n FROM a",
        # A count over the rows of `b` that the subquery keeps.
        "SELECT a.id, (SELECT COUNT(*) FROM b WHERE EXISTS (SELECT 1 FROM c WHERE c.k = a.id AND c.v > 5)) AS n FROM a",
        "SELECT a.id FROM a WHERE EXISTS (SELECT COUNT(*) FROM b WHERE EXISTS (SELECT 1 FROM c WHERE c.k = a.id AND c.v > 5))",
        # An aggregate in the order makes EXISTS see one row.
        "SELECT a.id, (SELECT COUNT(*) FROM b WHERE EXISTS (SELECT 1 FROM c WHERE c.k = a.id ORDER BY COUNT(*))) AS n FROM a",
        # The outer column is read in a join.
        "SELECT a.id, (SELECT COUNT(*) FROM b WHERE EXISTS (SELECT 1 FROM c JOIN d ON d.k = a.id WHERE c.k = a.id)) AS n FROM a",
        # The derived table declares no `a`.
        "SELECT a.id, (SELECT COUNT(*) FROM b WHERE b.v IN (SELECT (SELECT a.id FROM (SELECT MIN(k) AS k FROM d)) FROM c WHERE c.k = a.id)) AS n FROM a",
        # A filter other than an equality repeats no rows.
        "SELECT a.id, (SELECT COUNT(*) FROM d WHERE EXISTS (SELECT 1 FROM c WHERE c.k = d.k AND c.v > a.id)) AS n FROM a",
        # The condition of an outer join reads the outer row.
        "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM b LEFT JOIN d ON d.k = (SELECT c.k FROM c WHERE c.v = a.id * 10))",
        # `a.id` in the condition reads the outer `a`, not the one joined after it.
        "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM b JOIN d ON d.k = (SELECT c.k FROM c WHERE c.v = a.id) JOIN d AS a ON a.k = d.k)",
        # The value is only computed for the rows that the filter keeps.
        "SELECT a.id, EXISTS (SELECT 1 FROM d WHERE d.k IN (SELECT ROW_NUMBER() OVER () FROM c WHERE c.v < a.id)) AS z FROM a",
        "SELECT a.id, EXISTS (SELECT 1 FROM d WHERE d.k IN (SELECT CAST(c.p AS INT) FROM c WHERE c.v < a.id)) AS z FROM a",
        "SELECT a.id, EXISTS (SELECT 1 FROM d WHERE CAST(d.v AS VARCHAR) IN (SELECT SUBSTRING(c.p FROM 1 FOR c.v - 15) FROM c WHERE c.v < a.id * 10)) AS z FROM a",
        # No column of the innermost FROM is read.
        "SELECT a.id, EXISTS (SELECT 1 FROM b WHERE EXISTS (SELECT 1 FROM d WHERE a.id > b.v)) AS z FROM a",
    ],
)
def test_correlated_subquery_reading_query_further_out_scopes(query: str) -> None:
    assert_sql_matches(
        frames=_nested_frames(),
        query=query,
        compare_with="duckdb",
        check_row_order=False,
        engines=ENGINES,
    )


@pytest.mark.parametrize(
    "query",
    [
        # A window function in the order would see the rows of every key.
        "SELECT a.id, (SELECT COUNT(*) FROM b WHERE b.v = (SELECT c.v FROM c WHERE c.k = a.id ORDER BY ROW_NUMBER() OVER (PARTITION BY c.p ORDER BY c.v), c.v LIMIT 1)) AS n FROM a",
        # A row number sees the repeated rows.
        "SELECT a.id, 3 IN (SELECT ROW_NUMBER() OVER () FROM d WHERE EXISTS (SELECT 1 FROM c WHERE c.v < a.id * 10)) AS z FROM a",
        # A row number would count the rows of every key.
        "SELECT a.id, (SELECT COUNT(*) FROM b WHERE b.v = (SELECT ROW_NUMBER() FROM c WHERE c.k = a.id)) AS n FROM a",
        "SELECT a.id, (SELECT COUNT(*) FROM b WHERE b.v = (SELECT c.v FROM c WHERE c.k = a.id ORDER BY ROW_NUMBER() % 2, c.v LIMIT 1)) AS n FROM a",
        # The dropped ORDER BY of a subquery without FROM must still be checked.
        "SELECT a.id FROM a WHERE EXISTS (SELECT 1 FROM d WHERE d.k = (SELECT a.id ORDER BY CAST('bad' AS INT)))",
    ],
)
def test_correlated_subquery_reading_query_further_out_unsupported(query: str) -> None:
    ctx = pl.SQLContext(frames=_nested_frames())
    with pytest.raises(pl.exceptions.SQLInterfaceError):
        ctx.execute(query).collect()


def test_correlated_subquery_reading_query_further_out_exists_ignores_projection() -> (
    None
):
    # The projection of EXISTS is not computed, so its row number doesn't stop the move.
    query = "SELECT a.id, (SELECT COUNT(*) FROM d WHERE EXISTS (SELECT ROW_NUMBER() FROM c WHERE c.k = a.id AND c.v > 5)) AS n FROM a"
    res = pl.SQLContext(frames=_nested_frames()).execute(query, eager=True)
    assert_frame_equal(
        res.sort("id"), pl.DataFrame({"id": [1, 2], "n": [2, 0]}), check_dtypes=False
    )


@pytest.mark.parametrize(
    ("inner", "outer"),
    [
        (pl.Int64, pl.Int64),
        (pl.UInt64, pl.Int64),
        (pl.Int64, pl.UInt64),
        (pl.UInt64, pl.Int128),
        (pl.Int32, pl.Int64),
        (pl.Float32, pl.Float64),
        # The cast merges distinct values of the subquery.
        (pl.UInt128, pl.Int64),
        (pl.Int64, pl.Float64),
    ],
)
def test_correlated_subquery_reading_query_further_out_key_dtypes(
    inner: pl.DataType, outer: pl.DataType
) -> None:
    ctx = pl.SQLContext(
        a=pl.DataFrame({"id": [1, 2]}, schema={"id": outer}),
        b=pl.DataFrame({"v": [10]}),
        c=pl.DataFrame(
            {"k": [1, 1, 2], "v": [10, 10, 5]}, schema_overrides={"k": inner}
        ),
    )
    query = "SELECT a.id, (SELECT COUNT(*) FROM b WHERE b.v IN (SELECT c.v FROM c WHERE c.k = a.id)) AS n FROM a ORDER BY a.id"
    assert ctx.execute(query).collect()["n"].to_list() == [1, 0]


def test_correlated_subquery_reading_query_further_out_lossy_value() -> None:
    # Both integers equal the float, which `b.v` has once.
    ctx = pl.SQLContext(
        a=pl.DataFrame({"id": [1]}),
        b=pl.DataFrame({"v": [float(2**53)]}),
        c=pl.DataFrame({"k": [1, 1], "v": [2**53, 2**53 + 1]}),
    )
    query = "SELECT a.id, (SELECT COUNT(*) FROM b WHERE b.v IN (SELECT c.v FROM c WHERE c.k = a.id)) AS n FROM a"
    assert ctx.execute(query, eager=True).rows() == [(1, 1)]


def test_correlated_subquery_reading_query_further_out_lossy_derived_value() -> None:
    # `b.v` reads the Float64 `d.id`, which both integers of `c.v` equal.
    ctx = pl.SQLContext(
        a=pl.DataFrame({"id": [1]}),
        c=pl.DataFrame({"k": [1, 1], "v": [2**53, 2**53 + 1]}),
        d=pl.DataFrame({"a": [{"id": 2**53}], "id": [float(2**53)]}),
    )
    query = """
        SELECT a.id, (
            SELECT COUNT(*) FROM (SELECT (SELECT a.id FROM (SELECT * FROM d)) AS v) AS b
            WHERE b.v IN (SELECT c.v FROM c WHERE c.k = a.id)
        ) AS n FROM a
    """
    try:
        res = ctx.execute(query).collect()
    except pl.exceptions.SQLInterfaceError:
        return
    assert res.rows() == [(1, 1)]


def test_correlated_subquery_reading_query_further_out_exists_unnest() -> None:
    # An empty list unnests to no rows, so EXISTS is false for `a.id` 1.
    ctx = pl.SQLContext(
        a=pl.DataFrame({"id": [1, 2]}),
        b=pl.DataFrame({"v": [10]}),
        c=pl.DataFrame(
            {"k": [1, 2], "xs": [[], [10]]}, schema_overrides={"xs": pl.List(pl.Int64)}
        ),
    )
    query = """
        SELECT a.id, (
            SELECT COUNT(*) FROM b
            WHERE EXISTS (SELECT UNNEST(c.xs) FROM c WHERE c.k = a.id)
        ) AS n FROM a ORDER BY a.id
    """
    try:
        res = ctx.execute(query).collect()
    except pl.exceptions.SQLInterfaceError:
        return
    assert res.rows() == [(1, 0), (2, 1)]


@pytest.mark.parametrize("projection", ["x.v", "MAX(x.v)"])
def test_subquery_alias_case_insensitive(projection: str) -> None:
    # `X` is the subquery's own `x`, so the subquery is not correlated.
    assert_sql_matches(
        frames={
            "a": pl.DataFrame({"id": [1, 2], "k": [1, 2]}),
            "c": pl.DataFrame({"id": [1, 3], "k": [1, 2], "v": [10, 20]}),
        },
        query=f"SELECT a.id, (SELECT {projection} FROM c AS x WHERE x.id = X.k) AS v FROM a",
        compare_with="duckdb",
        check_row_order=False,
        expected={"id": [1, 2], "v": [10, 10]},
        engines=ENGINES,
    )


@pytest.mark.parametrize("projection", ["c.v", "MAX(c.v)"])
@pytest.mark.parametrize("field", ["s.id", "c.s.id", "a.id", "c.a.id"])
def test_subquery_struct_field_is_not_correlated(projection: str, field: str) -> None:
    # `s` and `a` are struct columns of `c`; `a` is also the outer relation.
    assert_sql_matches(
        frames={
            "a": pl.DataFrame({"id": [1, 2]}),
            "c": pl.DataFrame(
                {
                    "id": [1, 3],
                    "s": [{"id": 1}, {"id": 2}],
                    "a": [{"id": 1}, {"id": 2}],
                    "v": [10, 20],
                }
            ),
        },
        query=f"SELECT a.id, (SELECT {projection} FROM c WHERE {field} = c.id) AS v FROM a",
        compare_with="duckdb",
        check_row_order=False,
        expected={"id": [1, 2], "v": [10, 10]},
        engines=ENGINES,
    )


@pytest.mark.parametrize(
    ("exists", "expected"), [("EXISTS", [1, 2]), ("NOT EXISTS", [])]
)
@pytest.mark.parametrize("field", ["s.id", "c.s.id", "a.id", "c.a.id"])
def test_exists_subquery_struct_field_is_not_correlated(
    exists: str, expected: list[int], field: str
) -> None:
    # `s` and `a` are struct columns of `c`; `a` is also the outer relation.
    assert_sql_matches(
        frames={
            "a": pl.DataFrame({"id": [1, 2]}),
            "c": pl.DataFrame(
                {
                    "id": [1, 3],
                    "s": [{"id": 1}, {"id": 2}],
                    "a": [{"id": 1}, {"id": 2}],
                }
            ),
        },
        query=f"SELECT a.id FROM a WHERE {exists} (SELECT 1 FROM c WHERE {field} = c.id)",
        compare_with="duckdb",
        check_row_order=False,
        expected={"id": expected},
        engines=ENGINES,
    )


def _struct_scope_frames() -> dict[str, pl.DataFrame]:
    return {
        "o": pl.DataFrame({"id": [1, 2], "f": [10, 2]}),
        "o2": pl.DataFrame({"id": [1, 2], "s": [{"f": 10}, {"f": 2}]}),
        "i": pl.DataFrame({"k": [1, 2], "s": [{"f": 1}, {"f": 5}]}),
        "i_plain": pl.DataFrame({"k": [1, 2], "s": [1, 5]}),
        "tf": pl.DataFrame({"f": [2]}),
    }


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # a plain column `s` is no struct path, so `s.f` reads the outer relation
        (
            "SELECT id FROM o AS s WHERE EXISTS (SELECT 1 FROM i_plain WHERE s.f = i_plain.k)",
            {"id": [2]},
        ),
        # the inner struct column hides the outer one
        (
            "SELECT id FROM o2 WHERE EXISTS (SELECT 1 FROM i WHERE s.f = i.k)",
            {"id": [1, 2]},
        ),
        # in one scope, the relation `s` wins over the struct column `s`
        (
            "SELECT id, (SELECT MAX(s.f) FROM i JOIN tf AS s ON TRUE) AS m FROM o",
            {"id": [1, 2], "m": [2, 2]},
        ),
    ],
)
def test_subquery_struct_path_scope(query: str, expected: dict[str, Any]) -> None:
    assert_sql_matches(
        frames=_struct_scope_frames(),
        query=query,
        compare_with="duckdb",
        check_row_order=False,
        expected=expected,
        engines=ENGINES,
    )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT id FROM o AS s WHERE EXISTS (SELECT 1 FROM i WHERE s.g = i.k)",
        # an aggregate returns one row whatever WHERE keeps, but WHERE is still checked
        "SELECT id FROM o WHERE EXISTS (SELECT COUNT(*) FROM i WHERE s.g = 1)",
        "SELECT id FROM o WHERE EXISTS (SELECT COUNT(*) FROM i WHERE i.s.g = 1)",
        "SELECT id FROM o WHERE NOT EXISTS "
        "(SELECT COUNT(*) FROM i WHERE i.k = o.id AND s.g = 1)",
    ],
)
def test_subquery_missing_struct_field_is_an_error(query: str) -> None:
    with pytest.raises(pl.exceptions.StructFieldNotFoundError):
        pl.SQLContext(_struct_scope_frames()).execute(query, eager=True)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "SELECT id FROM a AS k WHERE EXISTS "
            "(SELECT 1 FROM c JOIN d ON c.k = d.k WHERE k.id = c.id)",
            [(1,)],
        ),
        (
            "SELECT id, (SELECT MAX(c.id) FROM c JOIN d ON c.k = d.k WHERE k.id = c.id) "
            "AS m FROM a AS k ORDER BY id",
            [(1, 1), (2, None)],
        ),
    ],
)
def test_subquery_dotted_name_over_joined_plain_columns(
    query: str, expected: list[tuple[Any, ...]]
) -> None:
    # `k` is a plain column of both joined relations, so `k.id` reads the outer `k`
    ctx = pl.SQLContext(
        a=pl.DataFrame({"id": [1, 2]}),
        c=pl.DataFrame({"id": [1, 3], "k": [7, 8]}),
        d=pl.DataFrame({"id": [1, 3], "k": [7, 9]}),
    )
    assert ctx.execute(query, eager=True).rows() == expected


@pytest.mark.parametrize("join", ["d JOIN cs", "cs JOIN d"])
def test_subquery_dotted_name_over_joined_struct_and_plain_column(join: str) -> None:
    # `k.f` can read the struct `cs.k` or the outer `k`
    ctx = pl.SQLContext(
        o=pl.DataFrame({"id": [1, 2], "f": [10, 2]}),
        cs=pl.DataFrame({"id": [1, 3], "k": [{"f": 1}, {"f": 3}]}),
        d=pl.DataFrame({"id": [1, 3], "k": [2, 9]}),
    )
    query = f"""
        SELECT id FROM o AS k
        WHERE EXISTS (SELECT 1 FROM {join} ON cs.id = d.id WHERE k.f = d.k)
    """
    with pytest.raises(
        pl.exceptions.SQLInterfaceError, match=r'ambiguous reference to column "k"'
    ):
        ctx.execute(query, eager=True)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "SELECT a.id, (SELECT c.v FROM c WHERE c.id = a.id) AS v FROM a",
            {"id": [1, 2, 3], "v": [10, 20, None]},
        ),
        (
            "SELECT a.id, (SELECT MAX(c.v) FROM c WHERE c.id = a.id) AS v FROM a",
            {"id": [1, 2, 3], "v": [10, 20, None]},
        ),
        (
            "SELECT id FROM a WHERE EXISTS (SELECT 1 FROM c WHERE c.id = a.id)",
            {"id": [1, 2]},
        ),
        (
            "SELECT id FROM a WHERE NOT EXISTS (SELECT 1 FROM c WHERE c.id = a.id)",
            {"id": [3]},
        ),
        (
            "SELECT id FROM a WHERE id IN (SELECT c.id FROM c WHERE c.v > a.id)",
            {"id": [1, 2]},
        ),
    ],
)
def test_subquery_non_struct_column_named_like_outer_relation(
    query: str, expected: dict[str, Sequence[Any]]
) -> None:
    # `a` is also an integer column of `c`, so `a.id` can only be the outer column.
    assert_sql_matches(
        frames={
            "a": pl.DataFrame({"id": [1, 2, 3]}),
            "c": pl.DataFrame({"id": [1, 2], "a": [0, 0], "v": [10, 20]}),
        },
        query=query,
        compare_with="duckdb",
        check_row_order=False,
        expected=expected,
        engines=ENGINES,
    )


@pytest.mark.parametrize("projection", ["c.v", "MAX(c.v)"])
def test_subquery_nested_struct_field_is_not_correlated(projection: str) -> None:
    # `s.a.id` is a field of the struct column `s`, not the outer `a.id`.
    assert_sql_matches(
        frames={
            "a": pl.DataFrame({"id": [1, 2]}),
            "c": pl.DataFrame(
                {
                    "k": [10, 20],
                    "v": [1, 2],
                    "s": [{"a": {"id": 10}}, {"a": {"id": 99}}],
                }
            ),
        },
        query=f"SELECT a.id, (SELECT {projection} FROM c WHERE s.a.id = c.k) AS v FROM a",
        compare_with="duckdb",
        check_row_order=False,
        expected={"id": [1, 2], "v": [1, 1]},
        engines=ENGINES,
    )


def _general_frames() -> dict[str, pl.DataFrame]:
    return {
        "o": pl.DataFrame(
            {
                "id": [1, 2, 3, 4, 5],
                "k": [1, 2, 3, 3, None],
                "x": [10, 20, 30, 30, 40],
                "s": ["ab", "cd", "zz", "zz", None],
            }
        ),
        "i": pl.DataFrame(
            {
                "cid": [1, 2, 4, 2, None],
                "cn": [100, 200, 300, 250, 150],
                "cs": ["xaby", "cdq", "no", None, "zz"],
            }
        ),
    }


@pytest.mark.parametrize(
    "condition",
    [
        "i.cid = o.k + 1",
        "i.cid * 2 = o.k",
        "i.cid < o.k - 1",
        "i.cs LIKE '%' || o.s || '%'",
        "i.cid IN (o.k, 4)",
        "(i.cid = o.k OR i.cn > 250)",
        "i.cid = 1 AND o.x > 15",
        "i.cid = o.k AND o.x > 15",
        "CASE WHEN o.k > 0 THEN NULL ELSE NULL END",
    ],
)
@pytest.mark.parametrize(
    ("subquery", "where"),
    [
        ("(SELECT MAX(cn) FROM i WHERE {})", "{} > 150"),
        ("(SELECT COUNT(*) + 1 FROM i WHERE {})", "{} > 1"),
        ("(SELECT cn FROM i WHERE {} ORDER BY cn DESC LIMIT 1)", "{} > 150"),
        ("o.x * 10 IN (SELECT cn FROM i WHERE {})", "{}"),
        ("o.x * 10 NOT IN (SELECT cn FROM i WHERE {})", "{}"),
        ("EXISTS (SELECT 1 FROM i WHERE {})", "{}"),
        ("NOT EXISTS (SELECT 1 FROM i WHERE {})", "{}"),
    ],
)
def test_correlated_subquery_general_condition(
    condition: str, subquery: str, where: str
) -> None:
    sub = subquery.format(condition)
    for query in [
        f"SELECT id, {sub} AS r FROM o ORDER BY id",
        f"SELECT id FROM o WHERE {where.format(sub)} ORDER BY id",
    ]:
        assert_sql_matches(
            frames=_general_frames(),
            query=query,
            compare_with="duckdb",
            engines=ENGINES,
        )


@pytest.mark.parametrize("join_type", ["INNER", "LEFT"])
def test_correlated_subquery_general_condition_join_on(join_type: str) -> None:
    frames = _general_frames()
    frames["b"] = pl.DataFrame({"bid": [1, 2, 3], "bn": [100, 200, 300]})
    assert_sql_matches(
        frames=frames,
        query=(
            f"SELECT o.id, b.bid FROM o {join_type} JOIN b ON b.bn = "
            "(SELECT MAX(cn) FROM i WHERE i.cs LIKE '%' || o.s || '%') "
            "ORDER BY o.id, b.bid"
        ),
        compare_with="duckdb",
        expected={"id": [1, 2, 3, 4, 5], "bid": [1, 2, None, None, None]}
        if join_type == "LEFT"
        else {"id": [1, 2], "bid": [1, 2]},
        engines=ENGINES,
    )


def test_correlated_subquery_general_condition_typing() -> None:
    # The decimal literals take the type of the Float32 column they are compared with.
    assert_sql_matches(
        frames={
            "o": pl.DataFrame({"k": [1, 2]}),
            "i": pl.DataFrame({"f": [0.1, 0.2]}, schema={"f": pl.Float32}),
        },
        query=(
            "SELECT k, (SELECT COUNT(*) FROM i "
            "WHERE i.f > CASE WHEN o.k = 1 THEN 0.1 ELSE 0.2 END) AS n FROM o ORDER BY k"
        ),
        compare_with="duckdb",
        expected={"k": [1, 2], "n": [1, 0]},
        engines=ENGINES,
    )


def test_correlated_subquery_general_condition_joined_outer() -> None:
    frames = {
        "a": pl.DataFrame({"id": [1, 2], "k": [1, 2]}),
        "b": pl.DataFrame({"id": [1, 2], "k": [5, 1]}),
        "i": pl.DataFrame({"cid": [1, 2, 6], "cn": [10, 20, 30]}),
    }
    assert_sql_matches(
        frames=frames,
        query=(
            "SELECT a.id, (SELECT MAX(cn) FROM i WHERE i.cid = b.k + a.k) AS m "
            "FROM a JOIN b ON a.id = b.id ORDER BY a.id"
        ),
        compare_with="duckdb",
        expected={"id": [1, 2], "m": [30, None]},
        engines=ENGINES,
    )


@pytest.mark.parametrize(("k", "expected"), [(0, 10), (1, None)])
def test_correlated_subquery_general_condition_single_row(
    k: int, expected: int | None
) -> None:
    # Only the inner rows an outer row matches must form a single row.
    frames = {
        "o": pl.DataFrame({"k": [k, k]}),
        "i": pl.DataFrame({"cid": [1, 2, 2], "cn": [10, 20, 30]}),
    }
    query = "SELECT k, (SELECT cn FROM i WHERE i.cid = o.k + 1) AS n FROM o"
    if expected is None:
        with pytest.raises(pl.exceptions.ComputeError, match="single value"):
            pl.SQLContext(frames).execute(query, eager=True)
    else:
        assert_sql_matches(
            frames=frames,
            query=query,
            compare_with="duckdb",
            expected={"k": [k, k], "n": [expected, expected]},
            engines=ENGINES,
        )


@pytest.mark.parametrize(
    "condition",
    [
        # A selector would pick its columns after the inner ones are renamed.
        "COLUMNS('^k$') = o.k + 1",
        # Not a boolean.
        "o.k || 'x'",
    ],
)
def test_correlated_subquery_general_condition_rejected(condition: str) -> None:
    frames = {"o": pl.DataFrame({"k": [1, 2]}), "i": pl.DataFrame({"k": [2, 3]})}
    with pytest.raises(pl.exceptions.SQLInterfaceError):
        pl.SQLContext(frames).execute(
            f"SELECT k, EXISTS (SELECT COUNT(*) FROM i WHERE {condition}) AS n FROM o",
            eager=True,
        )


@pytest.mark.parametrize("condition", ["cid = o.k", "cid = o.k + 1"])
def test_correlated_in_subquery_aggregate_of_lists(condition: str) -> None:
    frames = {
        "o": pl.DataFrame({"k": [0, 1, 2], "xs": [[20, 30], [10], []]}),
        "i": pl.DataFrame({"cid": [1, 2, 2], "v": [10, 20, 30]}),
    }
    assert_sql_matches(
        frames=frames,
        query=f"SELECT k, xs IN (SELECT ARRAY_AGG(v) FROM i WHERE {condition}) AS r FROM o",
        compare_with="duckdb",
        check_row_order=False,
        engines=ENGINES,
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "nested",
    [
        "i.cn > (SELECT AVG(cn) FROM i)",
        "i.cn IN (SELECT bn FROM b)",
        "i.cn NOT IN (SELECT bn FROM b)",
        "EXISTS (SELECT 1 FROM b WHERE b.bid = i.cid)",
        "NOT EXISTS (SELECT 1 FROM b WHERE b.bn = i.cn)",
        "i.cn > 100 AND i.cn IN (SELECT bn FROM b)",
    ],
)
@pytest.mark.parametrize(
    "condition", ["i.cid = o.k", "i.cid = o.k - 1", "i.cid <= o.k"]
)
@pytest.mark.parametrize(
    ("subquery", "where"),
    [
        ("(SELECT MAX(cn) FROM i WHERE {})", "{} > 150"),
        ("(SELECT COUNT(*) FROM i WHERE {})", "{} > 0"),
        ("(SELECT cn FROM i WHERE {} ORDER BY cn DESC LIMIT 1)", "{} > 150"),
        ("o.x * 10 IN (SELECT cn FROM i WHERE {})", "{}"),
        ("o.x * 10 NOT IN (SELECT cn FROM i WHERE {})", "{}"),
        ("EXISTS (SELECT 1 FROM i WHERE {})", "{}"),
        ("NOT EXISTS (SELECT 1 FROM i WHERE {})", "{}"),
        ("EXISTS (SELECT COUNT(*) FROM i WHERE {})", "{}"),
    ],
)
def test_correlated_subquery_inner_subquery_filter(
    nested: str, condition: str, subquery: str, where: str
) -> None:
    frames = _general_frames()
    frames["b"] = pl.DataFrame({"bid": [1, 2, None], "bn": [100, 250, None]})
    sub = subquery.format(f"{condition} AND {nested}")
    for query in [
        f"SELECT id, {sub} AS r FROM o ORDER BY id",
        f"SELECT id FROM o WHERE {where.format(sub)} ORDER BY id",
    ]:
        assert_sql_matches(
            frames=frames,
            query=query,
            compare_with="duckdb",
            engines=ENGINES,
        )


@pytest.mark.parametrize("join_type", ["INNER", "LEFT"])
def test_correlated_subquery_inner_subquery_filter_join_on(join_type: str) -> None:
    frames = _general_frames()
    frames["b"] = pl.DataFrame({"bid": [1, 2, 3]})
    frames["d"] = pl.DataFrame({"dn": [100, 200, 300]})
    assert_sql_matches(
        frames=frames,
        query=(
            f"SELECT o.id, b.bid FROM o {join_type} JOIN b ON o.k = b.bid AND EXISTS "
            "(SELECT 1 FROM i WHERE i.cid = b.bid AND i.cn IN (SELECT dn FROM d)) "
            "ORDER BY o.id, b.bid"
        ),
        compare_with="duckdb",
        expected={"id": [1, 2, 3, 4, 5], "bid": [1, 2, None, None, None]}
        if join_type == "LEFT"
        else {"id": [1, 2], "bid": [1, 2]},
        engines=ENGINES,
    )


def test_correlated_subquery_inner_subquery_filter_join_tree() -> None:
    frames = {
        "a": pl.DataFrame({"k": [1]}),
        "c": pl.DataFrame({"ck": [1, 1], "x": [1, 100], "v": [1000, 5]}),
    }
    assert_sql_matches(
        frames=frames,
        query="""
            SELECT c.x, c.v FROM a, c
            WHERE c.ck = a.k AND c.v = (
                SELECT MAX(c.v) FROM c
                WHERE c.ck = a.k AND c.x > (SELECT AVG(x) FROM c)
            )
        """,
        compare_with="duckdb",
        expected={"x": [100], "v": [5]},
        engines=ENGINES,
    )


@pytest.mark.parametrize(
    "condition",
    [
        "EXISTS (SELECT 1 FROM c WHERE c.id = {name}.id)",
        "NOT EXISTS (SELECT 1 FROM c WHERE c.id = {name}.id)",
        "a.id IN (SELECT c.id FROM c WHERE c.id = {name}.id)",
        "a.id = (SELECT MAX(c.id) FROM c WHERE c.id = {name}.id)",
    ],
)
@pytest.mark.parametrize(
    ("name", "error"),
    [
        ("nope", r"^no table or struct column named 'nope' found(\n|$)"),
        ("t", r"""named 't' found; table "t" is hidden by alias "a"(\n|$)"""),
    ],
)
def test_subquery_unknown_qualifier(condition: str, name: str, error: str) -> None:
    # A qualifier that names no relation or struct column of either query is an
    # error, as in the outer query; the alias `a` hides the table `t`.
    ctx = pl.SQLContext(
        t=pl.DataFrame({"id": [1, 2]}),
        c=pl.DataFrame({"id": [1, 3]}),
    )
    query = f"SELECT a.id FROM t AS a WHERE {condition.format(name=name)}"
    with pytest.raises(pl.exceptions.SQLInterfaceError, match=error):
        ctx.execute(query, eager=True)


@pytest.mark.parametrize(
    "query",
    [
        # The nested subquery reads the outer `a` through a FROM that declares `a`.
        """
        SELECT a.k, (
            SELECT COUNT(*) FROM c WHERE c.ck = e.ek AND c.x = (
                SELECT a.k FROM (SELECT MIN(k) AS k FROM d)
                WHERE EXISTS (SELECT 1 FROM a)
            )
        ) AS n
        FROM a JOIN e ON a.k = e.ek
        """,
        """
        SELECT a.k, (
            SELECT COUNT(*) FROM c WHERE c.ck = e.ek AND c.x = (
                SELECT a.k FROM (SELECT MIN(k) AS k FROM d) AS t
            )
        ) AS n
        FROM a JOIN e ON a.k = e.ek
        """,
    ],
)
def test_correlated_subquery_inner_subquery_filter_reads_outer(query: str) -> None:
    frames = {
        "a": pl.DataFrame({"k": [1, 2]}),
        "c": pl.DataFrame({"ck": [1, 2], "x": [1, 2]}),
        "d": pl.DataFrame({"k": [1]}),
        "e": pl.DataFrame({"ek": [1, 2]}),
    }
    assert_sql_matches(
        frames=frames, query=query, compare_with="duckdb", check_row_order=False
    )


@pytest.mark.parametrize(
    "query",
    [
        # The top group per outer row.
        """
        SELECT n.k, (
            SELECT c.ck FROM c WHERE c.nk = n.k
            GROUP BY c.ck ORDER BY SUM(c.x) DESC LIMIT 1
        ) AS top FROM n
        """,
        """
        SELECT n.k, (
            SELECT COUNT(*) FROM c WHERE c.nk = n.k
            GROUP BY c.ck ORDER BY SUM(c.x) DESC, c.ck FETCH FIRST 1 ROW ONLY
        ) AS top FROM n
        """,
        """
        SELECT n.k, (
            SELECT ck AS key FROM c WHERE c.nk = n.k AND c.x > 0
            GROUP BY ck ORDER BY key DESC LIMIT 1
        ) AS top FROM n
        """,
        # One group per outer row.
        """
        SELECT n.k, (
            SELECT SUM(c.x) FROM c WHERE c.nk = n.k AND c.ck = n.k GROUP BY c.ck
        ) AS s FROM n
        """,
        # Membership and existence over the groups that pass HAVING.
        """
        SELECT n.k FROM n WHERE 1 IN (
            SELECT c.ck FROM c WHERE c.nk = n.k GROUP BY c.ck HAVING SUM(c.x) > 2
        )
        """,
        """
        SELECT n.k FROM n WHERE n.k NOT IN (
            SELECT COUNT(*) FROM c WHERE c.nk = n.k GROUP BY c.ck
        )
        """,
        """
        SELECT n.k FROM n WHERE EXISTS (
            SELECT c.ck FROM c WHERE c.nk = n.k GROUP BY c.ck HAVING COUNT(*) > 1
        )
        """,
        # Correlated through a nested IN.
        """
        SELECT n.k, (
            SELECT c.ck FROM c WHERE c.ck IN (SELECT d.ck FROM d WHERE d.nk = n.k)
            GROUP BY c.ck ORDER BY SUM(c.x) DESC, c.ck LIMIT 1
        ) AS top FROM n
        """,
        # Two correlation keys and DISTINCT.
        """
        SELECT n.k, n.j, (
            SELECT DISTINCT MAX(c.x) FROM c WHERE c.nk = n.k AND c.ck = n.j
            GROUP BY c.ck
        ) AS m FROM n
        """,
        # Correlation other than equalities.
        """
        SELECT n.k, (
            SELECT SUM(c.x) FROM c WHERE c.nk < n.k GROUP BY c.nk ORDER BY c.nk LIMIT 1
        ) AS s FROM n
        """,
        "SELECT n.k FROM n WHERE EXISTS (SELECT c.ck FROM c WHERE c.nk = x + n.k GROUP BY c.ck)",
        "SELECT n.k FROM n WHERE 1 IN (SELECT c.ck FROM c WHERE c.nk = x - n.k GROUP BY c.ck)",
        # An outer column in GROUP BY, HAVING, or a SELECT item that aggregates.
        "SELECT n.k, (SELECT SUM(c.x) + n.j FROM c GROUP BY n.k) AS s FROM n",
        """
        SELECT n.k, (
            SELECT COUNT(*) FROM c GROUP BY c.ck > n.j ORDER BY 1 DESC LIMIT 1
        ) AS s FROM n
        """,
        """
        SELECT n.k FROM n WHERE 1 IN (
            SELECT c.ck FROM c WHERE c.nk = n.k GROUP BY c.ck HAVING SUM(c.x) > n.k
        )
        """,
        "SELECT n.k, (SELECT MAX(c.x) FROM c HAVING COUNT(*) > n.j + 5) AS m FROM n",
        # A SELECT alias in HAVING.
        """
        SELECT n.k FROM n WHERE 1 IN (
            SELECT c.ck AS s FROM c WHERE c.nk = n.k GROUP BY c.ck HAVING s > 0
        )
        """,
    ],
)
def test_correlated_subquery_group_by(query: str) -> None:
    frames = {
        "n": pl.DataFrame({"k": [1, 2, 3, None], "j": [1, 3, 2, 1]}),
        "c": pl.DataFrame(
            {
                "nk": [1, 1, 1, 2, 2, 2, 3, None],
                "ck": [1, 1, 2, 3, 3, 4, 2, 1],
                "x": [1, 2, 9, 5, 1, 4, None, 7],
            }
        ),
        "d": pl.DataFrame({"nk": [1, 1, 2, 3], "ck": [1, 2, 4, 9]}),
    }
    assert_sql_matches(
        frames=frames,
        query=query,
        compare_with="duckdb",
        check_row_order=False,
        check_dtypes=False,
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "query",
    [
        # `x` and the struct field `s.x` are different group keys.
        """
        SELECT o.b, (
            SELECT s.x FROM r WHERE r.i = o.b GROUP BY x, s.x ORDER BY s.x LIMIT 1
        ) AS v FROM o
        """,
        # ORDER BY binds a SELECT alias before a column of that name.
        """
        SELECT o.b, (
            SELECT SUM(x) AS g FROM r WHERE r.i = o.b GROUP BY g ORDER BY g DESC LIMIT 1
        ) AS v FROM o
        """,
        # An inner-only nested subquery.
        """
        SELECT o.b, (
            SELECT SUM(x) FROM r
            WHERE r.i = o.b AND EXISTS (SELECT 1 FROM d WHERE d.g = r.g)
            GROUP BY g ORDER BY g LIMIT 1
        ) AS v FROM o
        """,
        # The outer key is a column of the second outer relation.
        """
        SELECT o.a, p.a AS pa, (
            SELECT MAX(r.x) FROM r WHERE r.i = p.a GROUP BY r.g ORDER BY r.g LIMIT 1
        ) AS v FROM o CROSS JOIN p
        """,
    ],
)
def test_correlated_subquery_group_by_bindings(query: str) -> None:
    frames = {
        "o": pl.DataFrame({"a": [1.0, 2.0], "b": [1, 2]}),
        "p": pl.DataFrame({"a": [1, 2]}),
        "r": pl.DataFrame(
            {
                "i": [1, 1, 2],
                "g": [1, 2, 2],
                "x": [25, 20, 7],
                "s": [{"x": 100}, {"x": 200}, {"x": 50}],
            }
        ),
        "d": pl.DataFrame({"g": [2]}),
    }
    assert_sql_matches(
        frames=frames,
        query=query,
        compare_with="duckdb",
        check_row_order=False,
        check_dtypes=False,
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "query",
    [
        # More than one group for an outer row.
        "SELECT n.k, (SELECT SUM(c.x) FROM c WHERE c.nk = n.k GROUP BY c.ck) FROM n",
        # A correlation column that is not grouped.
        "SELECT n.k, (SELECT MAX(c.nk) + c.nk FROM c WHERE c.nk = n.k GROUP BY c.ck) FROM n",
        # HAVING reads a column that is not grouped, or an alias that is also a column.
        "SELECT n.k, (SELECT MAX(c.x) FROM c WHERE c.nk = n.k GROUP BY c.ck HAVING c.nk = 1) FROM n",
        """
        SELECT n.k, (
            SELECT SUM(c.x) AS nk FROM c WHERE c.nk = n.k GROUP BY c.ck HAVING nk > 1
        ) FROM n
        """,
    ],
)
def test_correlated_subquery_group_by_errors(query: str) -> None:
    frames = {
        "n": pl.DataFrame({"k": [1, 2], "f": [1.0, 2.0], "x": [0, 0]}),
        "c": pl.DataFrame({"nk": [1, 1, 2], "ck": [1, 2, 3], "x": [1, 2, 3]}),
    }
    with pytest.raises(pl.exceptions.PolarsError):
        pl.SQLContext(frames).execute(query, eager=True)


@pytest.mark.parametrize("op", ["IN", "NOT IN"])
def test_correlated_in_subquery_on_its_correlation_key(op: str) -> None:
    assert_sql_matches(
        frames={
            "o": pl.DataFrame({"k": [1, 2, 3, None]}),
            "l": pl.DataFrame({"k": [1, 1, 3, None]}),
        },
        query=f"SELECT k FROM o WHERE k {op} (SELECT l.k FROM l WHERE l.k = o.k)",
        compare_with="duckdb",
        check_row_order=False,
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "query",
    [
        # The first values per outer row in the subquery's order.
        """
        SELECT n.k FROM n WHERE n.k IN (
            SELECT c.ck FROM c WHERE c.nk = n.k ORDER BY c.x DESC LIMIT 1
        )
        """,
        """
        SELECT n.k FROM n WHERE n.k NOT IN (
            SELECT c.ck FROM c WHERE c.nk = n.k ORDER BY c.x LIMIT 2 OFFSET 1
        )
        """,
        """
        SELECT n.k FROM n WHERE n.j IN (
            SELECT c.ck FROM c WHERE c.nk = n.k
            ORDER BY c.x DESC NULLS LAST FETCH FIRST 2 ROWS ONLY
        )
        """,
        """
        SELECT n.k FROM n WHERE n.k IN (
            SELECT c.ck AS v FROM c WHERE c.nk = n.k ORDER BY v DESC, 1 LIMIT 1
        )
        """,
        "SELECT n.k FROM n WHERE n.k NOT IN (SELECT c.ck FROM c WHERE c.nk = n.k LIMIT 0)",
        # Values and sort keys are only computed for the matching inner rows.
        """
        SELECT n.k FROM n WHERE 3 IN (
            SELECT CAST(c.s AS INT) FROM c WHERE c.nk < n.k LIMIT 20
        )
        """,
        """
        SELECT n.k FROM n WHERE n.k IN (
            SELECT c.ck FROM c WHERE c.nk < n.k ORDER BY CAST(c.s AS INT) DESC LIMIT 1
        )
        """,
        # No more rows than the limit.
        "SELECT n.k FROM n WHERE n.k IN (SELECT c.ck FROM c WHERE c.nk = n.k LIMIT 5)",
        # Correlation other than equalities.
        """
        SELECT n.k FROM n WHERE n.j IN (
            SELECT c.ck FROM c WHERE c.nk < n.k ORDER BY c.x DESC, c.ck LIMIT 1
        )
        """,
        # An ORDER BY key of the outer query is the same for all rows of an outer row.
        """
        SELECT n.k, (
            SELECT c.ck FROM c WHERE c.nk = n.k ORDER BY n.j, c.x DESC LIMIT 1
        ) AS top FROM n
        """,
        """
        SELECT n.k FROM n WHERE n.k IN (
            SELECT c.ck FROM c WHERE c.nk = n.k ORDER BY j DESC LIMIT 5
        )
        """,
        "SELECT n.k, (SELECT c.ck FROM c WHERE c.nk = n.k ORDER BY c.ck LIMIT (1)) AS top FROM n",
        """
        SELECT n.k, (
            SELECT c.ck FROM c WHERE c.nk = n.k ORDER BY CAST(n.j AS INT), c.ck LIMIT 1
        ) AS top FROM n
        """,
        "SELECT n.k, (SELECT c.ck FROM c ORDER BY n.j, c.x NULLS LAST LIMIT 1) AS top FROM n",
        # An ORDER BY key reading both the subquery and the outer query, or the output.
        """
        SELECT n.k FROM n WHERE n.k IN (
            SELECT c.ck FROM c WHERE c.nk = n.k ORDER BY c.ck * (n.k - 2), c.ck LIMIT 1
        )
        """,
        "SELECT n.k, (SELECT c.ck FROM c ORDER BY ABS(c.ck - n.j), c.ck LIMIT 1) AS top FROM n",
        """
        SELECT n.k, (
            SELECT c.ck AS i FROM c WHERE c.nk = n.k ORDER BY i + 1 DESC LIMIT 1
        ) AS top FROM n
        """,
        # A limit of the distinct values.
        """
        SELECT n.k FROM n WHERE n.k IN (
            SELECT DISTINCT c.ck FROM c WHERE c.nk = n.k ORDER BY c.ck LIMIT 1
        )
        """,
        # A constant, which is not one value per inner row.
        """
        SELECT n.k FROM n WHERE 1 IN (
            SELECT 1 FROM c WHERE c.nk = n.k LIMIT 1 OFFSET 1
        )
        """,
        "SELECT n.k FROM n WHERE 1 IN (SELECT NULL FROM c WHERE c.nk < n.k LIMIT 1)",
    ],
)
def test_correlated_subquery_limit(query: str) -> None:
    frames = {
        "n": pl.DataFrame({"k": [1, 2, 3, None], "j": [1, 3, 2, 1]}),
        "c": pl.DataFrame(
            {
                "nk": [1, 1, 1, 2, 2, 2, 3, None],
                "ck": [1, 3, 2, 3, 2, 4, 2, 1],
                "x": [1, 2, 9, 5, None, 4, None, 7],
                "s": ["1", "3", "2", "3", "2", "4", "2", "bad"],
            }
        ),
    }
    assert_sql_matches(
        frames=frames,
        query=query,
        compare_with="duckdb",
        check_row_order=False,
        check_dtypes=False,
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "query",
    [
        # A limit that isn't a literal count, or is too large.
        """
        SELECT n.k FROM n WHERE n.k IN (
            SELECT c.ck FROM c WHERE c.nk = n.k LIMIT (SELECT 1)
        )
        """,
        """
        SELECT n.k FROM n WHERE n.k IN (
            SELECT c.ck FROM c WHERE c.nk = n.k LIMIT 9223372036854775808
        )
        """,
        # A window over the inner rows.
        """
        SELECT n.k FROM n WHERE 2 IN (
            SELECT ROW_NUMBER() OVER (ORDER BY c.x) FROM c WHERE c.nk = n.k
            ORDER BY c.x LIMIT 2
        )
        """,
        """
        SELECT n.k FROM n WHERE 2 IN (
            SELECT ROW_NUMBER() FROM c WHERE c.nk = n.k ORDER BY c.x LIMIT 20
        )
        """,
        """
        SELECT n.k FROM n WHERE 3 IN (
            SELECT c.ck FROM c WHERE c.nk = n.k ORDER BY ROW_NUMBER() % 2, c.x LIMIT 1
        )
        """,
        # An ORDER BY key that aggregates over the outer query.
        """
        SELECT n.k, (
            SELECT c.x FROM c WHERE c.nk = n.k ORDER BY SUM(n.k) LIMIT 1
        ) FROM n
        """,
        """
        SELECT n.k, (
            SELECT c.x FROM c WHERE c.nk = n.k ORDER BY COLUMNS('^ck$') + n.k LIMIT 1
        ) FROM n
        """,
    ],
)
def test_correlated_subquery_limit_errors(query: str) -> None:
    frames = {
        "n": pl.DataFrame({"k": [1, 2], "j": [100, 100]}),
        "c": pl.DataFrame({"nk": [1, 1, 2], "ck": [1, 2, 3], "x": [1, 2, 3]}),
    }
    with pytest.raises(pl.exceptions.PolarsError):
        pl.SQLContext(frames).execute(query, eager=True)


@pytest.mark.parametrize(
    "query",
    [
        "SELECT b.k, (SELECT a.k FROM a WHERE a.v = b.f) AS x FROM b",
        "SELECT b.k, (SELECT a.k FROM a WHERE a.v = b.f ORDER BY a.k LIMIT 1) AS x FROM b",
        "SELECT b.k, (SELECT SUM(a.k) FROM a WHERE a.v = b.f) AS x FROM b",
    ],
)
def test_correlated_decimal_float_keys(query: str) -> None:
    frames = {
        "a": pl.DataFrame(
            {"k": [1, 2, 3], "v": [Decimal("1.50"), Decimal("0"), Decimal("1.5")]},
            schema={"k": pl.Int32, "v": pl.Decimal(15, 2)},
        ),
        "b": pl.DataFrame({"k": [1, 2, 3], "f": [1.5, 3.0, 0.0]}),
    }
    if "LIMIT" not in query and "SUM" not in query:
        frames["a"] = frames["a"].head(2)
    assert_sql_matches(
        frames=frames,
        query=query,
        compare_with="duckdb",
        check_row_order=False,
        check_dtypes=False,
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "query",
    [
        "WITH x AS (SELECT a.id FROM t AS a WHERE {cond}) SELECT * FROM x",
        "SELECT * FROM (SELECT a.id FROM t AS a WHERE {cond}) AS y",
        "SELECT a.id FROM t AS a WHERE {cond} UNION ALL SELECT 9",
    ],
)
def test_subquery_unknown_qualifier_in_cte_derived_table_set_operand(
    query: str,
) -> None:
    ctx = pl.SQLContext(
        t=pl.DataFrame({"id": [1, 2]}),
        c=pl.DataFrame({"id": [1, 3]}),
    )
    cond = "EXISTS (SELECT 1 FROM c WHERE c.id = nope.id)"
    with pytest.raises(
        pl.exceptions.SQLInterfaceError,
        match=r"^no table or struct column named 'nope' found(\n|$)",
    ):
        ctx.execute(query.format(cond=cond), eager=True)


def test_subquery_qualifier_hidden_by_inner_alias() -> None:
    ctx = pl.SQLContext(
        t=pl.DataFrame({"id": [1, 2]}),
        c=pl.DataFrame({"id": [1, 3]}),
    )
    with pytest.raises(
        pl.exceptions.SQLInterfaceError,
        match=r"""named 'c' found; table "c" is hidden by alias "x"(\n|$)""",
    ):
        ctx.execute(
            "SELECT a.id FROM t AS a WHERE EXISTS (SELECT 1 FROM c AS x WHERE c.id = a.id)",
            eager=True,
        )


def test_nested_subquery_reading_outermost_query() -> None:
    ctx = pl.SQLContext(
        t=pl.DataFrame({"id": [1, 2]}),
        c=pl.DataFrame({"id": [1, 3]}),
        d=pl.DataFrame({"id": [1, 2]}),
    )
    query = """
        SELECT a.id FROM t AS a
        WHERE EXISTS (SELECT 1 FROM c WHERE EXISTS (SELECT 1 FROM d WHERE d.id > a.id))
    """
    assert ctx.execute(query, eager=True).rows() == [(1,)]

    query = """
        SELECT a.id, (
            SELECT max(c.id) FROM c WHERE EXISTS (SELECT 1 FROM d WHERE d.id > a.id)
        ) AS m
        FROM t AS a
    """
    assert sorted(ctx.execute(query, eager=True).rows(), key=str) == [(1, 3), (2, None)]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "SELECT a, (SELECT b.v FROM (SELECT o.a * 10 AS v) AS b) AS r FROM t AS o",
            [(1, 10), (2, 20), (3, 30), (4, 40)],
        ),
        (
            """
            SELECT a, (SELECT MAX(s.x) FROM (SELECT x FROM u WHERE u.k = o.a) AS s) AS r
            FROM t AS o
            """,
            [(1, 6), (2, 7), (3, 8), (4, None)],
        ),
        (
            """
            SELECT a, (
                SELECT COUNT(*) FROM (SELECT x AS y FROM u WHERE u.k = o.a) AS s
                WHERE s.y > 5
            ) AS r FROM t AS o
            """,
            [(1, 1), (2, 1), (3, 1), (4, 0)],
        ),
        (
            "SELECT a, (SELECT MIN(x) FROM (SELECT u.x FROM u WHERE u.k = o.a) AS s) AS r FROM t AS o",
            [(1, 5), (2, 7), (3, 8), (4, None)],
        ),
        (
            """
            SELECT a, NULL AS r FROM t AS o
            WHERE (SELECT MAX(s.x) FROM (SELECT x FROM u WHERE u.k = o.a) AS s) > 6
            """,
            [(2, None), (3, None)],
        ),
        (
            "SELECT a, (SELECT b.v FROM (SELECT a * 10 AS v) AS b) AS r FROM t AS o",
            [(1, 10), (2, 20), (3, 30), (4, 40)],
        ),
        (
            """
            SELECT a, (
                SELECT MIN(s.y) FROM (SELECT x AS y FROM u WHERE k = a) AS s
            ) AS r FROM t AS o
            """,
            [(1, 5), (2, 7), (3, 8), (4, None)],
        ),
        # `u.k` reads the outer `u`, not the relation of the derived table.
        (
            """
            SELECT o.a, (
                SELECT MAX(s.x) FROM (SELECT x FROM u WHERE u.k = o.a) AS s
                WHERE s.x > u.k
            ) AS r FROM t AS o CROSS JOIN (SELECT 5 AS k) AS u
            """,
            [(1, 6), (2, 7), (3, 8), (4, None)],
        ),
    ],
)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_scalar_subquery_derived_table_reads_outer(
    query: str, expected: list[tuple[int, int | None]], engine: EngineType
) -> None:
    ctx = pl.SQLContext(
        t=pl.DataFrame({"a": [1, 2, 3, 4]}),
        u=pl.DataFrame({"k": [1, 1, 2, 3], "x": [5, 6, 7, 8]}),
    )
    res = ctx.execute(query).sort("a").collect(engine=engine)
    assert res.rows() == expected


@pytest.mark.parametrize(
    "query",
    [
        # An item that is not read must still resolve.
        "SELECT a, (SELECT COUNT(*) FROM (SELECT o.b AS v FROM u) AS d) AS r FROM t AS o",
        # The selector reads the columns of the derived table.
        """
        SELECT a, (
            SELECT MAX(COLUMNS('^x$')) FROM (SELECT k AS x FROM u WHERE u.k = o.a) AS d
        ) AS r FROM t AS o
        """,
    ],
)
def test_scalar_subquery_derived_table_reads_outer_unsupported(query: str) -> None:
    ctx = pl.SQLContext(
        t=pl.DataFrame({"a": [1, 2, 3, 4]}),
        u=pl.DataFrame({"k": [1, 1, 2, 3], "x": [5, 6, 7, 8]}),
    )
    with pytest.raises(pl.exceptions.SQLInterfaceError, match="named 'o'"):
        ctx.execute(query, eager=True)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            """
            SELECT a, (
                SELECT COUNT(*) FROM (
                    SELECT * FROM t AS m
                    WHERE EXISTS (SELECT 1 FROM t AS i WHERE i.a = m.a AND i.a = o.a)
                ) AS s
            ) AS n FROM t AS o
            """,
            [(1, 1), (2, 1), (3, 1)],
        ),
        (
            """
            SELECT o.a, x.n FROM t AS o, LATERAL (
                SELECT COUNT(*) AS n FROM t AS m
                WHERE EXISTS (SELECT 1 FROM t AS i WHERE i.a = m.a AND i.a <= o.a)
            ) AS x
            """,
            [(1, 1), (2, 2), (3, 3)],
        ),
        # The `o` of the derived table in the nested query is visible only there.
        (
            """
            SELECT o.a, x.n FROM t AS o, LATERAL (
                SELECT COUNT(*) AS n FROM t AS m WHERE EXISTS (
                    SELECT 1 FROM (SELECT a FROM t AS o) AS i
                    WHERE i.a = m.a AND i.a = o.a
                )
            ) AS x
            """,
            [(1, 1), (2, 1), (3, 1)],
        ),
        # `rec.a` reads the outer row, and the struct column `rec` in the nested query.
        (
            """
            SELECT rec.a, x.n FROM t AS rec, LATERAL (
                SELECT COUNT(*) AS n FROM t AS m
                WHERE m.a <= rec.a AND EXISTS (SELECT 1 FROM v AS i WHERE rec.a = 2)
            ) AS x
            """,
            [(1, 1), (2, 2), (3, 3)],
        ),
        # `x.a` reads the outer row, as the column `x` of `u` is no struct.
        (
            """
            SELECT x.a, (
                SELECT COUNT(*) FROM (
                    SELECT * FROM t AS m
                    WHERE EXISTS (SELECT 1 FROM u WHERE u.k = m.a AND u.k = x.a)
                ) AS s
            ) AS n FROM t AS x
            """,
            [(1, 1), (2, 1), (3, 0)],
        ),
        # The `o` of the nested query is its own relation.
        (
            """
            SELECT o.a, x.n FROM t AS o, LATERAL (
                SELECT COUNT(*) AS n FROM t AS m
                WHERE EXISTS (SELECT 1 FROM t AS o WHERE o.a = m.a)
            ) AS x
            """,
            [(1, 3), (2, 3), (3, 3)],
        ),
        (
            """
            SELECT o.a, x.n FROM t AS o, LATERAL (
                SELECT COUNT(*) AS n FROM t AS m WHERE EXISTS (
                    SELECT 1 FROM u WHERE u.k = m.a AND EXISTS (
                        SELECT 1 FROM t AS z WHERE z.a = u.k AND z.a <= o.a
                    )
                )
            ) AS x
            """,
            [(1, 1), (2, 2), (3, 2)],
        ),
        (
            """
            SELECT o.a, x.v FROM t AS o, LATERAL (
                SELECT m.a AS v FROM t AS m
                WHERE NOT EXISTS (SELECT 1 FROM u WHERE u.k = m.a AND u.x > o.a + 4)
            ) AS x
            """,
            [(1, 3), (2, 1), (2, 3), (3, 1), (3, 2), (3, 3)],
        ),
        (
            "SELECT a, (SELECT MAX(s.a) FROM (SELECT * FROM t AS m WHERE m.a < o.a) AS s) "
            "AS n FROM t AS o",
            [(1, None), (2, 1), (3, 2)],
        ),
        (
            "SELECT a, (SELECT COUNT(*) FROM (SELECT x FROM u WHERE u.k = o.a) AS s) "
            "AS n FROM t AS o",
            [(1, 2), (2, 1), (3, 0)],
        ),
    ],
)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_exists_in_derived_table_reads_outer(
    query: str, expected: list[tuple[int, int | None]], engine: EngineType
) -> None:
    ctx = pl.SQLContext(
        t=pl.DataFrame({"a": [1, 2, 3]}),
        u=pl.DataFrame({"k": [1, 1, 2, None], "x": [5, 6, 7, 8]}),
        v=pl.DataFrame({"rec": [{"a": 2}]}),
    )
    res = ctx.execute(query).collect(engine=engine)
    assert sorted(res.rows(), key=str) == expected


def test_inner_subquery_filter_of_subquery_correlated_by_unqualified_name() -> None:
    # A conjunct with a nested subquery that reads only the inner relations, in a
    # subquery that reads the outer row by an unqualified name.
    frames = {
        "o": pl.DataFrame({"x": [1, 2, 3]}),
        "t": pl.DataFrame({"k": [1, 1, 2], "g": [1, 2, 2]}),
        "u": pl.DataFrame({"v": [1, 5]}),
    }
    for query in [
        "SELECT x FROM o WHERE EXISTS (SELECT * FROM t WHERE k = x AND EXISTS (SELECT * FROM u WHERE v = g)) ORDER BY x",
        "SELECT x FROM o WHERE NOT EXISTS (SELECT * FROM t WHERE k = x AND EXISTS (SELECT * FROM u WHERE v = g)) ORDER BY x",
        "SELECT x FROM o WHERE EXISTS (SELECT * FROM t WHERE k = x AND NOT EXISTS (SELECT * FROM u WHERE v = g)) ORDER BY x",
        "SELECT x FROM o WHERE EXISTS (SELECT * FROM t WHERE k = x AND g IN (SELECT v FROM u)) ORDER BY x",
        "SELECT x, (SELECT COUNT(*) FROM t WHERE k = x AND EXISTS (SELECT * FROM u WHERE v = g)) AS n FROM o ORDER BY x",
        "SELECT x, (SELECT COUNT(*) FROM t WHERE k = x AND g IN (SELECT v FROM u)) AS n FROM o ORDER BY x",
    ]:
        assert_sql_matches(frames, query=query, compare_with="duckdb")
    frames = {
        "a": pl.DataFrame({"k": [1, 2]}),
        "c": pl.DataFrame({"ck": [1, 2], "x": [1, 2]}),
        "e": pl.DataFrame({"ek": [1, 2]}),
    }
    assert_sql_matches(
        frames,
        query="""
        SELECT a.k, e.ek FROM a JOIN e ON EXISTS (
            SELECT 1 FROM c WHERE c.ck = a.k AND c.x > (SELECT AVG(k) FROM a)
        ) ORDER BY a.k, e.ek
        """,
        compare_with="duckdb",
    )


@pytest.mark.parametrize(
    "query",
    [
        # Two derived tables.
        "SELECT x, (SELECT COUNT(*) FROM (SELECT DISTINCT * FROM (SELECT a FROM t WHERE k = x) AS d1) AS d2) AS n FROM o",
        "SELECT o.x, (SELECT COUNT(*) FROM (SELECT d1.a FROM (SELECT t.a FROM t WHERE t.k = o.x) AS d1) AS d2) AS n FROM o",
        # Three derived tables.
        "SELECT x, (SELECT SUM(d3.a) FROM (SELECT * FROM (SELECT DISTINCT a FROM (SELECT a FROM t WHERE k = x) AS d1) AS d2) AS d3) AS n FROM o",
        # A UNION ALL in the derived table.
        "SELECT o.x, (SELECT COUNT(*) FROM (SELECT a FROM t WHERE t.k = o.x UNION ALL SELECT a FROM t WHERE t.k = o.x) AS d) AS n FROM o",
        "SELECT x, (SELECT COUNT(*) FROM (SELECT a FROM t WHERE k = x UNION SELECT a FROM t WHERE k = x + 1) AS d) AS n FROM o",
        # A derived table with a scalar subquery of its own.
        "SELECT x, (SELECT COUNT(*) FROM (SELECT *, (SELECT MAX(a) FROM t) AS m FROM t WHERE k = x) AS d) AS n FROM o",
        # A derived table joined to a LATERAL.
        "SELECT x, (SELECT COUNT(*) FROM (SELECT * FROM t WHERE k = x) AS l, LATERAL (SELECT 1 AS one) AS a) AS n FROM o",
        # A limit of the derived table applies per outer row.
        "SELECT x, (SELECT SUM(s.a) FROM (SELECT a FROM t WHERE t.k = o.x ORDER BY a DESC LIMIT 1) AS s) AS n FROM o",
        # The aggregate reads a derived column that holds a value of the outer row.
        "SELECT x, (SELECT MAX(d.v) FROM (SELECT o.x * 10 AS v FROM t) AS d) AS n FROM o",
        # A scalar subquery in WHERE.
        "SELECT x FROM o WHERE (SELECT COUNT(*) FROM (SELECT DISTINCT * FROM (SELECT a FROM t WHERE k = x) AS d1) AS d2) > 0",
        # An aggregate has one row, also with a limit; an offset skips it.
        "SELECT x, (SELECT COUNT(*) FROM (SELECT DISTINCT a FROM t WHERE k = x) AS d LIMIT 2) AS n FROM o",
        "SELECT x, (SELECT COUNT(*) FROM (SELECT DISTINCT a FROM t WHERE k = x) AS d OFFSET 1) AS n FROM o",
        # A LATERAL reads the derived table before it.
        "SELECT x, (SELECT COUNT(*) FROM (SELECT a FROM t WHERE k = x) AS d, LATERAL (SELECT d.a AS v) AS e) AS n FROM o",
        # Wildcards of derived tables.
        "SELECT x, (SELECT COUNT(*) FROM (SELECT DISTINCT * FROM (SELECT DISTINCT * FROM (SELECT a FROM t WHERE k = o.x) AS d0) AS d1) AS d2) AS n FROM o",
        # The item keeps the name of the outer column it reads.
        "SELECT x, (SELECT MAX(d.x) FROM (SELECT o.x FROM t WHERE t.k = o.x) AS d) AS n FROM o",
    ],
)
def test_scalar_subquery_reads_outer_through_nested_derived_tables(query: str) -> None:
    frames = {
        "o": pl.DataFrame({"x": [1, 2, 3]}),
        "t": pl.DataFrame({"k": [1, 1, 2], "a": [10, 20, 30]}),
    }
    assert_sql_matches(
        frames, query=query, compare_with="duckdb", check_row_order=False
    )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT o.x, l.n FROM o, LATERAL (SELECT COUNT(*) AS n FROM (SELECT DISTINCT t.a FROM t WHERE t.k = o.x) AS d) AS l",
        "SELECT x, l.n FROM o, LATERAL (SELECT COUNT(*) AS n FROM (SELECT a FROM t WHERE k = x) AS d) AS l",
        "SELECT o.x, l.a FROM o, LATERAL (SELECT d2.a FROM (SELECT d1.a FROM (SELECT t.a FROM t WHERE t.k = o.x) AS d1) AS d2) AS l",
        "SELECT x, l.n FROM o LEFT JOIN LATERAL (SELECT COUNT(*) AS n FROM (SELECT DISTINCT * FROM (SELECT a FROM t WHERE k = x) AS d1) AS d2) AS l ON TRUE",
        # A set operation as the derived table, or in it.
        "SELECT o.x, l.a FROM o, LATERAL (SELECT t.a FROM t WHERE t.k = o.x UNION ALL SELECT t.a FROM t WHERE t.k = o.x) AS l",
        "SELECT o.x, l.a FROM o, LATERAL (SELECT t.a FROM t WHERE t.k = o.x EXCEPT SELECT t.a FROM t WHERE t.a > 10) AS l",
        "SELECT o.x, l.n FROM o, LATERAL (SELECT COUNT(*) AS n FROM (SELECT a FROM t WHERE t.k = o.x UNION ALL SELECT a FROM t) AS d) AS l",
        # The `*` of the derived table selects the columns of its relations only.
        "SELECT o.x, l.* FROM o, LATERAL (SELECT * FROM t WHERE t.k = o.x) AS l",
        # The item keeps the name of the outer column it reads.
        "SELECT o.x, l.x AS lx FROM o, LATERAL (SELECT d.x FROM (SELECT o.x) AS d) AS l",
        "SELECT o.x, l.x AS lx FROM o, LATERAL (SELECT d.x FROM (SELECT (o.x) FROM t) AS d) AS l",
        # A derived table can't read the relations of the query it is in.
        "SELECT o.x, l.x AS lx FROM o, LATERAL (SELECT d.x FROM (SELECT x) AS d) AS l",
        "SELECT o.x, l.x AS lx FROM o, LATERAL (SELECT d.x FROM (SELECT x) AS d WHERE EXISTS (SELECT 1 FROM t WHERE t.a > x * 15)) AS l",
        "SELECT o.x, l.v FROM o, LATERAL (SELECT x AS v FROM (SELECT x + 100 AS y) AS d(x)) AS l",
        # Unless it is read implicitly LATERAL.
        "SELECT o.x, l.v FROM o, LATERAL (SELECT d.v FROM t CROSS JOIN (SELECT k AS v) AS d WHERE o.x > 1) AS l",
    ],
)
def test_lateral_reads_outer_through_nested_derived_tables(query: str) -> None:
    frames = {
        "o": pl.DataFrame({"x": [1, 2, 3]}),
        "t": pl.DataFrame({"k": [1, 1, 2], "a": [10, 20, 30]}),
    }
    assert_sql_matches(
        frames, query=query, compare_with="duckdb", check_row_order=False
    )


def test_lateral_nested_names() -> None:
    # A wildcard over joined relations with a column of the same name selects it
    # renamed, which the outer row also has.
    frames = {
        "o": pl.DataFrame({"x": [1], "k:u": [99]}),
        "t": pl.DataFrame({"k": [1]}),
        "u": pl.DataFrame({"k": [7]}),
    }
    query = """
    SELECT l.v FROM o, LATERAL (
        SELECT "k:u" AS v FROM (SELECT * FROM t CROSS JOIN u WHERE t.k = o.x) AS d
    ) AS l
    """
    assert pl.SQLContext(frames).execute(query, eager=True).rows() == [(7,)]
    query = """
    SELECT (SELECT "k:u" FROM (SELECT k FROM t WHERE k = o.x) AS d CROSS JOIN u LIMIT 1) AS v
    FROM o
    """
    assert pl.SQLContext(frames).execute(query, eager=True).rows() == [(7,)]
    query = """
    SELECT l.v FROM o, LATERAL (
        SELECT (SELECT "k:u" FROM (SELECT k FROM t WHERE k = o.x) AS d CROSS JOIN u LIMIT 1) AS v
    ) AS l
    """
    assert pl.SQLContext(frames).execute(query, eager=True).rows() == [(7,)]
    # A semi join keeps the left columns only.
    query = """
    SELECT l.v FROM o, LATERAL (
        SELECT "k:u" AS v FROM t SEMI JOIN u ON t.k + 6 = u.k WHERE o.x = t.k
    ) AS l
    """
    assert pl.SQLContext(frames).execute(query, eager=True).rows() == [(99,)]
    # The name of a replaced item binds first in ORDER BY.
    assert_sql_matches(
        {
            "o": pl.DataFrame({"x": [10]}),
            "t": pl.DataFrame({"x": [1, 4, 2], "k": [10, 40, 20]}),
        },
        query="SELECT l.a, l.b FROM o, LATERAL (SELECT * FROM (SELECT o.x, t.k FROM t ORDER BY x, t.k DESC LIMIT 1) AS d(a, b)) AS l",
        compare_with="duckdb",
    )
    assert_sql_matches(
        {
            "o": pl.DataFrame({"x": [10]}),
            "t": pl.DataFrame({"x": [1, 4], "k": [10, 40]}),
        },
        query="SELECT l.b FROM o, LATERAL (SELECT o.x, d.k FROM (SELECT * FROM t WHERE t.k >= o.x) AS d ORDER BY x, d.k DESC LIMIT 1) AS l(a, b)",
        compare_with="duckdb",
    )
    # ORDER BY names a qualified column by its column name.
    struct_frames = {
        "o": pl.DataFrame({"x": [10]}),
        "t": pl.DataFrame({"s": [{"x": 3}, {"x": 1}, {"x": 2}], "v": [77, 33, 88]}),
    }
    query = """
    SELECT l.v FROM o, LATERAL (
        SELECT d.v FROM (SELECT t.s.x, v FROM t ORDER BY x, v DESC LIMIT 1) AS d
        WHERE o.x > 0
    ) AS l
    """
    assert pl.SQLContext(struct_frames).execute(query, eager=True).rows() == [(33,)]
    # An expression is named after a column it reads, outer or not.
    cast_frames = {"o": pl.DataFrame({"k": [9]}), "t": pl.DataFrame({"k": [1, 2]})}
    query = """
    SELECT l.k FROM o, LATERAL (
        SELECT CAST(t.k AS BIGINT), o.k FROM t ORDER BY t.k LIMIT 1
    ) AS l
    """
    assert pl.SQLContext(cast_frames).execute(query, eager=True).rows() == [(1,)]
    query = """
    SELECT l.k FROM o, LATERAL (
        SELECT d.k FROM (SELECT CAST(o.k AS BIGINT), t.k FROM t) AS d
    ) AS l
    """
    assert pl.SQLContext(cast_frames).execute(query, eager=True).rows() == [(9,), (9,)]
    query = """
    SELECT l.v FROM o, LATERAL (
        SELECT CAST(o.k AS BIGINT), d.v
        FROM (SELECT * FROM t WHERE t.k < o.k) AS d
        ORDER BY k, d.v DESC LIMIT 1
    ) AS l(ck, v)
    """
    cast_frames["t"] = pl.DataFrame({"k": [1, 2], "v": [100, 200]})
    assert pl.SQLContext(cast_frames).execute(query, eager=True).rows() == [(200,)]
    query = """
    SELECT l.v FROM o, LATERAL (
        SELECT d.v FROM (
            SELECT CASE WHEN t.k > o.k THEN 1 ELSE 0 END, t.v
            FROM t ORDER BY k, t.v DESC LIMIT 1
        ) AS d
    ) AS l
    """
    assert pl.SQLContext(cast_frames).execute(query, eager=True).rows() == [(100,)]
    # ORDER BY reads the item of the scalar subquery first.
    query = """
    SELECT id, (
        SELECT d.s.x FROM (SELECT * FROM t WHERE t.v > o.id) AS d ORDER BY x LIMIT 1
    ) AS chosen FROM o
    """
    frames_by_name = {
        "o": pl.DataFrame({"id": [1]}),
        "t": pl.DataFrame({"s": [{"x": 3}, {"x": 1}], "x": [1, 2], "v": [77, 33]}),
    }
    assert pl.SQLContext(frames_by_name).execute(query, eager=True).rows() == [(1, 1)]
    # ORDER BY that names no item, or an item a wildcard doesn't select.
    for order_by in ["t.v", "id, t.v DESC"]:
        assert_sql_matches(
            {},
            query=f"""
            SELECT l.id, l.v FROM (VALUES (1), (2)) AS o(id), LATERAL (
                SELECT o.id, t.* FROM (VALUES (2), (3)) AS t(v)
                WHERE t.v > o.id ORDER BY {order_by} LIMIT 1
            ) AS l ORDER BY l.id
            """,
            compare_with="duckdb",
        )
    # An expression keeps the name of the outer column it reads.
    query = """
        SELECT l.v FROM (VALUES (9, 1)) AS o(k, z), LATERAL (
            SELECT e.v FROM (SELECT CAST(o.k AS BIGINT), o.z) AS d
            NATURAL JOIN (VALUES (9, 1, 'match'), (20, 1, 'extra')) AS e(k, z, v)
        ) AS l
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [("match",)]
    # ORDER BY reads an outer column before an item that SQL gives no name.
    query = """
    SELECT l.k FROM (VALUES (10)) AS o(len), LATERAL (
        SELECT d.k FROM (
            SELECT k, COUNT(*) FROM (VALUES (1), (2), (2)) AS t(k)
            GROUP BY k ORDER BY len DESC, k LIMIT 1
        ) AS d WHERE o.len > 0
    ) AS l
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [(1,)]
    query = """
    SELECT l.v FROM (VALUES (5)) AS o(price), LATERAL (
        SELECT d.v FROM (
            SELECT s #> '{product,price}', v
            FROM (VALUES ({'product': {'price': 9}}, 1), ({'product': {'price': 3}}, 2)) AS i(s, v)
            ORDER BY price, v LIMIT 1
        ) AS d WHERE o.price > 0
    ) AS l
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [(1,)]
    # ORDER BY repeats a GROUP BY expression that reads the outer row.
    query = """
        SELECT l.* FROM (VALUES (-1)) AS o(n), LATERAL (
            SELECT i.x * o.n, COUNT(*) AS cnt FROM (VALUES (1), (2), (2)) AS i(x)
            GROUP BY i.x * o.n ORDER BY i.x * o.n DESC LIMIT 1
        ) AS l
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [(-1, 1)]
    # ORDER BY reads a field of an outer column before one of a SELECT item, and a path
    # field of any name.
    query = """
    SELECT l.v FROM (VALUES ({'price': 5}, 1)) AS o(stats, k), LATERAL (
        SELECT d.v FROM (
            SELECT i.details AS stats, i.v
            FROM (VALUES ({'price': 9}, 1), ({'price': 3}, 2)) AS i(details, v)
            ORDER BY stats.price, i.v LIMIT 1
        ) AS d WHERE o.k > 0
    ) AS l
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [(1,)]
    query = """
    SELECT l.v FROM (VALUES (5)) AS o("unit-price"), LATERAL (
        SELECT d.v FROM (
            SELECT s #> '{product,unit-price}', v FROM (VALUES
                ({'product': {'unit-price': 9}}, 1), ({'product': {'unit-price': 3}}, 2)
            ) AS i(s, v)
            ORDER BY "unit-price", v LIMIT 1
        ) AS d WHERE o."unit-price" > 0
    ) AS l
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [(1,)]
    query = """
    SELECT l.v FROM (VALUES (7)) AS o(price), LATERAL (
        SELECT IF(active, o.price, 0), v FROM (VALUES (true, 1), (false, 2)) AS i(active, v)
        ORDER BY price, v LIMIT 1
    ) AS l
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [(1,)]
    # ORDER BY reads a field of a struct item, nested or not, if no outer column has its
    # name.
    for (nested, item), (name, expected_v) in itertools.product(
        [
            (True, "i.details.stats"),
            (False, "i.details.stats"),
            (False, "i.details.stats AS stats"),
        ],
        [("other", 2), ("stats", 1)],
    ):
        inner = f"""
            SELECT {item}, i.v
            FROM (VALUES ({{'stats': {{'price': 9}}}}, 1), ({{'stats': {{'price': 3}}}}, 2))
                AS i(details, v)
            WHERE o.k > 0 ORDER BY stats.price, i.v LIMIT 1
        """
        if nested:
            inner = f"SELECT d.v FROM ({inner}) AS d"
        query = f"""
        SELECT l.v FROM (VALUES ({{'price': 5}}, 1)) AS o({name}, k), LATERAL ({inner}) AS l
        """
        assert pl.SQLContext().execute(query, eager=True).rows() == [(expected_v,)]
    # A nested query reads its own items by name: a field, DISTINCT ON, a wildcard.
    struct_frames = {
        "i": pl.DataFrame({"s": [{"x": 8}, {"x": 8}, {"x": -5}], "v": [1, 2, 3]}),
        "w": pl.DataFrame(
            {"s": [{"stats": {"price": 9}}, {"stats": {"price": 3}}], "v": [1, 2]}
        ),
    }
    for derived, expected in [
        ("SELECT (i.s).x, i.v FROM i ORDER BY x DESC, v DESC LIMIT 1", [(2,)]),
        ("SELECT DISTINCT ON (x) i.s.x, i.v FROM i ORDER BY v", [(1,), (3,)]),
        ("SELECT s.*, v FROM w ORDER BY stats.price, v LIMIT 1", [(2,)]),
    ]:
        query = f"""
        SELECT l.v FROM (VALUES (5, {{'price': 5}})) AS o(x, other), LATERAL (
            SELECT d.v FROM ({derived}) AS d WHERE o.x > 0
        ) AS l ORDER BY 1
        """
        assert (
            pl.SQLContext(struct_frames).execute(query, eager=True).rows() == expected
        )
    # WHERE reads the outer column of the name that ORDER BY reads an item of.
    query = """
    SELECT l.v FROM (VALUES (7)) AS o(price), LATERAL (
        SELECT i.s.price, i.v FROM (VALUES ({'price': 1}, 5), ({'price': 0}, 9)) AS i(s, v)
        WHERE i.v < price ORDER BY price
    ) AS l
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [(5,)]
    # ORDER BY reads an item that has the name of the outer relation.
    query = """
    SELECT o.k, l.o FROM (VALUES (1, 10), (2, 20)) AS o(k, o), LATERAL (
        SELECT i.v AS o FROM (VALUES (1, 10), (2, 20)) AS i(k, v)
        WHERE i.k = o.k ORDER BY o
    ) AS l ORDER BY 1
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [(1, 10), (2, 20)]
    # A NATURAL join merges the columns of the same name, so `k:u` reads the outer row.
    for join in ["NATURAL JOIN", "NATURAL RIGHT JOIN", "NATURAL FULL JOIN"]:
        query = f"""
        SELECT l.v FROM (VALUES (99)) AS o("k:u"), LATERAL (
            SELECT "k:u" AS v
            FROM (VALUES (0)) AS a(z), (VALUES (1)) AS t(k) {join} (VALUES (1)) AS u(k)
        ) AS l
        """
        assert pl.SQLContext().execute(query, eager=True).rows() == [(99,)]
    # A SELECT alias doesn't hide the outer relation of its name.
    query = """
    SELECT o.k, l.o FROM (VALUES (1), (2)) AS o(k), LATERAL (
        SELECT i.v AS o FROM (VALUES (1, 10), (2, 20)) AS i(k, v) WHERE i.k = o.k
    ) AS l ORDER BY 1
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [(1, 10), (2, 20)]
    # A path key may hold a dot.
    query = """
    SELECT l.v FROM (VALUES (5)) AS o("unit.price"), LATERAL (
        SELECT d.v FROM (
            SELECT s #> '{product,unit.price}', v FROM (VALUES
                ({'product': {'unit.price': 9}}, 1), ({'product': {'unit.price': 3}}, 2)
            ) AS i(s, v)
            ORDER BY "unit.price", v LIMIT 1
        ) AS d WHERE o."unit.price" > 0
    ) AS l
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [(1,)]
    # A CASE is named after its results, not its conditions.
    for item in (
        "CASE WHEN i.amount >= threshold THEN i.amount END",
        "CASE WHEN threshold <= i.amount THEN i.amount END",
        "COALESCE(i.amount, threshold)",
    ):
        query = f"""
        SELECT l.* FROM (VALUES (7)) AS o(threshold), LATERAL (
            SELECT i.k, MAX({item})
            FROM (VALUES (1, 9), (2, 3)) AS i(k, amount)
            GROUP BY i.k HAVING SUM(i.amount) > threshold
        ) AS l
        """
        assert pl.SQLContext().execute(query, eager=True).rows() == [(1, 9)]
    # An expression is named after the first column it reads.
    query = """
    SELECT l.* FROM (VALUES (1)) AS o(target), LATERAL (
        SELECT i.k, AVG(i.x - o.target)
        FROM (VALUES (3, 1), (4, 2), (4, 2)) AS i(k, x)
        GROUP BY i.k HAVING AVG(i.x) > target
    ) AS l
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [(4, 1.0)]
    # HAVING may read an outer column, or a RENAME of a wildcard.
    having_frames = {
        "o": pl.DataFrame({"k": [9], "price": [9], "min_rows": [1]}),
        "t": pl.DataFrame({"k": [1, 2], "v": [100, 200]}),
    }
    query = """
    SELECT l.k, l.n FROM o, LATERAL (
        SELECT k, COUNT(*) FROM t WHERE k <= o.k GROUP BY k HAVING COUNT(*) >= min_rows
    ) AS l(k, n) ORDER BY 1
    """
    assert pl.SQLContext(having_frames).execute(query, eager=True).rows() == [
        (1, 1),
        (2, 1),
    ]
    query = """
    SELECT l.price FROM o, LATERAL (
        SELECT d.price FROM (
            SELECT * RENAME (v AS price) FROM t ORDER BY price DESC LIMIT 1
        ) AS d WHERE o.price > 0
    ) AS l
    """
    assert pl.SQLContext(having_frames).execute(query, eager=True).rows() == [(200,)]
    query = """
    SELECT l.v FROM o, LATERAL (
        SELECT d.v FROM (SELECT t.* RENAME (v AS price), price + 1 AS v FROM t) AS d
        WHERE o.price > 0
    ) AS l ORDER BY 1
    """
    assert pl.SQLContext(having_frames).execute(query, eager=True).rows() == [
        (101,),
        (201,),
    ]
    # GROUP BY repeats an item that reads the outer row.
    query = """
    SELECT d.* FROM o CROSS JOIN LATERAL (
        SELECT i.x + o.k, COUNT(*) AS n FROM i GROUP BY i.x + o.k
    ) AS d ORDER BY 1, 2
    """
    group_frames = {
        "o": pl.DataFrame({"k": [1, 2]}),
        "i": pl.DataFrame({"x": [1, 1, 2]}),
    }
    assert pl.SQLContext(group_frames).execute(query, eager=True).rows() == [
        (2, 2),
        (3, 1),
        (3, 2),
        (4, 1),
    ]
    # ORDER BY an item name the outer row doesn't have.
    group_frames["i"] = pl.DataFrame({"k": [1, 1, 2], "x": [5, 6, 7]})
    query = """
    SELECT l.* FROM o, LATERAL (
        SELECT i.k, COUNT(*) FROM i WHERE i.x > o.k GROUP BY i.k ORDER BY len DESC LIMIT 1
    ) AS l
    """
    assert pl.SQLContext(group_frames).execute(query, eager=True).rows() == [
        (1, 2),
        (1, 2),
    ]
    # A wildcard of a struct column may name any column.
    query = """
    SELECT l.* FROM o, LATERAL (
        SELECT o.k AS z, t.price FROM (SELECT s.* FROM i ORDER BY price DESC LIMIT 1) AS t
    ) AS l ORDER BY 1
    """
    struct_wildcard_frames = {
        "o": pl.DataFrame({"k": [1, 2], "price": [100, 200]}),
        "i": pl.DataFrame({"s": [{"price": 3}, {"price": 7}]}),
    }
    assert pl.SQLContext(struct_wildcard_frames).execute(query, eager=True).rows() == [
        (1, 7),
        (2, 7),
    ]
    # HAVING of a set operation branch reads the outer column, not the item.
    query = """
    SELECT l.val FROM (VALUES (2)) AS o(x), LATERAL (
        SELECT t.s.x FROM (VALUES ({'x': -1}), ({'x': 1})) AS t(s)
        GROUP BY t.s.x HAVING x > 0
        UNION ALL SELECT o.x
    ) AS l(val) ORDER BY 1
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [(-1,), (1,), (2,)]
    # A derived table reads the FROM items before it first.
    assert_sql_matches(
        {"o": pl.DataFrame({"x": [1], "k": [9]}), "t": pl.DataFrame({"k": [5, 6]})},
        query="SELECT l.v FROM o, LATERAL (SELECT d.v FROM t CROSS JOIN (SELECT k AS v) AS d WHERE o.x > 0) AS l ORDER BY 1",
        compare_with="duckdb",
    )
    # As do items of the same name.
    frames["o"] = pl.DataFrame({"x": [1], "k:1": [99]})
    query = """
    SELECT l.v FROM o, LATERAL (
        SELECT "k:1" AS v FROM (SELECT t.k, u.k FROM t CROSS JOIN u WHERE t.k = o.x) AS d
    ) AS l
    """
    assert pl.SQLContext(frames).execute(query, eager=True).rows() == [(7,)]
    # The planner renames the later of the outer and inner items of the same name.
    frames["o"] = pl.DataFrame({"k": [9]})
    for items, value in [("o.k, t.k", 9), ("t.k, o.k", 1), ("o.k AS k, t.k", 9)]:
        query = f"SELECT l.v FROM o, LATERAL (SELECT d.k AS v FROM (SELECT {items} FROM t) AS d) AS l"
        assert pl.SQLContext(frames).execute(query, eager=True).rows() == [(value,)]
    # An outer column read by a nested query keeps its name.
    assert_sql_matches(
        {"o": pl.DataFrame({"x": [1, 2]})},
        query="SELECT l.v FROM o, LATERAL (SELECT (SELECT x) AS v) AS l ORDER BY 1",
        compare_with="duckdb",
    )
    # Outer columns of the same name, named by the alias.
    assert_sql_matches(
        {"t": pl.DataFrame({"k": [1]}), "u": pl.DataFrame({"k": [7]})},
        query="SELECT l.a, l.b FROM t CROSS JOIN u CROSS JOIN LATERAL (SELECT t.k, u.k) AS l(a, b)",
        compare_with="duckdb",
    )


_AGGREGATES_31464 = [
    "COUNT(*)",
    "COUNT(*) FILTER (WHERE FALSE)",
    "COUNT(1 + 1)",
    "COUNT(NULL)",
    "COUNT(DISTINCT 1)",
    "COUNT(DISTINCT c.n) FILTER (WHERE c.b)",
    "COUNT_IF(c.b)",
    "COUNT_IF(TRUE)",
    "APPROX_COUNT_DISTINCT(c.n)",
    "APPROX_COUNT_DISTINCT(1)",
    "APPROX_COUNT_DISTINCT(c.n) FILTER (WHERE c.b)",
    "TOTAL(c.x)",
    "TOTAL(1)",
    "SUM(c.n)",
    "SUM(1)",
    "AVG(c.x)",
    "MIN(c.x)",
    "MAX(c.s)",
    "MAX(1) FILTER (WHERE c.b)",
    "MEDIAN(c.x)",
    "STDDEV(c.x)",
    "VARIANCE(c.x)",
    "STDDEV_POP(c.x)",
    "VAR_POP(c.x)",
    "VAR_POP(1)",
    "BOOL_AND(c.b)",
    "BOOL_OR(c.b)",
    "FIRST(c.x ORDER BY c.x)",
    "LAST(c.x ORDER BY c.x)",
    "FIRST_VALUE(c.x ORDER BY c.x DESC)",
    "ANY_VALUE(1)",
    "ARRAY_AGG(c.x ORDER BY c.x)",
    "STRING_AGG(c.s, ',' ORDER BY c.s)",
    "STRING_AGG('z', ',')",
    "MAX_BY(c.s, c.x)",
    "MIN_BY(c.s, c.x) FILTER (WHERE c.b)",
    "CORR(c.x, c.n)",
    "COVAR_POP(c.x, c.n)",
    "COVAR_SAMP(c.x, c.n)",
    "QUANTILE_CONT(c.x, 0.5)",
    "QUANTILE_DISC(c.x, 0.5)",
    "QUANTILE_CONT(c.x, 0.5) FILTER (WHERE c.b)",
    "PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY c.x)",
    "PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY c.x)",
    "APPROX_QUANTILE(c.x, 0.5)",
    "TYPEOF(MAX(c.x))",
    "TYPEOF(COUNT(*))",
]


@pytest.mark.parametrize("aggregate", _AGGREGATES_31464)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_correlated_aggregate_over_no_rows_31464(
    aggregate: str, engine: EngineType
) -> None:
    # An outer row gets the subquery run on its own for that row, also when it
    # has no inner rows.
    frames = {
        "p": pl.DataFrame({"id": [1, 2, 3, None]}, schema={"id": pl.Int64}),
        "c": pl.DataFrame(
            {
                "g": [1, 1, 1, 2, None],
                "x": [1.0, 2.0, 4.0, 5.0, 7.0],
                "n": [1, 3, 3, 2, 5],
                "s": ["a", "b", "c", "d", "e"],
                "b": [True, False, True, False, True],
            }
        ),
    }
    ctx = pl.SQLContext(frames)
    for proj in (aggregate, f"CASE WHEN COUNT(*) >= 0 THEN {aggregate} END"):
        for corr in ("c.g = {}", "c.g < {}", "c.g <> {}"):
            values = pl.concat(
                [
                    ctx.execute(
                        f"SELECT {proj} AS v FROM c WHERE {corr.format(key)}"
                    ).collect(engine=engine)
                    for key in ("1", "2", "3", "NULL")
                ],
                how="vertical_relaxed",
            )
            expected = pl.concat([frames["p"], values], how="horizontal")
            subquery = f"(SELECT {proj} FROM c WHERE {corr.format('p.id')})"
            result = ctx.execute(
                f"SELECT id, {subquery} AS v FROM p ORDER BY id NULLS LAST"
            ).collect(engine=engine)
            assert_frame_equal(result, expected)
            result = ctx.execute(
                f"SELECT id FROM p WHERE {subquery} IS NULL ORDER BY id NULLS LAST"
            ).collect(engine=engine)
            assert_frame_equal(
                result, expected.filter(pl.col("v").is_null()).select("id")
            )


@pytest.mark.parametrize(
    ("proj", "expected"),
    [
        ("APPROX_COUNT_DISTINCT(c.x) + COUNT(*)", [4, 2, 0]),
        ("COALESCE(QUANTILE_CONT(c.x, 0.5), 0) + COUNT(*)", [3.5, 6.0, 0.0]),
        ("QUANTILE_CONT(c.x, 0.5)", [1.5, 5.0, None]),
        (
            "COALESCE(MAX_BY(c.s, c.x), 'none') || ':' || COUNT(*)",
            ["b:2", "c:1", "none:0"],
        ),
        ("COUNT(*) FILTER (WHERE c.x > 1)", [1, 1, 0]),
        ("COUNT(DISTINCT 1)", [1, 1, 0]),
        ("MAX_BY(c.s, c.x)", ["b", "c", None]),
    ],
)
def test_correlated_function_aggregate_31464(proj: str, expected: list[Any]) -> None:
    assert_sql_matches(
        {
            "p": pl.DataFrame({"id": [1, 2, 3]}),
            "c": pl.DataFrame(
                {"g": [1, 1, 2], "x": [1.0, 2.0, 5.0], "s": ["a", "b", "c"]}
            ),
        },
        query=f"SELECT id, (SELECT {proj} FROM c WHERE c.g = p.id) AS n FROM p ORDER BY id",
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
        expected={"id": [1, 2, 3], "n": expected},
    )


def test_correlated_narrowing_cast_of_count_31464() -> None:
    # The cast runs after the fill: a matched group of 128 rows overflows to NULL,
    # an outer row without inner rows gets 0.
    frames = {"p": pl.DataFrame({"id": [1, 2]}), "c": pl.DataFrame({"g": [1] * 128})}
    assert_sql_matches(
        frames,
        query="""
          SELECT id, (SELECT TRY_CAST(COUNT(*) AS TINYINT) FROM c WHERE c.g = p.id) AS n
          FROM p ORDER BY id
        """,
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
        expected={"id": [1, 2], "n": [None, 0]},
    )


@pytest.mark.parametrize(
    "aggregate",
    [
        "PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY c.x)",
        "PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY c.x)",
        "QUANTILE_CONT(c.x, 0.5)",
    ],
)
def test_nested_correlated_function_aggregate_31464(aggregate: str) -> None:
    assert_sql_matches(
        {
            "p": pl.DataFrame({"id": [1, 2, 3]}),
            "c": pl.DataFrame({"g": [1, 1, 2], "x": [1.0, 2.0, 5.0]}),
            "d": pl.DataFrame({"y": [10, 20]}),
        },
        query=f"""
          SELECT id FROM p
          WHERE EXISTS (
            SELECT 1 FROM d
            WHERE d.y / 10.0 > (SELECT {aggregate} FROM c WHERE c.g = p.id)
          )
          ORDER BY id
        """,
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
        expected={"id": [1]},
    )


@pytest.mark.parametrize(
    "subquery",
    [
        # WHERE and ORDER BY read the outer `x`, as no SELECT item has the name.
        "SELECT COUNT(*) FROM (SELECT i.v FROM i WHERE i.k = x ORDER BY x, v LIMIT 1) AS d",
        # ORDER BY reads the alias, which is not in scope in a join condition.
        "SELECT MAX(x) FROM (SELECT i.v AS x FROM i JOIN j ON j.k = x ORDER BY x LIMIT 2) AS d",
        # A FROM item doesn't read its own columns, nor those of later FROM items.
        "SELECT MAX(e.x) FROM (SELECT * FROM (SELECT x) AS d) AS e",
        "SELECT MAX(d.a) FROM (SELECT d.a FROM (SELECT x AS a) AS d CROSS JOIN (SELECT 9 AS x) AS e) AS d",
        # A FROM item reads those before it, at every depth.
        "SELECT SUM(e.a) FROM (SELECT d.a FROM i CROSS JOIN LATERAL (SELECT i.v + x AS a) AS d) AS e",
        "SELECT SUM(e.a) FROM (SELECT d.a FROM i AS o CROSS JOIN LATERAL (SELECT o.k AS a) AS d WHERE o.v > x) AS e",
    ],
)
def test_nested_names_are_scoped_by_clause(subquery: str) -> None:
    frames = {
        "o": pl.DataFrame({"x": [1, 2, 4]}),
        "i": pl.DataFrame({"k": [1, 2, 3], "v": [8, 9, 1]}),
        "j": pl.DataFrame({"k": [1, 2]}),
    }
    assert_sql_matches(
        frames,
        query=f"SELECT o.x, ({subquery}) AS r FROM o ORDER BY o.x",
        compare_with="duckdb",
    )


@pytest.mark.parametrize(
    ("derived", "expected"),
    [
        # A FROM item in a join in parentheses reads the FROM items before it.
        (
            "SELECT a FROM (p CROSS JOIN LATERAL (SELECT x AS a) AS d) AS n WHERE o.x > 0",
            [2],
        ),
        # The expressions of a pivot name its own columns.
        (
            "SELECT t.x AS a FROM q UNPIVOT (x FOR name IN (z)) AS t WHERE o.x > 0",
            [8],
        ),
        (
            "SELECT t.jan AS a FROM r PIVOT (SUM(x) FOR m IN (1 AS jan)) AS t WHERE o.x > 0",
            [9],
        ),
        (
            "SELECT t.x AS a FROM r PIVOT (SUM(x) FOR m IN (1 AS jan)) UNPIVOT (x FOR m IN (jan)) AS t WHERE o.x > 0",
            [9],
        ),
        # `o.k` is a column of the outer table, not a field of the SELECT item `o`.
        (
            "SELECT i.s AS o, i.v AS a FROM i WHERE o.k > 0 ORDER BY o.k, i.v LIMIT 1",
            [10],
        ),
        # `p.k` is a field of the outer column `p`, not of the SELECT item `p`.
        (
            "SELECT i.s AS p, i.v AS a FROM i WHERE o.x > 0 ORDER BY p.k, i.v LIMIT 1",
            [10],
        ),
        # The name of the derived table `l` is not in scope inside it.
        (
            "SELECT i.s AS l, i.v AS a FROM i WHERE o.x > 0 ORDER BY l.k, i.v LIMIT 1",
            [10],
        ),
        # `m.k` is a field of the SELECT item `m`, as no column has that name.
        (
            "SELECT i.s AS m, i.v AS a FROM i WHERE o.x > 0 ORDER BY m.k, i.v LIMIT 1",
            [20],
        ),
        # Each query block has its own FROM items.
        (
            "SELECT (SELECT MAX(a) FROM (SELECT x AS a UNION ALL SELECT p.x FROM p) AS d) AS a",
            [2],
        ),
    ],
)
def test_lateral_reads_from_items_in_scope(derived: str, expected: list[int]) -> None:
    ctx = pl.SQLContext(
        o=pl.DataFrame(
            {"x": [1], "k": [1], "o": [0], "p": [{"k": 0}], "l": [{"k": 0}]}
        ),
        r=pl.DataFrame({"m": [1], "x": [9]}),
        p=pl.DataFrame({"x": [2]}),
        q=pl.DataFrame({"z": [8]}),
        i=pl.DataFrame({"s": [{"k": 2}, {"k": 1}], "v": [10, 20]}),
        eager=True,
    )
    df = ctx.execute(f"SELECT l.a FROM o, LATERAL ({derived}) AS l")
    assert_frame_equal(df, pl.DataFrame({"a": expected}))


def test_where_does_not_read_select_alias_of_outer_name() -> None:
    frames = {
        "o": pl.DataFrame({"x": [1, 2, 4]}),
        "i": pl.DataFrame({"k": [1, 2, 3], "v": [8, 9, 1]}),
    }
    for query in [
        "SELECT o.x, l.x AS v FROM o, LATERAL (SELECT i.v AS x FROM i WHERE i.k = x) AS l ORDER BY o.x",
        "SELECT o.x, (SELECT MAX(d.x) FROM (SELECT i.v AS x FROM i WHERE i.k = x) AS d) AS v FROM o WHERE x < 3 ORDER BY x",
    ]:
        assert pl.SQLContext(frames, eager=True).execute(query).rows() == [
            (1, 8),
            (2, 9),
        ]


@pytest.mark.parametrize("nested", [False, True])
def test_qualifier_reads_outer_relation_before_select_alias(nested: bool) -> None:
    inner = """
        SELECT i.s AS o, i.v FROM (VALUES ({'k': 2}, 10), ({'k': 1}, 20)) AS i(s, v)
        WHERE o.k > 0 ORDER BY o.k, i.v LIMIT 1
    """
    if nested:
        inner = f"SELECT d.v FROM ({inner}) AS d"
    # `L` differs from the alias of the LATERAL subquery only in case, and the other
    # `l` is not visible outside `z`.
    for before in [
        "",
        '(VALUES (3)) AS "L"(o), ',
        "((VALUES (3)) AS l(o) CROSS JOIN (VALUES (0)) AS b(j)) AS z, ",
    ]:
        query = f'SELECT v FROM {before}(VALUES (1)) AS o(k), LATERAL ({inner}) AS "l"'
        assert pl.SQLContext().execute(query, eager=True).rows() == [(10,)]


def test_lateral_alias_not_in_its_own_scope() -> None:
    query = """
    SELECT l.v FROM (VALUES (1, {'k': 0})) AS o(x, l), LATERAL (
        SELECT d.v FROM (SELECT {'k': 2} AS l, l.k AS v) AS d WHERE o.x > 0
    ) AS l
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [(0,)]


def test_qualifier_in_order_by_of_nested_set_operation() -> None:
    # `o.k` reads the result of the UNION, as its ORDER BY reads nothing else.
    query = """
    WITH t(x, k) AS (VALUES (1, 5))
    SELECT l.v FROM t AS o, LATERAL (
        SELECT d.v FROM (
            SELECT {'k': 2} AS o, 10 AS v UNION ALL SELECT {'k': 1} AS o, 20 AS v
            ORDER BY o.k, v LIMIT 1
        ) AS d WHERE x > 0
    ) AS l
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [(20,)]


@pytest.mark.parametrize("nested", [False, True])
def test_having_does_not_read_planner_name_of_item(nested: bool) -> None:
    # The planner names the first item `x`.
    inner = """
        SELECT x - SUM(i.v), i.v FROM (VALUES (1), (3)) AS i(v)
        GROUP BY i.v HAVING x - SUM(i.v) > 0
    """
    if nested:
        inner = f"SELECT d.v FROM ({inner}) AS d"
    query = f"SELECT l.v FROM (VALUES (2)) AS o(x), LATERAL ({inner}) AS l"
    assert pl.SQLContext().execute(query, eager=True).rows() == [(1,)]


def test_select_alias_before_relation_hidden_by_join_alias() -> None:
    query = """
    SELECT l.v FROM ((VALUES (1)) AS a(x) CROSS JOIN (VALUES (9)) AS p(k)) AS z, LATERAL (
        SELECT d.v FROM (
            SELECT s AS p, v FROM (VALUES ({'k': 2}, 10), ({'k': 1}, 20)) AS i(s, v)
            ORDER BY p.k, v LIMIT 1
        ) AS d WHERE z.x > 0
    ) AS l
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [(20,)]


def test_outer_name_with_colon_in_nested_query() -> None:
    for join in ["", "CROSS JOIN (VALUES (2)) AS t(j)"]:
        query = f"""
        SELECT l.v FROM (VALUES (7, 1)) AS o("a:b", x), LATERAL (
            SELECT e.v FROM (
                SELECT "a:b" + d.k AS v FROM (SELECT o.x AS k) AS d {join}
            ) AS e
        ) AS l
        """
        assert pl.SQLContext().execute(query, eager=True).rows() == [(8,)]


@pytest.mark.parametrize("item", ["x::int", "o.x::int", "x", "o.x", "o.x * 0"])
@pytest.mark.parametrize("nested", [False, True])
def test_having_reads_outer_column_not_item_of_it(item: str, nested: bool) -> None:
    # The outer relation also has a column of its own name.
    inner = f"""
        SELECT {item}, i.k FROM (VALUES (1)) AS i(k)
        GROUP BY i.k HAVING x > 2 AND x < 2.5
    """
    if nested:
        inner = f"SELECT d.k FROM ({inner}) AS d"
    query = f"SELECT l.k FROM (VALUES (2.1, 0)) AS o(x, o), LATERAL ({inner}) AS l"
    assert pl.SQLContext().execute(query, eager=True).rows() == [(1,)]


@pytest.mark.parametrize(
    ("subquery", "expected"),
    [
        # `x` of WHERE, GROUP BY and HAVING is the outer column, not the item.
        (
            "SELECT (o.s).x AS f, (o.s).x WHERE x > 0 GROUP BY (o.s).x HAVING x > 0",
            [(-5,)],
        ),
        (
            "SELECT (i.s).x AS f, (i.s).x FROM i WHERE x > 0 GROUP BY (i.s).x HAVING COUNT(*) <= x",
            [(-5,), (4,)],
        ),
        ("SELECT COUNT(*) AS f, o.x FROM i WHERE x > 0 GROUP BY i.k % x", [(1,), (2,)]),
        ("SELECT COUNT(*) AS f, o.x FROM i GROUP BY x", [(3,), (3,)]),
    ],
)
def test_group_by_and_having_read_outer_column(
    subquery: str, expected: list[tuple[int]]
) -> None:
    frames = {
        "o": pl.DataFrame({"x": [2, -1], "o": [0, 0], "s": [{"x": -5}, {"x": 4}]}),
        "i": pl.DataFrame({"k": [1, 3, 2], "s": [{"x": -5}, {"x": 4}, {"x": 4}]}),
    }
    query = f"SELECT l.f FROM o, LATERAL ({subquery}) AS l ORDER BY l.f"
    assert pl.SQLContext(frames).execute(query, eager=True).rows() == expected


@pytest.mark.parametrize(
    "clause", ["GROUP BY public.posts.id", "HAVING public.posts.id > 0"]
)
def test_lateral_schema_name_is_also_a_column(clause: str) -> None:
    posts = pl.DataFrame({"id": [1, 2], "public": [True, False]})
    query = f"""
    SELECT posts.id, l.public, l.n FROM public.posts, LATERAL (
        SELECT public.posts.public, COUNT(*) AS n
        FROM (VALUES (1), (1), (2)) AS i(post_id)
        WHERE i.post_id = public.posts.id {clause}
    ) AS l ORDER BY posts.id
    """
    result = pl.SQLContext({"public.posts": posts}).execute(query, eager=True)
    assert result.rows() == [(1, True, 2), (2, False, 1)]


def test_lateral_join_condition_reads_column_that_join_alias_renames() -> None:
    query = """
    SELECT o.x, l.x AS y FROM (VALUES (1), (2)) AS o(x), LATERAL (
        SELECT t.a AS x
        FROM ((VALUES (1), (2)) AS r(x) JOIN (VALUES (2)) AS s(b) ON x = s.b) AS t(a, b)
        WHERE t.a = o.x
    ) AS l
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [(2, 2)]


@pytest.mark.parametrize(
    "subquery",
    [
        "SELECT MAX(k + o.v) FROM i",
        "SELECT CASE WHEN COUNT(*) > o.v THEN o.s ELSE 'z' END FROM i",
        "SELECT k + o.v FROM i WHERE g = 2",
        # ORDER BY reads the column, not the item that Polars names after it.
        "SELECT ABS(k - o.v - 3) FROM i ORDER BY k LIMIT 1",
        "SELECT k FROM i WHERE k <= o.v + 2 ORDER BY k OFFSET 1",
        "SELECT o.v FROM e",
        "SELECT COUNT(*) + o.v FROM e",
        "SELECT COUNT(y.k) FROM i AS x LEFT JOIN i AS y ON x.g = y.g AND y.k > o.v + 2",
        "SELECT MIN(k) FROM (SELECT k FROM i WHERE g = o.v UNION ALL SELECT o.v) AS t",
        "SELECT SUM(k * o.v) FROM i WHERE k > (SELECT MIN(k) + o.v FROM i WHERE g = o.v)",
    ],
)
def test_scalar_subquery_joined_to_outer_rows(subquery: str) -> None:
    assert_sql_matches(
        frames=_outer_and_inner_frames(),
        query=f"SELECT id, ({subquery}) AS r FROM o",
        compare_with="duckdb",
        check_row_order=False,
        check_dtypes=False,
        engines=ENGINES,
    )


@pytest.mark.parametrize(
    "predicate",
    [
        "EXISTS (SELECT g FROM i GROUP BY g HAVING COUNT(*) > o.v)",
        "EXISTS (SELECT MAX(k) FROM i HAVING COUNT(*) > o.v + 2)",
        "EXISTS (SELECT k FROM i WHERE g = o.v OFFSET 1)",
        "EXISTS (SELECT o.v FROM e UNION ALL SELECT o.v WHERE o.v > 1)",
        "v IN (SELECT g + o.id - 1 FROM i GROUP BY g)",
        "v IN (SELECT MAX(k + o.v) - 7 FROM i)",
        "v IN (SELECT COUNT(*) FROM i HAVING COUNT(*) > o.v + 2)",
        "v IN (SELECT g FROM i UNION ALL SELECT o.id)",
        "v IN (SELECT k - o.id FROM e GROUP BY k)",
        "s IN (SELECT s FROM i GROUP BY s HAVING COUNT(*) < o.v)",
        "NULL IN (SELECT k + o.v FROM i GROUP BY k)",
    ],
)
def test_predicate_subquery_joined_to_outer_rows(predicate: str) -> None:
    for query in [
        f"SELECT id, {predicate} AS r FROM o",
        f"SELECT id, NOT {predicate} AS r FROM o",
        f"SELECT id FROM o WHERE NOT {predicate}",
    ]:
        assert_sql_matches(
            frames=_outer_and_inner_frames(),
            query=query,
            compare_with="duckdb",
            check_row_order=False,
            engines=ENGINES,
        )


def _outer_and_inner_frames() -> dict[str, pl.DataFrame]:
    return {
        "o": pl.DataFrame(
            {"id": [1, 2, 3, 4], "v": [3, 3, None, 1], "s": ["a", "b", "a", None]}
        ),
        "i": pl.DataFrame(
            {
                "k": [5, 4, 7, 6, None],
                "g": [1, 1, 2, 3, 3],
                "s": ["a", "b", "a", None, "c"],
            }
        ),
        "e": pl.DataFrame(schema={"k": pl.Int64}),
    }


@pytest.mark.parametrize(
    "query",
    [
        "SELECT v, (SELECT MAX(k + o.v) FROM i) AS r, COUNT(*) AS n FROM o GROUP BY v",
        "SELECT * FROM o WHERE (SELECT MAX(k + o.v) FROM i) > 8",
        "SELECT v FROM o GROUP BY v HAVING (SELECT SUM(k + o.v) FROM i) > 26",
    ],
)
def test_joined_subquery_column_is_hidden(query: str) -> None:
    assert_sql_matches(
        frames=_outer_and_inner_frames(),
        query=query,
        compare_with="duckdb",
        check_row_order=False,
        check_dtypes=False,
        engines=ENGINES,
    )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT (SELECT k + o.v FROM i) AS r FROM o",
        "SELECT (SELECT k FROM i WHERE g = o.v - 2 LIMIT 2) AS r FROM o",
        "SELECT (SELECT SUM(k) FROM i GROUP BY g > o.v) AS r FROM o",
        "SELECT id FROM o WHERE id IN (SELECT g FROM i WHERE g < (SELECT k FROM i WHERE g = o.v - 2))",
    ],
)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_joined_subquery_with_several_rows(query: str, engine: EngineType) -> None:
    lf = pl.SQLContext(_outer_and_inner_frames()).execute(query)
    with pytest.raises(pl.exceptions.ComputeError, match="single value"):
        lf.collect(engine=engine)


@pytest.mark.parametrize(
    "query",
    [
        "SELECT (SELECT k, g FROM i WHERE k > o.v + g LIMIT 1) AS r FROM o",
        "SELECT v IN (SELECT k, g FROM i WHERE k > o.v + g) AS r FROM o",
        "SELECT (SELECT k FROM i ORDER BY o.nope, k LIMIT 1) AS r FROM o",
        "SELECT (SELECT k FROM i ORDER BY ABS(o.v, 0), k LIMIT 1) AS r FROM o",
        # The nearest `o` has no column `v`.
        "SELECT (SELECT (SELECT k FROM i ORDER BY o.v, k LIMIT 1) FROM i AS o LIMIT 1) AS r FROM o",
        "SELECT (SELECT STRING_AGG(s, o.s) FROM i) AS r FROM o",
        # All outer rows would share the random values of a table.
        "SELECT (SELECT MAX(r) FROM (SELECT k, RANDOM() AS r FROM i) q WHERE q.k = o.v) AS r FROM o",
        "SELECT (SELECT MAX(r) FROM random_view q WHERE q.k = o.v) AS r FROM o",
        "SELECT (SELECT q.k + o.v FROM ((SELECT 1 AS k) x JOIN (SELECT 1 AS y) z ON RANDOM() < 0.5) q) AS r FROM o",
        "SELECT (SELECT x.g + o.v FROM i, i x JOIN i y ON RANDOM() < 0.5 LIMIT 1) AS r FROM o",
        "SELECT (SELECT t.r FROM i j, i CROSS JOIN LATERAL (SELECT RANDOM() + i.k AS r) t WHERE i.k = o.v LIMIT 1) AS r FROM o",
        "SELECT (SELECT t.r FROM i j, i JOIN LATERAL (SELECT RANDOM() + i.k AS r) t ON TRUE WHERE i.k = o.v LIMIT 1) AS r FROM o",
        # The ORDER BY or DISTINCT ON item draws other values than the SELECT item.
        "SELECT DISTINCT ON ((SELECT RANDOM() WHERE o.v > 0)) (SELECT RANDOM() WHERE o.v > 0) FROM o",
        "SELECT (SELECT MAX(RANDOM()) FROM i WHERE k = o.v) FROM o ORDER BY (SELECT MAX(RANDOM()) FROM i WHERE k = o.v)",
        # The count would see the rows before they are grouped.
        "SELECT v FROM o GROUP BY v HAVING COUNT(*) IN (SELECT g FROM i WHERE g <> o.v)",
        "SELECT v FROM o GROUP BY v HAVING COUNT(*) IN (SELECT g FROM i GROUP BY g HAVING g <> o.v)",
        "SELECT COUNT(*) OVER (PARTITION BY v) IN (SELECT COUNT(*) FROM i WHERE g = o.v) FROM o GROUP BY v",
        # A window function would see the rows of every outer row.
        "SELECT (SELECT ROW_NUMBER() OVER (ORDER BY k + o.v) FROM i LIMIT 1) AS r FROM o",
    ],
)
def test_joined_subquery_errors(query: str) -> None:
    ctx = pl.SQLContext(_outer_and_inner_frames())
    ctx.execute("CREATE VIEW random_view AS SELECT k, RANDOM() AS r FROM i")
    with pytest.raises((SQLInterfaceError, SQLSyntaxError)):
        ctx.execute(query, eager=True)


@pytest.mark.parametrize(
    "value",
    [
        "(SELECT MAX(RANDOM()) FROM i WHERE i.k = o.v)",
        "(SELECT MAX(RANDOM()) FROM i WHERE i.k > o.v)",
        "(SELECT SUM(g + RANDOM()) FROM i WHERE i.k = o.v GROUP BY k)",
        "(SELECT g + RANDOM() FROM i WHERE i.k = o.v ORDER BY g LIMIT 1)",
        "(SELECT MAX(r) FROM (SELECT RANDOM() AS r FROM i WHERE i.k = o.v) q)",
        "(SELECT COUNT(*) + RANDOM() FROM i WHERE i.k = o.v)",
    ],
)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_random_in_correlated_subquery(value: str, engine: EngineType) -> None:
    # Rows with the same `v` draw their own values.
    n = 50
    o = pl.DataFrame({"id": range(n), "v": [1] * n})
    i = pl.DataFrame({"k": [1, 1, 2], "g": [1, 2, 3]})
    ctx = pl.SQLContext(o=o, i=i)
    lf = ctx.execute(f"SELECT id, {value} AS r, {value} AS s FROM o")
    res = lf.collect(engine=engine)
    assert res["id"].sort().to_list() == list(range(n))
    assert res["r"].append(res["s"]).n_unique() == 2 * n

    res = ctx.execute(f"SELECT v, MAX({value}) AS r FROM o GROUP BY id, v").collect(
        engine=engine
    )
    assert res["r"].n_unique() == n


@pytest.mark.parametrize(
    "predicate",
    [
        "EXISTS (SELECT 1 FROM i WHERE i.k = o.v AND RANDOM() < 0.3)",
        "NOT EXISTS (SELECT 1 FROM i WHERE i.k = o.v AND RANDOM() < 0.3)",
        "EXISTS (SELECT 1 FROM i WHERE i.k > o.v AND RANDOM() < 0.5)",
        "EXISTS (SELECT MAX(g) FROM i WHERE i.k = o.v HAVING MAX(RANDOM()) < 0.7)",
        "EXISTS (SELECT 1 FROM i WHERE RANDOM() < 0.3 AND EXISTS (SELECT 1 FROM i j WHERE j.k = o.v))",
        "o.v IN (SELECT k FROM i WHERE i.k = o.v AND RANDOM() < 0.3)",
        "o.v NOT IN (SELECT k FROM i WHERE i.k = o.v AND RANDOM() < 0.3)",
        "(SELECT COUNT(*) FROM i WHERE i.k = o.v AND RANDOM() < 0.5) = 1",
    ],
)
def test_random_in_correlated_predicate(predicate: str) -> None:
    n = 100
    o = pl.DataFrame({"id": range(n), "v": [1] * n})
    i = pl.DataFrame({"k": [1, 1, 2], "g": [1, 2, 3]})
    ctx = pl.SQLContext(o=o, i=i)
    for query in [
        f"SELECT COUNT(*) FROM o WHERE {predicate}",
        f"SELECT COUNT(*) FROM (SELECT {predicate} AS p FROM o) q WHERE p",
        f"SELECT COUNT(*) FROM o JOIN (SELECT 1 AS x) j ON {predicate}",
    ]:
        assert 0 < ctx.execute(query, eager=True).item() < n


def test_random_in_lateral() -> None:
    o = pl.DataFrame({"id": range(50), "v": [1] * 50})
    i = pl.DataFrame({"k": [1, 1, 2]})
    query = "SELECT l.r FROM o, LATERAL (SELECT RANDOM() AS r FROM i WHERE k = o.v) l"
    res = pl.SQLContext(o=o, i=i).execute(query, eager=True)
    assert res.height == res["r"].n_unique() == 100


@pytest.mark.parametrize(
    "tables",
    [
        "j CROSS JOIN i CROSS JOIN LATERAL (SELECT RANDOM() + i.k AS r) t",
        "j, i, LATERAL (SELECT RANDOM() + i.k AS r) t",
    ],
)
def test_random_in_lateral_of_correlated_subquery(tables: str) -> None:
    o = pl.DataFrame({"v": [1] * 50})
    i = pl.DataFrame({"k": [1]})
    query = f"SELECT (SELECT t.r FROM {tables} WHERE i.k = o.v) AS r FROM o"
    res = pl.SQLContext(o=o, i=i, j=i).execute(query, eager=True)
    assert res["r"].n_unique() == 50


def test_uncorrelated_random_subquery_is_evaluated_once() -> None:
    o = pl.DataFrame({"id": range(50)})
    query = "SELECT (SELECT MAX(RANDOM()) FROM o) AS r FROM o"
    assert pl.SQLContext(o=o).execute(query, eager=True)["r"].n_unique() == 1


def test_random_in_join_condition_subquery() -> None:
    # Each pair of rows draws its own value.
    o = pl.DataFrame({"v": [1] * 100})
    query = (
        "SELECT COUNT(*) FROM a JOIN o ON o.v * 0.5 < (SELECT RANDOM() WHERE a.x = 1)"
    )
    res = pl.SQLContext(o=o, a=pl.DataFrame({"x": [1]})).execute(query, eager=True)
    assert 0 < res.item() < 100


def test_random_subquery_with_outer_select_item() -> None:
    o = pl.DataFrame({"id": range(100), "v": [1] * 100})
    query = "SELECT (SELECT o.v FROM i WHERE RANDOM() < 0.5 LIMIT 1) AS r FROM o"
    res = pl.SQLContext(o=o, i=pl.DataFrame({"k": [1]})).execute(query, eager=True)
    assert 0 < res["r"].null_count() < 100


def test_cte_hides_random_view() -> None:
    ctx = pl.SQLContext(o=pl.DataFrame({"v": [1, 1, 2]}))
    ctx.execute("CREATE VIEW rv AS SELECT RANDOM() AS k")
    query = """
        WITH rv AS (SELECT 1 AS k)
        SELECT (SELECT COUNT(*) FROM rv WHERE k = o.v) AS n FROM o ORDER BY v
    """
    assert ctx.execute(query, eager=True)["n"].to_list() == [1, 1, 0]


def test_correlated_subquery_with_single_random_value() -> None:
    # The nested subquery is evaluated once.
    o = pl.DataFrame({"v": [1, 1, 2]})
    query = """
        SELECT (
            SELECT COUNT(*) FROM i WHERE k = o.v AND k > (SELECT RANDOM()) ORDER BY 1
        ) AS n FROM o ORDER BY v
    """
    ctx = pl.SQLContext(o=o, i=pl.DataFrame({"k": [1, 1, 1]}))
    assert ctx.execute(query, eager=True)["n"].to_list() == [3, 3, 0]


@pytest.mark.parametrize("extra", ["TRUE", "i.k IN (SELECT k FROM i)"])
def test_random_predicate_keeps_join_key(extra: str) -> None:
    df = pl.DataFrame({"k": [1, 2, 3]})
    query = f"""
        SELECT k FROM o WHERE EXISTS (
            SELECT 1 FROM i WHERE i.k = o.k AND RANDOM() < 0.5 AND {extra}
        )
    """
    plan = pl.SQLContext(o=df, i=df).execute(query).explain()
    assert "INNER JOIN" in plan
    assert "CROSS JOIN" not in plan


@pytest.mark.parametrize(
    ("subquery", "expected"),
    [
        # SQL names the item after its function, and a name on its own reads that first.
        ("SELECT ABS(abs - o.v) FROM i ORDER BY abs LIMIT 1", 0),
        ("SELECT ABS(abs - o.v) FROM i ORDER BY (abs) LIMIT 1", 0),
        ("SELECT (ABS(abs - o.v)) FROM i ORDER BY abs LIMIT 1", 0),
        ("SELECT ABS(abs - o.v)::int FROM i ORDER BY abs LIMIT 1", 0),
        ("SELECT CASE WHEN o.v = 0 THEN 9 ELSE ABS(abs - o.v) END FROM i ORDER BY abs LIMIT 1", 0),
        ("SELECT FLOOR(k - o.v) FROM i ORDER BY floor DESC LIMIT 1", 3),
        ("SELECT COUNT(*) FROM i GROUP BY k ORDER BY count DESC LIMIT 1", 2),
        ("SELECT COUNT(*) FROM i WHERE k > o.v - 3 GROUP BY k ORDER BY count DESC, k LIMIT 1", 2),
        ("SELECT FLOOR(k - 4) FROM i GROUP BY floor ORDER BY 1 DESC LIMIT 1", 2),
        # Within an expression it reads a column.
        ("SELECT ABS(abs - o.v) FROM i ORDER BY abs + 1 LIMIT 1", 2),
        ("SELECT ABS(abs - o.v) FROM i ORDER BY abs::int LIMIT 1", 2),
        ("SELECT COUNT(*) FROM i WHERE k > o.v - 3 GROUP BY k ORDER BY count + 1, k LIMIT 1", 1),
        # An alias replaces the name of the function.
        ("SELECT ABS(abs - o.v) AS a FROM i ORDER BY abs LIMIT 1", 2),
    ],
)  # fmt: skip
def test_order_by_function_name_in_subquery(subquery: str, expected: int) -> None:
    # The columns of `o` with these names must not be read.
    frames = {
        "o": pl.DataFrame({"v": [3], "count": [1], "floor": [1]}),
        "i": pl.DataFrame({"k": [2, 6, 6], "abs": [1, 3, 5]}),
    }
    query = f"SELECT ({subquery}) AS r FROM o"
    assert pl.SQLContext(frames).execute(query, eager=True).rows() == [(expected,)]


@pytest.mark.parametrize(
    ("item", "name", "is_name"),
    [
        ("(k + 1)::text", "text", True),
        ("(k + 1)::int::text", "text", True),
        ("(CASE WHEN k = 1 THEN '4' ELSE (k + 1)::text END)::text", "text", True),
        ("(SELECT (k + 1)::text)::text", "text", True),
        ("(k + 1)::text::int", "text", False),
        ("CASE WHEN k = 1 THEN '2' ELSE (k + 1)::text END", "text", False),
        ("(SELECT k + 1)::text", "text", False),
        ("ABS(k + 1)::text", "text", False),
        ("TRIM(s)::text", "text", False),
        ("a[1]::text", "text", False),
        ("(d AT TIME ZONE 'UTC')::date", "date", False),
        ("SUBSTR(s, 1, 1)", "substr", True),
        ("SUBSTR(s, 1, 1)", "substring", False),
        ("SUBSTRING(s, 1, 1)", "substring", True),
        ("SUBSTRING(s FROM 1 FOR 1)", "substring", True),
        ("SUBSTRING(s, 1, 1)", "substr", False),
    ],
)
def test_order_by_name_of_cast_in_subquery(item: str, name: str, is_name: bool) -> None:
    # The column `name` has the opposite order of the item.
    i = pl.DataFrame(
        {"k": [1, 3], "s": ["a", "b"], "a": [[1], [3]], name: [2, 1]}
    ).with_columns(d=pl.datetime(2020, 1, "k"))
    ctx = pl.SQLContext(i=i, eager=True)
    result = ctx.execute(f"SELECT (SELECT {item} FROM i ORDER BY {name} LIMIT 1) AS r")
    expected = ctx.execute(f"SELECT {item} AS r FROM i WHERE k = {1 if is_name else 3}")
    assert result.rows() == expected.rows()


@pytest.mark.parametrize(
    ("subquery", "expected"),
    [
        ("SELECT j.*, ABS(k - o.v) FROM i, j ORDER BY abs LIMIT 1", (8, 0)),
        ("SELECT j.*, ABS(k - o.v) FROM i, j ORDER BY (abs) DESC LIMIT 1", (8, 4)),
        ("SELECT DISTINCT j.*, ABS(k - o.v) FROM i, j ORDER BY abs LIMIT 1", (8, 0)),
        ("SELECT j.*, 10 - k AS k, ABS(k - o.v) FROM i, j ORDER BY abs LIMIT 1", (8, 7, 0)),
        ("SELECT j.*, SUM(k) FROM i, j WHERE k <> o.v GROUP BY x, sum ORDER BY sum LIMIT 1", (8, 1)),
        ("SELECT * FROM (SELECT DISTINCT ON (abs) j.*, ABS(k) FROM i, j ORDER BY abs DESC LIMIT 1) q WHERE x > o.v", (8, 7)),
        # No column has the name.
        ("SELECT j.*, SIGN(k - o.v) FROM i, j ORDER BY sign LIMIT 1", (8, -1)),
        # The wildcard has the column too, so that the name is ambiguous in SQL.
        ("SELECT i.*, ABS(k - o.v) FROM i ORDER BY abs LIMIT 1", (7, 0, 5, 4)),
    ],
)  # fmt: skip
def test_order_by_function_name_after_wildcard(
    subquery: str, expected: tuple[int, ...]
) -> None:
    frames = {
        "o": pl.DataFrame({"v": [3]}),
        "i": pl.DataFrame({"k": [1, 3, 7], "abs": [1, 3, 0], "sum": [1, 1, 5]}),
        "j": pl.DataFrame({"x": [8]}),
    }
    query = f"SELECT l.* FROM o, LATERAL ({subquery}) l"
    assert pl.SQLContext(frames).execute(query, eager=True).rows() == [expected]


def test_group_by_function_name_after_wildcard() -> None:
    ctx = pl.SQLContext(o=pl.DataFrame({"v": [3]}), i=pl.DataFrame({"k": [1, 3]}))
    query = (
        "SELECT l.* FROM o, LATERAL (SELECT i.*, ABS(k - o.v) FROM i GROUP BY k, abs) l"
    )
    with pytest.raises(SQLInterfaceError, match="give the item an alias"):
        ctx.execute(query, eager=True)


@pytest.mark.parametrize(
    ("subquery", "columns", "expected"),
    [
        # Polars names the item `k`, but SQL doesn't.
        ("SELECT ABS(k - o.v) FROM i ORDER BY k LIMIT 1", ["k"], (2,)),
        ("SELECT ABS(k - o.v) FROM i ORDER BY (k) DESC LIMIT 1", ["k"], (0,)),
        ("SELECT g, ABS(k - o.v) FROM i ORDER BY k LIMIT 1", ["g", "k"], (2, 2)),
        ("SELECT ABS(k - o.v) FROM i GROUP BY k ORDER BY k LIMIT 1", ["k"], (2,)),
        ("SELECT ABS(q.k - o.v) FROM (SELECT * FROM i) q ORDER BY k LIMIT 1", ["k"], (2,)),
        ("SELECT ABS(k - o.v) FROM i JOIN j USING (k) ORDER BY k LIMIT 1", ["k"], (2,)),
        # Another item is the column `k`.
        ("SELECT ABS(k - o.v), i.* FROM i ORDER BY k LIMIT 1", ["k", "k:1", "g"], (2, 1, 2)),
        ("SELECT ABS(i.k - o.v), i.* FROM i JOIN j ON i.k = j.k ORDER BY k LIMIT 1", ["k", "k:1", "g"], (2, 1, 2)),
        ("SELECT ABS(i.k - o.v), i.k FROM i JOIN j ON i.k = j.k ORDER BY k LIMIT 1", ["k", "k:1"], (2, 1)),
        ("SELECT ABS(i.k - o.v), j.h AS k FROM i JOIN j ON i.k = j.k ORDER BY k LIMIT 1", ["k:1", "k"], (0, 4)),
        ("SELECT * FROM (SELECT DISTINCT ON (k) ABS(k - 3), g FROM i ORDER BY k DESC LIMIT 1) q WHERE q.g < o.v", ["k", "g"], (0, 1)),
        # SQL names the item like the column.
        ("SELECT j.*, ABS(abs) FROM (VALUES (-2), (-1)) t(abs), j ORDER BY abs, j.k LIMIT 1", ["k", "h", "abs"], (1, 5, 1)),
        ("SELECT (s).k, k + 0 FROM u ORDER BY k LIMIT 1", ["k", "k:1"], (5, 3)),
        ('SELECT CASE WHEN true THEN "case" * -1 END FROM (SELECT k AS "case" FROM i) t ORDER BY "case" LIMIT 1', ["case"], (-3,)),
        ("SELECT (int4 * -1)::int FROM (SELECT k AS int4 FROM i) t ORDER BY int4 LIMIT 1", ["int4"], (-3,)),
        ("SELECT ABS(ABS - 3) FROM (SELECT k AS ABS FROM i) t ORDER BY ABS LIMIT 1", ["ABS"], (0,)),
        ("SELECT * FROM (SELECT DISTINCT ON (abs) q.*, t.abs + 1 FROM (SELECT k AS abs FROM i) t, (SELECT ABS(abs) FROM (VALUES (1)) s(abs)) q ORDER BY abs, t.abs) r WHERE o.v > 0", ["abs", "abs:1"], (1, 2)),
        # Only `j.*` has the column `k`.
        ("SELECT i.* RENAME (k AS ik), j.*, ABS(i.k) FROM i JOIN j ON i.k <> j.k ORDER BY k LIMIT 1", ["ik", "g", "k", "h", "k:1"], (3, 1, 1, 5, 3)),
    ],
)  # fmt: skip
def test_lateral_order_by_column_with_item_name(
    subquery: str, columns: list[str], expected: tuple[int, ...]
) -> None:
    frames = {
        "o": pl.DataFrame({"v": [3]}),
        "i": pl.DataFrame({"k": [1, 3], "g": [2, 1]}),
        "j": pl.DataFrame({"k": [1, 3], "h": [5, 4]}),
        "u": pl.DataFrame({"k": [1, 3], "s": [{"k": 7}, {"k": 5}]}),
    }
    query = f"SELECT l.* FROM o, LATERAL ({subquery}) l"
    result = pl.SQLContext(frames).execute(query, eager=True)
    assert result.columns == columns
    assert result.rows() == [expected]


def test_nested_order_by_replaced_column() -> None:
    # `k` is the replaced column of the wildcard.
    ctx = pl.SQLContext(o=pl.DataFrame({"v": [3]}), i=pl.DataFrame({"k": [1, 3]}))
    query = """
        SELECT * FROM (SELECT i.* REPLACE (-k AS k), ABS(k) FROM i ORDER BY k LIMIT 1) l
        WHERE EXISTS (SELECT 1 FROM o WHERE o.v > l.k)
    """
    assert ctx.execute(query, eager=True).rows() == [(-3, 3)]
