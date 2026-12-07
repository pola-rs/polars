import operator
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414

_COMPARISONS = {
    "Eq": operator.eq,
    "NotEq": operator.ne,
    "Lt": operator.lt,
    "LtEq": operator.le,
    "Gt": operator.gt,
    "GtEq": operator.ge,
    "EqValidity": pl.Expr.eq_missing,
    "NotEqValidity": pl.Expr.ne_missing,
}

# Each input pair is less, equal, greater, both null, and one null.
_FORWARD = {
    "Eq": [False, True, False, None, None],
    "NotEq": [True, False, True, None, None],
    "Lt": [True, False, False, None, None],
    "LtEq": [True, True, False, None, None],
    "Gt": [False, False, True, None, None],
    "GtEq": [False, True, True, None, None],
    "EqValidity": [False, True, False, True, False],
    "NotEqValidity": [True, False, True, False, True],
}
_REVERSE = {"Lt": "Gt", "LtEq": "GtEq", "Gt": "Lt", "GtEq": "LtEq"}
_NY = ZoneInfo("America/New_York")


@pytest.mark.parametrize(
    ("left_type", "right_type", "left", "point"),
    [
        (
            pl.Date,
            pl.Date,
            [date(1970, 1, d) for d in (1, 2, 3)],
            date(1970, 1, 2),
        ),
        (pl.Time, pl.Time, [time(h) for h in (1, 2, 3)], time(2)),
        (
            pl.Duration("ms"),
            pl.Duration("ns"),
            [timedelta(milliseconds=ms) for ms in (-1, 0, 1)],
            timedelta(0),
        ),
        (
            pl.Datetime("ns"),
            pl.Datetime("us"),
            [datetime(1970, 1, d) for d in (1, 2, 3)],
            datetime(1970, 1, 2),
        ),
        (
            pl.Datetime("ms", str(_NY)),
            pl.Datetime("us", str(_NY)),
            [datetime(1970, 1, d, tzinfo=_NY) for d in (1, 2, 3)],
            datetime(1970, 1, 2, tzinfo=_NY),
        ),
        (
            pl.Date,
            pl.Datetime("ms"),
            [date(1970, 1, d) for d in (1, 2, 3)],
            datetime(1970, 1, 2),
        ),
        (
            pl.Date,
            pl.Datetime("us", str(_NY)),
            [date(1970, 1, d) for d in (1, 2, 3)],
            datetime(1970, 1, 1, 19, tzinfo=_NY),
        ),
    ],
    ids=[
        "date",
        "time",
        "duration-mixed-unit",
        "datetime-naive-mixed-unit",
        "datetime-named-mixed-unit",
        "date-datetime-naive",
        "date-datetime-named",
    ],
)
def test_typed_temporal_comparisons_in_both_orders(
    shadow_report, left_type, right_type, left, point
):
    a, b = pl.col("a"), pl.col("b")
    expressions = {}
    expected = {}
    for symbol, compare in _COMPARISONS.items():
        expressions[f"{symbol}_forward"] = compare(a, b)
        expressions[f"{symbol}_reverse"] = compare(b, a)
        expected[f"{symbol}_forward"] = _FORWARD[symbol]
        expected[f"{symbol}_reverse"] = _FORWARD[_REVERSE.get(symbol, symbol)]
    q = pl.LazyFrame(
        {"a": [*left, None, left[0]], "b": [point, point, point, None, None]},
        schema={"a": left_type, "b": right_type},
    ).select(**expressions)
    assert q.collect_schema() == dict.fromkeys(expressions, pl.Boolean)
    assert q.collect().to_dict(as_series=False) == expected

    report = shadow_report()
    for source in ("schema_records", "records"):
        final = report["schemas" if source == "schema_records" else "collects"]
        records = [r for r in report[source] if r["query"] == final]
        assert {r["output"] for r in records} == expressions.keys()
        for r in records:
            symbol, order = r["output"].split("_")
            assert r["source_path"] == f"Expr.BinaryExpr.{symbol}"
            assert [operand["column"] for operand in r["inputs"]] == (
                ["a", "b"] if order == "forward" else ["b", "a"]
            )
            assert r["oracle"] == "Boolean" and r["plan_matches"] is True
            if source == "records":
                assert r["actual_matches"] is True


def test_date_is_promoted_not_datetime_truncated_to_date(shadow_report):
    q = pl.LazyFrame(
        {
            "d": [date(1969, 12, 31)],
            "ts": [datetime(1969, 12, 31, 12)],
        }
    ).select(
        before=pl.col("d") < pl.col("ts"),
        after=pl.col("ts") > pl.col("d"),
        equal=pl.col("d") == pl.col("ts"),
    )
    assert q.collect().to_dict(as_series=False) == {
        "before": [True],
        "after": [True],
        "equal": [False],
    }
    assert all(r["actual_matches"] is True for r in shadow_report()["records"])


def test_temporal_and_null_comparison(shadow_report):
    a, b = pl.col("a"), pl.col("b")
    q = pl.LazyFrame(
        {"a": [date(1970, 1, 1), None], "b": [None, None]},
        schema={"a": pl.Date, "b": pl.Null},
    ).select(
        equal=a == b,
        equal_missing=b.eq_missing(a),
        unequal_missing=a.ne_missing(b),
    )
    assert q.collect().to_dict(as_series=False) == {
        "equal": [None, None],
        "equal_missing": [False, True],
        "unequal_missing": [True, False],
    }
    assert all(r["actual_matches"] is True for r in shadow_report()["records"])


def test_temporal_comparison_does_not_prejudge_conversion_overflow(shadow_report):
    q = pl.LazyFrame(
        {
            "d": [date(2500, 1, 1), date(1970, 1, 1)],
            "ts": [datetime(1970, 1, 1), datetime(1970, 1, 1)],
        },
        schema={"d": pl.Date, "ts": pl.Datetime("ns")},
    ).select(out=pl.col("d") == pl.col("ts"))
    assert q.collect_schema() == {"out": pl.Boolean}
    assert q.collect()["out"].to_list() == [None, True]
    (r,) = shadow_report()["records"]
    assert r["oracle"] == "Boolean" and r["actual_matches"] is True


@pytest.mark.parametrize("right_zone", [None, "Europe/Amsterdam"])
@pytest.mark.parametrize("reverse", [False, True])
def test_direct_comparison_across_zone_domains_remains_a_gap(
    shadow_report, right_zone, reverse
):
    a = pl.col("a")
    b = pl.col("b")
    if reverse:
        a, b = b, a
    rtz = None if right_zone is None else ZoneInfo(right_zone)
    q = pl.LazyFrame(
        {
            "a": [datetime(1970, 1, 1, tzinfo=_NY)],
            "b": [datetime(1970, 1, 1, tzinfo=rtz)],
        },
        schema={"a": pl.Datetime("us", str(_NY)), "b": pl.Datetime("us", right_zone)},
    ).select(out=a == b)
    with pytest.raises(pl.exceptions.PolarsError):
        q.collect()
    report = shadow_report()
    (r,) = (r for r in report["records"] if r["query"] == report["collects"])
    assert r["diagnostic_kind"] == "Unsupported"
    assert r["oracle"] is None


def test_datetime_duration_all_null_does_not_establish_a_comparison_domain(
    shadow_report,
):
    q = pl.LazyFrame(
        {"ts": [None], "span": [None]},
        schema={"ts": pl.Datetime("us"), "span": pl.Duration("us")},
    ).select(out=pl.col("ts") >= pl.col("span"))
    assert q.collect()["out"].to_list() == [None]
    (r,) = shadow_report()["records"]
    assert r["actual"] == "Boolean"
    assert r["diagnostic_kind"] == "Unsupported" and r["oracle"] is None
