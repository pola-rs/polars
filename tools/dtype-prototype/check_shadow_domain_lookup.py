from datetime import datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def assert_typed(record, dtype, path):
    assert record["source_path"] == path
    assert record["diagnostic_kind"] is None
    assert record["oracle"] == record["planned"] == dtype
    assert record["plan_matches"] is True
    if record["source"] == "collect":
        assert record["actual"] == dtype
        assert record["actual_matches"] is True


def assert_lookup_pair(report, dtype):
    for lane in ("schema_records", "records"):
        query = report["schemas" if lane == "schema_records" else "collects"]
        get, has = (r for r in report[lane] if r["query"] == query)
        assert_typed(get, dtype, "Expr.Function.MapExpr.Get")
        assert_typed(has, "Boolean", "Expr.Function.MapExpr.ContainsKey")
        assert get["inputs"] == has["inputs"]


@pytest.mark.parametrize(
    ("key_type", "key", "needle", "found"),
    [
        (pl.Int8, 7, 7, True),
        (pl.Int8, 7, 263, False),
        (pl.UInt8, 255, -1, False),
        (pl.Int64, -1, 2**64 - 1, False),
    ],
)
def test_raw_map_needles_do_not_wrap(key_type, key, needle, found, shadow_report):
    lf = pl.LazyFrame(
        {"m": [{key: 3}, {key: None}, {}, None]},
        schema={"m": pl.Map(key_type, pl.Int64)},
    )
    m = pl.col("m").map
    q = lf.select(m.get(needle), has=m.contains_key(needle).alias("inner"))
    assert q.collect_schema() == {"m": pl.Int64, "has": pl.Boolean}
    out = q.collect()
    assert out.to_dict(as_series=False) == {
        "m": [3 if found else None, None, None, None],
        "has": [found, found, False, None],
    }
    report = shadow_report()
    assert_lookup_pair(report, "Int64")
    get, has = report["records"]
    assert get["output"] == "m" and get["aliases"] == []
    assert has["output"] == "has" and has["aliases"] == ["has", "inner"]
    assert get["inputs"][1] == {"int": str(needle)}


@pytest.mark.parametrize(
    ("key_type", "key", "needle_type", "needles"),
    [
        pytest.param(pl.Float32, 1.5, pl.Float64, [1.5, 1.1], id="float"),
        pytest.param(
            pl.Decimal(3, 1),
            Decimal("15.0"),
            pl.Int64,
            [15, 150],
            id="integer-to-decimal",
        ),
        pytest.param(
            pl.Int8,
            7,
            pl.Decimal(5, 2),
            [Decimal("7.00"), Decimal("7.50")],
            id="decimal-to-integer",
        ),
        pytest.param(
            pl.Enum(["b", "a"]), "a", pl.String, ["a", "missing"], id="string-to-enum"
        ),
        pytest.param(
            pl.String, "a", pl.Enum(["b", "a"]), ["a", "b"], id="enum-to-string"
        ),
        pytest.param(
            pl.Duration("ms"),
            timedelta(milliseconds=5),
            pl.Duration("us"),
            [timedelta(microseconds=5000), timedelta(microseconds=5001)],
            id="duration",
        ),
        pytest.param(
            pl.Datetime("ms", "UTC"),
            datetime(2025, 1, 1, 4, tzinfo=ZoneInfo("UTC")),
            pl.Datetime("us", "America/New_York"),
            [
                datetime(2024, 12, 31, 23, tzinfo=ZoneInfo("America/New_York")),
                datetime(
                    2024, 12, 31, 23, microsecond=1, tzinfo=ZoneInfo("America/New_York")
                ),
            ],
            id="aware-instants",
        ),
    ],
)
def test_map_guarded_domains_keep_the_value_dtype(
    key_type, key, needle_type, needles, shadow_report
):
    lf = pl.LazyFrame(
        {"m": [{key: 99}] * 3, "key": [*needles, None]},
        schema={"m": pl.Map(key_type, pl.Int64), "key": needle_type},
    )
    m = pl.col("m").map
    q = lf.select(value=m.get(pl.col("key")), has=m.contains_key(pl.col("key")))
    assert q.collect_schema() == {"value": pl.Int64, "has": pl.Boolean}
    assert q.collect().to_dict(as_series=False) == {
        "value": [99, None, None],
        "has": [True, False, False],
    }
    assert_lookup_pair(shadow_report(), "Int64")


def test_map_accepts_a_typed_needle_for_nested_null_keys(shadow_report):
    m = pl.Series(
        "m",
        [[{"key": [None], "value": 9}]] * 2,
        dtype=pl.List(pl.Struct({"key": pl.List(pl.Null), "value": pl.Int64})),
    ).list.to_map()
    key = pl.Series("key", [[None], [1]], dtype=pl.List(pl.Int64))
    q = pl.LazyFrame({"m": m, "key": key}).select(
        value=pl.col("m").map.get(pl.col("key")),
        has=pl.col("m").map.contains_key(pl.col("key")),
    )
    assert q.collect_schema() == {"value": pl.Int64, "has": pl.Boolean}
    assert q.collect().rows() == [(9, True), (None, False)]
    assert_lookup_pair(shadow_report(), "Int64")


def test_map_lookup_accepts_an_exact_nested_map_key(shadow_report):
    key_dtype = pl.Map(pl.String, pl.Int64)
    m = pl.Series(
        "m",
        [[{"key": {"a": 1, "b": 2}, "value": 9}]] * 2,
        dtype=pl.List(pl.Struct({"key": key_dtype, "value": pl.Int64})),
    ).list.to_map()
    key = pl.Series("key", [{"a": 1, "b": 2}, {"b": 2, "a": 1}], dtype=key_dtype)
    q = pl.LazyFrame({"m": m, "key": key}).select(
        value=pl.col("m").map.get(pl.col("key")),
        has=pl.col("m").map.contains_key(pl.col("key")),
    )
    assert q.collect_schema() == {"value": pl.Int64, "has": pl.Boolean}
    assert q.collect().rows() == [(9, True), (None, False)]
    assert_lookup_pair(shadow_report(), "Int64")


def test_map_contains_still_finds_a_key_in_a_null_value_domain(shadow_report):
    m = pl.col("m").map
    q = pl.LazyFrame(
        {"m": [{"k": None}, {}, None]}, schema={"m": pl.Map(pl.String, pl.Null)}
    ).select(value=m.get("k"), has=m.contains_key("k"))
    assert q.collect_schema() == {"value": pl.Null, "has": pl.Boolean}
    assert q.collect().rows() == [(None, True), (None, False), (None, None)]
    assert_lookup_pair(shadow_report(), "Null")


@pytest.mark.parametrize(
    ("key_type", "key", "needle_type", "needle"),
    [
        (pl.Int8, 1, pl.Float64, 1.0),
        (pl.Enum(["a", "b"]), "a", pl.Enum(["b", "a"]), "a"),
        (
            pl.Datetime("ms"),
            datetime(2025, 1, 1),
            pl.Datetime("ms", "UTC"),
            datetime(2025, 1, 1, tzinfo=ZoneInfo("UTC")),
        ),
    ],
)
def test_map_lookup_rejects_incompatible_original_domains(
    key_type, key, needle_type, needle, shadow_report
):
    lf = pl.LazyFrame(
        {"m": [{key: 1}], "key": [needle]},
        schema={"m": pl.Map(key_type, pl.Int64), "key": needle_type},
    )
    m = pl.col("m").map
    for expr in (m.get(pl.col("key")), m.contains_key(pl.col("key"))):
        with pytest.raises(pl.exceptions.InvalidOperationError, match="cannot look up"):
            lf.select(expr).collect_schema()
    get, has = shadow_report()["schema_records"]
    assert get["source_path"] == "Expr.Function.MapExpr.Get"
    assert has["source_path"] == "Expr.Function.MapExpr.ContainsKey"
    for record in (get, has):
        assert record["diagnostic_kind"] == "Invalid"
        assert record["oracle"] is None and record["planned"] is None


def test_map_get_and_exact_field_preserve_composable_nested_domains(shadow_report):
    labels = pl.Enum(["low", "high"])
    timestamp = pl.Datetime("ms", "UTC")
    stamp = datetime(2025, 1, 1, tzinfo=ZoneInfo("UTC"))
    value = pl.Struct(
        {"status.by.name": labels, "seen": timestamp, "meta": pl.Map(pl.String, labels)}
    )
    item = {"status.by.name": "high", "seen": stamp, "meta": {"detail": "low"}}
    lf = pl.LazyFrame(
        {"m": [{7: item}, {}, None], "label": ["high"] * 3},
        schema={"m": pl.Map(pl.Int8, value), "label": labels},
    )
    payload = pl.col("m").map.get(7)
    field = payload.struct.field("status.by.name")
    q = lf.select(
        field,
        last_seen=payload.struct.field("seen"),
        detail=payload.struct.field("meta").map.get("detail"),
        same=field == pl.col("label"),
    )
    assert q.collect_schema() == {
        "status.by.name": labels,
        "last_seen": timestamp,
        "detail": labels,
        "same": pl.Boolean,
    }
    assert q.collect().rows() == [
        ("high", stamp, "low", True),
        (None,) * 4,
        (None,) * 4,
    ]
    label_report = {"Enum": ["low", "high"]}
    report = shadow_report()
    for lane in ("schema_records", "records"):
        tag, seen, detail, same = report[lane]
        assert_typed(tag, label_report, "Expr.Function.StructExpr.FieldByName")
        assert_typed(
            seen, {"Datetime": ["ms", "UTC"]}, "Expr.Function.StructExpr.FieldByName"
        )
        assert_typed(detail, label_report, "Expr.Function.MapExpr.Get")
        assert_typed(same, "Boolean", "Expr.BinaryExpr.Eq")
        assert tag["output"] == "status.by.name" and tag["aliases"] == []
        assert seen["output"] == "last_seen" and seen["parameters"] == {"field": "seen"}
        assert detail["inputs"][0]["oracle"] == {"Map": ["String", label_report]}
        assert same["inputs"][0]["oracle"] == label_report
