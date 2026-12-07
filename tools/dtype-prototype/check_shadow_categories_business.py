from datetime import date, datetime
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414


def assert_typed(record, dtype):
    assert record["diagnostic_kind"] is None
    assert record["oracle"] == record["planned"] == dtype
    assert record["plan_matches"] is True
    if record["phase"] == "returned":
        assert record["actual"] == dtype
        assert record["actual_matches"] is True


def test_enum_label_functions_and_physical_order(shadow_report):
    frame = pl.LazyFrame(
        {"label": ["Café", "東京", None]}, schema={"label": pl.Enum(["東京", "Café"])}
    )
    cat = pl.col("label").cat
    q = frame.select(
        bytes=cat.len_bytes(),
        chars=cat.len_chars(),
        starts=cat.starts_with("Ca"),
        ends=cat.ends_with("京"),
        suffix=cat.slice(-1, 1),
        ids=cat.physical(),
    )
    assert q.collect_schema() == {
        "bytes": pl.UInt32,
        "chars": pl.UInt32,
        "starts": pl.Boolean,
        "ends": pl.Boolean,
        "suffix": pl.String,
        "ids": pl.UInt8,
    }
    assert q.collect().rows() == [
        (5, 4, True, False, "é", 1),
        (6, 2, False, True, "京", 0),
        (None, None, None, None, None, None),
    ]
    report = shadow_report()
    for key in ("schema_records", "records"):
        nbytes, nchars, starts, ends, suffix, ids = report[key]
        for r, dtype in zip(
            (nbytes, nchars, starts, ends, suffix, ids),
            ("UInt32", "UInt32", "Boolean", "Boolean", "String", "UInt8"),
            strict=True,
        ):
            assert_typed(r, dtype)
            assert r["inputs"][0]["dtype"] == {"Enum": ["東京", "Café"]}
        assert starts["parameters"] == {"prefix": "Ca"}
        assert ends["parameters"] == {"suffix": "京"}
        assert suffix["parameters"] == {"offset": -1, "length": 1}


def test_named_categories_round_trip_without_assuming_assigned_ids(shadow_report):
    dtype = pl.Categorical(pl.Categories("C15-labels", "dtype-shadow", pl.UInt16))
    frame = pl.LazyFrame({"c": ["river", "hill", "river", None]}, schema={"c": dtype})
    physical = pl.col("c").cat.physical()
    q = frame.select(ids=physical, restored=physical.cat.to(dtype))
    assert q.collect_schema() == {"ids": pl.UInt16, "restored": dtype}
    result = q.collect()
    assert result.schema == {"ids": pl.UInt16, "restored": dtype}
    assert result["restored"].to_list() == ["river", "hill", "river", None]
    for key in ("schema_records", "records"):
        ids, restored = shadow_report()[key]
        assert_typed(ids, "UInt16")
        domain = {"Categorical": ["C15-labels", "dtype-shadow", "u16"]}
        assert_typed(restored, domain)
        assert restored["parameters"] == {"target": domain, "strict": True}
        assert restored["inputs"][0]["oracle"] == "UInt16"


def test_cat_to_strictness_does_not_use_ids_to_type_call(shadow_report):
    dtype = pl.Enum(["off", "on"])
    frame = pl.LazyFrame({"id": [0, 7, None]}, schema={"id": pl.UInt8})
    permissive = frame.select(pl.col("id").cat.to(dtype, strict=False))
    strict = frame.select(pl.col("id").cat.to(dtype))
    assert permissive.collect_schema() == strict.collect_schema() == {"id": dtype}
    assert permissive.collect()["id"].to_list() == ["off", None, None]
    with pytest.raises(pl.exceptions.ComputeError, match="invalid category value"):
        strict.collect()
    returned, failed = shadow_report()["records"]
    metadata = {"Enum": ["off", "on"]}
    assert_typed(returned, metadata)
    assert_typed(failed, metadata)
    assert returned["parameters"] == {"target": metadata, "strict": False}
    assert failed["parameters"] == {"target": metadata, "strict": True}
    assert failed["phase"] == "planned" and failed["actual"] is None


def test_cat_to_leaves_implicit_cast_and_dtype_expression_unresolved(shadow_report):
    dtype = pl.Enum(["red", "green"])
    frame = pl.LazyFrame(
        {"exact": [1], "wider": [0], "color": ["red"]},
        schema={"exact": pl.UInt8, "wider": pl.Int64, "color": dtype},
    )
    q = frame.select(
        casted=pl.col("wider").cat.to(dtype),
        inferred=pl.col("exact").cat.to(pl.dtype_of("color")),
    )
    assert q.collect_schema() == {"casted": dtype, "inferred": dtype}
    assert q.collect().rows() == [("red", "green")]
    for key in ("schema_records", "records"):
        casted, inferred = shadow_report()[key]
        assert casted["diagnostic_kind"] == inferred["diagnostic_kind"] == "Unsupported"
        assert casted["oracle"] is None and inferred["oracle"] is None
        assert casted["parameters"]["target"] == {"Enum": ["red", "green"]}
        assert inferred["parameters"]["target"] == {
            "unavailable": "nonliteral dtype expression",
        }


def test_cat_physical_rejects_plain_unsigned_input_at_planning(shadow_report):
    frame = pl.LazyFrame({"id": [1]}, schema={"id": pl.UInt8})
    q = frame.select(pl.col("id").cat.physical())
    with pytest.raises(
        pl.exceptions.SchemaError, match="expected an Enum or Categorical"
    ):
        q.collect_schema()
    (record,) = shadow_report()["schema_records"]
    assert record["diagnostic_kind"] == "Invalid"
    assert record["oracle"] is None and record["planned"] is None


def test_business_day_count_and_rowwise_holidays(shadow_report):
    frame = pl.LazyFrame(
        {
            "start": [date(2024, 7, 5), date(2024, 7, 8), date(2024, 7, 10)],
            "end": [date(2024, 7, 10)] * 3,
            "holidays": [[date(2024, 7, 8)], [date(2024, 7, 9)], None],
        },
        schema={"start": pl.Date, "end": pl.Date, "holidays": pl.List(pl.Date)},
    )
    mask = [True, True, True, True, True, True, False]
    q = frame.select(
        pl.business_day_count(
            "start", "end", week_mask=mask, holidays=pl.col("holidays")
        )
    )
    assert q.collect_schema() == {"start": pl.Int32}
    assert q.collect()["start"].to_list() == [3, 1, None]
    for key in ("schema_records", "records"):
        (record,) = shadow_report()[key]
        assert_typed(record, "Int32")
        assert record["operation"] == "business_day_count"
        assert record["parameters"] == {"week_mask": mask}
        assert record["inputs"][2] == {"column": "holidays", "dtype": {"List": "Date"}}


def test_business_datetime_uses_local_dates_and_preserves_zone(shadow_report):
    paris = ZoneInfo("Europe/Paris")
    start = datetime(2024, 7, 13, 0, 30, tzinfo=paris)
    next_day = datetime(2024, 7, 16, 0, 30, tzinfo=paris)
    dtype = pl.Datetime("ms", "Europe/Paris")
    ts = pl.col("ts").dt
    q = pl.LazyFrame({"ts": [start]}, schema={"ts": dtype}).select(
        rolled=ts.add_business_days(0, holidays=[date(2024, 7, 15)], roll="forward"),
        open=ts.is_business_day(),
    )
    assert q.collect_schema() == {"rolled": dtype, "open": pl.Boolean}
    assert q.collect().row(0) == (next_day, False)
    for key in ("schema_records", "records"):
        report = shadow_report()
        query = report["schemas" if key == "schema_records" else "collects"]
        added, is_open = (r for r in report[key] if r["query"] == query)
        assert_typed(added, {"Datetime": ["ms", "Europe/Paris"]})
        assert_typed(is_open, "Boolean")
        assert added["parameters"] == {
            "week_mask": [True, True, True, True, True, False, False],
            "roll": "forward",
        }
        assert added["inputs"][1] == {"int": "0"}
        assert added["inputs"][2] == {"typed": {"List": "Date"}}


def test_business_raw_date_holidays_depend_on_operand_provenance(shadow_report):
    monday = date(2024, 7, 8)
    frame = pl.LazyFrame({"d": [monday], "holiday": [monday]})
    value = pl.col("d").dt
    series = frame.select(value.is_business_day(holidays=pl.Series([monday])))
    column = frame.select(value.is_business_day(holidays=pl.col("holiday")))
    assert series.collect_schema() == {"d": pl.Boolean}
    assert series.collect()["d"].to_list() == [False]
    with pytest.raises(pl.exceptions.ComputeError, match=r"must be List\(Date\)"):
        column.collect_schema()
    report = shadow_report()
    from_series, from_column = report["schema_records"]
    assert from_series["inputs"][1] == {"series": "Date"}
    assert from_column["inputs"][1] == {"column": "holiday", "dtype": "Date"}
    for record in (from_series, from_column, *report["records"]):
        assert record["diagnostic_kind"] == "Unsupported"
        assert record["oracle"] is None


def test_business_rejects_nondates_in_holiday_lists(shadow_report):
    q = pl.LazyFrame({"d": [date(2024, 7, 8)], "bad": [["2024-07-08"]]}).select(
        pl.col("d").dt.is_business_day(holidays=pl.col("bad"))
    )
    with pytest.raises(pl.exceptions.ComputeError, match=r"must be List\(Date\)"):
        q.collect_schema()
    (record,) = shadow_report()["schema_records"]
    assert record["diagnostic_kind"] == "Invalid"
    assert record["oracle"] is None and record["planned"] is None


def test_business_mask_and_offset_can_be_rejected_after_planning(shadow_report):
    frame = pl.LazyFrame(
        {"d": [date(2024, 7, 8)], "n": [2]},
        schema={"d": pl.Date, "n": pl.Int16},
    )
    ts = pl.col("d").dt
    with pytest.raises(pl.exceptions.ComputeError, match="at least one business day"):
        frame.select(ts.is_business_day(week_mask=[False] * 7)).collect()
    with pytest.raises(pl.exceptions.InvalidOperationError, match="expected Int64"):
        frame.select(ts.add_business_days(pl.col("n"))).collect()
    mask, offset = shadow_report()["records"]
    assert mask["planned"] == "Boolean" and offset["planned"] == "Date"
    for record in (mask, offset):
        assert record["diagnostic_kind"] == "Invalid"
        assert record["phase"] == "planned" and record["actual"] is None
