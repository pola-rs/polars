import polars as pl
import pytest
from dtype_shadow import shadow_report as shadow_report  # noqa: PLC0414

FIELD = pl.col("Receiver").struct.field("Value")


def field_frame():
    return pl.LazyFrame(
        {"Receiver": [{"Value": 7}, {"Value": 9}]},
        schema={"Receiver": pl.Struct({"Value": pl.Int16})},
    )


def assert_named_field(report, output, aliases):
    for kind in ("schema_records", "records"):
        (r,) = report[kind]
        assert r["operation"] == "struct.field"
        assert r["source_path"].endswith(".FieldByName")
        assert r["parameters"] == {"field": "Value"}
        assert r["output"] == output
        assert r["aliases"] == aliases
        assert r["oracle"] == r["planned"] == "Int16"
        assert r["plan_matches"] is True
        if kind == "records":
            assert r["actual"] == "Int16"
            assert r["actual_matches"] is True


@pytest.mark.parametrize(
    ("expr", "output", "aliases"),
    [
        (FIELD.name.keep(), "Receiver", []),
        (FIELD.name.prefix("Got_"), "Got_Value", []),
        (FIELD.name.suffix("_raw"), "Value_raw", []),
        (FIELD.name.to_lowercase(), "value", []),
        (FIELD.name.to_uppercase(), "VALUE", []),
        (FIELD.alias("Given").name.keep(), "Receiver", ["Given"]),
        (FIELD.alias("Given").name.prefix("pre_"), "pre_Given", ["Given"]),
        (
            FIELD.name.keep().name.to_lowercase().name.suffix("_out"),
            "receiver_out",
            [],
        ),
        (
            FIELD.alias("Inner").name.keep().name.prefix("pre_").alias("Outer"),
            "Outer",
            ["Outer", "Inner"],
        ),
    ],
)
def test_original_receiver_and_field_name_are_not_interchangeable(
    shadow_report, expr, output, aliases
):
    q = field_frame().select(expr)
    assert q.collect_schema() == {output: pl.Int16}
    assert q.collect()[output].to_list() == [7, 9]
    assert_named_field(shadow_report(), output, aliases)


def test_transparent_child_renames_keep_t4_alias_order(shadow_report):
    inner = (pl.col("x") / 2).alias("inner").name.prefix("p_").alias("outer")
    q = pl.LazyFrame({"x": [8.0]}, schema={"x": pl.Float32}).select(
        (inner / 2).name.suffix("_out")
    )
    assert q.collect_schema() == {"outer_out": pl.Float32}
    assert q.collect()["outer_out"].to_list() == [2.0]
    (record,) = shadow_report()["records"]
    assert record["operation"] == "truediv"
    assert record["output"] == "outer_out"
    assert record["aliases"] == []
    assert record["plan_matches"] is record["actual_matches"] is True
    child = record["inputs"][0]
    assert child["operation"] == "truediv"
    assert child["aliases"] == ["inner", "outer"]
    assert child["oracle"] == "Float32"


def test_callback_rename_is_not_invoked_by_the_observer(shadow_report):
    calls = []

    def rename(name):
        calls.append(name)
        return "Mapped_" + name

    assert field_frame().select(FIELD.name.map(rename)).collect_schema() == {
        "Mapped_Value": pl.Int16,
    }
    observed_calls = tuple(calls)
    assert observed_calls
    report = shadow_report()
    assert not report["schema_records"]
    calls.clear()
    assert field_frame().select(FIELD.name.map(rename)).collect_schema() == {
        "Mapped_Value": pl.Int16,
    }
    assert tuple(calls) == observed_calls


def test_multiple_receivers_do_not_get_a_guessed_name(shadow_report):
    q = pl.LazyFrame({"a": [1], "b": [2]}).select(
        (pl.col("a") + pl.col("b")).name.keep()
    )
    assert q.collect().to_series().to_list() == [3]
    for record in shadow_report()["records"]:
        assert record["output"] is None
        assert record["plan_matches"] is record["actual_matches"] is None


def test_naming_wrapper_does_not_enable_wildcard_expansion(shadow_report):
    q = pl.LazyFrame({"a": [1], "b": [2]}).select(pl.all().sum().name.suffix("_sum"))
    assert q.collect_schema() == {"a_sum": pl.Int64, "b_sum": pl.Int64}
    assert q.collect().to_dict(as_series=False) == {"a_sum": [1], "b_sum": [2]}
    report = shadow_report()
    for kind in ("schema_records", "records"):
        assert all(r.get("expansion_index") is None for r in report[kind])
