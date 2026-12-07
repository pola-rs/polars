import json
from collections import Counter

import polars as pl
import polars._plr as plr


def _observe(enabled, query):
    if not enabled:
        return query(), None
    plr._dtype_shadow_start()
    try:
        result = query()
    finally:
        report = json.loads(plr._dtype_shadow_finish())
    return result, report


def test_shadow_does_not_repeat_udf_or_name_callback():
    def run(enabled):
        events = []

        def identity(series):
            events.append("udf")
            return series

        def rename(name):
            events.append("name")
            return f"renamed_{name}"

        q = pl.LazyFrame({"x": [1, 2, 3]}).select(
            pl.col("x").sum().name.map(rename),
            out=pl.col("x").map_batches(identity, return_dtype=pl.Int64).sum(),
        )

        def evaluate():
            return q.collect_schema(), q.collect()

        (schema, result), report = _observe(enabled, evaluate)
        assert schema == {"renamed_x": pl.Int64, "out": pl.Int64}
        assert result.to_dict(as_series=False) == {"renamed_x": [6], "out": [6]}
        return Counter(events), report

    baseline, _ = run(False)
    observed, report = run(True)
    assert baseline["udf"] > 0 and baseline["name"] > 0
    assert observed == baseline
    for source in ("schema_records", "records"):
        (record,) = [r for r in report[source] if r["output"] == "out"]
        assert record["operation"] == "agg.sum"
        assert record["diagnostic_kind"] == "Unsupported"
        assert record["oracle"] is None


def test_extension_dtype_is_not_an_observer_operand_or_comparator():
    name = "testing.c39_shadow_extension"
    events = []

    class CountedExtension(pl.datatypes.BaseExtension):
        @classmethod
        def ext_from_params(cls, name, storage, metadata):
            events.append("factory")
            return super().ext_from_params(name, storage, metadata)

        def _string_repr(self):
            events.append("display")
            return "counter"

        def ext_metadata(self):
            events.append("metadata")
            return super().ext_metadata()

    pl.register_extension_type(name, CountedExtension)
    try:
        dtype = CountedExtension(name, pl.Int64)
        frame = pl.DataFrame(
            {"ext": [1, 2], "n": [2, 3]}, schema={"ext": dtype, "n": pl.Int64}
        )
        assert "factory" in events

        def run(enabled):
            q = frame.lazy().select(out=pl.col("ext").first(), total=pl.col("n").sum())
            events.clear()
            result, report = _observe(enabled, q.collect)
            calls = Counter(events)
            assert result["total"].to_list() == [5]
            assert result["out"].ext.storage().to_list() == [1]
            return calls, report

        baseline, _ = run(False)
        observed, report = run(True)
        assert observed == baseline
        records = {r["output"]: r for r in report["records"]}
        ext, total = records["out"], records["total"]
        assert ext["diagnostic_kind"] == "Unsupported" and ext["oracle"] is None
        assert ext["planned"] == ext["actual"] == "Extension"
        assert ext["plan_actual_matches"] is None
        assert total["actual_matches"] is True
    finally:
        pl.unregister_extension_type(name)


def test_observed_categorical_metadata_does_not_include_live_labels():
    categories = pl.Categories(
        "c39_shadow_domain", namespace="testing", physical=pl.UInt8
    )
    dtype = pl.Categorical(categories)
    frame = pl.DataFrame({"c": ["alpha", "beta", None]}, schema={"c": dtype})

    def collect(enabled):
        result, report = _observe(
            enabled, frame.lazy().select(pl.col("c").null_count()).collect
        )
        assert result["c"].to_list() == [1]
        if report is not None:
            (record,) = report["records"]
            return record
        return None

    collect(False)
    before = collect(True)
    # Keep a sibling using the same domain alive while its fresh label is in the map.
    sibling = pl.Series("sibling", ["side label"], dtype=dtype)
    after = collect(True)
    expected = [
        {
            "column": "c",
            "dtype": {"Categorical": ["c39_shadow_domain", "testing", "u8"]},
        }
    ]
    assert before["inputs"] == after["inputs"] == expected
    assert before["actual_matches"] is True and after["actual_matches"] is True
    assert len(sibling) == 1
