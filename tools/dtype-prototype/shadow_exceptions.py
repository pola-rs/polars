"""Reviewed exceptions at concrete query boundaries; no pytest IDs or wildcards."""

import json
from area_rejections import entries as area_entries
from expression_rejections import entries as expression_entries

from late_fields import eager_unary_cases


_KEY = (
    "source",
    "engine",
    "scope",
    "input_steps",
    "expansion_index",
    "name_wrappers",
    "comparison",
    "root_count",
    "aliases",
    "output",
    "operation",
    "parameters",
    "inputs",
    "phase",
    "diagnostic_kind",
    "diagnostic",
    "oracle",
    "planned",
    "actual",
    "error",
    "plan_matches",
    "actual_matches",
    "plan_actual_matches",
)


def _key(record):
    return json.dumps([record.get(k) for k in _KEY], sort_keys=True)


def col(name, dtype):
    return {"column": name, "dtype": dtype}


def _entries():
    yield from area_entries()
    yield from expression_entries()
    intersection = dict(
        scope="select",
        root_count=1,
        aliases=["out"],
        output="out",
        operation="list.intersection",
        parameters={"set_operation": "intersection"},
        inputs=[col("n", {"List": "Null"}), col("v", "List(Int64)")],
        oracle="List(Int64)",
        planned={"List": "Null"},
        plan_matches=False,
    )
    reason = "D11: plan uses left List(Null), execution specializes its element dtype"
    yield reason, dict(intersection, source="schema", engine="schema", phase="planned")
    for engine in ("streaming", "in-memory"):
        yield (
            reason,
            dict(
                intersection,
                source="collect",
                engine=engine,
                phase="returned",
                actual="List(Int64)",
                actual_matches=True,
                plan_actual_matches=False,
            ),
        )
    for engine in ("streaming", "in-memory"):
        base = dict(
            source="collect",
            scope="select",
            root_count=1,
            aliases=[],
            parameters={},
            engine=engine,
        )
        column = {"column": "x", "dtype": "UInt8"}
        reverse_div = dict(
            base,
            root_count=8,
            output="div_left",
            aliases=["div_left"],
            operation="truediv",
            inputs=[{"float": "1.5"}, col("f", "Float32")],
            oracle="Float32",
            planned="Float64",
            plan_matches=False,
        )
        yield (
            "C33: reversed literal declares Float64",
            dict(
                reverse_div,
                phase="returned",
                actual="Float32",
                actual_matches=True,
                plan_actual_matches=False,
            ),
        )
        if engine == "in-memory":
            yield (
                "C33: reversed literal declares Float64",
                dict(reverse_div, source="schema", engine="schema", phase="planned"),
            )
        for operation, inputs, params, reason, planned in (
            (
                "sin",
                [col("x", "Null")],
                {},
                "operand[0]: expected a primitive numeric operand",
                "Float64",
            ),
            (
                "gather",
                [col("x", "Int16"), col("i", "Float64")],
                {"returns_scalar": False, "null_on_oob": False},
                "operand[1]: gather index must be integral",
                "Int16",
            ),
        ):
            yield (
                "C32: planned field before invalid operand rejection",
                dict(
                    base,
                    aliases=["out"],
                    output="out",
                    operation=operation,
                    inputs=inputs,
                    parameters=params,
                    phase="planned",
                    diagnostic_kind="Invalid",
                    diagnostic=reason,
                    planned=planned,
                    error="InvalidOperation",
                ),
            )
        # A one-root reduction and the original eager multi-root reference projection.
        for root_count in [1, 11] if engine == "in-memory" else [1]:
            yield (
                "C12–16: dynamic float division planning/materialization",
                dict(
                    base,
                    root_count=root_count,
                    operation="truediv",
                    output="flt",
                    aliases=["flt"],
                    inputs=[{"float": "1.5"}, col("flt", "Float32")],
                    oracle="Float32",
                    planned="Float64",
                    actual="Float32",
                    phase="returned",
                    plan_matches=False,
                    actual_matches=True,
                    plan_actual_matches=False,
                ),
            )
        yield (
            "C12: window/index unit mismatch deferred to execution",
            dict(
                base,
                operation="rolling_sum_by",
                output="out",
                aliases=["out"],
                inputs=[col("n", "Int64"), col("date", "Date")],
                parameters={
                    "window_size": {
                        "months": 0,
                        "weeks": 0,
                        "days": 0,
                        "nanoseconds": 2,
                        "parsed_int": True,
                        "negative": False,
                    },
                    "min_samples": 0,
                    "closed": "right",
                    "fn_params": None,
                },
                diagnostic_kind="Invalid",
                diagnostic="window_size: rolling-by duration units must match the index dtype",
                phase="planned",
                planned="Int64",
                error="InvalidOperation",
            ),
        )
        for op, inputs, params, reason, planned, error in (
            (
                "is_business_day",
                [col("d", "Date"), {"typed": {"List": "Date"}}],
                {"week_mask": [False] * 7},
                "week_mask: week mask must contain a business day",
                "Boolean",
                "ComputeError",
            ),
            (
                "add_business_days",
                [col("d", "Date"), col("n", "Int16"), {"typed": {"List": "Date"}}],
                {"roll": "raise", "week_mask": [True] * 5 + [False] * 2},
                "operand[1]: expected Int32, Int64, UInt32 or UInt64 offset",
                "Date",
                "InvalidOperation",
            ),
        ):
            yield (
                "C15: business-date field before argument rejection",
                dict(
                    base,
                    operation=op,
                    output="d",
                    inputs=inputs,
                    parameters=params,
                    diagnostic_kind="Invalid",
                    diagnostic=reason,
                    phase="planned",
                    planned=planned,
                    error=error,
                ),
            )
        yield (
            "C8: arr.join field before element rejection",
            dict(
                base,
                operation="arr.join",
                output="out",
                aliases=["out"],
                parameters={"ignore_nulls": True},
                inputs=[col("x", {"Array": ["Int64", 2]}), {"typed": "String"}],
                diagnostic_kind="Invalid",
                diagnostic="operand[0]: array join requires String elements",
                planned="String",
                error="InvalidOperation",
                phase="planned",
            ),
        )
        # These queries acquire a field before a kernel rejects the dtype.
        for operation, params, operands, diagnostic in (
            (
                "is_nan",
                {},
                [col("x", {"Decimal": [38, 1]})],
                "operand[0]: classification requires a primitive number or Null",
            ),
            (
                "any_horizontal",
                {},
                [col("x", "Boolean"), col("y", "String")],
                "operand[1]: reduction requires Boolean-convertible input",
            ),
            (
                "is_between",
                {"closed": "both"},
                [
                    col("x", "List(Int64)"),
                    col("y", "List(Int64)"),
                    col("y", "List(Int64)"),
                ],
                "operand[0]: is_between requires ordered scalar operands",
            ),
            (
                "is_close",
                {"abs_tol": 0.0, "rel_tol": 1e-9, "nans_equal": False},
                [col("x", "String"), col("y", "String")],
                "operand[0]: is_close requires a numeric comparison domain",
            ),
            (
                "all_horizontal",
                {},
                [col("s", "String")],
                "operand[0]: reduction requires Boolean-convertible input",
            ),
        ):
            record = dict(
                base,
                scope="select",
                output="out",
                aliases=["out"],
                operation=operation,
                parameters=params,
                inputs=operands,
                diagnostic_kind="Invalid",
                diagnostic=diagnostic,
                planned="Boolean",
            )
            yield (
                "C1: boolean field before operand rejection",
                record | {"error": "InvalidOperation", "phase": "planned"},
            )
            if operation == "all_horizontal":
                yield (
                    "C1: all-null String bypasses truth conversion",
                    record
                    | {
                        "phase": "returned",
                        "actual": "Boolean",
                        "plan_actual_matches": True,
                    },
                )
        yield (
            "C4: year field before operand rejection",
            dict(
                base,
                operation="dt.year",
                output="x",
                inputs=[col("x", "Int64")],
                diagnostic_kind="Invalid",
                diagnostic="operand[0]: expected Date or Datetime",
                planned="Int32",
                phase="planned",
                error="InvalidOperation",
            ),
        )
        if engine == "in-memory":
            yield (
                "C1: between field before incompatible literal bounds",
                dict(
                    base,
                    operation="is_between",
                    output="literal",
                    parameters={"closed": "both"},
                    inputs=[{"int": "2"}, {"typed": "String"}, {"typed": "String"}],
                    diagnostic_kind="Invalid",
                    diagnostic="is_between operands require a common ordering domain",
                    planned="Boolean",
                    phase="planned",
                    error="ComputeError",
                ),
            )
            for op, name, dt, params, planned, error, reason in eager_unary_cases():
                yield (
                    "C1–C5: eager field before operand rejection",
                    dict(
                        base,
                        operation=op,
                        output=name,
                        inputs=[col(name, dt)],
                        parameters=params,
                        diagnostic_kind="Invalid",
                        diagnostic=reason,
                        planned=planned,
                        phase="planned",
                        error=error,
                    ),
                )
            for op in ("all_horizontal", "any_horizontal"):
                yield (
                    "C1: horizontal field before list rejection",
                    dict(
                        base,
                        operation=op,
                        output="cola",
                        inputs=[
                            col("cola", {"Decimal": [38, 2]}),
                            col("colb", "List(Int64)"),
                            col("colc", "String"),
                            col("cold", "String"),
                            col("cole", "Int64"),
                        ],
                        diagnostic_kind="Invalid",
                        diagnostic="operand[1]: reduction requires Boolean-convertible input",
                        planned="Boolean",
                        phase="planned",
                        error="InvalidOperation",
                    ),
                )
            for args, unit, error, reason in (
                (
                    [{"typed": "Time"}, {"typed": "Time"}],
                    "day",
                    "InvalidOperation",
                    "date_diff with a calendar unit cannot use Time",
                ),
                (
                    [{"int": "1"}, {"int": "2"}],
                    "day",
                    "InvalidOperation",
                    "operand[0]: expected Date, Datetime, Time or Null",
                ),
                (
                    [{"typed": "Date"}, {"typed": "Time"}],
                    "hour",
                    "SchemaMismatch",
                    "Time has no common temporal dtype with Date or Datetime",
                ),
            ):
                yield (
                    "C4: date_diff field before operand rejection",
                    dict(
                        base,
                        operation="date_diff",
                        inputs=args,
                        output="literal",
                        parameters={"unit": unit},
                        diagnostic_kind="Invalid",
                        diagnostic=reason,
                        planned="Int64",
                        phase="planned",
                        error=error,
                    ),
                )
        for value, element in (
            (255, "UInt8"),
            (256, "UInt16"),
            (-1, "Int16"),
            (700, "UInt16"),
        ):
            dtype = f"List({element})"
            yield (
                "#31298",
                dict(
                    base,
                    operation="concat_list",
                    inputs=[column, {"int": str(value)}],
                    phase="returned",
                    output="out",
                    aliases=["out"],
                    oracle=dtype,
                    planned=dtype,
                    actual="List(Int32)",
                    plan_matches=True,
                    actual_matches=False,
                    plan_actual_matches=False,
                ),
            )
        for a, b, actual in ((300, -1, "UInt16"), (-300, 301, "UInt8")):
            yield (
                "#31386",
                dict(
                    base,
                    operation="add",
                    inputs=[column, {"add": [{"int": str(a)}, {"int": str(b)}]}],
                    phase="returned",
                    output="x",
                    diagnostic_kind="Unsupported",
                    diagnostic="#31386: unresolved typing of a folded integer subtree",
                    planned="Int16",
                    actual=actual,
                    plan_actual_matches=False,
                ),
            )

        # test_lazy_collect_schema_matches_computed_schema exits on the collect
        # error; it never asked for a schema. Do not exempt a schema-only query.
        for duration, timestamp, unit in (
            ("ms", "ms", "ms"),
            ("ms", "us", "ms"),
            ("ms", "ns", "ms"),
            ("us", "ms", "ms"),
            ("us", "us", "us"),
            ("us", "ns", "us"),
            ("ns", "ms", "ms"),
            ("ns", "us", "us"),
            ("ns", "ns", "ns"),
        ):
            yield (
                "T6: reverse temporal subtraction on naive timestamps",
                dict(
                    base,
                    operation="sub",
                    output="col0",
                    inputs=[
                        {"column": "col0", "dtype": {"Duration": duration}},
                        {"column": "col1", "dtype": {"Datetime": [timestamp, None]}},
                    ],
                    diagnostic_kind="Invalid",
                    diagnostic="cannot subtract a timestamp from a duration",
                    phase="planned",
                    planned={"Datetime": [unit, None]},
                    error="InvalidOperation",
                ),
            )

    # T3: the field has the left shape even though addition rejects unequal widths.
    for engine in ("schema", "streaming", "in-memory"):
        base = dict(
            source="schema" if engine == "schema" else "collect",
            engine=engine,
            scope="select",
            root_count=1,
            aliases=["out"],
            output="out",
            parameters={},
            operation="add",
            diagnostic_kind="Invalid",
            phase="planned",
            error=None if engine == "schema" else "InvalidOperation",
        )
        for left, right, planned, path in (
            (["Int32", 4], ["Int64", 8], ["Int64", 4], ""),
            (
                [{"Array": ["Int32", 2]}, 2],
                [{"Array": ["Int64", 1]}, 2],
                [{"Array": ["Int64", 2]}, 2],
                "element: ",
            ),
        ):
            yield (
                "T3: unequal-width array add",
                dict(
                    base,
                    diagnostic=f"{path}array add requires equal widths",
                    planned={"Array": planned},
                    inputs=[
                        {"column": "a", "dtype": {"Array": left}},
                        {"column": "b", "dtype": {"Array": right}},
                    ],
                ),
            )

        # T5's negative controls assert the planned field and the later error.
        yield (
            "T5: reverse temporal subtraction",
            dict(
                base,
                operation="sub",
                inputs=[
                    {"column": "d", "dtype": {"Duration": "us"}},
                    {"column": "t", "dtype": {"Datetime": ["ms", "UTC"]}},
                ],
                diagnostic="cannot subtract a timestamp from a duration",
                planned={"Datetime": ["ms", "UTC"]},
            ),
        )
        for left, right in (
            ({"Enum": ["a", "b"]}, {"Enum": ["b", "a"]}),
            (
                {"Categorical": ["t5", "", "u32"]},
                {"Categorical": ["other", "", "u32"]},
            ),
        ):
            yield (
                "T5: incompatible logical domains",
                dict(
                    base,
                    operation="eq",
                    inputs=[
                        {"column": "a", "dtype": left},
                        {"column": "b", "dtype": right},
                    ],
                    diagnostic="operand[1]: comparison requires matching domains",
                    planned="Boolean",
                    error=None if engine == "schema" else "SchemaMismatch",
                ),
            )


_EXCEPTIONS = {_key(record): ref for ref, record in _entries()}


def known_exception(record):
    return _EXCEPTIONS.get(_key(record))
