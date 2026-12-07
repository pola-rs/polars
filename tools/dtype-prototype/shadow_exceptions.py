"""Reviewed exceptions at concrete query boundaries; no pytest IDs or wildcards."""

import json


_KEY = (
    "source",
    "engine",
    "scope",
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


def _entries():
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
