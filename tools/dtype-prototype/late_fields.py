"""Observed unary calls that acquire a planned field before execution rejects the dtype."""


def eager_unary_cases():
    # operation, input name/dtype, parameters, planned field, kernel error, shadow reason
    for dtype in ("Float64", "String", "Boolean"):
        yield (
            "str.from_code_point",
            "",
            dtype,
            {},
            "String",
            "InvalidOperation",
            "operand[0]: expected an integer code point",
        )
    duration = {"Duration": "us"}
    for accessor, dtypes, planned, reason in (
        (
            "dt.date",
            ["Time", duration],
            "Date",
            "operand[0]: expected Date or Datetime",
        ),
        (
            "dt.time",
            ["Date", duration],
            "Time",
            "operand[0]: expected Time or Datetime",
        ),
    ):
        for dtype in dtypes:
            yield accessor, "", dtype, {}, planned, "ComputeError", reason
    for name in ("dt.base_utc_offset", "dt.dst_offset"):
        yield (
            name,
            "literal",
            {"Datetime": ["us", None]},
            {},
            {"Duration": "ms"},
            "InvalidOperation",
            "operand[0]: expected zoned Datetime",
        )
    yield (
        "dt.timestamp(μs)",
        "",
        duration,
        {"time_unit": "us"},
        "Int64",
        "InvalidOperation",
        "operand[0]: expected Date or Datetime",
    )
    for name in ("dt.month_start", "dt.month_end"):
        yield (
            name,
            "",
            "Time",
            {},
            "Time",
            "InvalidOperation",
            "operand[0]: expected Date or Datetime",
        )
