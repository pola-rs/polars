"""C12–16 planner fields that survive a later, independently known rejection."""


def _column(name, dtype):
    return {"column": name, "dtype": dtype}


def _late(
    reason,
    *,
    operation,
    source_path,
    output,
    inputs,
    planned,
    diagnostic,
    engine="in-memory",
    scope="select",
    parameters=None,
    aliases=(),
    error="InvalidOperation",
):
    return reason, {
        "source": "collect",
        "engine": engine,
        "scope": scope,
        "root_count": 1,
        "aliases": list(aliases),
        "output": output,
        "operation": operation,
        "source_path": f"Expr.Function.{source_path}",
        "parameters": {} if parameters is None else parameters,
        "inputs": inputs,
        "phase": "planned",
        "diagnostic_kind": "Invalid",
        "diagnostic": diagnostic,
        "oracle": None,
        "planned": planned,
        "actual": None,
        "error": error,
        "plan_matches": None,
        "actual_matches": None,
        "plan_actual_matches": None,
    }


def _by_parameters(
    *, closed, days=0, count=0, negative=False, min_samples=1, rank=False
):
    return {
        "closed": closed,
        "fn_params": {"method": "average", "seed": None} if rank else None,
        "min_samples": min_samples,
        "window_size": {
            "days": days,
            "months": 0,
            "weeks": 0,
            "nanoseconds": count,
            "negative": negative,
            "parsed_int": count != 0,
        },
    }


def entries():
    for engine in ("streaming", "in-memory"):
        yield _late(
            "C16: int_range defers its zero-step check to execution",
            engine=engine,
            operation="int_range",
            source_path="Range.IntRange",
            output="a",
            inputs=[
                {
                    "operation": "agg.first",
                    "family": "aggregate",
                    "inputs": [_column("a", "Int64")],
                    "parameters": {},
                    "oracle": "Int64",
                    "diagnostic_kind": None,
                    "diagnostic": None,
                },
                {"int": "10"},
            ],
            parameters={"dtype": "Int64", "step": 0},
            planned="Int64",
            diagnostic="step: integer range step must not be zero",
        )

    date_list = {"typed": {"List": "Date"}}
    empty_week = {"week_mask": [False] * 7}
    empty_week_diagnostic = "week_mask: week mask must contain a business day"
    yield _late(
        "C15: business_day_count plans a count for an empty workweek",
        operation="business_day_count",
        source_path="Business.BusinessDayCount",
        output="start",
        inputs=[_column("start", "Date"), _column("end", "Date"), date_list],
        parameters=empty_week,
        planned="Int32",
        diagnostic=empty_week_diagnostic,
        error="ComputeError",
    )
    yield _late(
        "C15: add_business_days plans a date for an empty workweek",
        operation="add_business_days",
        source_path="Business.AddBusinessDay",
        output="start",
        inputs=[_column("start", "Date"), _column("n", "Int64"), date_list],
        parameters=empty_week | {"roll": "raise"},
        planned="Date",
        diagnostic=empty_week_diagnostic,
        error="ComputeError",
    )
    yield _late(
        "C15: add_business_days propagates a duration that its start domain rejects",
        operation="add_business_days",
        source_path="Business.AddBusinessDay",
        output="result",
        aliases=("result",),
        inputs=[_column("start", {"Duration": "us"}), {"int": "2"}, date_list],
        parameters={"roll": "raise", "week_mask": [True] * 7},
        planned={"Duration": "us"},
        diagnostic="operand[0]: expected Date or Datetime",
    )
    yield _late(
        "C15: is_business_day plans Boolean for an empty workweek",
        operation="is_business_day",
        source_path="Business.IsBusinessDay",
        output="date",
        inputs=[_column("date", "Date"), date_list],
        parameters=empty_week,
        planned="Boolean",
        diagnostic=empty_week_diagnostic,
        error="ComputeError",
    )

    naive = {"Datetime": ["us", None]}
    two = {"int": "2"}
    for name, dt, kind in (("a", naive, "datetime"), ("", "Date", "date")):
        yield _late(
            f"C14: pow propagates a {kind} base that its numeric kernel rejects",
            operation="pow",
            source_path="Pow.Generic",
            output=name,
            inputs=[_column(name, dt), two],
            planned=dt,
            diagnostic="operand[0]: expected a primitive numeric operand",
        )
        yield _late(
            f"C14: pow plans an integer with a {kind} exponent",
            operation="pow",
            source_path="Pow.Generic",
            output=name,
            aliases=(name,),
            inputs=[two, _column(name, dt)],
            planned="Int32",
            diagnostic="operand[1]: expected a primitive numeric operand",
        )
    yield _late(
        "C14: pow plans an integer with a null exponent dtype",
        operation="pow",
        source_path="Pow.Generic",
        output="",
        inputs=[_column("", "Int64"), {"typed": "Null"}],
        planned="Int64",
        diagnostic="operand[1]: expected a primitive numeric operand",
    )
    for operation, variant, dtype in (
        ("sin", "Sin", "String"),
        ("cosh", "Cosh", "Date"),
    ):
        yield _late(
            f"C14: {operation} plans Float64 for rejected {dtype} input",
            operation=operation,
            source_path=f"Trigonometry.{variant}",
            output="a",
            inputs=[_column("a", dtype)],
            planned="Float64",
            diagnostic="operand[0]: expected a primitive numeric operand",
        )

    for closed in ("left", "none"):
        yield _late(
            f"C12: rolling_rank_by rejects a {closed}-closed window after planning",
            operation="rolling_rank_by",
            source_path="RollingExprBy.RankBy",
            output="rank",
            aliases=("rank",),
            inputs=[_column("values", "Int64"), _column("dt", naive)],
            parameters=_by_parameters(closed=closed, days=2, rank=True),
            planned="Float64",
            diagnostic="closed: rolling rank requires a right-closed window",
        )
    yield _late(
        "C12: rolling_min_by plans an output with an Int16 index",
        operation="rolling_min_by",
        source_path="RollingExprBy.MinBy",
        output="b",
        inputs=[_column("b", "Int64"), _column("a", "Int16")],
        parameters=_by_parameters(closed="right", count=2),
        planned="Int64",
        diagnostic="operand[1]: unsupported rolling-by index dtype",
    )
    for method, variant, scope, closed, min_samples in (
        ("min", "MinBy", "select", "right", 1),
        ("sum", "SumBy", "with_columns", "left", 0),
    ):
        yield _late(
            f"C12: rolling_{method}_by plans a count window on a Date index",
            operation=f"rolling_{method}_by",
            source_path=f"RollingExprBy.{variant}",
            scope=scope,
            output="a",
            inputs=[_column("a", "Int64"), _column("b", "Date")],
            parameters=_by_parameters(closed=closed, count=2, min_samples=min_samples),
            planned="Int64",
            diagnostic="window_size: rolling-by duration units must match the index dtype",
        )
    for engine in ("streaming", "in-memory"):
        yield _late(
            "C12: rolling_min_by defers rejection of a negative duration",
            engine=engine,
            operation="rolling_min_by",
            source_path="RollingExprBy.MinBy",
            output="value",
            inputs=[_column("value", "Int64"), _column("ts", naive)],
            parameters=_by_parameters(closed="left", days=1, negative=True),
            planned="Int64",
            diagnostic="window_size: rolling-by window must be strictly positive",
        )
