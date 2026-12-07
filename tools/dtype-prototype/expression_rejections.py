"""Exact focused findings where legacy planning declares a field without validating the call."""


def _column(name, dtype):
    return {"column": name, "dtype": dtype}


def _rejection(
    operation,
    source_path,
    family,
    inputs,
    diagnostic,
    planned,
    *,
    parameters=None,
    output="out",
    unaliased=False,
):
    return {
        "operation": operation,
        "source_path": source_path,
        "family": family,
        "inputs": inputs,
        "diagnostic_kind": "Invalid",
        "diagnostic": diagnostic,
        "oracle": None,
        "planned": planned,
        "actual": None,
        "phase": "planned",
        "scope": "select",
        "root_count": 1,
        "root_index": 0,
        "aliases": [] if unaliased else [output],
        "output": output,
        "parameters": {} if parameters is None else parameters,
    }


def _observed(reference, record, *, schema=False, in_memory=None, streaming=None):
    if schema:
        yield reference, dict(record, source="schema", engine="schema", error=None)
    for engine, error in (("in-memory", in_memory), ("streaming", streaming)):
        if error is not None:
            yield reference, dict(record, source="collect", engine=engine, error=error)


def _list_struct(*fields):
    return {"List": {"Struct": [list(field) for field in fields]}}


def _strict_nested_cast(source, target):
    return _rejection(
        "cast",
        "Expr.Cast",
        "cast",
        [_column("s", source)],
        "target: strict cast requires the same ordered fields",
        target,
        parameters={"options": "strict", "target": target},
    )


def _strict_nested_casts():
    source = _list_struct(("a", "Int16"), ("b", "Int32"))
    for target in (
        _list_struct(("b", "Int32"), ("a", "Int64")),
        _list_struct(("b", "Int32"), ("c", "Int64")),
    ):
        yield from _observed(
            "#28587: strict nested fields checked after planning",
            _strict_nested_cast(source, target),
            schema=True,
            in_memory="InvalidOperation",
            streaming="InvalidOperation",
        )

    # Both boundary fixtures have the same record; only these exact source and target
    # dtypes are reviewed. The record itself does not contain row count or validity.
    target = _list_struct(("b", "Int32"))
    boundary = _strict_nested_cast(_list_struct(("a", "Int16")), target)
    reference = "#28587: empty/all-null strict nested cast bypass"
    yield from _observed(reference, boundary, schema=True)
    for engine in ("in-memory", "streaming"):
        yield (
            reference,
            dict(
                boundary,
                source="collect",
                engine=engine,
                phase="returned",
                error=None,
                actual=target,
                plan_actual_matches=True,
            ),
        )


def _distinct_label_comparisons():
    cat = {"Categorical": ["d2-same", "d2", "u8"]}
    domain = {"Enum": ["z", "a"]}
    for lhs, rhs in (
        (domain, {"Enum": ["a", "z"]}),
        (domain, {"Enum": ["z", "b"]}),
        (cat, {"Categorical": ["other", "d2", "u8"]}),
        (cat, {"Categorical": ["d2-same", "other", "u8"]}),
        (cat, {"Categorical": ["d2-same", "d2", "u16"]}),
    ):
        args = [_column("lhs", lhs), _column("rhs", rhs)]
        for pair in (args, args[::-1]):
            for name, variant in (
                ("eq", "Eq"),
                ("!=", "NotEq"),
                ("==v", "EqValidity"),
                ("!=v", "NotEqValidity"),
                ("<", "Lt"),
                ("<=", "LtEq"),
                (">", "Gt"),
                (">=", "GtEq"),
            ):
                record = _rejection(
                    name,
                    f"Expr.BinaryExpr.{variant}",
                    "domain",
                    pair,
                    "operand[1]: comparison requires matching domains",
                    "Boolean",
                    output=pair[0]["column"],
                    unaliased=True,
                )
                yield from _observed(
                    "D2: mismatched label domains checked after planning",
                    record,
                    in_memory="SchemaMismatch",
                    streaming="SchemaMismatch",
                )


def entries():
    yield from _strict_nested_casts()
    temporal = _list_struct(("n", "Int16"), ("d", {"Datetime": ["ms", None]}))
    yield from _observed(
        "#28587: a valid temporal leaf cannot reorder a strict Struct",
        dict(
            _strict_nested_cast(_list_struct(("d", "Date"), ("n", "Int16")), temporal),
            output="bad",
            aliases=["bad"],
        ),
        in_memory="InvalidOperation",
        streaming="InvalidOperation",
    )
    target = {"Struct": [["b", "Float32"], ["a", "Float32"]]}
    yield from _observed(
        "#28587: validating primitive leaves does not validate field order",
        _rejection(
            "cast",
            "Expr.Cast",
            "cast",
            [_column("x", {"Struct": [["a", "UInt8"], ["b", "Int16"]]})],
            "target: strict cast requires the same ordered fields",
            target,
            parameters={"options": "strict", "target": target},
        ),
        in_memory="InvalidOperation",
        streaming="InvalidOperation",
    )
    yield from _distinct_label_comparisons()

    a, b = _column("a", "Float64"), _column("b", "String")
    for inputs, index in (([a, b], 1), ([b, a], 0)):
        # Schema-only evidence: this fixture does not collect the covariance.
        yield from _observed(
            "C28: covariance field does not prove a numeric domain",
            _rejection(
                "cov",
                "Expr.Function.Correlation.Covariance",
                "covariance",
                inputs,
                f"operand[{index}]: correlation requires two numeric operands",
                "Float64",
                parameters={"ddof": 1},
            ),
            schema=True,
        )

    yield from _observed(
        "C20: arg_where index field before predicate rejection",
        _rejection(
            "arg_where",
            "Expr.Function.ArgWhere",
            "order_stats",
            [_column("n", "Int64")],
            "operand[0]: arg_where requires boolean input",
            "UInt32",
            output="idx",
        ),
        schema=True,
        in_memory="SchemaMismatch",
        streaming="ComputeError",
    )

    x, f = _column("x", "Int64"), _column("f", "Float64")
    yield from _observed(
        "C17: gather field before index rejection",
        _rejection(
            "gather",
            "Expr.Gather",
            "selection",
            [x, f],
            "operand[1]: gather index must be integral",
            "Int64",
            parameters={"null_on_oob": False, "returns_scalar": False},
        ),
        in_memory="InvalidOperation",
        streaming="InvalidOperation",
    )
    yield from _observed(
        "C17: filter field before predicate rejection",
        _rejection(
            "filter",
            "Expr.Filter",
            "selection",
            [x, f],
            "operand[1]: filter predicate must be Boolean",
            "Int64",
        ),
        in_memory="SchemaMismatch",
        streaming="ComputeError",
    )
    yield from _observed(
        "C22: cumulative sum field before dtype rejection",
        _rejection(
            "cum_sum",
            "Expr.Function.CumSum",
            "transforms",
            [_column("x", "String")],
            "operand[0]: cum_sum requires numeric, Boolean, or Duration input",
            "Int64",
            parameters={"reverse": False},
        ),
        in_memory="InvalidOperation",
        streaming="InvalidOperation",
    )

    yield from _observed(
        "C19: ternary branch field before predicate rejection",
        _rejection(
            "ternary",
            "Expr.Ternary",
            "conditional",
            [_column("bad", "Int64"), _column("a", "Int64"), _column("b", "Int64")],
            "operand[0]: ternary requires a Boolean predicate",
            "Int64",
            output="a",
            unaliased=True,
        ),
        schema=True,
        in_memory="SchemaMismatch",
        streaming="SchemaMismatch",
    )
