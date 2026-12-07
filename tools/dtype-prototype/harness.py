from _dtype_prototype import resolve

import polars as pl


def observe(df, operands, operation, query, **params):
    # Read the columns on the source frame, never the types of rewritten expressions.
    schema = df.schema
    spec = resolve(
        operation, [schema[x] if isinstance(x, str) else x for x in operands], **params
    )
    execution = query.clone()
    try:
        planned = query.collect_schema()["out"]
    except pl.exceptions.PolarsError as exc:
        planned = exc
    try:
        result = execution.collect()["out"]
    except pl.exceptions.PolarsError as exc:
        result = exc
    return spec, planned, result


def assert_typed(observed, expected):
    spec, planned, result = observed
    status, dtype, reason = spec
    assert status == "typed" and expected.is_(dtype) and reason is None, observed
    assert expected.is_(planned), observed
    assert isinstance(result, pl.Series) and expected.is_(result.dtype), observed
    return result
