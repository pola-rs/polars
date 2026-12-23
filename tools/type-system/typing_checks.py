"""Checks for small, ordered numeric projections."""

import polars as pl


def observe(
    query: pl.LazyFrame, *, simplify: bool = True
) -> tuple[pl.Schema, pl.DataFrame]:
    # collect_schema can cache a partially resolved plan on the frame.
    inferred = query.clone().collect_schema()
    flags = pl.QueryOptFlags(simplify_expression=simplify)
    return inferred, query.collect(optimizations=flags)


def check_query(query, *, schema, rows, planned=None, simplify=True):
    """Check schema-only planning and execution against independent expectations."""
    inferred, result = observe(query, simplify=simplify)
    expected = pl.Schema(schema)
    expected_plan = expected if planned is None else pl.Schema(planned)
    differences = []
    for phase, actual, wanted in [
        ("collect_schema", inferred, expected_plan),
        ("collected schema", result.schema, expected),
        ("values", result.rows(), rows),
    ]:
        if actual != wanted:
            differences.append(f"{phase}: expected {wanted!r}, got {actual!r}")
    if differences:
        raise AssertionError("\n".join(differences))


def check_sql(df, expression, dtype, rows):
    """Check all four SQL entry points against the same typed result."""
    schema = {"out": dtype}
    select = f"SELECT {expression} AS out"
    expr = pl.sql_expr(expression)
    check_query(df.lazy().select(out=expr), schema=schema, rows=rows)
    ctx = pl.SQLContext(t=df)
    check_query(ctx.execute(f"{select} FROM t"), schema=schema, rows=rows)
    for result in (df.select(out=expr), df.sql(f"{select} FROM self")):
        assert result.schema == schema, result.schema
        assert result.rows() == rows, result.rows()
