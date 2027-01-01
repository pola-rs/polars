from __future__ import annotations

from datetime import date, datetime, time
from decimal import Decimal as D
from typing import Any

import pytest

import polars as pl
import polars.selectors as cs
from polars.exceptions import (
    ComputeError,
    InvalidOperationError,
    SQLInterfaceError,
    SQLSyntaxError,
)
from polars.testing import assert_frame_equal


def test_cast() -> None:
    df = pl.DataFrame(
        {
            "a": [1, 2, 3, 4, 5],
            "b": [1.1, 2.2, 3.3, 4.4, 5.5],
            "c": ["a", "b", "c", "d", "e"],
            "d": [True, False, True, False, True],
            "e": [-1, 0, None, 1, 2],
        }
    )

    # test various dtype casts, using standard ("CAST <col> AS <dtype>")
    # and postgres-specific ("<col>::<dtype>") cast syntax
    with pl.SQLContext(df=df, eager=True) as ctx:
        res = ctx.execute(
            """
            SELECT
              -- float
              CAST(a AS DOUBLE PRECISION) AS a_f64,
              a::real AS a_f32,
              b::float(24) AS b_f32,
              b::float(25) AS b_f64,
              e::float8 AS e_f64,
              e::float4 AS e_f32,

              -- integer
              CAST(b AS TINYINT) AS b_i8,
              CAST(b AS SMALLINT) AS b_i16,
              b::bigint AS b_i64,
              d::tinyint AS d_i8,
              d::hugeint AS d_i128,
              d::uhugeint as d_u128,
              a::int1 AS a_i8,
              a::int2 AS a_i16,
              a::int4 AS a_i32,
              a::int8 AS a_i64,

              -- unsigned integer
              CAST(a AS TINYINT UNSIGNED) AS a_u8,
              d::uint1 AS d_u8,
              a::uint2 AS a_u16,
              b::uint4 AS b_u32,
              b::uint8 AS b_u64,
              CAST(a AS BIGINT UNSIGNED) AS a_u64,
              b::utinyint AS b_u8,
              b::usmallint AS b_u16,
              a::uinteger AS a_u32,
              d::ubigint AS d_u64,

              -- string/binary
              CAST(a AS CHAR) AS a_char,
              CAST(b AS VARCHAR) AS b_varchar,
              c::blob AS c_blob,
              c::bytes AS c_bytes,
              c::VARBINARY AS c_varbinary,
              CAST(d AS CHARACTER VARYING) AS d_charvar,

              -- boolean
              e::bool AS e_bool,
              e::boolean AS e_boolean
            FROM df
            """
        )
    assert res.schema == {
        "a_f64": pl.Float64,
        "a_f32": pl.Float32,
        "b_f32": pl.Float32,
        "b_f64": pl.Float64,
        "e_f64": pl.Float64,
        "e_f32": pl.Float32,
        "b_i8": pl.Int8,
        "b_i16": pl.Int16,
        "b_i64": pl.Int64,
        "d_i8": pl.Int8,
        "d_i128": pl.Int128,
        "d_u128": pl.UInt128,
        "a_i8": pl.Int8,
        "a_i16": pl.Int16,
        "a_i32": pl.Int32,
        "a_i64": pl.Int64,
        "a_u8": pl.UInt8,
        "d_u8": pl.UInt8,
        "a_u16": pl.UInt16,
        "b_u32": pl.UInt32,
        "b_u64": pl.UInt64,
        "a_u64": pl.UInt64,
        "b_u8": pl.UInt8,
        "b_u16": pl.UInt16,
        "a_u32": pl.UInt32,
        "d_u64": pl.UInt64,
        "a_char": pl.String,
        "b_varchar": pl.String,
        "c_blob": pl.Binary,
        "c_bytes": pl.Binary,
        "c_varbinary": pl.Binary,
        "d_charvar": pl.String,
        "e_bool": pl.Boolean,
        "e_boolean": pl.Boolean,
    }
    assert res.select(cs.by_dtype(pl.Float32)).rows() == pytest.approx(
        [
            (1.0, 1.100000023841858, -1.0),
            (2.0, 2.200000047683716, 0.0),
            (3.0, 3.299999952316284, None),
            (4.0, 4.400000095367432, 1.0),
            (5.0, 5.5, 2.0),
        ]
    )
    assert res.select(cs.by_dtype(pl.Float64)).rows() == [
        (1.0, 1.1, -1.0),
        (2.0, 2.2, 0.0),
        (3.0, 3.3, None),
        (4.0, 4.4, 1.0),
        (5.0, 5.5, 2.0),
    ]
    assert res.select(cs.integer()).rows() == [
        (1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
        (2, 2, 2, 0, 0, 0, 2, 2, 2, 2, 2, 0, 2, 2, 2, 2, 2, 2, 2, 0),
        (3, 3, 3, 1, 1, 1, 3, 3, 3, 3, 3, 1, 3, 3, 3, 3, 3, 3, 3, 1),
        (4, 4, 4, 0, 0, 0, 4, 4, 4, 4, 4, 0, 4, 4, 4, 4, 4, 4, 4, 0),
        (6, 6, 6, 1, 1, 1, 5, 5, 5, 5, 5, 1, 5, 6, 6, 5, 6, 6, 5, 1),
    ]
    assert res.select(cs.string()).rows() == [
        ("1", "1.1", "true"),
        ("2", "2.2", "false"),
        ("3", "3.3", "true"),
        ("4", "4.4", "false"),
        ("5", "5.5", "true"),
    ]
    assert res.select(cs.binary()).rows() == [
        (b"a", b"a", b"a"),
        (b"b", b"b", b"b"),
        (b"c", b"c", b"c"),
        (b"d", b"d", b"d"),
        (b"e", b"e", b"e"),
    ]
    assert res.select(cs.boolean()).rows() == [
        (True, True),
        (False, False),
        (None, None),
        (True, True),
        (True, True),
    ]

    with pytest.raises(
        SQLInterfaceError,
        match="use of FORMAT is not currently supported in CAST",
    ):
        pl.SQLContext(df=df, eager=True).execute(
            "SELECT CAST(a AS STRING FORMAT 'HEX') FROM df"
        )


@pytest.mark.parametrize(
    ("values", "cast_op", "exc", "error"),
    [
        (
            [1.0, -1.0],
            "values::uint8",
            InvalidOperationError,
            "conversion from `f64` to `u64` failed",
        ),
        (
            [10, 0, -1],
            "values::uint4",
            InvalidOperationError,
            "conversion from `i64` to `u32` failed",
        ),
        (
            [int(1e8)],
            "values::int1",
            InvalidOperationError,
            "conversion from `i64` to `i8` failed",
        ),
        (
            ["a", "b"],
            "values::time",
            ComputeError,
            "could not find an appropriate format to parse times",
        ),
        (
            ["a", "b"],
            "values::int4",
            InvalidOperationError,
            "conversion from `str` to `i32` failed",
        ),
    ],
)
def test_cast_errors(
    values: Any, cast_op: str, exc: type[Exception], error: str
) -> None:
    df = pl.DataFrame({"values": values})

    # invalid CAST should raise an error...
    with pytest.raises(exc, match=error):
        df.sql(f"SELECT {cast_op} FROM self")

    # ... or return `null` values if using TRY_CAST
    target_type = cast_op.split("::")[1]
    res = df.sql(f"SELECT TRY_CAST(values AS {target_type}) AS cast_values FROM self")
    assert None in res.to_series()


@pytest.mark.parametrize(
    ("sql_type", "dtype", "value", "expected"),
    [
        ("date", pl.Date, "2000-02-01", date(2000, 2, 1)),
        ("date", pl.Date, "2000/2/1", date(2000, 2, 1)),
        (
            "timestamp",
            pl.Datetime("us"),
            "2000-02-01 12:30:00",
            datetime(2000, 2, 1, 12, 30),
        ),
        (
            "datetime",
            pl.Datetime("us"),
            "2000-02-01 12:30:00",
            datetime(2000, 2, 1, 12, 30),
        ),
        ("time", pl.Time, "12:30:00", time(12, 30)),
    ],
)
def test_cast_string_to_temporal(
    sql_type: str, dtype: pl.DataType, value: str, expected: Any
) -> None:
    df = pl.DataFrame({"s": [value, None]})

    # a column operand keeps the frame's null; a literal broadcasts to both rows
    for operand, rows in (("s", [expected, None]), (f"'{value}'", [expected] * 2)):
        for cast_op in (
            f"CAST({operand} AS {sql_type})",
            f"TRY_CAST({operand} AS {sql_type})",
            f"{operand}::{sql_type}",
        ):
            res = df.sql(f"SELECT {cast_op} AS x FROM self")
            assert_frame_equal(res, pl.DataFrame({"x": rows}, schema={"x": dtype}))


@pytest.mark.parametrize(
    ("sql_type", "dtype", "error", "match"),
    [
        ("date", pl.Date, InvalidOperationError, r"conversion .* failed|year first"),
        (
            "timestamp",
            pl.Datetime("us"),
            InvalidOperationError,
            r"conversion .* failed|year first",
        ),
        ("time", pl.Time, ComputeError, "could not find an appropriate format"),
    ],
)
def test_try_cast_string_to_temporal_nulls(
    sql_type: str, dtype: pl.DataType, error: type[Exception], match: str
) -> None:
    df = pl.DataFrame({"s": ["not a temporal value"]})

    for operand in ("s", "'not a temporal value'"):
        res = df.sql(f"SELECT TRY_CAST({operand} AS {sql_type}) AS x FROM self")
        assert_frame_equal(res, pl.DataFrame({"x": [None]}, schema={"x": dtype}))

        with pytest.raises(error, match=match):
            df.sql(f"SELECT CAST({operand} AS {sql_type}) AS x FROM self")


@pytest.mark.parametrize("value", ["3/5/2024", "13/05/2024", "05.03.2024", "24-03-05"])
def test_cast_string_to_temporal_year_first_31034(value: str) -> None:
    # 3/5/2024 could be 3 May or 5 March, so casts do not guess
    df = pl.DataFrame({"s": [value, "2024-01-01"]})
    for sql_type in ("DATE", "TIMESTAMP"):
        res = df.sql(
            f"SELECT TRY_CAST(s AS {sql_type}) AS x, TRY_CAST('{value}' AS {sql_type}) AS y FROM self"
        )
        assert res["x"].dt.year().to_list() == [None, 2024]
        assert res["y"].null_count() == 2
        array = df.sql(f"SELECT [TRY_CAST('{value}' AS {sql_type})] AS a FROM self")
        assert array["a"].to_list() == [[None], [None]]
        func = "TO_DATE" if sql_type == "DATE" else "TO_TIMESTAMP"
        for parse in (f"CAST(s AS {sql_type})", f"{sql_type}('{value}')", f"{func}(s)"):
            with pytest.raises(InvalidOperationError, match=r"conversion .* failed"):
                df.sql(f"SELECT {parse} AS x FROM self")
        with pytest.raises(InvalidOperationError, match=r"year first.*STRPTIME"):
            df.sql(f"SELECT CAST('{value}' AS {sql_type}) AS x FROM self")


def test_cast_temporal_to_temporal_is_not_parsed() -> None:
    df = pl.DataFrame(
        {"dtm": [datetime(2000, 2, 1, 12, 30)]},
        schema={"dtm": pl.Datetime("us")},
    )
    res = df.sql(
        """
        SELECT
          CAST(dtm AS date) AS d,
          CAST(dtm AS time) AS t
        FROM self
        """
    )
    assert_frame_equal(
        res,
        pl.DataFrame({"d": [date(2000, 2, 1)], "t": [time(12, 30)]}),
    )


def test_cast_string_to_date_in_between() -> None:
    df = pl.DataFrame(
        {"d": [date(1999, 1, 1), date(1999, 3, 1), date(2000, 1, 1)]},
    )
    res = df.sql(
        "SELECT * FROM self WHERE d BETWEEN CAST('1999-02-22' AS date) AND CAST('1999-03-24' AS date)"
    )
    assert_frame_equal(res, pl.DataFrame({"d": [date(1999, 3, 1)]}))


def test_temporal_in_string_list() -> None:
    df = pl.DataFrame(
        {"d": [date(1999, 1, 1), date(1999, 3, 1), date(2000, 1, 1)]},
    )
    res = df.sql("SELECT * FROM self WHERE d IN ('1999-03-01', '2000-01-01')")
    assert_frame_equal(res, pl.DataFrame({"d": [date(1999, 3, 1), date(2000, 1, 1)]}))

    # day-first strings are not inferred
    with pytest.raises(ComputeError, match="could not find an appropriate format"):
        df.sql("SELECT * FROM self WHERE d IN ('01/03/1999')")


def test_try_cast_string_to_temporal_partial() -> None:
    df = pl.DataFrame({"s": ["2000-02-01", "nope"]})

    res = df.sql("SELECT TRY_CAST(s AS date) AS x FROM self")
    assert_frame_equal(
        res, pl.DataFrame({"x": [date(2000, 2, 1), None]}, schema={"x": pl.Date})
    )

    with pytest.raises(InvalidOperationError, match=r"conversion .* failed"):
        df.sql("SELECT CAST(s AS date) AS x FROM self")


def test_cast_json() -> None:
    df = pl.DataFrame(
        {
            "txt": ['{"a":[1,2,3],"c":5.0}', None],
            "s": [{"k": 1, "v": "a"}, {"k": 2, "v": None}],
        }
    )
    with pl.SQLContext(df=df, eager=True) as ctx:
        for json_cast in ("txt::json", "CAST(txt AS JSON)"):
            res = ctx.execute(
                f"SELECT {json_cast} AS j, {json_cast} ->> 'c' AS c FROM df"
            )
            assert res.rows() == [('{"a":[1,2,3],"c":5.0}', "5.0"), (None, None)]

        res = ctx.execute("SELECT s::json AS j, s::json ->> 'v' AS v FROM df")
        assert res.rows() == [('{"k":1,"v":"a"}', "a"), ('{"k":2,"v":null}', None)]

        res = ctx.execute(
            """SELECT '{"k": {"z": 2}}'::JSON -> 'k' ->> 'z' AS z, 1::JSON AS i"""
        )
        assert res.rows() == [("2", "1")]

    res = pl.sql(
        """
        SELECT COUNT(s), COUNT(s::JSON), COUNT(*) FILTER (WHERE s::JSON IS NULL)
        FROM (VALUES ({'a': 1}), (NULL)) t(s)
        """,
        eager=True,
    )
    assert res.rows() == [(1, 1, 1)]
    with pytest.raises(SQLInterfaceError, match=r"cannot cast .* to JSON"):
        pl.sql("SELECT {'b': X'01'}::JSON", eager=True)
    with pytest.raises(SQLInterfaceError, match="only CAST of text to JSON"):
        pl.sql("SELECT TRY_CAST('{}' AS JSON)", eager=True)

    res = pl.DataFrame({"x": [1.5, float("inf"), float("-inf")]}).sql(
        "SELECT x::JSON AS j, TRY_CAST(x AS JSON) AS t FROM self"
    )
    assert res.rows() == [
        ("1.5", "1.5"),
        ("Infinity", "Infinity"),
        ("-Infinity", "-Infinity"),
    ]


@pytest.mark.parametrize(
    ("sql_type", "expected"),
    [
        ("STRUCT<y VARCHAR, x BIGINT>", {"y": "a", "x": 1}),
        ("STRUCT<x BIGINT, y VARCHAR, z DOUBLE>", {"x": 1, "y": "a", "z": None}),
    ],
)
def test_cast_struct_fields_strict(sql_type: str, expected: dict[str, Any]) -> None:
    # CAST, like a strict `Series.cast`, rejects reordered or added struct fields
    df = pl.DataFrame({"s": [{"x": 1, "y": "a"}]})
    with pytest.raises(InvalidOperationError, match="failed in column 's'"):
        df.sql(f"SELECT CAST(s AS {sql_type}) AS s FROM self")

    # TRY_CAST matches fields by name
    out = df.sql(f"SELECT TRY_CAST(s AS {sql_type}) AS s FROM self")
    assert out["s"].to_list() == [expected]


@pytest.mark.parametrize(
    ("sql_type", "dtype"),
    [
        # reorder and add a field
        (
            "STRUCT<y VARCHAR, x BIGINT, z DOUBLE>",
            pl.Struct({"y": pl.String, "x": pl.Int64, "z": pl.Float64}),
        ),
        # drop a field, narrow another and add one
        ("STRUCT<x INT, z DOUBLE>", pl.Struct({"x": pl.Int32, "z": pl.Float64})),
    ],
)
def test_try_cast_struct(sql_type: str, dtype: pl.DataType) -> None:
    # TRY_CAST matches struct fields by name; an added field is null
    df = pl.DataFrame({"s": [{"x": 1, "y": "a"}, {"x": 2, "y": None}]})
    res = df.sql(f"SELECT TRY_CAST(s AS {sql_type}) AS s FROM self")
    assert_frame_equal(res, df.select(pl.col("s").cast(dtype, strict=False)))
    assert res["s"].struct.field("z").null_count() == 2


@pytest.mark.parametrize(
    ("sql_type", "dtype"),
    [
        ("STRUCT<a INT, b VARCHAR>", pl.Struct({"a": pl.Int32, "b": pl.String})),
        (
            'STRUCT<a INT[], "My Field" STRUCT<c DATE>>',
            pl.Struct({"a": pl.List(pl.Int32), "My Field": pl.Struct({"c": pl.Date})}),
        ),
        ("MAP(VARCHAR, INT)", pl.Map(pl.String, pl.Int32)),
        (
            "MAP(VARCHAR, STRUCT<x DOUBLE>)",
            pl.Map(pl.String, pl.Struct({"x": pl.Float64})),
        ),
    ],
)
def test_struct_and_map_type_names(sql_type: str, dtype: pl.DataType) -> None:
    res = pl.sql(f"SELECT CAST(NULL AS {sql_type}) AS c", eager=True)
    assert res.schema == {"c": dtype}

    with pl.SQLContext() as ctx:
        ctx.execute(f"CREATE TABLE tbl (c {sql_type})")
        assert ctx.execute("SELECT * FROM tbl", eager=True).schema == {"c": dtype}


@pytest.mark.parametrize(
    ("sql", "exc", "error"),
    [
        (
            "SELECT CAST(NULL AS STRUCT) AS c",
            SQLSyntaxError,
            "STRUCT type requires at least one field",
        ),
        (
            "SELECT CAST(NULL AS STRUCT<INT>) AS c",
            SQLInterfaceError,
            "STRUCT fields must be named",
        ),
        (
            "SELECT CAST(NULL AS STRUCT<a INT, a VARCHAR>) AS c",
            SQLSyntaxError,
            "STRUCT field 'a' is given more than once",
        ),
        (
            "SELECT CAST(NULL AS STRUCT<a NOT_A_TYPE>) AS c",
            SQLInterfaceError,
            "datatype `NOT_A_TYPE` is not currently supported",
        ),
        # only a STRUCT (MAP) value or NULL casts to STRUCT (MAP)
        (
            "SELECT CAST('1' AS STRUCT<x INT>) AS c",
            SQLInterfaceError,
            "CAST from str to STRUCT is not supported",
        ),
        (
            "SELECT TRY_CAST('{}' AS MAP(VARCHAR, INT)) AS c",
            SQLInterfaceError,
            "TRY_CAST from str to MAP is not supported",
        ),
        # a literal is named by the type it becomes
        (
            "SELECT CAST(1 AS STRUCT<x INT>) AS c",
            SQLInterfaceError,
            "CAST from i32 to STRUCT is not supported",
        ),
        (
            "SELECT CAST(1 AS STRUCT<x INT>[]) AS c",
            SQLInterfaceError,
            r"CAST from i32 to STRUCT\[\] is not supported; only STRUCT\[\] values",
        ),
        # a nested mismatch says where it is
        (
            "SELECT CAST([1] AS STRUCT<x INT>[]) AS c",
            SQLInterfaceError,
            r"CAST from list\[i64\] to STRUCT\[\] is not supported: list element is i64; "
            r"only STRUCT values",
        ),
        (
            "SELECT CAST(CAST(NULL AS STRUCT<x INT>) AS STRUCT<x STRUCT<y INT>>) AS c",
            SQLInterfaceError,
            r"CAST from struct\[1\] to STRUCT is not supported: field 'x' is i32; "
            r"only STRUCT values",
        ),
        (
            "SELECT CAST(CAST(NULL AS MAP(VARCHAR, INT)) "
            "AS STRUCT<key STRUCT<x VARCHAR>, value INT>[]) AS c",
            SQLInterfaceError,
            r"CAST from map\[str, i32\] to STRUCT\[\] is not supported: "
            r"field 'key' of map entry is str; only STRUCT values",
        ),
    ],
)
def test_struct_and_map_type_name_errors(
    sql: str, exc: type[Exception], error: str
) -> None:
    with pytest.raises(exc, match=error):
        pl.sql(sql, eager=True)


@pytest.mark.parametrize(
    "cast_op",
    [
        # string-like sources
        "CAST(s AS STRUCT<x INT>)",
        "CAST(c AS STRUCT<x INT>)",
        "CAST(e AS MAP(VARCHAR, INT))",
        # other sources, including into a 1-field struct
        "CAST(1 AS STRUCT<x INT>)",
        "CAST(i AS STRUCT<x INT>)",
        "TRY_CAST(i AS STRUCT<x INT, y INT>)",
        "CAST(1.5 AS STRUCT<x INT>)",
        "CAST(d AS STRUCT<x DATE>)",
        "CAST(l AS STRUCT<x INT>)",
        "CAST(i AS MAP(VARCHAR, INT))",
        "CAST(CAST(NULL AS INT) AS STRUCT<x INT>)",
        # a struct is not a map, and the other way round
        "CAST(st AS MAP(VARCHAR, INT))",
        "CAST(m AS STRUCT<x INT>)",
        # at any depth: a struct field, a list element, a map value or key
        "CAST(st AS STRUCT<x STRUCT<y INT>>)",
        "TRY_CAST(ls AS STRUCT<y INT>[])",
        "CAST(m AS MAP(VARCHAR, STRUCT<y INT>))",
        "CAST(m AS STRUCT<key STRUCT<x VARCHAR>, value INT>[])",
        # a list target needs a list or map source
        "TRY_CAST(i AS STRUCT<x INT>[])",
        "CAST(CAST(NULL AS INT) AS STRUCT<x INT>[])",
        "CAST(st AS STRUCT<x INT>[])",
        "CAST(i AS MAP(VARCHAR, INT)[])",
        "CAST(st AS STRUCT<x STRUCT<y INT>[]>)",
        # windows
        "CAST(FIRST_VALUE(i) OVER () AS STRUCT<x INT>)",
        "CAST(SUM(i) OVER () + 1 AS STRUCT<x INT>)",
        # array literals and scalar subqueries
        "ARRAY[CAST('1' AS STRUCT<x INT>)]",
        "ARRAY[CAST(1 AS STRUCT<x INT>), '2']",
        "CAST((SELECT '1') AS STRUCT<x INT>)",
    ],
)
def test_cast_to_nested_errors(cast_op: str) -> None:
    df = pl.DataFrame(
        {
            "s": ["1"],
            "c": pl.Series(["1"], dtype=pl.Categorical),
            "e": pl.Series(["1"], dtype=pl.Enum(["1"])),
            "i": [1],
            "d": [date(2024, 1, 1)],
            "l": [[1]],
            "ls": [["1"]],
            "st": [{"x": 1}],
            "m": pl.Series(
                [[{"key": "a", "value": 1}]], dtype=pl.Map(pl.String, pl.Int32)
            ),
        }
    )
    with pytest.raises(
        SQLInterfaceError,
        match=r"(TRY_)?CAST from .+ is not supported(: .+)?; only (STRUCT|MAP)(\[\])* values",
    ):
        df.sql(f"SELECT {cast_op} AS r FROM self")


def test_cast_categorical_enum_time_zone() -> None:
    df = pl.DataFrame(
        {
            "status": ["new", "done"],
            "at": ["2024-01-01 12:00:00", "2024-07-01 12:00:00"],
        }
    )
    res = df.sql(
        """
        SELECT
          CAST(status AS CATEGORICAL) AS cat,
          CAST(status AS CATEGORICAL('status')) AS named,
          status::ENUM('new', 'done') AS enum,
          CAST(at AS DATETIME64(3, 'Europe/Amsterdam')) AS at
        FROM self
        """
    )
    expected = df.select(
        pl.col("status").cast(pl.Categorical()).alias("cat"),
        pl.col("status").cast(pl.Categorical(pl.Categories("status"))).alias("named"),
        pl.col("status").cast(pl.Enum(["new", "done"])).alias("enum"),
        pl.col("at").str.to_datetime(time_unit="ms", time_zone="Europe/Amsterdam"),
    )
    assert_frame_equal(res, expected)

    # a value outside the enum
    with pytest.raises((InvalidOperationError, ComputeError)):
        df.sql("SELECT CAST(status AS ENUM('new')) FROM self")


def test_cast_map_to_map() -> None:
    df = pl.DataFrame(
        {
            "m": pl.Series(
                [[{"key": "a", "value": 1}]], dtype=pl.Map(pl.String, pl.Int32)
            )
        }
    )
    res = df.sql("SELECT CAST(m AS MAP(VARCHAR, BIGINT)) AS m FROM self")
    assert_frame_equal(res, df.select(pl.col("m").cast(pl.Map(pl.String, pl.Int64))))


@pytest.mark.parametrize(
    ("cast_op", "column", "dtype"),
    [
        (
            "CAST(nst AS STRUCT<x STRUCT<y BIGINT>>)",
            "nst",
            pl.Struct({"x": pl.Struct({"y": pl.Int64})}),
        ),
        ("CAST(lst AS STRUCT<y BIGINT>[])", "lst", pl.List(pl.Struct({"y": pl.Int64}))),
        # a map is a list of key/value structs
        (
            "CAST(m AS STRUCT<key VARCHAR, value BIGINT>[])",
            "m",
            pl.List(pl.Struct({"key": pl.String, "value": pl.Int64})),
        ),
    ],
)
def test_cast_nested_structs(cast_op: str, column: str, dtype: pl.DataType) -> None:
    df = pl.DataFrame(
        {
            "nst": [{"x": {"y": 1}}],
            "lst": [[{"y": 1}]],
            "m": pl.Series(
                [[{"key": "a", "value": 1}]], dtype=pl.Map(pl.String, pl.Int32)
            ),
        }
    )
    res = df.sql(f"SELECT {cast_op} AS r FROM self")
    assert_frame_equal(res, df.select(pl.col(column).cast(dtype).alias("r")))


def test_sql_expr_cast_string_to_struct_errors() -> None:
    # without a schema, an explicit string cast still identifies the source
    with pytest.raises(
        SQLInterfaceError, match="CAST from str to STRUCT is not supported"
    ):
        pl.sql_expr("CAST(CAST(s AS VARCHAR) AS STRUCT<x INT>)")


def test_cast_number_to_integer_rounds_31356() -> None:
    df = pl.DataFrame(
        {
            "f": [0.7, -0.7, 0.5, 1.5, -2.5, None],
            "d": ["0.7", "-0.7", "0.5", "1.5", "-2.5", None],
        }
    ).with_columns(pl.col("d").cast(pl.Decimal(38, 37)))
    df = df.with_columns(pl.col("f").cast(pl.Float32).alias("f32"))

    res = df.sql(
        """
        SELECT
          CAST(f AS INTEGER) AS f,
          f32::bigint AS f32,
          TRY_CAST(d AS SMALLINT) AS d,
          CAST(d AS DECIMAL(3, 0)) AS dec
        FROM self
        """
    )
    # Floats round half to even, decimals half away from zero.
    even = [1, -1, 0, 2, -2, None]
    away = [1, -1, 1, 2, -3, None]
    expected = pl.DataFrame(
        {"f": even, "f32": even, "d": away, "dec": away},
        schema={
            "f": pl.Int32,
            "f32": pl.Int64,
            "d": pl.Int16,
            "dec": pl.Decimal(3, 0),
        },
    )
    assert_frame_equal(res, expected)
    assert df.select(pl.col("f", "d").cast(pl.Int64)).rows()[0] == (0, 0)


def test_cast_number_to_integer_literals_31356() -> None:
    res = pl.sql(
        """
        SELECT
          CAST(CAST(0.7 AS DOUBLE PRECISION) AS INTEGER) AS a,
          CAST(CAST(-0.7 AS DOUBLE PRECISION) AS INTEGER) AS b,
          CAST(CAST(1.7 AS DECIMAL(5,1)) AS INTEGER) AS c,
          CAST(1.7 AS INTEGER) AS d,
          ARRAY[CAST(1.5 AS INTEGER), CAST(-0.5 AS INTEGER)] AS e,
          ARRAY[1.5, 0.2]::int[] AS f
        """,
        eager=True,
    )
    assert res.rows() == [(1, -1, 2, 2, [2, -1], [2, 0])]


def test_cast_rounds_out_of_range_31356() -> None:
    df = pl.DataFrame({"f": [127.4, 127.6]})
    assert df.sql("SELECT TRY_CAST(f AS TINYINT) f FROM self")["f"].to_list() == [
        127,
        None,
    ]
    with pytest.raises(InvalidOperationError, match="conversion from `f64` to `i8`"):
        df.sql("SELECT CAST(f AS TINYINT) FROM self")

    df = pl.DataFrame({"d": ["9.99"]}).cast(pl.Decimal(3, 2))
    assert df.sql("SELECT TRY_CAST(d AS DECIMAL(2, 1)) d FROM self").item() is None
    with pytest.raises(InvalidOperationError):
        df.sql("SELECT CAST(d AS DECIMAL(2, 1)) FROM self")


@pytest.mark.parametrize("dtype", [pl.Decimal(12, 5), pl.Float64])
def test_cast_to_smaller_scale_rounds_half_away_31357(dtype: pl.DataType) -> None:
    df = pl.DataFrame({"x": [2.03125, -2.03125, 0.09375, 2.03124, None]})
    res = df.cast(dtype).sql("SELECT x::decimal(19, 4) AS x FROM self")
    expected = pl.DataFrame(
        {"x": ["2.0313", "-2.0313", "0.0938", "2.0312", None]}
    ).cast(pl.Decimal(19, 4))
    assert_frame_equal(res, expected)


def test_cast_large_float_to_decimal_rounds_half_away_31357() -> None:
    # These midpoints are exact, and the next float is more than 0.01 away.
    df = pl.DataFrame({"x": [100000000000000.125, -100000000000000.125, None]})
    res = df.sql(
        """
        SELECT
          x::DECIMAL(17, 2) AS x,
          100000000000000.125::DOUBLE::DECIMAL(17, 2) AS lit
        FROM self
        """
    )
    up = D("100000000000000.13")
    assert res.rows() == [(up, up), (-up, up), (None, up)]


def test_cast_float_to_decimal_out_of_range() -> None:
    df = pl.DataFrame({"x": [float("inf"), float("nan"), 1e8, 0.125]})
    res = df.sql("SELECT TRY_CAST(x AS DECIMAL(9, 2)) AS x FROM self")
    assert res["x"].to_list() == [None, None, None, D("0.13")]
    for x in df["x"][:3]:
        with pytest.raises(InvalidOperationError, match=r"`f64` to `decimal\[9,2\]`"):
            pl.DataFrame({"x": [x]}).sql("SELECT x::DECIMAL(9, 2) FROM self")

    # A value below a null row doesn't raise.
    lists = pl.DataFrame({"x": [[1e300], [0.125]]}).select(
        pl.when(pl.col("x").list.first() < 1).then("x")
    )
    res = lists.sql("SELECT x::DECIMAL(9, 2)[] AS x FROM self")
    assert res["x"].to_list() == [None, [D("0.13")]]


def test_cast_literal_to_smaller_scale_31357() -> None:
    res = pl.sql(
        """
        SELECT
          CAST(2.00025 AS DECIMAL(19,4)) AS a,
          CAST(-2.00025 AS DECIMAL(19,4)) AS b,
          CAST(CAST(0.125 AS DECIMAL(5,3)) AS DECIMAL(5,2)) AS c
        """,
        eager=True,
    )
    assert res.rows() == [(D("2.0003"), D("-2.0003"), D("0.13"))]


def test_cast_nested_numbers_round() -> None:
    df = pl.DataFrame(
        {
            "l": [[0.5, 1.7], None, [None, -0.7]],
            "s": [{"a": 0.7, "b": 0.7}, None, {"a": -1.5, "b": -1.5}],
        },
        schema_overrides={"s": pl.Struct({"a": pl.Float64, "b": pl.Decimal(5, 1)})},
    )
    query = "SELECT l::int[] AS l, s::STRUCT<a FLOAT8, b INT> AS s FROM self"
    expected = pl.DataFrame(
        {
            "l": [[0, 2], None, [None, -1]],
            "s": [{"a": 0.7, "b": 1}, None, {"a": -1.5, "b": -2}],
        },
        schema={
            "l": pl.List(pl.Int32),
            "s": pl.Struct({"a": pl.Float64, "b": pl.Int32}),
        },
    )
    assert_frame_equal(df.sql(query), expected)


def test_cast_array_to_list_rounds() -> None:
    df = pl.DataFrame({"a": [[1.7, 127.6]]}, schema={"a": pl.Array(pl.Float64, 2)})
    out = df.sql("SELECT a::INT[] AS i, TRY_CAST(a AS TINYINT[]) AS t FROM self")
    assert out.rows() == [([2, 128], [2, None])]
    with pytest.raises(InvalidOperationError, match="128"):
        df.sql("SELECT a::TINYINT[] FROM self")


def test_cast_sliced_lists_rounds() -> None:
    df = pl.DataFrame({"a": [[1.5], [2.5, 3.5], [None], [4.6]]}).slice(1, 2)
    assert df.sql("SELECT a::INT[] AS i FROM self").rows() == [([2, 4],), ([None],)]


def test_try_cast_in_array_literal_gives_null() -> None:
    query = "SELECT ARRAY[TRY_CAST(127.6 AS TINYINT)] AS r, ARRAY[TRY_CAST('x' AS INT), 1] AS s"
    assert pl.sql(query, eager=True).rows() == [([None], [None, 1])]


@pytest.mark.parametrize(
    ("elements", "expected"),
    [
        ("-TRY_CAST(127.6 AS TINYINT)", [None]),
        ("-TRY_CAST(256 AS UTINYINT)", [None]),
        # The value doesn't change how the types are combined.
        ("TRY_CAST(127.4 AS TINYINT), 1::INT", [127, 1]),
        ("TRY_CAST(127.6 AS TINYINT), 1::INT", [None, 1]),
        ("-TRY_CAST(300 AS TINYINT), 1::INT", [None, 1]),
        ("TRY_CAST('x' AS DATE), '2024-02-01'", [None, date(2024, 2, 1)]),
        (
            "TRY_CAST('x' AS TIMESTAMP(3)), 5::TIMESTAMP(6)",
            [None, datetime(1970, 1, 1, 0, 0, 0, 5)],
        ),
    ],
)
def test_try_cast_in_array_literal_with_other_types(
    elements: str, expected: list[Any]
) -> None:
    assert pl.sql(f"SELECT ARRAY[{elements}] AS r", eager=True).rows() == [(expected,)]


@pytest.mark.parametrize("value", ["'0'", "'x'"])
def test_try_cast_in_array_literal_type_errors_ignore_value(value: str) -> None:
    query = f"SELECT ARRAY[TRY_CAST({value} AS DECIMAL(38, 37)), %s] AS r"
    with pytest.raises(SQLInterfaceError, match="expected consistent dtypes"):
        pl.sql(query % "'10'::INT", eager=True)
    with pytest.raises(SQLInterfaceError, match="don't fit their common type"):
        pl.sql(query % "10::INT", eager=True)


@pytest.mark.parametrize(
    "elements",
    [
        "ARRAY[10::INT], ARRAY[0::DECIMAL(38, 37)]",
        "NULL::DECIMAL(38, 37)[], ARRAY[10::INT]",
        "ARRAY[ARRAY[10::INT]], ARRAY[ARRAY[0::DECIMAL(38, 37)]]",
        "NULL::TIMESTAMP(9)[], ARRAY['1500-01-01'::TIMESTAMP(3)]",
    ],
)
def test_nested_array_literal_values_fit_common_type(elements: str) -> None:
    with pytest.raises(SQLInterfaceError, match="don't fit their common type"):
        pl.sql(f"SELECT ARRAY[{elements}]", eager=True)


@pytest.mark.parametrize(
    ("dtype", "fits", "too_large"),
    [
        ("STRUCT<x INT>[]", [{"x": 1}], [{"x": 9.7}]),
        ("STRUCT<y INT, x INT>[]", [{"y": 1, "x": 1}], [{"y": 1, "x": 9.7}]),
        ("STRUCT<x INT>[][]", [[{"x": 1}]], [[None, {"x": 9.7}]]),
    ],
)
def test_nested_array_literal_struct_values_fit_common_type(
    dtype: str, fits: list[Any], too_large: list[Any]
) -> None:
    decimal = dtype.replace("x INT", "x DECIMAL(38, 37)")
    query = f"SELECT ARRAY[CAST(? AS {decimal}), CAST(? AS {dtype})] AS a"
    with pytest.raises(SQLInterfaceError, match="don't fit their common type"):
        pl.sql(query, params=[fits, too_large], eager=True)


def test_struct_literal_field_converts_to_common_type() -> None:
    res = pl.sql("VALUES ({'x': ARRAY[1]}), ({'x': 'hi'})", eager=True)
    assert res.rows() == [({"x": "[1]"},), ({"x": "hi"},)]


def test_nested_array_literal_struct_with_added_field() -> None:
    params = [[{"a": 1}, None], [{"b": 2.5, "a": None}, {"b": None, "a": 1.5}]]
    res = pl.sql("SELECT ARRAY[?, ?] AS a", params=params, eager=True)
    assert res.item().to_list() == [
        [{"b": None, "a": 1.0}, None],
        [{"b": 2.5, "a": None}, {"b": None, "a": 1.5}],
    ]


@pytest.mark.parametrize(
    "query",
    [
        "VALUES (MAP {'a': 10::INT}), (MAP {'a': 0::DECIMAL(38, 37)})",
        "SELECT MAP {'a': ARRAY[10::INT], 'b': ARRAY[0::DECIMAL(38, 37)]}",
    ],
)
def test_map_literal_values_fit_common_type(query: str) -> None:
    with pytest.raises(SQLInterfaceError, match="don't fit their common type"):
        pl.sql(query, eager=True)


def test_try_cast_in_list_compares_like_cast() -> None:
    df = pl.DataFrame({"x": [2**53 + 1]})
    for cast in ["CAST", "TRY_CAST"]:
        query = f"SELECT x IN ({cast}(2 AS DOUBLE), {2**53}::BIGINT) FROM self"
        assert df.sql(query).item() is False


def test_try_cast_in_array_literal_keeps_nested_values() -> None:
    query = "SELECT ARRAY[TRY_CAST(? AS TINYINT[])] AS r"
    assert pl.sql(
        query, params=[[D("1.7"), D("9.6")]], eager=True
    ).item().to_list() == [[2, 10]]
    assert pl.sql(
        query, params=[[D("1.7"), D("127.6")]], eager=True
    ).item().to_list() == [[2, None]]


def test_cast_map_values_round() -> None:
    query = """
      WITH t AS (SELECT MAP {'a': 2.5, 'b': 127.6} AS m)
      SELECT TRY_CAST(m AS MAP(VARCHAR, TINYINT)) AS m FROM t
    """
    assert pl.sql(query, eager=True).item() == {"a": 3, "b": None}

    query = """
      WITH t AS (SELECT MAP {1.24: 1, 1.25: 2} AS m)
      SELECT m::MAP(DECIMAL(4, 1), INT) AS m FROM t
    """
    assert pl.sql(query, eager=True).item() == {D("1.2"): 1, D("1.3"): 2}


def test_cast_map_checks_values_of_equal_rounded_keys() -> None:
    query = "WITH t AS (SELECT MAP {1.21: 200, 1.22: 2} AS m) SELECT %s AS m FROM t"
    with pytest.raises(InvalidOperationError, match="200"):
        pl.sql(query % "m::MAP(DECIMAL(4, 1), TINYINT)", eager=True)

    for cast in [
        "TRY_CAST(m AS MAP(DECIMAL(4, 1), TINYINT))",
        "m::MAP(DECIMAL(4, 1), INT)",
    ]:
        assert pl.sql(query % cast, eager=True).item() == {D("1.2"): 2}


def test_cast_rounded_literal_is_folded() -> None:
    a = pl.DataFrame({"i": [1, 2]})
    b = pl.DataFrame({"k": [3, 4]})
    for literal in ["1.6::INT", "1.6::DOUBLE::INT"]:
        query = f"SELECT * FROM a JOIN b ON a.i + {literal} < b.k"
        lf = pl.SQLContext(a=a, b=b).execute(query)
        assert "CROSS" not in lf.explain()
        assert lf.collect().rows() == [(1, 4)]

    for literal in ["128.0::TINYINT", "128::DOUBLE::TINYINT", "10e0::DECIMAL(3, 2)"]:
        query = f"SELECT COUNT(*) FROM a WHERE i > 10 AND i < {literal}"
        with pytest.raises(InvalidOperationError):
            pl.SQLContext(a=a).execute(query).collect(engine="streaming")


def test_try_cast_in_array_literal_unsupported_cast_raises() -> None:
    with pytest.raises(InvalidOperationError, match="not supported"):
        pl.sql("SELECT ARRAY[TRY_CAST(X'31' AS INT)]", eager=True)


def test_cast_meta_without_schema() -> None:
    assert pl.sql_expr("x::INT").meta.is_length_preserving()


def test_cast_of_correlated_count_31356() -> None:
    # An empty group still counts 0 under casts.
    ctx = pl.SQLContext(
        a=pl.DataFrame({"k": [1, 2]}), b=pl.DataFrame({"k": [1, 1]}), eager=True
    )
    res = ctx.execute(
        """
        SELECT k, (SELECT CAST(COUNT(*) AS INTEGER)::bigint FROM b WHERE b.k = a.k) AS n
        FROM a ORDER BY k
        """
    )
    assert res.rows() == [(1, 2), (2, 0)]
