from __future__ import annotations

import gzip
import io
import json
import math
import re
import zlib
from collections import OrderedDict
from datetime import UTC, datetime
from decimal import Decimal as D
from io import BytesIO
from typing import TYPE_CHECKING, Any

import zstandard
from hypothesis import given

from polars.datatypes.group import FLOAT_DTYPES

if TYPE_CHECKING:
    from pathlib import Path
    from typing import IO

    from polars._typing import TimeUnit
    from tests.conftest import PlMonkeyPatch

import orjson
import pyarrow as pa
import pytest

import polars as pl
from polars.exceptions import ComputeError, InvalidOperationError
from polars.testing import assert_frame_equal, assert_series_equal
from polars.testing.parametric import dataframes


@pytest.mark.may_fail_cloud  # reason: object
def test_write_json_example() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": ["a", "b", None]})
    out = df.write_json()
    assert out == '[{"a":1,"b":"a"},{"a":2,"b":"b"},{"a":3,"b":null}]'

    # Test round trip
    f = io.BytesIO()
    f.write(out.encode())
    f.seek(0)
    result = pl.read_json(f)
    assert_frame_equal(result, df)


@pytest.mark.slow
@pytest.mark.may_fail_cloud  # reason: object
@given(
    df=dataframes(
        min_size=1,
        allow_infinity=False,
        allow_nan=False,
        excluded_dtypes=[
            pl.Binary,
            pl.Categorical,
            pl.Date,
            pl.Datetime,
            pl.Decimal,
            pl.Duration,  # See #20198
            pl.Enum,
            pl.Extension,
            pl.Int128,
            pl.Struct,
            pl.Time,
            pl.UInt128,
        ],
    )
)
def test_write_json_roundtrip(df: pl.DataFrame) -> None:
    f = io.BytesIO()
    f.write(df.write_json().encode())
    f.seek(0)
    result = pl.read_json(f, schema=df.schema)
    assert_frame_equal(result, df)


@pytest.mark.slow
@given(
    df=dataframes(
        min_size=1,
        allowed_dtypes=FLOAT_DTYPES,
    )
)
def test_write_json_floats(df: pl.DataFrame) -> None:
    f = io.BytesIO()
    f.write(df.write_json().encode())
    f.seek(0)
    result = pl.read_json(f, schema=df.schema)

    df = df.select(
        pl.all()
        .replace(math.inf, None)
        .replace(-math.inf, None)
        .replace(math.nan, None)
    )
    assert_frame_equal(result, df)


def test_write_json_categoricals() -> None:
    data = {"column": ["test1", "test2", "test3", "test4"]}
    df = pl.DataFrame(data).with_columns(pl.col("column").cast(pl.Categorical))
    expected = (
        '[{"column":"test1"},{"column":"test2"},{"column":"test3"},{"column":"test4"}]'
    )
    assert df.write_json() == expected


def test_write_json_sliced_list_of_categoricals() -> None:
    s = pl.Series("l", [["a", "b"], ["c"], ["d", "e"]], dtype=pl.List(pl.Categorical))
    assert s[1:].to_frame().write_ndjson() == '{"l":["c"]}\n{"l":["d","e"]}\n'


def test_write_json_duration() -> None:
    df = pl.DataFrame(
        {
            "a": pl.Series(
                [91762939, 91762890, 6020836], dtype=pl.Duration(time_unit="ms")
            )
        }
    )

    # we don't guarantee a format, just round-circling
    value = df.write_json()
    expected = '[{"a":"PT91762.939S"},{"a":"PT91762.89S"},{"a":"PT6020.836S"}]'
    assert value == expected


def test_write_json_time() -> None:
    ns = 1_000_000_000
    df = pl.DataFrame(
        {
            "a": pl.Series(
                [7291 * ns + 54321, 54321 * ns + 12345, 86399 * ns],
                dtype=pl.Time,
            ),
        }
    )

    value = df.write_json()
    expected = (
        '[{"a":"02:01:31.000054321"},{"a":"15:05:21.000012345"},{"a":"23:59:59"}]'
    )
    assert value == expected


def test_write_json_list_of_arrays() -> None:
    df = pl.DataFrame(
        {
            "a": pl.Series(
                [[(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)], [(7.0, 8.0, 9.0)]],
                dtype=pl.List(pl.Array(pl.Float32, 3)),
            ),
        }
    )

    value = df.write_json()
    expected = '[{"a":[[1.0,2.0,3.0],[4.0,5.0,6.0]]},{"a":[[7.0,8.0,9.0]]}]'
    assert value == expected


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([None, [0, 1]], '[{"a":null},{"a":[0,1]}]'),
        ([[0, 1], None, [3, 3]], '[{"a":[0,1]},{"a":null},{"a":[3,3]}]'),
        (
            [[0, 1], None, None, [7, 7]],
            '[{"a":[0,1]},{"a":null},{"a":null},{"a":[7,7]}]',
        ),
        ([None, None], '[{"a":null},{"a":null}]'),
    ],
)
def test_write_json_array_with_nulls(
    values: list[list[int] | None], expected: str
) -> None:
    df = pl.DataFrame({"a": values}, schema={"a": pl.Array(pl.Int8, 2)})
    assert df.write_json() == expected


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([None, [0, 1]], '{"a":null}\n{"a":[0,1]}\n'),
        ([[0, 1], None, [3, 3]], '{"a":[0,1]}\n{"a":null}\n{"a":[3,3]}\n'),
        ([None, None], '{"a":null}\n{"a":null}\n'),
    ],
)
def test_write_ndjson_array_with_nulls(
    values: list[list[int] | None], expected: str
) -> None:
    df = pl.DataFrame({"a": values}, schema={"a": pl.Array(pl.Int8, 2)})
    assert df.write_ndjson() == expected


def test_write_json_decimal() -> None:
    df = pl.DataFrame({"a": pl.Series([D("1.00"), D("2.00"), None])})

    # we don't guarantee a format, just round-circling
    value = df.write_json()
    assert value == """[{"a":"1.00"},{"a":"2.00"},{"a":null}]"""


def test_json_infer_schema_length_11148() -> None:
    response = [{"col1": 1}] * 2 + [{"col1": 1, "col2": 2}] * 1
    with pytest.raises(
        pl.exceptions.ComputeError, match="extra field in struct data: col2"
    ):
        pl.read_json(json.dumps(response).encode(), infer_schema_length=2)

    response = [{"col1": 1}] * 2 + [{"col1": 1, "col2": 2}] * 1
    result = pl.read_json(json.dumps(response).encode(), infer_schema_length=3)
    assert set(result.columns) == {"col1", "col2"}


def test_to_from_buffer_arraywise_schema() -> None:
    buf = io.StringIO(
        """
    [
        {"a": 5, "b": "foo", "c": null},
        {"a": 11.4, "b": null, "c": true, "d": 8},
        {"a": -25.8, "b": "bar", "c": false}
    ]"""
    )

    read_df = pl.read_json(buf, schema={"b": pl.String, "e": pl.Int16})

    assert_frame_equal(
        read_df,
        pl.DataFrame(
            {
                "b": pl.Series(["foo", None, "bar"], dtype=pl.String),
                "e": pl.Series([None, None, None], dtype=pl.Int16),
            }
        ),
    )


def test_to_from_buffer_arraywise_schema_override() -> None:
    buf = io.StringIO(
        """
    [
        {"a": 5, "b": "foo", "c": null},
        {"a": 11.4, "b": null, "c": true, "d": 8},
        {"a": -25.8, "b": "bar", "c": false}
    ]"""
    )

    read_df = pl.read_json(buf, schema_overrides={"c": pl.Int64, "d": pl.Float64})

    assert_frame_equal(
        read_df,
        pl.DataFrame(
            {
                "a": pl.Series([5, 11.4, -25.8], dtype=pl.Float64),
                "b": pl.Series(["foo", None, "bar"], dtype=pl.String),
                "c": pl.Series([None, 1, 0], dtype=pl.Int64),
                "d": pl.Series([None, 8, None], dtype=pl.Float64),
            }
        ),
        check_column_order=False,
    )


def test_write_ndjson() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": ["a", "b", None]})
    out = df.write_ndjson()
    assert out == '{"a":1,"b":"a"}\n{"a":2,"b":"b"}\n{"a":3,"b":null}\n'

    # Test round trip
    f = io.BytesIO()
    f.write(out.encode())
    f.seek(0)
    result = pl.read_ndjson(f)
    assert_frame_equal(result, df)


def test_write_ndjson_with_trailing_newline() -> None:
    input = """{"Column1":"Value1"}\n"""
    df = pl.read_ndjson(io.StringIO(input))

    expected = pl.DataFrame({"Column1": ["Value1"]})
    assert_frame_equal(df, expected)


def test_read_ndjson_empty_array() -> None:
    assert pl.read_ndjson(io.StringIO("""{"foo": {"bar": []}}""")).to_dict(
        as_series=False
    ) == {"foo": [{"bar": []}]}


def test_ndjson_nested_null() -> None:
    json_payload = """{"foo":{"bar":[{}]}}"""
    df = pl.read_ndjson(io.StringIO(json_payload))

    # 'bar' represents an empty list of structs; check the schema is correct (eg: picks
    # up that it IS a list of structs), but confirm that list is empty (ref: #11301)
    # We don't support empty structs yet. So Null is closest.
    assert df.schema == {"foo": pl.Struct([pl.Field("bar", pl.List(pl.Struct({})))])}
    assert df.to_dict(as_series=False) == {"foo": [{"bar": [{}]}]}


def test_ndjson_nested_string_int() -> None:
    ndjson = """{"Accumulables":[{"Value":32395888},{"Value":"539454"}]}"""
    assert pl.read_ndjson(io.StringIO(ndjson)).to_dict(as_series=False) == {
        "Accumulables": [[{"Value": "32395888"}, {"Value": "539454"}]]
    }


def test_json_supertype_infer() -> None:
    json_string = """[
{"c":[{"b": [], "a": "1"}]},
{"c":[{"b":[]}]},
{"c":[{"b":["1"], "a": "1"}]}]
"""
    python_infer = pl.from_records(json.loads(json_string))
    polars_infer = pl.read_json(io.StringIO(json_string))
    assert_frame_equal(python_infer, polars_infer)


@pytest.mark.may_fail_cloud  # reason: object
def test_ndjson_sliced_list_serialization() -> None:
    data = {"col1": [0, 2], "col2": [[3, 4, 5], [6, 7, 8]]}
    df = pl.DataFrame(data)
    f = io.BytesIO()
    sliced_df = df[1, :]
    sliced_df.write_ndjson(f)
    assert f.getvalue() == b'{"col1":2,"col2":[6,7,8]}\n'


def test_write_ndjson_sliced_list_of_structs_30178() -> None:
    df = pl.DataFrame(
        {"a": [[{"x": 1}, None], [None, {"x": 2}], [{"x": 3}]]},
        schema={"a": pl.List(pl.Struct({"x": pl.Int64}))},
    )
    assert df.tail(2).write_ndjson() == '{"a":[null,{"x":2}]}\n{"a":[{"x":3}]}\n'


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        (
            [[{"x": 1}, None], [None, {"x": 2}], [{"x": 3}], None, [{"x": 4}, None]],
            pl.List(pl.Struct({"x": pl.Int64})),
        ),
        (
            [[{"x": 1}, {"x": 2}], [{"x": 3}], [], [{"x": 4}, {"x": 5}]],
            pl.List(pl.Struct({"x": pl.Int64})),
        ),
        (
            [[[1, 2], None], [None, [3, 4]], [[5, 6]], None, [[7, 8], None]],
            pl.List(pl.Array(pl.Int64, 2)),
        ),
        (
            [
                [{"y": {"x": 1}}, None],
                [None, {"y": None}],
                [{"y": {"x": 3}}],
                [{"y": {"x": 4}}, None],
            ],
            pl.List(pl.Struct({"y": pl.Struct({"x": pl.Int64})})),
        ),
        (
            [
                [[{"x": 1}, None], None],
                [None, [None, {"x": 2}]],
                [[{"x": 3}, None]],
                [[{"x": 4}, {"x": 5}], None],
            ],
            pl.List(pl.Array(pl.Struct({"x": pl.Int64}), 2)),
        ),
        (
            [
                [{"a": [1, 2]}, None],
                [None, {"a": None}],
                [{"a": [3, 4]}],
                [{"a": [5, 6]}, None],
            ],
            pl.List(pl.Struct({"a": pl.Array(pl.Int64, 2)})),
        ),
        (
            [
                [{"l": [1]}, None],
                [None, {"l": [2, 3]}],
                [{"l": None}],
                [{"l": [4]}, None],
            ],
            pl.List(pl.Struct({"l": pl.List(pl.Int64)})),
        ),
        (
            [[[1, 2], None], [None, [3]], [[4], None, []], [[5, 6]], None],
            pl.List(pl.List(pl.Int64)),
        ),
        (
            [
                [[{"x": 1}, None]],
                [None, [None, {"x": 2}]],
                [[{"x": 3}]],
                [[{"x": 4}, None]],
            ],
            pl.List(pl.List(pl.Struct({"x": pl.Int64}))),
        ),
        (
            [[{"k": 1}, None], [None, {"k": 2, "l": None}], [{"m": 3}], [{"n": 4}]],
            pl.List(pl.Map(pl.String, pl.Int64)),
        ),
        (
            [{"l": [[1], None]}, None, {"l": [None, [2, 3]]}, {"l": [[4]]}],
            pl.Struct({"l": pl.List(pl.List(pl.Int64))}),
        ),
    ],
)
@pytest.mark.parametrize(("offset", "length"), [(1, None), (1, 1), (2, None)])
def test_write_json_sliced_nested_30178(
    values: list[Any], dtype: pl.DataType, offset: int, length: int | None
) -> None:
    df = pl.DataFrame({"a": values}, schema={"a": dtype}).slice(offset, length)
    rows = [json.dumps(row, separators=(",", ":")) for row in df.rows(named=True)]

    assert df.write_ndjson() == "".join(f"{row}\n" for row in rows)
    assert df.write_json() == f"[{','.join(rows)}]"
    assert df.select(pl.struct("a").struct.json_encode())["a"].to_list() == rows


@pytest.mark.parametrize("chunk_lens", [[0, 3, 3], [3, 0, 3], [3, 3, 0], [0, 0, 0]])
def test_write_json_empty_chunks_30309(chunk_lens: list[int]) -> None:
    df = pl.concat(
        [
            pl.DataFrame({"x": [1, 2, 3], "y": ["a", "b", "c"]}),
            pl.DataFrame({"x": [4, 5, 6], "y": ["d", "e", "f"]}),
            pl.DataFrame({"x": [7, 8, 9], "y": ["g", "h", "i"]}),
        ],
        rechunk=False,
    )
    # A boolean Series mask keeps the chunk layout, including empty chunks.
    mask = pl.Series([n > 0 for n in chunk_lens for _ in range(3)])
    out = df.filter(mask)
    for s in out.iter_columns():
        assert [len(c) for c in s.get_chunks()] == chunk_lens

    assert out.write_json() == out.rechunk().write_json()
    assert json.loads(out.write_json()) == out.to_dicts()


def test_write_ndjson_sliced_masked_nested_list() -> None:
    # Null rows that keep non-empty ranges of masked-out values, at both levels.
    inner = pa.LargeListArray.from_arrays(
        pa.array([0, 2, 4, 5, 8, 10, 10, 10], pa.int64()),
        pa.array(range(10), pa.int64()),
        mask=pa.array([False, True, False, False, False, True, False]),
    )
    outer = pa.LargeListArray.from_arrays(
        pa.array([0, 2, 3, 5, 7, 7], pa.int64()),
        inner,
        mask=pa.array([False, True, False, False, True]),
    )
    df = pl.from_arrow(pa.table({"a": outer}))
    assert isinstance(df, pl.DataFrame)

    for offset in range(df.height):
        for length in range(df.height - offset + 1):
            sliced = df.slice(offset, length)
            expected = "".join(
                f"{json.dumps(row, separators=(',', ':'))}\n"
                for row in sliced.rows(named=True)
            )
            assert sliced.write_ndjson() == expected


@pytest.mark.slow
def test_sink_ndjson_nested_multiple_morsels_30178(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    # Every morsel after the first is a slice, so its lists start at an offset.
    plmonkeypatch.setenv("POLARS_IDEAL_SINK_MORSEL_SIZE_ROWS", "100")
    n = 1000
    df = pl.DataFrame(
        {
            "s": [[None, {"x": i}] if i % 3 == 0 else [{"x": i}] for i in range(n)],
            "a": [[None, [i, i]] if i % 3 == 0 else [[i, i]] for i in range(n)],
        },
        schema={
            "s": pl.List(pl.Struct({"x": pl.Int64})),
            "a": pl.List(pl.Array(pl.Int64, 2)),
        },
    )
    expected = "".join(
        f"{json.dumps(row, separators=(',', ':'))}\n" for row in df.rows(named=True)
    )

    assert df.write_ndjson() == expected

    f = io.BytesIO()
    df.lazy().sink_ndjson(f)
    assert f.getvalue().decode() == expected


def test_json_deserialize_9687() -> None:
    response = {
        "volume": [0.0, 0.0, 0.0],
        "open": [1263.0, 1263.0, 1263.0],
        "close": [1263.0, 1263.0, 1263.0],
        "high": [1263.0, 1263.0, 1263.0],
        "low": [1263.0, 1263.0, 1263.0],
    }

    result = pl.read_json(json.dumps(response).encode())

    assert result.to_dict(as_series=False) == {k: [v] for k, v in response.items()}


def test_ndjson_ignore_errors() -> None:
    # this schema is inconsistent as "value" is string and object
    jsonl = r"""{"Type":"insert","Key":[1],"SeqNo":1,"Timestamp":1,"Fields":[{"Name":"added_id","Value":2},{"Name":"body","Value":{"a": 1}}]}
    {"Type":"insert","Key":[1],"SeqNo":1,"Timestamp":1,"Fields":[{"Name":"added_id","Value":2},{"Name":"body","Value":{"a": 1}}]}"""

    buf = io.BytesIO(jsonl.encode())

    # check if we can replace with nulls
    assert pl.read_ndjson(buf, ignore_errors=True).to_dict(as_series=False) == {
        "Type": ["insert", "insert"],
        "Key": [[1], [1]],
        "SeqNo": [1, 1],
        "Timestamp": [1, 1],
        "Fields": [
            [{"Name": "added_id", "Value": "2"}, {"Name": "body", "Value": '{"a": 1}'}],
            [{"Name": "added_id", "Value": "2"}, {"Name": "body", "Value": '{"a": 1}'}],
        ],
    }

    schema = {
        "Fields": pl.List(
            pl.Struct([pl.Field("Name", pl.String), pl.Field("Value", pl.Int64)])
        )
    }
    # schema argument only parses Fields
    assert pl.read_ndjson(buf, schema=schema, ignore_errors=True).to_dict(
        as_series=False
    ) == {
        "Fields": [
            [{"Name": "added_id", "Value": 2}, {"Name": "body", "Value": None}],
            [{"Name": "added_id", "Value": 2}, {"Name": "body", "Value": None}],
        ]
    }

    # schema_overrides argument does schema inference, but overrides Fields
    result = pl.read_ndjson(buf, schema_overrides=schema, ignore_errors=True)
    expected = {
        "Type": ["insert", "insert"],
        "Key": [[1], [1]],
        "SeqNo": [1, 1],
        "Timestamp": [1, 1],
        "Fields": [
            [{"Name": "added_id", "Value": 2}, {"Name": "body", "Value": None}],
            [{"Name": "added_id", "Value": 2}, {"Name": "body", "Value": None}],
        ],
    }
    assert result.to_dict(as_series=False) == expected


def test_json_null_infer() -> None:
    json = BytesIO(
        bytes(
            """
    [
      {
        "a": 1,
        "b": null
      }
    ]
    """,
            "UTF-8",
        )
    )

    assert pl.read_json(json).schema == OrderedDict({"a": pl.Int64, "b": pl.Null})


def test_ndjson_null_buffer() -> None:
    data = io.BytesIO(
        b"""\
    {"id": 1, "zero_column": 0, "empty_array_column": [], "empty_object_column": {}, "null_column": null}
    {"id": 2, "zero_column": 0, "empty_array_column": [], "empty_object_column": {}, "null_column": null}
    {"id": 3, "zero_column": 0, "empty_array_column": [], "empty_object_column": {}, "null_column": null}
    {"id": 4, "zero_column": 0, "empty_array_column": [], "empty_object_column": {}, "null_column": null}
    """
    )

    assert pl.read_ndjson(data).schema == OrderedDict(
        [
            ("id", pl.Int64),
            ("zero_column", pl.Int64),
            ("empty_array_column", pl.List(pl.Null)),
            ("empty_object_column", pl.Struct([])),
            ("null_column", pl.Null),
        ]
    )


def test_ndjson_null_inference_13183() -> None:
    assert pl.read_ndjson(
        b"""
    {"map": "a", "start_time": 0.795, "end_time": 1.495}
    {"map": "a", "start_time": 1.6239999999999999, "end_time": 2.0540000000000003}
    {"map": "c", "start_time": 2.184, "end_time": 2.645}
    {"map": "a", "start_time": null, "end_time": null}
    """.strip()
    ).to_dict(as_series=False) == {
        "map": ["a", "a", "c", "a"],
        "start_time": [0.795, 1.6239999999999999, 2.184, None],
        "end_time": [1.495, 2.0540000000000003, 2.645, None],
    }


def test_ndjson_expected_null_got_object_inference_22807() -> None:
    buf = io.StringIO()
    for _ in range(100):
        buf.write('{"a":[]}\n')
    buf.write('{"a":[{"b":[]}]}\n')

    buf.seek(0)

    assert pl.read_ndjson(buf, infer_schema_length=None).schema == (
        {"a": pl.List(pl.Struct([pl.Field("b", pl.List(pl.Null))]))}
    )


@pytest.mark.may_fail_cloud  # reason: object
@pytest.mark.write_disk
def test_json_wrong_input_handle_textio(tmp_path: Path) -> None:
    # This shouldn't be passed, but still we test if we can handle it gracefully
    df = pl.DataFrame(
        {
            "x": [1, 2, 3],
            "y": ["a", "b", "c"],
        }
    )
    file_path = tmp_path / "test.ndjson"
    df.write_ndjson(file_path)

    with file_path.open() as f:
        result = pl.read_ndjson(f)
        assert_frame_equal(result, df)


def test_json_normalize() -> None:
    data = [
        {"id": 1, "name": {"first": "Coleen", "last": "Volk"}},
        {"name": {"given": "Mark", "family": "Regner"}},
        {"id": 2, "name": "Faye Raker"},
    ]

    assert pl.json_normalize([], schema=pl.Schema({"test": pl.Int32})).to_dict(
        as_series=False
    ) == {
        "test": [],
    }

    assert pl.json_normalize(data, max_level=0).to_dict(as_series=False) == {
        "id": [1, None, 2],
        "name": [
            '{"first": "Coleen", "last": "Volk"}',
            '{"given": "Mark", "family": "Regner"}',
            "Faye Raker",
        ],
    }

    assert pl.json_normalize(data, max_level=1).to_dict(as_series=False) == {
        "id": [1, None, 2],
        "name.first": ["Coleen", None, None],
        "name.last": ["Volk", None, None],
        "name.given": [None, "Mark", None],
        "name.family": [None, "Regner", None],
        "name": [None, None, "Faye Raker"],
    }

    data = [
        {
            "id": 1,
            "name": "Cole Volk",
            "fitness": {"height": 130, "weight": 60},
        },
        {"name": "Mark Reg", "fitness": {"height": 130, "weight": 60}},
        {
            "id": 2,
            "name": "Faye Raker",
            "fitness": {"height": 130, "weight": 60},
        },
    ]
    assert pl.json_normalize(data, max_level=1, separator=":").to_dict(
        as_series=False,
    ) == {
        "id": [1, None, 2],
        "name": ["Cole Volk", "Mark Reg", "Faye Raker"],
        "fitness:height": [130, 130, 130],
        "fitness:weight": [60, 60, 60],
    }
    assert pl.json_normalize(data, max_level=0).to_dict(
        as_series=False,
    ) == {
        "id": [1, None, 2],
        "name": ["Cole Volk", "Mark Reg", "Faye Raker"],
        "fitness": [
            '{"height": 130, "weight": 60}',
            '{"height": 130, "weight": 60}',
            '{"height": 130, "weight": 60}',
        ],
    }
    assert pl.json_normalize(data, max_level=0, encoder=orjson.dumps).to_dict(
        as_series=False,
    ) == {
        "id": [1, None, 2],
        "name": ["Cole Volk", "Mark Reg", "Faye Raker"],
        "fitness": [
            b'{"height":130,"weight":60}',
            b'{"height":130,"weight":60}',
            b'{"height":130,"weight":60}',
        ],
    }


def test_empty_json() -> None:
    df = pl.read_json(io.StringIO("{}"))
    assert df.shape == (0, 0)
    assert isinstance(df, pl.DataFrame)

    df = pl.read_json(b'{"j":{}}')
    assert df.dtypes == [pl.Struct([])]
    assert df.shape == (1, 1)


def test_compressed_json() -> None:
    # shared setup
    json_obj = [
        {"id": 1, "name": "Alice", "trusted": True},
        {"id": 2, "name": "Bob", "trusted": True},
        {"id": 3, "name": "Carol", "trusted": False},
    ]
    expected = pl.DataFrame(json_obj, orient="row")
    json_bytes = json.dumps(json_obj).encode()

    # gzip
    compressed_bytes = gzip.compress(json_bytes)
    out = pl.read_json(compressed_bytes)
    assert_frame_equal(out, expected)

    # zlib
    compressed_bytes = zlib.compress(json_bytes)
    out = pl.read_json(compressed_bytes)
    assert_frame_equal(out, expected)

    # zstd
    compressed_bytes = zstandard.compress(json_bytes)
    out = pl.read_json(compressed_bytes)
    assert_frame_equal(out, expected)

    # no compression
    uncompressed = io.BytesIO(json_bytes)
    out = pl.read_json(uncompressed)
    assert_frame_equal(out, expected)


def test_empty_list_json() -> None:
    df = pl.read_json(io.StringIO("[]"))  #
    assert df.shape == (0, 0)
    assert isinstance(df, pl.DataFrame)

    df = pl.read_json(b"[]")
    assert df.shape == (0, 0)
    assert isinstance(df, pl.DataFrame)


def test_json_infer_3_dtypes() -> None:
    # would SO before
    df = pl.DataFrame({"a": ["{}", "1", "[1, 2]"]})

    with pytest.raises(pl.exceptions.ComputeError):
        df.select(pl.col("a").str.json_decode(pl.Int64))

    df = pl.DataFrame({"a": [None, "1", "[1, 2]"]})
    out = df.select(pl.col("a").str.json_decode(dtype=pl.List(pl.String)))
    assert out["a"].to_list() == [None, ["1"], ["1", "2"]]
    assert out.dtypes[0] == pl.List(pl.String)


# NOTE: This doesn't work for 0, but that is normal
@pytest.mark.parametrize("size", [1, 2, 13])
def test_zfs_json_roundtrip(size: int) -> None:
    a = pl.Series("a", [{}] * size, pl.Struct([])).to_frame()

    f = io.StringIO()
    a.write_json(f)

    f.seek(0)
    assert_frame_equal(a, pl.read_json(f))


def test_read_json_raise_on_data_type_mismatch() -> None:
    with pytest.raises(ComputeError):
        pl.read_json(
            b"""\
[
    {"a": null},
    {"a": 1}
]
""",
            infer_schema_length=1,
        )


def test_read_json_struct_schema() -> None:
    with pytest.raises(ComputeError, match="extra field in struct data: b"):
        pl.read_json(
            b"""\
[
    {"a": 1},
    {"a": 2, "b": 2}
]
""",
            infer_schema_length=1,
        )

    assert_frame_equal(
        pl.read_json(
            b"""\
[
    {"a": 1},
    {"a": 2, "b": 2}
]
""",
            infer_schema_length=2,
        ),
        pl.DataFrame({"a": [1, 2], "b": [None, 2]}),
    )

    # If the schema was explicitly given, then we ignore extra fields.
    # TODO: There should be a `columns=` parameter to this.
    assert_frame_equal(
        pl.read_json(
            b"""\
[
    {"a": 1},
    {"a": 2, "b": 2}
]
""",
            schema={"a": pl.Int64},
        ),
        pl.DataFrame({"a": [1, 2]}),
    )


def test_read_ndjson_inner_list_types_18244() -> None:
    assert pl.read_ndjson(
        io.StringIO("""{"a":null,"b":null,"c":null}"""),
        schema={
            "a": pl.List(pl.String),
            "b": pl.List(pl.Int32),
            "c": pl.List(pl.Float64),
        },
    ).schema == (
        {"a": pl.List(pl.String), "b": pl.List(pl.Int32), "c": pl.List(pl.Float64)}
    )


def test_read_json_utf_8_sig_encoding() -> None:
    data = [{"a": [1, 2], "b": [1, 2]}]
    result = pl.read_json(json.dumps(data).encode("utf-8-sig"))
    expected = pl.DataFrame(data)
    assert_frame_equal(result, expected)


@pytest.mark.may_fail_cloud  # reason: object
def test_write_masked_out_list_22202() -> None:
    df = pl.DataFrame({"x": [1, 2], "y": [None, 3]})

    output_file = io.BytesIO()

    query = (
        df.group_by("x", maintain_order=True)
        .all()
        .select(pl.when(pl.col("y").list.sum() > 0).then("y"))
    )

    eager = query.write_ndjson().encode()

    query.lazy().sink_ndjson(output_file)
    lazy = output_file.getvalue()

    assert eager == lazy


def test_nested_datetime_ndjson() -> None:
    f = io.StringIO(
        """{"start_date":"2025-03-14T09:30:27Z","steps":[{"id":1,"start_date":"2025-03-14T09:30:27Z"},{"id":2,"start_date":"2025-03-14T09:31:27Z"}]}"""
    )

    schema = {
        "start_date": pl.Datetime,
        "steps": pl.List(pl.Struct({"id": pl.Int64, "start_date": pl.Datetime})),
    }

    assert pl.read_ndjson(f, schema=schema).to_dict(as_series=False) == {  # type: ignore[arg-type]
        "start_date": [datetime(2025, 3, 14, 9, 30, 27)],
        "steps": [
            [
                {"id": 1, "start_date": datetime(2025, 3, 14, 9, 30, 27)},
                {"id": 2, "start_date": datetime(2025, 3, 14, 9, 31, 27)},
            ]
        ],
    }


DATETIME_CASES_29262 = [
    ("2020-01-01T12:34:56", datetime(2020, 1, 1, 12, 34, 56)),
    ("2020-01-01T12:34", datetime(2020, 1, 1, 12, 34)),
    ("2020-01-01T12:34+05:00", datetime(2020, 1, 1, 7, 34)),
    ("2020-01-01T12:34+06:00", datetime(2020, 1, 1, 6, 34)),
    ("2020-01-01T12:34:56-01:00", datetime(2020, 1, 1, 13, 34, 56)),
    ("2020-01-01T01:00+05:00", datetime(2019, 12, 31, 20, 0)),
    ("2020-01-01T23:00-05:00", datetime(2020, 1, 2, 4, 0)),
    ("2020-01-01T12:34:56Z", datetime(2020, 1, 1, 12, 34, 56)),
    ("2020-01-01 12:34+05:00", datetime(2020, 1, 1, 7, 34)),
    ("2020-01-01t12:34:56.123456+05:00", datetime(2020, 1, 1, 7, 34, 56, 123456)),
    ("2020-01-01T12:34:56+05", datetime(2020, 1, 1, 7, 34, 56)),
    ("2020-01-01T12:34+05:00x", None),
    ("not a datetime", None),
    (None, None),
]


@pytest.mark.parametrize("time_zone", [None, "UTC", "Europe/Amsterdam"])
def test_read_json_datetime_offset_29262(time_zone: str | None) -> None:
    dtype = pl.Datetime("us", time_zone)
    data = json.dumps([{"a": s} for s, _ in DATETIME_CASES_29262])
    result = pl.read_json(io.StringIO(data), schema={"a": dtype})
    expected_values = [
        v if v is None or time_zone is None else v.replace(tzinfo=UTC)
        for _, v in DATETIME_CASES_29262
    ]
    expected = pl.DataFrame({"a": pl.Series(expected_values, dtype=dtype)})
    assert_frame_equal(result, expected)


def test_json_decode_datetime_offset_29262() -> None:
    s = pl.Series([json.dumps({"a": s}) for s, _ in DATETIME_CASES_29262])
    result = s.str.json_decode(pl.Struct({"a": pl.Datetime("us")}))
    expected = pl.Series(
        [{"a": v} for _, v in DATETIME_CASES_29262],
        dtype=pl.Struct({"a": pl.Datetime("us")}),
    )
    assert_series_equal(result, expected)


@pytest.mark.parametrize(
    ("time_unit", "expected_values"),
    [
        ("ms", [datetime(2020, 1, 1, 7, 34, 56, 123000), datetime(2300, 1, 1)]),
        ("us", [datetime(2020, 1, 1, 7, 34, 56, 123456), datetime(2300, 1, 1)]),
        ("ns", [datetime(2020, 1, 1, 7, 34, 56, 123456), None]),
    ],
)
def test_read_json_datetime_time_unit_29262(
    time_unit: TimeUnit, expected_values: list[datetime | None]
) -> None:
    dtype = pl.Datetime(time_unit)
    data = json.dumps(
        [{"a": "2020-01-01T12:34:56.123456+05:00"}, {"a": "2300-01-01T00:00"}]
    )
    result = pl.read_json(io.StringIO(data), schema={"a": dtype})
    expected = pl.DataFrame({"a": pl.Series(expected_values, dtype=dtype)})
    assert_frame_equal(result, expected)


def test_ndjson_22229() -> None:
    li = [
        '{ "campaign": {  "id": "123456" }, "metrics": { "conversions": 7}}',
        '{ "campaign": {  "id": "654321" }, "metrics": { "conversions": 3.5}}',
    ]

    assert pl.read_ndjson(io.StringIO("\n".join(li))).to_dict(as_series=False)


def test_json_encode_enum_23826() -> None:
    s = pl.Series("a", ["foo", "bar"], dtype=pl.Enum(["bar", "foo"]))
    assert_series_equal(
        s.to_frame().select(c=pl.struct("a").struct.json_encode()).to_series(),
        pl.Series("c", ['{"a":"foo"}', '{"a":"bar"}'], pl.String),
    )


def test_json_encode_categorical() -> None:
    s = pl.Series("a", ["foo", "bar"], dtype=pl.Categorical)
    assert_series_equal(
        s.to_frame().select(c=pl.struct("a").struct.json_encode()).to_series(),
        pl.Series("c", ['{"a":"foo"}', '{"a":"bar"}'], pl.String),
    )


@pytest.mark.parametrize(
    "ndjson_str", ["10", "null", "true", "false", "1.5", "[]", "[1, 2]"]
)
def test_ndjson_row_not_an_object_24267(ndjson_str: str) -> None:
    with pytest.raises(
        ComputeError, match="NDJSON line expected to contain JSON object: "
    ):
        pl.read_ndjson(
            io.StringIO(ndjson_str), ignore_errors=False, infer_schema_length=100
        )

    with pytest.raises(
        ComputeError, match="NDJSON line expected to contain JSON object: "
    ):
        pl.read_ndjson(
            io.StringIO('{"a": 10}\n' + ndjson_str),
            ignore_errors=False,
            infer_schema_length=1,
        )

    assert_frame_equal(
        pl.read_ndjson(
            io.StringIO('{"a": 10}\n' + ndjson_str),
            infer_schema_length=1,
            ignore_errors=True,
        ),
        pl.DataFrame({"a": [10, None]}),
    )


def test_ndjson_no_cast_int_to_float_19138() -> None:
    with pytest.raises(
        ComputeError, match=re.escape("cannot parse '2.7' (f64) as Int64")
    ):
        pl.read_ndjson(
            io.StringIO('{"a": 1}\n{"a": 2.7}\n'),
            infer_schema_length=1,
            ignore_errors=False,
        )

    assert_frame_equal(
        pl.read_ndjson(
            io.StringIO('{"a": 1}\n{"a": 2.7}\n'),
            infer_schema_length=1,
            ignore_errors=True,
        ),
        pl.DataFrame({"a": [1, None]}),
    )

    assert_frame_equal(
        pl.read_ndjson(
            io.StringIO('{"a": 2.7}\n{"a": 1}\n'),
            infer_schema_length=1,
            ignore_errors=False,
        ),
        pl.DataFrame({"a": [2.7, 1]}),
    )


def test_ndjson_large_u64_infer_25894() -> None:
    data = b"""{"id":14933243513335727983}"""
    df = pl.read_ndjson(data)
    assert_frame_equal(
        df,
        pl.DataFrame({"id": pl.Series("id", [14933243513335727983], dtype=pl.Int128)}),
    )


def test_read_ndjson_small_integers_16167() -> None:
    data = b'{"a": 1, "b": 300, "c": -1, "d": -300}\n{"a": 255, "b": 65535, "c": 127, "d": null}\n'
    schema = {"a": pl.UInt8, "b": pl.UInt16, "c": pl.Int8, "d": pl.Int16}
    df = pl.read_ndjson(io.BytesIO(data), schema=schema)
    expected = pl.DataFrame(
        {"a": [1, 255], "b": [300, 65535], "c": [-1, 127], "d": [-300, None]},
        schema=schema,
    )
    assert_frame_equal(df, expected)

    for dtype in schema.values():
        with pytest.raises(ComputeError, match="cannot parse '100000'"):
            pl.read_ndjson(io.BytesIO(b'{"a": 100000}\n'), schema={"a": dtype})

    with pytest.raises(ComputeError, match="cannot parse '-1'"):
        pl.read_ndjson(io.BytesIO(b'{"a": -1}\n'), schema={"a": pl.UInt8})


@pytest.mark.parametrize(
    ("row", "schema"),
    [
        ('{"s": {"b": 1, "b": 2}}', {"s": pl.Struct({"b": pl.Int64})}),
        (
            '{"s": {"b": {"c": 1}, "b": 2}}',
            {"s": pl.Struct({"b": pl.Struct({"c": pl.Int64})})},
        ),
        ('{"s": {"b": 1, "b": [2]}}', {"s": pl.Struct({"b": pl.Int64})}),
        ('{"a": 2.5, "a": 1}', {"a": pl.Float64}),
        ('{"a": "x", "a": 1}', {"a": pl.String}),
    ],
)
def test_json_repeated_key_infers_first_value(row: str, schema: Any) -> None:
    # Which value of a repeated key is read is unspecified (#29476).
    assert pl.read_json(io.StringIO(f"[{row}]")).schema == schema
    assert pl.scan_ndjson(io.BytesIO(f"{row}\n".encode())).collect_schema() == schema
    assert pl.Series([row]).str.json_decode().dtype == pl.Struct(schema)


def _ndjson_with_late_row(first: dict[str, Any], late: dict[str, Any]) -> bytes:
    # 100 rows fill the default inference window; the late row comes after it.
    return "".join(json.dumps(r) + "\n" for r in [first] * 100 + [late]).encode()


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize(
    ("first", "late", "path"),
    [
        ({"a": 1}, {"a": 2, "b": 3}, "b"),
        ({"a": 1}, {"a": 2, "b": None}, "b"),
        ({"a": 1}, {"b": 3}, "b"),
        ({"s": {"x": 1}}, {"s": {"x": 2, "y": 3}}, "s.y"),
        ({"l": [{"x": 1}]}, {"l": [{"x": 2, "y": 3}]}, "l[].y"),
        ({}, {"b": 1}, "b"),
    ],
)
def test_ndjson_late_key_raises_29330(
    first: dict[str, Any], late: dict[str, Any], path: str, engine: Any
) -> None:
    data = _ndjson_with_late_row(first, late)
    msg = f"extra field in NDJSON data: {path}, consider increasing infer_schema_length"
    with pytest.raises(ComputeError, match=re.escape(msg)):
        pl.scan_ndjson(io.BytesIO(data)).collect(engine=engine)
    with pytest.raises(ComputeError, match=re.escape(msg)):
        pl.read_ndjson(data)
    # Values that fail to parse can be ignored, unknown keys cannot.
    with pytest.raises(ComputeError, match=re.escape(msg)):
        pl.read_ndjson(data, ignore_errors=True)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_ndjson_late_key_ignored_29330(engine: Any) -> None:
    first = {"a": 1, "s": {"x": 1}}
    data = _ndjson_with_late_row(first, {"a": 2, "b": 3, "s": {"x": 2, "y": 3}})
    schema = pl.Schema({"a": pl.Int64(), "s": pl.Struct({"x": pl.Int64})})
    expected = pl.DataFrame(
        {"a": [1] * 100 + [2], "s": [{"x": 1}] * 100 + [{"x": 2}]}, schema=schema
    )

    lf = pl.scan_ndjson(io.BytesIO(data), schema=schema)
    assert_frame_equal(lf.collect(engine=engine), expected)
    lf = pl.scan_ndjson(io.BytesIO(data), extra_columns="ignore")
    assert_frame_equal(lf.collect(engine=engine), expected)

    lf = pl.scan_ndjson(io.BytesIO(data), schema=schema, extra_columns="raise")
    with pytest.raises(ComputeError, match="extra field in NDJSON data"):
        lf.collect(engine=engine)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_ndjson_late_key_projection_29330(engine: Any) -> None:
    # Only columns that are read whole are checked.
    first = {"a": 1, "s": {"x": 1, "y": 1}, "t": {"x": 1}}
    data = _ndjson_with_late_row(first, {"a": 2, "s": {"x": 2, "y": 2}, "b": 3})
    lf = pl.scan_ndjson(io.BytesIO(data))
    assert lf.select("a").collect(engine=engine)["a"].to_list() == [1] * 100 + [2]
    assert lf.select(pl.len()).collect(engine=engine).item() == 101
    pruned = lf.select(pl.col("s").struct.field("x")).collect(engine=engine)
    assert pruned["x"].to_list() == [1] * 100 + [2]
    with pytest.raises(ComputeError, match="extra field in NDJSON data: b"):
        lf.collect(engine=engine)

    data = _ndjson_with_late_row(first, {"a": 2, "s": {"x": 2, "y": 2}, "t": {"z": 3}})
    lf = pl.scan_ndjson(io.BytesIO(data))
    assert lf.select("a", "s").collect(engine=engine).height == 101
    with pytest.raises(
        ComputeError, match=re.escape("extra field in NDJSON data: t.z")
    ):
        lf.select("t").collect(engine=engine)


def test_ndjson_duplicate_known_key_is_not_extra_29330() -> None:
    data = (
        b'{"a": 1, "s": {"x": 1}}\n' * 100
        + b'{"a": 2, "a": 3, "s": {"x": 1, "x": 2}}\n'
    )
    assert pl.read_ndjson(data).height == 101


def test_ndjson_map_keys_are_not_extra_29330() -> None:
    m = pl.Map(pl.String, pl.Int64)
    data = _ndjson_with_late_row({"m": {"k": 1}}, {"m": {"other": 2}})
    assert pl.read_ndjson(data, schema_overrides={"m": m}).height == 101


@pytest.mark.parametrize(
    ("first", "late", "dtypes", "path"),
    [
        (
            {"s": {"x": 1}},
            {"s": {"x": 2, "y": 3}},
            {"s": pl.Struct({"x": pl.Int64})},
            "s.y",
        ),
        (
            {"l": [{"x": 1}]},
            {"l": [{"x": 2, "y": 3}]},
            {"l": pl.Array(pl.Struct({"x": pl.Int64}), 1)},
            "l[].y",
        ),
        (
            {"m": {"k": 1}},
            {"m": {"k": 2}, "b": 3},
            {"m": pl.Map(pl.String, pl.Int64)},
            "b",
        ),
        (
            {"s": {"m": {"k": 1}}},
            {"s": {"m": {"k": 2}, "y": 3}},
            {"s": pl.Struct({"m": pl.Map(pl.String, pl.Int64)})},
            "s.y",
        ),
        (
            {"m": {"k": {"x": 1}}},
            {"m": {"k": {"x": 2, "y": 3}}},
            {"m": pl.Map(pl.String, pl.Struct({"x": pl.Int64}))},
            "m[].value.y",
        ),
    ],
)
def test_ndjson_extra_field_in_overridden_dtype_29330(
    first: dict[str, Any], late: dict[str, Any], dtypes: dict[str, Any], path: str
) -> None:
    data = _ndjson_with_late_row(first, late)
    msg = re.escape(f"extra field in NDJSON data: {path},")
    with pytest.raises(ComputeError, match=msg):
        pl.read_ndjson(data, schema_overrides=dtypes)
    with pytest.raises(ComputeError, match=msg):
        pl.read_ndjson(data, schema=dtypes, extra_columns="raise")


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_ndjson_sliced_read_skips_check_29330(engine: Any) -> None:
    # A sliced read also parses the rows next to the slice, so it doesn't check.
    data = b'{"a": 0}\n{"a": 1, "b": 2}\n{"a": 2}\n'
    assert pl.read_ndjson(data, infer_schema_length=1, n_rows=1)["a"].to_list() == [0]
    lf = pl.scan_ndjson(io.BytesIO(data), infer_schema_length=1)
    assert lf.head(1).collect(engine=engine)["a"].to_list() == [0]
    assert lf.tail(1).collect(engine=engine)["a"].to_list() == [2]
    with pytest.raises(ComputeError, match="extra field in NDJSON data: b"):
        lf.collect(engine=engine)


@pytest.mark.write_disk
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_ndjson_late_key_in_later_file_29330(tmp_path: Path, engine: Any) -> None:
    (tmp_path / "1.ndjson").write_text('{"a": 1}\n')
    (tmp_path / "2.ndjson").write_text('{"a": 2, "b": 3}\n')
    lf = pl.scan_ndjson(tmp_path / "*.ndjson")
    with pytest.raises(ComputeError) as exc:
        lf.collect(engine=engine)
    assert "extra field in NDJSON data: b in file '" in str(exc.value)
    assert "2.ndjson'" in str(exc.value)


@pytest.mark.write_disk
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_ndjson_late_key_with_row_index_and_paths_29330(
    tmp_path: Path, engine: Any
) -> None:
    path = tmp_path / "data.ndjson"
    path.write_bytes(b'{"a": 1}\n{"a": 2, "b": 3}\n')
    for lf in [
        pl.scan_ndjson(path, infer_schema_length=1, row_index_name="i"),
        pl.scan_ndjson(path, infer_schema_length=1).with_row_index(),
        pl.scan_ndjson(path, infer_schema_length=1, include_file_paths="p"),
    ]:
        with pytest.raises(ComputeError, match="extra field in NDJSON data: b"):
            lf.collect(engine=engine)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_ndjson_late_key_empty_schema_29330(engine: Any) -> None:
    sources: list[IO[bytes]] = [io.BytesIO(b'{}\n{"b": 3}\n'), io.BytesIO(b"{}\n")]
    lf = pl.scan_ndjson(sources, infer_schema_length=1)
    for q in [lf, lf.select(pl.len())]:
        with pytest.raises(ComputeError, match="extra field in NDJSON data: b"):
            q.collect(engine=engine)


@pytest.mark.write_disk
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_ndjson_empty_schema_row_counts_follow_policy_29330(
    tmp_path: Path, engine: Any
) -> None:
    # Internal row-count reads use the scan's policy.
    p1, p2 = tmp_path / "1.ndjson", tmp_path / "2.ndjson"
    p1.write_text('{}\n{"b": 3}\n')
    p2.write_text("{}\n{}\n")
    for kwargs in [
        {"schema": {}},
        {"extra_columns": "ignore", "infer_schema_length": 1},
    ]:
        lf = pl.scan_ndjson([p1, p2], include_file_paths="p", n_rows=3, **kwargs)  # type: ignore[arg-type]
        out = lf.filter(pl.col("p").str.ends_with("2.ndjson")).collect(engine=engine)
        assert out.height == 1


JSON_STRUCT_EXTENSION = "testing.json_struct_extension"
pl.register_extension_type(JSON_STRUCT_EXTENSION, pl.Extension)


JSON_PATHS = ["read_json", "json_decode", "read_ndjson", "scan_ndjson"]


def _read_json_column(
    path: str, values: list[str], dtype: pl.DataType, *, ignore_errors: bool = False
) -> pl.Series:
    if path == "json_decode":
        return pl.Series("a", values).str.json_decode(dtype)
    lines = [f'{{"a":{v}}}' for v in values]
    if path == "read_json":
        doc = "[" + ",".join(lines) + "]"
        return pl.read_json(io.StringIO(doc), schema={"a": dtype})["a"]
    ndjson = "\n".join(lines) + "\n"
    if path == "read_ndjson":
        return pl.read_ndjson(
            io.StringIO(ndjson), schema={"a": dtype}, ignore_errors=ignore_errors
        )["a"]
    return pl.scan_ndjson(
        io.BytesIO(ndjson.encode()), schema={"a": dtype}, ignore_errors=ignore_errors
    ).collect()["a"]


@pytest.mark.parametrize("path", JSON_PATHS)
@pytest.mark.parametrize(
    ("dtype", "values", "expected"),
    [
        (
            pl.Array(pl.Int64, 2),
            ["[1,2]", "null", "[3,null]"],
            [[1, 2], None, [3, None]],
        ),
        (
            pl.List(pl.Array(pl.Int64, 2)),
            ["[[1,2],null,[3,4]]", "[]", "null"],
            [[[1, 2], None, [3, 4]], [], None],
        ),
        (
            pl.Struct({"x": pl.Array(pl.Int64, 2), "y": pl.String}),
            ['{"x":[1,2],"y":"a"}', '{"x":null,"y":"b"}', "null"],
            [{"x": [1, 2], "y": "a"}, {"x": None, "y": "b"}, None],
        ),
        (
            pl.Array(pl.Array(pl.Int64, 2), 2),
            ["[[1,2],[3,4]]", "[null,[5,6]]", "null"],
            [[[1, 2], [3, 4]], [None, [5, 6]], None],
        ),
        (
            pl.Array(pl.Enum(["x", "y"]), 2),
            ['["y","x"]', '[null,"x"]'],
            [["y", "x"], [None, "x"]],
        ),
    ],
)
def test_json_read_array(
    path: str, dtype: pl.DataType, values: list[str], expected: list[Any]
) -> None:
    assert_series_equal(
        _read_json_column(path, values, dtype),
        pl.Series("a", expected, dtype=dtype),
    )


ARRAY_WRONG_WIDTH = [
    (pl.Array(pl.Int64, 2), "[1]", None),
    (pl.Array(pl.Int64, 2), "[1,2,3]", None),
    (pl.Array(pl.Int64, 2), "[]", None),
    (pl.List(pl.Array(pl.Int64, 2)), "[[1,2],[3]]", [[1, 2], None]),
    (pl.Struct({"x": pl.Array(pl.Int64, 2)}), '{"x":[1]}', {"x": None}),
    (pl.Array(pl.Array(pl.Int64, 2), 2), "[[1,2],[3]]", [[1, 2], None]),
]


@pytest.mark.parametrize("path", JSON_PATHS)
@pytest.mark.parametrize(("dtype", "value", "ignored"), ARRAY_WRONG_WIDTH)
def test_json_read_array_wrong_width_raises(
    path: str, dtype: pl.DataType, value: str, ignored: Any
) -> None:
    with pytest.raises(ComputeError, match="not all elements have the specified width"):
        _read_json_column(path, ["null", value], dtype)


@pytest.mark.parametrize("path", ["read_ndjson", "scan_ndjson"])
@pytest.mark.parametrize(("dtype", "value", "ignored"), ARRAY_WRONG_WIDTH)
def test_ndjson_read_array_wrong_width_ignore_errors(
    path: str, dtype: pl.DataType, value: str, ignored: Any
) -> None:
    s = _read_json_column(path, ["null", value], dtype, ignore_errors=True)
    assert_series_equal(s, pl.Series("a", [None, ignored], dtype=dtype))


@pytest.mark.parametrize("path", ["read_json", "json_decode"])
def test_json_read_struct_extension(path: str) -> None:
    storage = pl.Struct({"x": pl.Int64, "y": pl.Array(pl.Int64, 2)})
    dtype = pl.Extension(name=JSON_STRUCT_EXTENSION, storage=storage)
    s = _read_json_column(
        path, ['{"x":1,"y":[2,3]}', '{"x":null,"y":null}', "null"], dtype
    )
    expected = pl.Series(
        "a", [{"x": 1, "y": [2, 3]}, {"x": None, "y": None}, None], dtype=storage
    ).ext.to(dtype)
    assert_series_equal(s, expected)


@pytest.mark.parametrize("path", ["read_json", "json_decode"])
def test_json_read_nested_extension_raises(path: str) -> None:
    dtype = pl.Extension(
        name=JSON_STRUCT_EXTENSION,
        storage=pl.Extension(name=JSON_STRUCT_EXTENSION, storage=pl.Int64),
    )
    with pytest.raises(InvalidOperationError, match="cannot be nested directly"):
        _read_json_column(path, ["1"], dtype)


def test_json_roundtrip_array_and_extension() -> None:
    ext = pl.Extension(
        name=JSON_STRUCT_EXTENSION, storage=pl.Struct({"x": pl.Array(pl.Int64, 2)})
    )
    df = pl.DataFrame(
        {
            "arr": [[1, 2], None, [None, 4]],
            "list": [[[1, 2]], [], None],
            "nested": [[[1, 2], [3, 4]], None, [None, [5, 6]]],
            "ext": [{"x": [1, 2]}, None, {"x": None}],
        },
        schema={
            "arr": pl.Array(pl.Int64, 2),
            "list": pl.List(pl.Array(pl.Int64, 2)),
            "nested": pl.Array(pl.Array(pl.Int64, 2), 2),
            "ext": pl.Struct({"x": pl.Array(pl.Int64, 2)}),
        },
    ).with_columns(pl.col("ext").ext.to(ext))

    assert_frame_equal(pl.read_json(io.StringIO(df.write_json()), schema=df.schema), df)
    decoded = (
        df.select(pl.struct(pl.all()).struct.json_encode())
        .to_series()
        .str.json_decode(pl.Struct(df.schema))
        .struct.unnest()
    )
    assert_frame_equal(decoded, df)


def test_json_readers_schema_as_pairs(tmp_path: Path) -> None:
    ndjson = '{"foo":1,"bar":6}\n{"foo":2,"bar":7}\n'
    json_data = '[{"foo":1,"bar":6},{"foo":2,"bar":7}]'
    schema_pairs = [("foo", pl.String), ("bar", pl.Int32)]
    schema_dict = {"foo": pl.String, "bar": pl.Int32}

    assert_frame_equal(
        pl.read_ndjson(io.StringIO(ndjson), schema=schema_pairs),
        pl.read_ndjson(io.StringIO(ndjson), schema=schema_dict),
    )
    assert_frame_equal(
        pl.read_json(io.StringIO(json_data), schema=schema_pairs),
        pl.read_json(io.StringIO(json_data), schema=schema_dict),
    )

    path = tmp_path / "data.ndjson"
    path.write_text(ndjson)
    assert_frame_equal(
        pl.scan_ndjson(path, schema=schema_pairs).collect(),
        pl.scan_ndjson(path, schema=schema_dict).collect(),
    )
    assert_frame_equal(
        pl.read_ndjson(io.StringIO(ndjson), schema_overrides=[("foo", pl.String)]),
        pl.read_ndjson(io.StringIO(ndjson), schema_overrides={"foo": pl.String}),
    )


def test_json_readers_schema_pairs_invalid() -> None:
    ndjson = '{"foo":1,"bar":6}\n'
    with pytest.raises(TypeError, match=r"\(name, dtype\) pairs"):
        pl.read_ndjson(io.StringIO(ndjson), schema=["foo", "bar"])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="duplicate column name"):
        pl.read_json(
            io.StringIO('[{"foo":1}]'),
            schema=[("foo", pl.Int64), ("foo", pl.Int64)],
        )
