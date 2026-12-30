from __future__ import annotations

import io
import pickle
from typing import TYPE_CHECKING

import pytest
from hypothesis import example, given

import polars as pl
from polars.exceptions import ComputeError
from polars.testing import assert_frame_equal
from polars.testing.parametric import dataframes

if TYPE_CHECKING:
    from pathlib import Path

    from polars._typing import SerializationFormat
    from tests.conftest import PlMonkeyPatch


@pytest.mark.slow
@given(
    lf=dataframes(
        lazy=True,
        excluded_dtypes=[pl.Struct],
    )
)
@example(lf=pl.LazyFrame({"foo": ["a", "b", "a"]}, schema={"foo": pl.Enum(["b", "a"])}))
def test_lf_serde_roundtrip_binary(lf: pl.LazyFrame) -> None:
    serialized = lf.serialize(format="binary")
    result = pl.LazyFrame.deserialize(io.BytesIO(serialized), format="binary")
    assert_frame_equal(result, lf, categorical_as_str=True)


@pytest.mark.slow
@given(
    lf=dataframes(
        lazy=True,
        excluded_dtypes=[
            pl.Float32,  # Bug, see: https://github.com/pola-rs/polars/issues/17211
            pl.Float64,  # Bug, see: https://github.com/pola-rs/polars/issues/17211
            pl.Struct,  # Outer nullability not supported
        ],
    )
)
@pytest.mark.filterwarnings("ignore")
def test_lf_serde_roundtrip_json(lf: pl.LazyFrame) -> None:
    serialized = lf.serialize(format="json")
    result = pl.LazyFrame.deserialize(io.StringIO(serialized), format="json")
    assert_frame_equal(result, lf, categorical_as_str=True)


@pytest.mark.filterwarnings("ignore")
def test_lf_deserialize_struct_duplicate_field_names() -> None:
    lf = pl.LazyFrame({"x": [1]}).cast({"x": pl.Struct({"a": pl.Int64, "b": pl.Int64})})
    serialized = lf.serialize(format="json").replace('"b"', '"a"')
    with pytest.raises(ComputeError, match="multiple fields with name 'a'"):
        pl.LazyFrame.deserialize(io.StringIO(serialized), format="json")


@pytest.mark.filterwarnings("ignore")
def test_lf_deserialize_schema_duplicate_column_names() -> None:
    lf = pl.LazyFrame({"a": [1], "b": ["x"]})
    serialized = lf.serialize(format="json").replace('"b":"String"', '"a":"String"')
    with pytest.raises(ComputeError, match="duplicate name 'a' in schema"):
        pl.LazyFrame.deserialize(io.StringIO(serialized), format="json")


@pytest.fixture
def lf() -> pl.LazyFrame:
    """Sample LazyFrame for testing serialization/deserialization."""
    return pl.LazyFrame({"a": [1, 2, 3], "b": ["a", "b", "c"]}).select("a").sum()


@pytest.mark.filterwarnings("ignore")
def test_lf_serde_json_stringio(lf: pl.LazyFrame) -> None:
    serialized = lf.serialize(format="json")
    assert isinstance(serialized, str)
    result = pl.LazyFrame.deserialize(io.StringIO(serialized), format="json")
    assert_frame_equal(result, lf)


def test_lf_serde(lf: pl.LazyFrame) -> None:
    serialized = lf.serialize()
    assert isinstance(serialized, bytes)
    result = pl.LazyFrame.deserialize(io.BytesIO(serialized))
    assert_frame_equal(result, lf)


@pytest.mark.parametrize(
    ("format", "buf"),
    [
        ("binary", io.BytesIO()),
        ("json", io.StringIO()),
        ("json", io.BytesIO()),
    ],
)
@pytest.mark.filterwarnings("ignore")
def test_lf_serde_to_from_buffer(
    lf: pl.LazyFrame, format: SerializationFormat, buf: io.IOBase
) -> None:
    lf.serialize(buf, format=format)
    buf.seek(0)
    result = pl.LazyFrame.deserialize(buf, format=format)
    assert_frame_equal(lf, result)


@pytest.mark.write_disk
def test_lf_serde_to_from_file(lf: pl.LazyFrame, tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)

    file_path = tmp_path / "small.bin"
    lf.serialize(file_path)
    result = pl.LazyFrame.deserialize(file_path)

    assert_frame_equal(lf, result)


def test_lf_deserialize_validation() -> None:
    f = io.BytesIO(b"hello world!")
    with pytest.raises(ComputeError, match="expected value at line 1 column 1"):
        pl.LazyFrame.deserialize(f, format="json")


@pytest.mark.write_disk
def test_lf_serde_scan(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)
    path = tmp_path / "dataset.parquet"

    df = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    df.write_parquet(path)
    lf = pl.scan_parquet(path)

    ser = lf.serialize()
    result = pl.LazyFrame.deserialize(io.BytesIO(ser))
    assert_frame_equal(result, lf)
    assert_frame_equal(result.collect(), df)


def test_lf_serde_scan_bytes() -> None:
    expected = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    buffer = io.BytesIO()
    expected.write_parquet(buffer)

    lf = pl.scan_parquet(buffer.getvalue())

    serialized = lf.serialize()
    result = pl.LazyFrame.deserialize(io.BytesIO(serialized))
    assert_frame_equal(result.collect(), expected)

    result = pickle.loads(pickle.dumps(lf))
    assert_frame_equal(result.collect(), expected)


@pytest.mark.filterwarnings("ignore::polars.exceptions.PolarsInefficientMapWarning")
def test_lf_serde_version_specific_lambda() -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3]}).select(
        pl.col("a").map_elements(lambda x: x + 1, return_dtype=pl.Int64)
    )
    ser = lf.serialize()

    result = pl.LazyFrame.deserialize(io.BytesIO(ser))
    expected = pl.LazyFrame({"a": [2, 3, 4]})
    assert_frame_equal(result, expected)


def custom_function(x: pl.Series) -> pl.Series:
    return x + 1


@pytest.mark.may_fail_cloud  # reason: cloud does not have access to this scope
@pytest.mark.filterwarnings("ignore::polars.exceptions.PolarsInefficientMapWarning")
def test_lf_serde_version_specific_named_function() -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3]}).select(
        pl.col("a").map_batches(custom_function, return_dtype=pl.Int64)
    )
    ser = lf.serialize()

    result = pl.LazyFrame.deserialize(io.BytesIO(ser))
    expected = pl.LazyFrame({"a": [2, 3, 4]})
    assert_frame_equal(result, expected)


@pytest.mark.filterwarnings("ignore::polars.exceptions.PolarsInefficientMapWarning")
def test_lf_serde_map_batches_on_lazyframe() -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3]}).map_batches(lambda x: x + 1)
    ser = lf.serialize()

    result = pl.LazyFrame.deserialize(io.BytesIO(ser))
    expected = pl.LazyFrame({"a": [2, 3, 4]})
    assert_frame_equal(result, expected)


@pytest.mark.parametrize("max_byte_slice_len", [1, 2, 3, 100, 4294967295])
def test_lf_serde_chunked_bytes(
    plmonkeypatch: PlMonkeyPatch, max_byte_slice_len: int
) -> None:
    plmonkeypatch.setenv(
        "POLARS_SERIALIZE_LAZYFRAME_MAX_BYTE_SLICE_LEN", str(max_byte_slice_len)
    )
    lf = pl.LazyFrame({"a": range(5000)})

    b = lf.serialize()

    assert_frame_equal(pl.LazyFrame.deserialize(io.BytesIO(b)).collect(), lf.collect())


def test_lf_serde_dataframe_as_byte_string_25707() -> None:
    # All bytes are 0xFF, these take 2 bytes each if serialized as integers.
    df = pl.DataFrame({"a": [-1] * 10_000})

    assert len(df.lazy().serialize()) < 1.1 * len(df.serialize())


def test_lf_serialize_partial_writes(plmonkeypatch: PlMonkeyPatch) -> None:
    # Single chunk, the size of the writes must be bounded independently.
    plmonkeypatch.setenv(
        "POLARS_SERIALIZE_LAZYFRAME_MAX_BYTE_SLICE_LEN", str(4294967295)
    )

    class PartialWriter(io.RawIOBase):
        def __init__(self) -> None:
            self.data = bytearray()
            self.requested = 0

        def writable(self) -> bool:
            return True

        def write(self, b: bytes) -> int:  # type: ignore[override]
            self.requested += len(b)
            accepted = b[: 64 * 1024]
            self.data += accepted
            return len(accepted)

    lf = pl.LazyFrame({"a": range(500_000)})
    f = PartialWriter()
    lf.serialize(f)

    assert bytes(f.data) == lf.serialize()
    # Retries must not copy the entire remaining buffer every time.
    assert f.requested < 5 * len(f.data)


def test_lf_deserialize_short_reads() -> None:
    class ShortReader(io.RawIOBase):
        def __init__(self, data: bytes) -> None:
            self.inner = io.BytesIO(data)
            self.requested = 0

        def readable(self) -> bool:
            return True

        def read(self, size: int = -1) -> bytes:
            self.requested += size
            return self.inner.read(min(size, 64 * 1024))

    lf = pl.LazyFrame({"a": range(500_000)})
    b = lf.serialize()
    f = ShortReader(b)

    assert_frame_equal(pl.LazyFrame.deserialize(f).collect(), lf.collect())
    # Retries must not request the entire remaining frame every time.
    assert f.requested < 5 * len(b)


@pytest.mark.parametrize("rows", [1, 10_000])
def test_lf_serialize_rejected_write(rows: int) -> None:
    class RejectingWriter(io.RawIOBase):
        calls = 0

        def writable(self) -> bool:
            return True

        def write(self, b: bytes) -> int:  # type: ignore[override]
            self.calls += 1
            if self.calls == 1:
                msg = "disk full"
                raise OSError(msg)
            return len(b)

    # Small plans write on the final drain. Large plans write during serialization.
    lf = pl.LazyFrame({"a": [-1] * rows})
    size = len(lf.serialize())
    if rows == 1:
        assert size < 8 * 1024
    else:
        assert size > 8 * 1024

    writer = RejectingWriter()
    match = "disk full" if rows == 1 else "serialization failed"
    with pytest.raises(ComputeError, match=match):
        lf.serialize(writer)
    assert writer.calls == 1


def test_lf_collect_schema_does_not_change_serialize_25719() -> None:
    df = pl.DataFrame({"x": [1, 2, 3]})

    lf = df.lazy()
    lf.collect_schema()

    assert lf.serialize() == df.lazy().serialize()
    lf_sum = lf.sum()
    lf_sum.collect_schema()
    assert lf_sum.serialize() == df.lazy().sum().serialize()

    q = pl.concat([lf_sum, lf_sum])

    assert_frame_equal(
        pl.LazyFrame.deserialize(q.serialize()).collect(),
        pl.DataFrame({"x": [6, 6]}),
    )
