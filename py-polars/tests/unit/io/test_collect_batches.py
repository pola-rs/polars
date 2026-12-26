from __future__ import annotations

import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

import polars as pl
from polars.exceptions import PanicException
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from polars._typing import EngineType


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_sink_batches(engine: EngineType) -> None:
    df = pl.DataFrame({"a": range(100)})
    frames: list[pl.DataFrame] = []

    df.lazy().sink_batches(lambda df: frames.append(df), engine=engine)  # type: ignore[call-overload]

    assert_frame_equal(pl.concat(frames), df)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_sink_batches_early_stop(engine: EngineType) -> None:
    df = pl.DataFrame({"a": range(1000)})
    stopped = False

    def cb(_: pl.DataFrame) -> bool | None:
        nonlocal stopped
        assert not stopped
        stopped = True
        return True

    df.lazy().sink_batches(cb, chunk_size=100, engine=engine)  # type: ignore[call-overload]
    assert stopped


def test_collect_batches() -> None:
    df = pl.DataFrame({"a": range(100)})
    frames = []

    for f in df.lazy().collect_batches():
        frames += [f]

    assert_frame_equal(pl.concat(frames), df)


def _panics_on_last_row(n_rows: int) -> pl.LazyFrame:
    def f(s: pl.Series) -> pl.Series:
        if s[-1] == n_rows - 1:
            # Raising this from Python panics in Rust.
            msg = "engine panic"
            raise PanicException(msg)
        return s

    return pl.LazyFrame({"a": range(n_rows)}).select(
        pl.col("a").map_batches(f, return_dtype=pl.Int64, is_elementwise=True)
    )


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("lazy", [True, False])
def test_collect_batches_raises_panic_31818(engine: EngineType, lazy: bool) -> None:
    lf = _panics_on_last_row(10_000)
    with pytest.raises(PanicException, match="engine panic"):
        for _ in lf.collect_batches(engine=engine, chunk_size=100, lazy=lazy):
            pass


def test_collect_batches_arrow_c_stream_raises_panic_31818() -> None:
    pa = pytest.importorskip("pyarrow")
    with pytest.raises(OSError, match="engine panic"):
        pa.table(_panics_on_last_row(10_000).collect_batches(chunk_size=100))


def test_chunk_size() -> None:
    df = pl.DataFrame({"a": range(113)})

    for f in df.lazy().collect_batches(chunk_size=17):
        expected = df.head(17)
        df = df.slice(17)

        assert_frame_equal(f, expected)

    df = pl.DataFrame({"a": range(10)})

    for f in df.lazy().collect_batches(chunk_size=10):
        assert not f.is_empty()

        expected = df.head(10)
        df = df.slice(10)

        assert_frame_equal(f, expected)


@pytest.mark.slow
def test_collect_batches_releases_gil_26031() -> None:
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            """\
import polars as pl
from polars.testing import assert_frame_equal

def reentrant_add(x: int):
    return next(
        pl.DataFrame({"": x})
        .lazy()
        .select(pl.first().map_elements(lambda x: x + 1, return_dtype=pl.UInt32))
        .collect_batches(engine="streaming")
    ).item()

assert_frame_equal(
    pl.concat(
        pl.LazyFrame({"a": range(10)})
        .with_columns(
            out=pl.col("a").map_elements(reentrant_add, return_dtype=pl.UInt32)
        )
        .collect_batches(engine="streaming")
    ),
    pl.DataFrame(
        [
            pl.Series("a", [0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=pl.Int64),
            pl.Series("out", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=pl.UInt32),
        ]
    ),
)

print("OK", end="")
""",
        ],
        timeout=5,
    )

    assert out == b"OK"


@pytest.mark.slow
def test_collect_batches_arrow_c_stream_python_dataset_28628() -> None:
    # Resolving a `PythonDataset` scan (`scan_delta` / `scan_iceberg`) calls back into
    # Python from another thread, so `__arrow_c_stream__` must not hold the GIL while
    # it resolves the schema. Run in a subprocess: on regression this deadlocks.
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            """\
import polars as pl
import pyarrow as pa
from polars._plr import PyLazyFrame
from polars._utils.wrap import wrap_ldf

SCHEMA = pa.schema([pa.field("id", pa.int64())])
BATCH = pa.record_batch([pa.array(range(1000), type=pa.int64())], schema=SCHEMA)


class DatasetObject:
    def schema(self):
        return SCHEMA

    def to_dataset_scan(self, **kwargs):
        def impl(*args, **kw):
            return iter([pl.from_arrow(BATCH)]), False

        lf = pl.LazyFrame._scan_python_function(SCHEMA, impl, pyarrow=True, is_pure=True)
        return lf, "v1"


lf = wrap_ldf(PyLazyFrame.new_from_dataset_object(DatasetObject()))
reader = pa.RecordBatchReader.from_stream(lf.collect_batches(engine="streaming"))
assert reader.read_all().num_rows == 1000

print("OK", end="")
""",
        ],
        timeout=30,
    )

    assert out == b"OK"


@pytest.mark.parametrize("chunk_size", [None, 2, 3])
def test_sink_batches_null_column_after_typed_batches(chunk_size: int | None) -> None:
    # A batch whose column was inferred as Null is cast to the type of the first batch.
    # Keep the typed and null-producing rows in separate sources so they arrive
    # in distinct morsels regardless of the morsel size or number of threads.
    lf = pl.concat(
        [
            pl.LazyFrame({"a": [0, 1, 2]}),
            pl.LazyFrame({"a": [3]}),
            pl.LazyFrame({"a": [4, 5, 6]}),
        ]
    )

    def f(df: pl.DataFrame) -> pl.DataFrame:
        if df.item(0, 0) >= 3:
            return pl.DataFrame({"a": pl.Series("a", [None] * df.height)})
        return df

    frames: list[pl.DataFrame] = []
    lf.map_batches(f, streamable=True, validate_output_schema=False).sink_batches(
        lambda df: frames.append(df),  # type: ignore[arg-type]
        chunk_size=chunk_size,
        engine="streaming",
    )

    assert all(df.schema == {"a": pl.Int64} for df in frames)
    assert_frame_equal(
        pl.concat(frames), pl.DataFrame({"a": [0, 1, 2, None, None, None, None]})
    )
