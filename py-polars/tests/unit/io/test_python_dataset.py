from __future__ import annotations

from datetime import date, timedelta
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.dataset as ds
import pytest

import polars as pl
from polars._plr import PyLazyFrame
from polars._utils.wrap import wrap_ldf
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from polars._typing import RowLineage
    from tests.conftest import PlMonkeyPatch


class CapturingDataset:
    """Minimal dataset provider that records the predicate Polars lowers for it."""

    def __init__(self, df: pl.DataFrame) -> None:
        self.df = df
        self.arrow_schema = df.to_arrow().schema
        self.pyarrow_predicate: str | None = None

    def schema(self) -> pa.Schema:
        return self.arrow_schema

    def to_dataset_scan(
        self, *, pyarrow_predicate: str | None = None, **_kwargs: Any
    ) -> tuple[pl.LazyFrame, str]:
        self.pyarrow_predicate = pyarrow_predicate

        def impl(*_args: Any, **_kwargs: Any) -> tuple[Iterator[pl.DataFrame], bool]:
            # Return everything: the engine re-applies the predicate itself.
            return iter([self.df]), False

        lf = pl.LazyFrame._scan_python_function(
            self.arrow_schema, impl, pyarrow=True, is_pure=True
        )

        return lf, "v1"


def lowered_predicate(
    df: pl.DataFrame, predicate: pl.Expr, *, partial: bool = False
) -> str | None:
    """
    Return the predicate string handed to a dataset provider for `predicate`.

    Also asserts that the scan produces correct results, and - when something was
    lowered - that the string builds a PyArrow expression selecting the same rows
    (a superset of them, if only part of the predicate was lowered).
    """
    dataset = CapturingDataset(df)
    lf = wrap_ldf(PyLazyFrame.new_from_dataset_object(dataset))

    expected = df.filter(predicate)
    assert_frame_equal(lf.filter(predicate).collect(), expected)

    pyarrow_predicate = dataset.pyarrow_predicate

    if pyarrow_predicate is not None:
        from polars._utils.convert import (
            to_py_date,
            to_py_datetime,
            to_py_time,
            to_py_timedelta,
        )

        # The provider protocol says this is valid Python building a PyArrow
        # expression - the same environment `scan_delta` evaluates it in.
        expr = eval(
            pyarrow_predicate,
            {
                "pa": pa,
                "to_py_date": to_py_date,
                "to_py_datetime": to_py_datetime,
                "to_py_time": to_py_time,
                "to_py_timedelta": to_py_timedelta,
            },
        )
        filtered = pl.from_arrow(ds.dataset(df.to_arrow()).to_table(filter=expr))
        assert isinstance(filtered, pl.DataFrame)

        if partial:
            assert_frame_equal(filtered.filter(predicate), expected)
        else:
            assert_frame_equal(filtered, expected)

    return pyarrow_predicate


@pytest.fixture
def df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "cat": ["alpha", "beta", "gamma", "delta", "alpha", "beta"],
            "val": [0.25, 0.5, 0.75, 1.0, 1.25, 1.5],
        }
    )


def test_dataset_provider_predicate_comparison(df: pl.DataFrame) -> None:
    assert lowered_predicate(df, pl.col("id") > 3) == "(pa.compute.field('id') > 3)"


def test_dataset_provider_predicate_is_in(df: pl.DataFrame) -> None:
    assert (
        lowered_predicate(df, pl.col("cat").is_in(["alpha", "beta"]))
        == '(pa.compute.field(\'cat\')).isin(["alpha","beta"])'
    )
    assert (
        lowered_predicate(df, pl.col("id").is_in([1, 3, 5]))
        == "(pa.compute.field('id')).isin([1,3,5])"
    )


def test_dataset_provider_predicate_is_in_empty(df: pl.DataFrame) -> None:
    assert lowered_predicate(df, pl.col("id").is_in([])) == "pa.compute.scalar(False)"


def test_dataset_provider_predicate_is_in_nulls_equal(df: pl.DataFrame) -> None:
    df = df.with_columns(pl.when(pl.col("id") > 3).then(pl.col("cat")).alias("cat"))

    # Nulls are dropped from the haystack unless they are to compare equal.
    assert (
        lowered_predicate(df, pl.col("cat").is_in(["alpha", None]))
        == "(pa.compute.field('cat')).isin([\"alpha\"])"
    )
    assert (
        lowered_predicate(df, pl.col("cat").is_in(["alpha", None], nulls_equal=True))
        == "(pa.compute.field('cat')).isin([\"alpha\",None])"
    )


def test_dataset_provider_predicate_is_in_boolean() -> None:
    df = pl.DataFrame({"flag": [True, False, True]})
    assert (
        lowered_predicate(df, pl.col("flag").is_in([True]))
        == "(pa.compute.field('flag')).isin([True])"
    )


def test_dataset_provider_predicate_is_in_date() -> None:
    df = pl.DataFrame({"d": [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 3)]})
    assert (
        lowered_predicate(df, pl.col("d").is_in([date(2020, 1, 1), date(2020, 1, 3)]))
        == "(pa.compute.field('d')).isin([to_py_date(18262),to_py_date(18264)])"
    )


def test_dataset_provider_predicate_is_in_not_lowered() -> None:
    df = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "bin": [b"a", b"b", b"c"],
            "st": [{"a": 1}, {"a": 2}, {"a": 3}],
            "ids": [[1, 2], [3], [1]],
        }
    )
    # Values we cannot safely write out as Python source text.
    assert lowered_predicate(df, pl.col("bin").is_in([b"a", b"c"])) is None
    assert lowered_predicate(df, pl.col("st").is_in([{"a": 1}])) is None
    # A haystack that is not a literal at all.
    assert lowered_predicate(df, pl.col("id").is_in(pl.col("ids"))) is None

    arrays = pl.DataFrame({"a": [[1, 2], [3, 4]]}, schema={"a": pl.Array(pl.Int64, 2)})
    haystack = pl.Series([[[1, 2]]], dtype=pl.List(pl.Array(pl.Int64, 2)))
    assert lowered_predicate(arrays, pl.col("a").is_in(pl.lit(haystack))) is None


def test_dataset_provider_predicate_series_literal_not_lowered(
    df: pl.DataFrame,
) -> None:
    # A `Series` literal is only meaningful as an `is_in` haystack.
    assert lowered_predicate(df, pl.col("id") == pl.lit(pl.Series("s", [3]))) is None


def test_dataset_provider_predicate_is_between(df: pl.DataFrame) -> None:
    assert (
        lowered_predicate(df, pl.col("id").is_between(2, 4))
        == "((pa.compute.field('id') >= 2) & (pa.compute.field('id') <= 4))"
    )
    assert (
        lowered_predicate(df, pl.col("id").is_between(2, 4, closed="none"))
        == "((pa.compute.field('id') > 2) & (pa.compute.field('id') < 4))"
    )


def test_dataset_provider_predicate_nested_conjunction(df: pl.DataFrame) -> None:
    # Top-level conjuncts are lowered one by one, but an `&` nested under an `|`
    # has to be written out as an operator of its own.
    assert (
        lowered_predicate(
            df, ((pl.col("id") > 3) & (pl.col("cat") == "alpha")) | (pl.col("id") < 2)
        )
        == "(((pa.compute.field('id') > 3) & (pa.compute.field('cat') == 'alpha'))"
        " | (pa.compute.field('id') < 2))"
    )


def test_dataset_provider_predicate_eq_missing(df: pl.DataFrame) -> None:
    df = df.with_columns(pl.when(pl.col("id") > 3).then(pl.col("cat")).alias("cat"))

    # `==v` and `!=v` are not Python operators. A null is not equal to a non-null
    # literal, where the plain comparison would evaluate to null.
    assert lowered_predicate(df, pl.col("cat").eq_missing("alpha")) == (
        "((pa.compute.field('cat') == 'alpha') & ~(pa.compute.field('cat')).is_null())"
    )
    assert lowered_predicate(df, pl.col("cat").ne_missing("alpha")) == (
        "((pa.compute.field('cat') != 'alpha') | (pa.compute.field('cat')).is_null())"
    )
    # The column may be on either side.
    assert lowered_predicate(df, pl.lit("alpha").eq_missing(pl.col("cat"))) == (
        "((pa.compute.field('cat') == 'alpha') & ~(pa.compute.field('cat')).is_null())"
    )
    # Against a null literal the optimizer has already rewritten it to `is_null`.
    assert (
        lowered_predicate(df, pl.col("cat").eq_missing(None))
        == "(pa.compute.field('cat')).is_null()"
    )
    assert (
        lowered_predicate(df, pl.col("cat").ne_missing(None))
        == "~(pa.compute.field('cat')).is_null()"
    )
    # Two columns are not lowered: the operands are written out twice.
    assert lowered_predicate(df, pl.col("cat").eq_missing(pl.col("cat"))) is None


def test_dataset_provider_predicate_xor(df: pl.DataFrame) -> None:
    # PyArrow expressions have no `^` operator.
    assert lowered_predicate(df, (pl.col("id") > 3) ^ (pl.col("val") > 1.0)) == (
        "(((pa.compute.field('id') > 3) | (pa.compute.field('val') > 1.0))"
        " & ~((pa.compute.field('id') > 3) & (pa.compute.field('val') > 1.0)))"
    )
    # `^` on integers is a bitwise operation, which the rewrite does not hold for.
    assert lowered_predicate(df, (pl.col("id") ^ 1) > 2) is None
    # A bare column is not known to be boolean without consulting the schema,
    # not even under a `~`, which is also the bitwise negation.
    flags = pl.DataFrame({"f": [True, False, True], "g": [False, False, True]})
    assert lowered_predicate(flags, pl.col("f") ^ pl.col("g")) is None
    assert lowered_predicate(flags, ~pl.col("f") ^ pl.col("g").is_null()) is None


def test_dataset_provider_predicate_xor_operands(df: pl.DataFrame) -> None:
    # Operands that are known to be boolean without a schema: a nested `&` over
    # comparisons, a boolean literal, and a boolean function.
    assert (
        lowered_predicate(
            df, ((pl.col("id") > 3) & (pl.col("val") > 1.0)) ^ (pl.col("id") < 2)
        )
        is not None
    )
    assert lowered_predicate(df, (pl.col("id") > 3) ^ pl.lit(True)) is not None
    assert (
        lowered_predicate(df, pl.col("cat").is_null() ^ (pl.col("id") > 3)) is not None
    )


def test_dataset_provider_predicate_arithmetic(df: pl.DataFrame) -> None:
    # Only `Float64` arithmetic lowers: PyArrow's checked kernels raise on
    # integer overflow where Polars wraps.
    assert (
        lowered_predicate(df, pl.col("val") * 2 > 1.0)
        == "((pa.compute.field('val') * 2.0) > 1.0)"
    )
    assert (
        lowered_predicate(df, pl.col("val") + 1.0 <= 1.5)
        == "((pa.compute.field('val') + 1.0) <= 1.5)"
    )
    # PyArrow expressions have no reflected arithmetic, so a literal on the left
    # has to become an expression of its own.
    assert (
        lowered_predicate(df, 2.0 - pl.col("val") > 1.0)
        == "((pa.compute.scalar(2.0) - pa.compute.field('val')) > 1.0)"
    )


def test_dataset_provider_predicate_arithmetic_not_lowered(
    df: pl.DataFrame,
) -> None:
    # Integer arithmetic would raise on overflow in PyArrow where Polars wraps.
    assert lowered_predicate(df, pl.col("id") * pl.col("id") > 4) is None
    assert lowered_predicate(df, pl.col("id") + 1 > 0) is None
    # `/` never lowers: PyArrow raises on division by zero where Polars yields
    # `inf`/`NaN`, follows the operand types where Polars always float-divides,
    # and its safe casts lose precision (`Float32`) or error (large integers).
    assert lowered_predicate(df, pl.col("id") / 4 > 1.0) is None
    assert lowered_predicate(df, pl.col("val") / 2.0 > 1.0) is None
    # `Float32` arithmetic is not `Float64`: rounding can differ.
    floats = pl.DataFrame({"x": [1.0]}, schema={"x": pl.Float32})
    assert lowered_predicate(floats, pl.col("x") * 2 > 1.0) is None
    # Temporal arithmetic has no PyArrow equivalent with Polars' semantics
    # (`Date + Duration` truncates to a `Date` in Polars).
    temporal = pl.DataFrame(
        {
            "x": [date(2024, 1, 1)],
            "d": [timedelta(hours=1)],
            "y": [date(2024, 1, 1)],
        }
    )
    assert (
        lowered_predicate(temporal, (pl.col("x") + pl.col("d")) == pl.col("y")) is None
    )


def test_dataset_provider_predicate_not_lowered(df: pl.DataFrame) -> None:
    # `%` has no PyArrow expression form.
    assert lowered_predicate(df, pl.col("id") % 2 == 0) is None
    # Neither does a cast.
    assert lowered_predicate(df, pl.col("id").cast(pl.String) == "1") is None


def test_dataset_provider_predicate_partial(df: pl.DataFrame) -> None:
    # Unconvertible conjuncts are dropped, the rest is still lowered.
    assert (
        lowered_predicate(
            df, (pl.col("id") > 3) & (pl.col("id") % 2 == 0), partial=True
        )
        == "(pa.compute.field('id') > 3)"
    )


class ParquetDataset:
    """Test dataset provider that expands to a Parquet scan."""

    def __init__(self, paths: list[Path], schema: pl.Schema | None = None) -> None:
        self.paths = paths
        self.pl_schema = (
            schema if schema is not None else pl.scan_parquet(paths[0]).collect_schema()
        )
        self.arrow_schema = self.pl_schema.to_arrow()

    def schema(self) -> pa.Schema:
        return self.arrow_schema

    def to_dataset_scan(self, **_kwargs: Any) -> tuple[pl.LazyFrame, str]:
        # Provide known file sizes, as native Iceberg and Delta scans do.
        sizes = [p.stat().st_size for p in self.paths]
        lf = pl.scan_parquet(self.paths, schema=self.pl_schema, _source_sizes=sizes)
        return lf, "v1"


def test_python_dataset_resolves_heavy_footers(
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    # Dataset expansion must resolve heavy-file footers after DSL-to-IR conversion.
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    paths = []
    for i, n in enumerate([1, 1, 4000]):
        path = tmp_path / f"{i}.parquet"
        pl.DataFrame({"x": range(n)}).write_parquet(path, row_group_size=500)
        paths.append(path)

    dataset = ParquetDataset(paths)
    lf = wrap_ldf(PyLazyFrame.new_from_dataset_object(dataset, resolve_heavy_sources=4))

    # Partial metadata requires source 0; source 2 is heavy.
    assert lf._ldf._retained_parquet_footers() == [[(0, 1), (2, 8)]]
    assert lf.collect().height == 4002

    captured = capfd.readouterr().err
    assert "parquet resolve: pinned 1 / 1 heavy sources" in captured


def test_python_dataset_samples_footers_for_statistics(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    # Keeping chunk statistics also reads a sample of the other footers, for their
    # statistics. The three sources fit the default footer budget, so all are read.
    paths = []
    for i, n in enumerate([1, 1, 4000]):
        path = tmp_path / f"{i}.parquet"
        pl.DataFrame({"x": range(n)}).write_parquet(path, row_group_size=500)
        paths.append(path)

    def retained() -> list[list[tuple[int, int]]]:
        dataset = ParquetDataset(paths)
        lf = wrap_ldf(
            PyLazyFrame.new_from_dataset_object(dataset, resolve_heavy_sources=4)
        )
        return lf._ldf._retained_parquet_footers()

    assert retained() == [[(0, 1), (2, 8)]]
    plmonkeypatch.setenv("POLARS_SCAN_CHUNK_STATISTICS", "1")
    assert retained() == [[(0, 1), (1, 1), (2, 8)]]


def test_python_dataset_leaves_footers_alone_without_the_flag(
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    paths = []
    for i, n in enumerate([1, 4000]):
        path = tmp_path / f"{i}.parquet"
        pl.DataFrame({"x": range(n)}).write_parquet(path, row_group_size=500)
        paths.append(path)

    lf = wrap_ldf(PyLazyFrame.new_from_dataset_object(ParquetDataset(paths)))

    assert lf._ldf._retained_parquet_footers() == [[]]
    assert lf.collect().height == 4001
    assert "heavy sources" not in capfd.readouterr().err


def test_python_dataset_with_no_sources_resolves_nothing() -> None:
    # Empty datasets must not attempt to read source 0.
    lf = wrap_ldf(
        PyLazyFrame.new_from_dataset_object(
            ParquetDataset([], pl.Schema({"x": pl.Int64})), resolve_heavy_sources=4
        )
    )

    assert lf._ldf._retained_parquet_footers() == [[]]
    assert lf.collect().height == 0


@pytest.mark.parametrize("mode", ["none", "row_counts"])
def test_python_dataset_heavy_footers_disabled_by_the_resolve_mode(
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    plmonkeypatch: PlMonkeyPatch,
    mode: str,
) -> None:
    # Expanded datasets need no planning footer reads in these modes.
    plmonkeypatch.setenv("POLARS_RESOLVE_METADATA_LEVEL", mode)
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    paths = []
    for i, n in enumerate([20, 4000, 20]):
        path = tmp_path / f"{i}.parquet"
        pl.DataFrame({"x": range(n)}).write_parquet(path, row_group_size=500)
        paths.append(path)

    capfd.readouterr()
    lf = wrap_ldf(
        PyLazyFrame.new_from_dataset_object(
            ParquetDataset(paths), resolve_heavy_sources=4
        )
    )

    assert lf._ldf._retained_parquet_footers() == [[]]
    assert "heavy sources" not in capfd.readouterr().err


def test_python_dataset_survives_an_unreadable_heavy_footer(tmp_path: Path) -> None:
    # Failed footer reads leave sources unresolved; execution still raises.
    paths = []
    for i, n in enumerate([20, 4000, 20]):
        path = tmp_path / f"{i}.parquet"
        pl.DataFrame({"x": range(n)}).write_parquet(path, row_group_size=500)
        paths.append(path)

    # Corrupt the footer without changing the reported file size.
    size = paths[1].stat().st_size
    with paths[1].open("r+b") as f:
        f.write(b"x" * size)

    lf = wrap_ldf(
        PyLazyFrame.new_from_dataset_object(
            ParquetDataset(paths, pl.Schema({"x": pl.Int64})), resolve_heavy_sources=4
        )
    )

    lf.explain(optimized=True)
    assert lf._ldf._retained_parquet_footers() == [[(0, 1)]]

    with pytest.raises(pl.exceptions.ComputeError, match="parquet magic bytes"):
        lf.collect()


def test_python_dataset_rejects_zero_heavy_sources() -> None:
    with pytest.raises(ValueError, match="must be at least 1"):
        PyLazyFrame.new_from_dataset_object(
            ParquetDataset([], pl.Schema({"x": pl.Int64})), resolve_heavy_sources=0
        )


class AllRowsDeletedDataset:
    """Dataset provider over a file whose rows are all deleted."""

    def __init__(self, tmp_path: Path) -> None:
        self.path = tmp_path / "data.parquet"
        pl.DataFrame({"k": [1, 2]}).write_parquet(self.path)
        self.deletes = tmp_path / "deletes.parquet"
        pl.DataFrame({"file_path": ["", ""], "pos": [0, 1]}).write_parquet(self.deletes)

    def schema(self) -> pa.Schema:
        return pa.schema([("k", pa.int64())])

    def to_dataset_scan(self, **_kwargs: Any) -> tuple[pl.LazyFrame, str]:
        idx = pl.get_index_type()
        statistics = pl.DataFrame(
            {"len": [2], "k_nc": [0], "k_min": [1], "k_max": [2]},
            schema={"len": idx, "k_nc": idx, "k_min": pl.Int64, "k_max": pl.Int64},
        )
        lf = pl.scan_parquet(
            self.path,
            _deletion_files=("iceberg", ({0: [str(self.deletes)]}, {})),
            _row_count=(2, 2),
            _table_statistics=statistics,
        )
        return lf, "v1"


@pytest.mark.write_disk
def test_python_dataset_join_with_every_row_deleted(tmp_path: Path) -> None:
    lf = wrap_ldf(PyLazyFrame.new_from_dataset_object(AllRowsDeletedDataset(tmp_path)))
    q = lf.join(pl.LazyFrame({"k": [1, 2, 3]}), on="k").join(
        pl.LazyFrame({"k": [1, 2]}), on="k"
    )
    assert q.collect().height == 0


class DerivedColumnsDataset(ParquetDataset):
    """Parquet provider whose scan computes a file id and a file row position."""

    file_ids: tuple[int, ...] = (7, 9)

    def to_dataset_scan(self, **_kwargs: Any) -> tuple[pl.LazyFrame, str]:
        lf = pl.scan_parquet(
            self.paths,
            _expand_paths=False,
            _file_ids=("f", list(self.file_ids)),
            _file_row_position="p",
        )
        return lf, "v1"


def test_python_dataset_derived_columns(tmp_path: Path) -> None:
    paths = []
    for i in range(2):
        paths.append(tmp_path / f"{i}.parquet")
        pl.DataFrame({"v": [10 * i, 10 * i + 1]}).write_parquet(paths[-1])
    schema = pl.Schema({"v": pl.Int64, "f": pl.UInt32, "p": pl.get_index_type()})
    dataset = DerivedColumnsDataset(paths, schema)
    lf = wrap_ldf(PyLazyFrame.new_from_dataset_object(dataset))

    expect = pl.DataFrame(
        {"v": [0, 1, 10, 11], "f": [7, 7, 9, 9], "p": [0, 1, 0, 1]}, schema=schema
    )
    assert_frame_equal(lf.collect(), expect)
    # Again, through the cached expansion.
    assert_frame_equal(lf.collect(), expect)
    assert_frame_equal(lf.select("f").collect(), expect.select("f"))
    assert_frame_equal(lf.select("v").collect(), expect.select("v"))


@pytest.mark.parametrize("name", ["f", "p"])
def test_python_dataset_derived_columns_file_column(tmp_path: Path, name: str) -> None:
    paths = []
    for i in range(2):
        paths.append(tmp_path / f"{i}.parquet")
        pl.DataFrame({"v": [i], name: [i]}).write_parquet(paths[-1])
    schema = pl.Schema({"v": pl.Int64, "f": pl.UInt32, "p": pl.get_index_type()})
    dataset = DerivedColumnsDataset(paths, schema)
    lf = wrap_ldf(PyLazyFrame.new_from_dataset_object(dataset))

    # A file column named as a computed column is extra, also when pruned.
    for q in [lf, lf.select("v")]:
        with pytest.raises(pl.exceptions.SchemaError, match="extra column in file"):
            q.collect()


def test_python_dataset_derived_columns_wrong_count(tmp_path: Path) -> None:
    paths = []
    for i in range(2):
        paths.append(tmp_path / f"{i}.parquet")
        pl.DataFrame({"v": [i]}).write_parquet(paths[-1])
    schema = pl.Schema({"v": pl.Int64, "f": pl.UInt32, "p": pl.get_index_type()})
    dataset = DerivedColumnsDataset(paths, schema)
    dataset.file_ids = (7,)
    lf = wrap_ldf(PyLazyFrame.new_from_dataset_object(dataset))

    # Also when projection pushdown prunes the file ids.
    for q in [lf, lf.select("v"), lf.select(pl.len())]:
        with pytest.raises(pl.exceptions.ShapeError, match="file ids have 1 values"):
            q.collect()


class RowLineageDataset(ParquetDataset):
    """Parquet provider whose scan has the given row lineage."""

    def __init__(
        self,
        paths: list[Path],
        schema: pl.Schema,
        row_lineage: RowLineage,
        file_ids: tuple[str, list[int]] | None = None,
    ) -> None:
        super().__init__(paths, schema)
        self.row_lineage = row_lineage
        self.file_ids = file_ids

    def to_dataset_scan(self, **_kwargs: Any) -> tuple[pl.LazyFrame, str]:
        lf = pl.scan_parquet(
            self.paths,
            _expand_paths=False,
            _row_lineage=self.row_lineage,
            _file_ids=self.file_ids,
        )
        return lf, "v1"


@pytest.mark.parametrize(
    ("row_lineage", "file_ids", "error", "match"),
    [
        (
            {
                "row_id": "rid",
                "last_updated_sequence_number": None,
                "sources": [(100, None)],
            },
            None,
            pl.exceptions.ShapeError,
            "metadata for 1 files",
        ),
        (
            {
                "row_id": "rid",
                "last_updated_sequence_number": "rid",
                "sources": [(100, 1), (200, 2)],
            },
            None,
            pl.exceptions.DuplicateError,
            "must differ",
        ),
        (
            {
                "row_id": "rid",
                "last_updated_sequence_number": None,
                "sources": [(100, 1), (200, 2)],
            },
            ("rid", [1, 2]),
            pl.exceptions.DuplicateError,
            "must differ",
        ),
    ],
    ids=["source_count", "same_names", "file_ids_name"],
)
def test_python_dataset_row_lineage_checked_before_pruning(
    tmp_path: Path,
    row_lineage: RowLineage,
    file_ids: tuple[str, list[int]] | None,
    error: type[Exception],
    match: str,
) -> None:
    paths = []
    for i in range(2):
        paths.append(tmp_path / f"{i}.parquet")
        pl.DataFrame({"v": [i]}).write_parquet(paths[-1])
    schema = pl.Schema({"v": pl.Int64, "rid": pl.Int64})
    dataset = RowLineageDataset(paths, schema, row_lineage, file_ids)
    lf = wrap_ldf(PyLazyFrame.new_from_dataset_object(dataset))

    for q in [lf, lf.select("v"), lf.select(pl.len())]:
        with pytest.raises(error, match=match):
            q.collect()
