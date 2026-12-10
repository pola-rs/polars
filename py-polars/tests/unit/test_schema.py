from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import pytest

import polars as pl

if TYPE_CHECKING:
    from collections.abc import ItemsView, Iterator


def test_contains_dtype_top_level() -> None:
    s = pl.Schema({"x": pl.Int64(), "y": pl.String()})
    assert s.contains_dtype(pl.Int64(), recursive=False)
    assert not s.contains_dtype(pl.Float64(), recursive=False)


def test_contains_dtype_recursive_nested() -> None:
    s = pl.Schema({"x": pl.Int64(), "y": pl.List(pl.Float64)})
    assert not s.contains_dtype(pl.Float64(), recursive=False)
    assert s.contains_dtype(pl.Float64(), recursive=True)


def test_contains_dtype_recursive_struct() -> None:
    s = pl.Schema({"x": pl.Struct({"a": pl.Int32, "b": pl.List(pl.String)})})
    assert s.contains_dtype(pl.String(), recursive=True)
    assert not s.contains_dtype(pl.Float64(), recursive=True)


class _RepeatedKeyMapping(Mapping[str, pl.DataType]):
    def __getitem__(self, key: str) -> pl.DataType:
        return pl.Int64()

    def __iter__(self) -> Iterator[str]:
        return iter(["a", "a"])

    def __len__(self) -> int:
        return 2

    def items(self) -> ItemsView[str, pl.DataType]:
        return [("a", pl.Int64()), ("a", pl.Int64())]  # type: ignore[return-value]


def test_schema_mapping_repeated_key_raises() -> None:
    with pytest.raises(pl.exceptions.DuplicateError, match="'a'"):
        pl.col("a").meta.pop(schema=_RepeatedKeyMapping())
