from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

import polars as pl

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from polars import DataFrame, LazyFrame
    from polars._dependencies import pyarrow as pa


def _scan_pyarrow_dataset(
    ds: pa.dataset.Dataset,
    *,
    allow_pyarrow_filter: bool = True,
    batch_size: int | None = None,
    reapply_predicate: bool = False,
    declined_columns: Sequence[str] = (),
) -> LazyFrame:
    """
    Pickle the partially applied function `_scan_pyarrow_dataset_impl`.

    The bytes are then sent to the polars logical plan. It can be deserialized once
    executed and ran.

    Parameters
    ----------
    ds
        pyarrow dataset
    allow_pyarrow_filter
        Allow predicates to be pushed down to pyarrow. This can lead to different
        results if comparisons are done with null values as pyarrow handles this
        different than polars does.
    batch_size
        The maximum row count for scanned pyarrow record batches.
    reapply_predicate
        The dataset may return rows that the predicate pushed to it excludes (it
        trusts statistics): apply the whole predicate to what it returns as well.
    declined_columns
        Do not push predicates that use any of these columns (those whose dataset
        type is not that of the stored data).
    """
    # when `allow_pyarrow_filter=False`, the Rust side passes `batch_size`
    # positionally, so we set as `user_batch_size` to avoid collision
    func = partial(
        _scan_pyarrow_dataset_impl,
        ds,
        allow_pyarrow_filter=allow_pyarrow_filter,
        user_batch_size=batch_size,
    )
    if reapply_predicate or declined_columns:
        # Read by the planner, when it hands a predicate to this function.
        func._polars_pyarrow_pushdown = {  # type: ignore[attr-defined]
            "reapply": reapply_predicate,
            "declined": list(declined_columns),
        }
    return pl.LazyFrame._scan_python_function(
        ds.schema, func, pyarrow=allow_pyarrow_filter
    )


def _scan_pyarrow_dataset_impl(
    ds: pa.dataset.Dataset,
    with_columns: list[str] | None,
    predicate: pa.compute.Expression | None,
    n_rows: int | None,
    batch_size: int | None = None,
    *,
    allow_pyarrow_filter: bool = True,
    user_batch_size: int | None = None,
) -> tuple[Iterator[DataFrame], bool]:
    """
    Take the projected columns and materialize an arrow table.

    Parameters
    ----------
    ds
        pyarrow dataset.
    with_columns
        Columns that are projected.
    predicate
        pyarrow expression (when `allow_pyarrow_filter=True`) or
        serialized Polars predicate bytes (when `allow_pyarrow_filter=False`).
    n_rows:
        Materialize only `n` rows from the arrow dataset.
    batch_size
        The maximum row count for scanned pyarrow record batches.
    allow_pyarrow_filter
        If True, evaluate predicate and return DataFrame directly.
        If False, return `(generator, False)` tuple for IOPlugin path.
    user_batch_size
        User-specified `batch_size` (takes precedence over Rust-provided `batch_size`).

    Returns
    -------
    tuple[Iterator[DataFrame], bool]
    A generator over the DataFrames and a boolean indicating if the
    predicates is applied.
    """
    # If this is None, the engine will post-apply a predicate if there is one.
    # If the dataset cannot do it at the source, we want that to happen in the engine
    # so that we have better parallelism
    filter_ = None

    if allow_pyarrow_filter and predicate is not None:
        if n_rows is None:
            filter_ = predicate

    common_params: dict[str, Any] = {"columns": with_columns, "filter": filter_}
    batch_size = user_batch_size if user_batch_size is not None else batch_size
    if batch_size is not None:
        common_params["batch_size"] = batch_size

    def frames() -> Iterator[DataFrame]:
        remaining = n_rows  # None = unlimited

        for batch in ds.to_batches(**common_params):
            if batch.num_rows == 0:
                continue

            # 1. Slice to row limit first (zero-copy)
            if remaining is not None:
                if remaining <= 0:
                    break
                if batch.num_rows > remaining:
                    batch = batch.slice(0, remaining)
                remaining -= batch.num_rows

            yield pl.from_arrow(batch)  # type: ignore[misc]

    applies_predicate_in_this_function = filter_ is not None
    return frames(), applies_predicate_in_this_function
