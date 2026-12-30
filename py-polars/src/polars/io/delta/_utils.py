from __future__ import annotations

import warnings
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from polars._dependencies import _DELTALAKE_AVAILABLE, deltalake
from polars._utils.logging import eprint
from polars.datatypes import Null, Time
from polars.datatypes.convert import unpack_dtypes
from polars.io._utils import null_count_dtype
from polars.io.cloud._utils import POLARS_STORAGE_CONFIG_KEYS, _get_path_scheme

if TYPE_CHECKING:
    from collections.abc import Sequence

    from deltalake import DeltaTable

    from polars import DataFrame, DataType, Series
    from polars._typing import PolarsDataType, SchemaDict, StorageOptionsDict


def _resolve_delta_lake_uri(table_uri: str | Path, *, strict: bool = True) -> str:
    resolved_uri = str(
        Path(table_uri).expanduser().resolve(strict)
        if _get_path_scheme(table_uri) is None
        else table_uri
    )

    return resolved_uri


def _get_delta_lake_table(
    table_path: str | Path | DeltaTable,
    version: int | str | datetime | None = None,
    storage_options: StorageOptionsDict | None = None,
    delta_table_options: dict[str, Any] | None = None,
    *,
    resolved: bool = False,
) -> deltalake.DeltaTable:
    """
    Initialize a Delta lake table for use in read and scan operations.

    Notes
    -----
    Make sure to install deltalake>=0.8.0. Read the documentation
    `here <https://delta-io.github.io/delta-rs/usage/installation/>`_.
    """
    _check_if_delta_available()

    if storage_options is not None:
        # Don't pass these to delta as it errors on non-string type values.
        storage_options = {
            k: v
            for k, v in storage_options.items()
            if k not in POLARS_STORAGE_CONFIG_KEYS
        }

    if isinstance(table_path, deltalake.DeltaTable):
        if any(
            [
                version is not None,
                storage_options is not None,
                delta_table_options is not None,
            ]
        ):
            warnings.warn(
                """When supplying a DeltaTable directly, `version`, `storage_options`, and `delta_table_options` are ignored.
                To silence this warning, don't supply those parameters.""",
                RuntimeWarning,
                stacklevel=1,
            )
        return table_path
    if delta_table_options is None:
        delta_table_options = {}
    resolved_uri = str(table_path) if resolved else _resolve_delta_lake_uri(table_path)
    if not isinstance(version, (str, datetime)):
        dl_tbl = deltalake.DeltaTable(
            resolved_uri,
            version=version,
            storage_options=storage_options,
            **delta_table_options,
        )
    else:
        dl_tbl = deltalake.DeltaTable(
            table_path,
            storage_options=storage_options,
            **delta_table_options,
        )
        dl_tbl.load_as_version(version)

    return dl_tbl


def _check_if_delta_available() -> None:
    if not _DELTALAKE_AVAILABLE:
        msg = "deltalake is not installed\n\nPlease run: pip install deltalake"
        raise ModuleNotFoundError(msg)


def _check_for_unsupported_types(dtypes: list[DataType]) -> None:
    schema_dtypes = unpack_dtypes(*dtypes)
    unsupported_types = {Time, Null}
    # Note that this overlap check does NOT work correctly for Categorical, so
    # if Categorical is added back to unsupported_types a different check will
    # need to be used.

    if overlap := schema_dtypes & unsupported_types:
        msg = f"dataframe contains unsupported data types: {overlap!r}"
        raise TypeError(msg)


def _widen_truncated_timestamp_max(s: Series) -> Series:
    """
    Widen the max statistics of timestamp columns (including struct fields) by 1ms.

    The Delta protocol truncates timestamp min/max statistics down to milliseconds,
    so the real max of a file can lie up to (but excluding) 1ms above the recorded max.
    """
    import polars as pl

    dtype = s.dtype
    name = s.name
    # Series methods and `pl.select` run as expressions over names, and read `*` as a
    # wildcard and `^...$` as a regex: work under a neutral name, restore it at the end.
    s = s.alias("_")

    if isinstance(dtype, pl.Datetime):
        # Add in physical units to keep the time unit (adding a `timedelta` turns ns
        # into us) and map overflow to null (unknown) rather than wrapping around.
        one_ms = {"ms": 1, "us": 1_000, "ns": 1_000_000}[dtype.time_unit]
        phys = s.to_physical()
        return (
            pl.select(
                pl.when(phys <= 2**63 - 1 - one_ms)
                .then(phys + one_ms)
                .cast(dtype)
                .alias("_")
            )
            .to_series()
            .alias(name)
        )

    if isinstance(dtype, pl.Struct) and dtype.fields:
        columns = s.struct.unnest().iter_columns()
        fields = [
            _widen_truncated_timestamp_max(c).alias(f"c{i}")
            for i, c in enumerate(columns)
        ]
        # Positional names in the expression; the field names go back by position.
        widened = (
            pl.DataFrame(fields)
            .to_struct("_")
            .struct.rename_fields([f.name for f in dtype.fields])
        )
        return (
            pl.select(pl.when(s.is_not_null()).then(widened).alias("_"))
            .to_series()
            .alias(name)
        )

    return s.alias(name)


def _struct_by_name(s: Series, dtype: PolarsDataType) -> Series:
    """
    Return the struct statistics `s` in the layout of `dtype`, matched by field name.

    A field the statistics lack (a column outside the indexed ones, or a type with no
    min/max) is null, not an error and not a positional cast.
    """
    import polars as pl

    if not isinstance(dtype, pl.Struct) or not isinstance(s.dtype, pl.Struct):
        return s.cast(dtype)
    if s.dtype == dtype:
        return s
    # Field names are data: look them up by exact name, never through `pl.col` or
    # `struct.field`, which read `*` as a wildcard and `^...$` as a regex.
    have = s.struct.unnest().to_dict(as_series=True)
    fields = [
        (
            _struct_by_name(have[f.name], f.dtype)
            if f.name in have and isinstance(f.dtype, pl.Struct)
            else have[f.name].cast(f.dtype)
            if f.name in have
            else pl.Series(f.name, [None] * len(s), dtype=f.dtype)
        )
        for f in dtype.fields
    ]
    # The schema keeps the names: an unnamed (`""`) series would become `column_0`.
    out = pl.DataFrame(
        fields, schema=[(f.name, f.dtype) for f in dtype.fields]
    ).to_struct(s.name)
    # A null struct stays null.
    # Series methods run as expressions over the series' name: use a neutral one.
    valid = s.alias("_").is_not_null()
    return pl.select(
        pl.when(valid).then(out.alias("_")).otherwise(None).alias(s.name)
    ).to_series()


def _extract_table_statistics_from_delta_add_actions(
    add_actions_df: DataFrame,
    *,
    filter_columns: list[str],
    best_effort_columns: Sequence[str] = (),
    schema: SchemaDict,
    verbose: bool,
) -> DataFrame | None:
    import polars as pl

    if "num_records" not in add_actions_df:
        if verbose:
            eprint(
                "scan_delta: statistics load failed: 'num_records' column not present"
            )

        return None

    out: dict[str, pl.Series] = {"len": add_actions_df["num_records"]}

    null_count_cols = (
        add_actions_df["null_count"].struct.unnest().to_dict(as_series=True)
        if "null_count" in add_actions_df
        else {}
    )
    min_cols = (
        add_actions_df["min"].struct.unnest().to_dict(as_series=True)
        if "min" in add_actions_df
        else {}
    )
    max_cols = (
        add_actions_df["max"].struct.unnest().to_dict(as_series=True)
        if "max" in add_actions_df
        else {}
    )

    height = add_actions_df.height

    def null_col(dt: PolarsDataType) -> Series:
        return pl.Series([None], dtype=dt).new_from_index(0, height)

    def column_statistics(col_name: str) -> dict[str, Series]:
        dtype = schema[col_name]
        # The skip-batch predicate expects `<col>_nc` in the index type (a per-field
        # struct of index counts for struct columns), so normalise the counts here.
        nc_dtype = null_count_dtype(dtype)
        col_nc = null_count_cols.get(col_name)
        col_min = min_cols.get(col_name)
        col_max = max_cols.get(col_name)

        stats: dict[str, Series] = {
            f"{col_name}_nc": (
                _struct_by_name(col_nc, nc_dtype)
                if col_nc is not None
                else null_col(nc_dtype)
            )
        }

        if isinstance(dtype, pl.Struct):
            # Delta records struct min/max field-wise as a struct mirroring the column
            # schema. Cast to the column dtype so every schema field is present and
            # resolvable, letting the skip-batch predicate prune on an individual struct
            # field via `col("<c>_min").struct.field(..)`.
            stats[f"{col_name}_min"] = (
                _struct_by_name(col_min, dtype)
                if col_min is not None
                else null_col(dtype)
            )
            stats[f"{col_name}_max"] = (
                _struct_by_name(col_max, dtype)
                if col_max is not None
                else null_col(dtype)
            )
        else:
            stats[f"{col_name}_min"] = (
                col_min if col_min is not None else null_col(dtype)
            )
            stats[f"{col_name}_max"] = (
                col_max if col_max is not None else null_col(dtype)
            )

        stats[f"{col_name}_max"] = _widen_truncated_timestamp_max(
            stats[f"{col_name}_max"]
        )

        return stats

    def best_effort_column_statistics(col_name: str) -> dict[str, Series]:
        try:
            return column_statistics(col_name)
        except Exception as e:
            if verbose:
                eprint(
                    f"scan_delta: statistics load failed for column {col_name!r}: {e!r}"
                )

            dtype = schema[col_name]
            return {
                f"{col_name}_nc": null_col(null_count_dtype(dtype)),
                f"{col_name}_min": null_col(dtype),
                f"{col_name}_max": null_col(dtype),
            }

    for col_name in filter_columns:
        out.update(column_statistics(col_name))

    for col_name in best_effort_columns:
        out.update(best_effort_column_statistics(col_name))

    return pl.DataFrame(out, height=height)
