from __future__ import annotations

from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Sequence

    from polars._typing import (
        ColumnMapping,
        DefaultFieldValues,
        DeletionFiles,
        RowLineage,
        SchemaDict,
        StorageOptionsDict,
    )
    from polars.dataframe.frame import DataFrame
    from polars.io.cloud.credential_provider._builder import CredentialProviderBuilder
    from polars.io.scan_options.cast_options import ScanCastOptions

from dataclasses import dataclass


@dataclass(kw_only=True)
class ScanOptions:
    """
    Holds scan options that are generic over scan type.

    For internal use. Most of the options will parse into `UnifiedScanArgs`.
    """

    row_index: tuple[str, int] | None = None
    # (i64, usize)
    pre_slice: tuple[int, int] | None = None
    cast_options: ScanCastOptions | None = None
    extra_columns: Literal["ignore", "raise"] = "raise"
    missing_columns: Literal["insert", "raise"] = "raise"
    include_file_paths: str | None = None
    # Zero-based position of each row in its file, before deletes, slices and filters.
    file_row_position: str | None = None
    # (name, id per source): a caller-supplied UInt32 id of each row's source.
    file_ids: tuple[str, Sequence[int]] | None = None

    # For path expansion
    glob: bool = True
    expand_paths: bool = True
    hidden_file_prefix: Sequence[str] | None = None

    # Hive
    # Note: `None` means auto.
    hive_partitioning: bool | None = None
    hive_schema: SchemaDict | None = None
    try_parse_hive_dates: bool = True
    hive_partitions: DataFrame | None = None

    rechunk: bool = False
    cache: bool = True

    # Cloud
    storage_options: StorageOptionsDict | None = None
    credential_provider: CredentialProviderBuilder | None = None

    column_mapping: ColumnMapping | None = None
    default_values: DefaultFieldValues | None = None
    row_lineage: RowLineage | None = None
    deletion_files: DeletionFiles | None = None
    table_statistics: DataFrame | None = None
    # Iceberg: integer, decimal, date, time and boolean bounds are values of their file
    table_statistics_tight: bool = False
    # (physical, deleted)
    row_count: tuple[int, int] | None = None
    source_sizes: Sequence[int] | None = None
    resolve_heavy_sources: int | None = None
