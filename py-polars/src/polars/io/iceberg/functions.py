from __future__ import annotations

from datetime import datetime, time
from typing import TYPE_CHECKING, Literal

from polars._dependencies import _check_for_pyiceberg
from polars._utils.convert import datetime_to_int
from polars._utils.unstable import issue_unstable_warning
from polars._utils.various import qualified_type_name
from polars._utils.wrap import wrap_ldf
from polars.io.cloud._utils import NoPickleOption
from polars.io.iceberg._catalog_resolver import check_catalog_name
from polars.io.iceberg._dataset import (
    IcebergCatalogConfig,
    IcebergCatalogTableDescriptor,
    IcebergScanResolver,
    IcebergScanTableSerializer,
    IcebergTableWrap,
    _reusable_catalog,
)

if TYPE_CHECKING:
    from datetime import date

    import pyiceberg.catalog
    import pyiceberg.table

    import polars.io.iceberg
    from polars._typing import StorageOptionsDict
    from polars.expr.expr import Expr
    from polars.io.iceberg._time_travel import TableVersion
    from polars.lazyframe.frame import LazyFrame


def scan_iceberg(
    source: str | pyiceberg.table.Table,
    *,
    snapshot_id: int | None = None,
    ref: str | None = None,
    as_of: datetime | date | None = None,
    from_snapshot_id_exclusive: int | None = None,
    to_snapshot_id_inclusive: int | None = None,
    storage_options: StorageOptionsDict | None = None,
    catalog: pyiceberg.catalog.Catalog
    | polars.io.iceberg.IcebergCatalogConfig
    | str
    | None = None,
    reader_override: Literal["native", "pyiceberg"] | None = None,
    use_metadata_statistics: bool = True,
    fast_deletion_count: bool | None = None,
    use_pyiceberg_filter: bool = True,
    row_lineage: bool = False,
) -> LazyFrame:
    """
    Lazily read from an Apache Iceberg table.

    .. engine-support:: in-memory, streaming, distributed

    Parameters
    ----------
    source
        A PyIceberg table, or a 'namespace.table_name' identifier string,
        or an absolute path to the metadata.

        A path to a `.metadata.json` file is read without PyIceberg if
        `polars_iceberg>=0.2.0` is installed. PyIceberg is still needed for tables and
        options that this package does not support.
    snapshot_id
        The snapshot ID to scan from.
    ref
        The branch or tag to scan. A branch is read with the table's current schema,
        a tag with the schema of its snapshot.

        .. warning::
            This functionality is considered **unstable**. It may be changed
            at any point without it being considered a breaking change.
    as_of
        Scan the snapshot that was current on the main branch at this time, with its
        schema: that of the last entry at or before the time in the table's snapshot
        log. A time without such an entry, or whose snapshot has expired, is refused. A
        time without a time zone is in UTC, and a date is its midnight.

        .. warning::
            This functionality is considered **unstable**. It may be changed
            at any point without it being considered a breaking change.
    from_snapshot_id_exclusive
        The snapshot ID immediately before the first append snapshot to scan.
        Setting this or `to_snapshot_id_inclusive` enables an incremental append
        scan. If omitted, the scan starts from the oldest ancestor of the end
        snapshot.
    to_snapshot_id_inclusive
        The last snapshot ID to include in an incremental append scan. If omitted,
        the table's current snapshot is used.
    storage_options
        Extra options for the storage backends supported by `pyiceberg`.
        For cloud storages, this may include configurations for authentication etc.

        More info is available `here <https://py.iceberg.apache.org/configuration/>`__.

        Storage credentials vended by the table's catalog are used by default, and
        renewed from the catalog before they expire, so the catalog's own
        authentication must outlive the scan (e.g. PyIceberg's ``auth.type`` rather
        than a static ``token``). Credentials given here replace them.

        Not renewed: credentials vended without an expiry, and those of files on
        another cloud than the table's. The PyIceberg reader uses one set of
        credentials per table, also if the catalog vends separate ones for its
        metadata and data files.
    catalog
        PyIceberg catalog to load the table from if the provided `target`
        was a table name.

        This can also be a catalog name, which is kept in the query plan and
        resolved with `pyiceberg.catalog.load_catalog(name)` when the table is
        loaded, in the process where the query runs.

        .. warning::
            Passing a catalog name is considered **unstable**. It may be changed
            at any point without it being considered a breaking change.
    reader_override
        Overrides the reader used to read the data.

        .. warning::
            This functionality is considered **unstable**. It may be changed
            at any point without it being considered a breaking change.

        Note that this parameter should not be necessary outside of testing, as
        polars will by default automatically select the best reader.

        Available options:

        * native: Uses polars native reader. This allows for more optimizations to
          improve performance.
        * pyiceberg: Uses PyIceberg, which may support more features.
    use_metadata_statistics
        Whether to allow using statistics from Iceberg metadata files.

        .. warning::
            This functionality is considered **unstable**. It may be changed
            at any point without it being considered a breaking change.

        When a filter is present, this allows using min/max statistics present
        in the Iceberg metadata files can be used to allow the reader to skip
        scanning of metadata from data files that are guaranteed to not match
        the filter.

        If a row-count is requested (i.e. `scan_iceberg().select(pl.len())`), this
        allows returning a count directly from Iceberg metadata. Note however that
        for datasets containing position delete files, `fast_deletion_count` must
        also be enabled for this to work.

    fast_deletion_count
        Allows returning a row count calculated directly from Iceberg metadata
        for datasets that contain position delete files. This will give incorrect
        results if position delete files contain duplicated entries.

        .. warning::
            This functionality is considered **unstable**. It may be changed
            at any point without it being considered a breaking change.
    use_pyiceberg_filter
        Convert and push the filter to the planner where possible, so that it skips
        files: the `polars_iceberg` plugin, or PyIceberg.
    row_lineage
        Include the Iceberg v3 metadata columns `_row_id` and
        `_last_updated_sequence_number` in the scan. Row IDs identify rows
        across rewrites. The sequence number identifies their last update.
        Both columns are nullable Int64. Files without an assigned first row
        ID, such as those of snapshots from before the upgrade to v3, read
        null. Raises for a v1 or v2 table. Requires the `polars_iceberg`
        plugin planner (`polars_iceberg>=0.2.0`): the PyIceberg planner raises.

        .. warning::
            This functionality is considered **unstable**. It may be changed
            at any point without it being considered a breaking change.

    Returns
    -------
    LazyFrame

    Notes
    -----
    Iceberg manifest lists and manifests, and the metadata file of a scanned
    metadata path, are cached in memory for the lifetime of the process when their
    file name carries a UUID, and shared between scans with the same storage and
    catalog properties. The cache assumes that credentials taken from the
    environment stay the same for the lifetime of the process.

    Examples
    --------
    Creates a scan for an Iceberg table from local filesystem, or object store.

    >>> table_path = "file:/path/to/iceberg-table/metadata.json"
    >>> pl.scan_iceberg(table_path).collect()  # doctest: +SKIP

    Creates a scan for an Iceberg table from S3.
    See a list of supported storage options for S3 `here
    <https://py.iceberg.apache.org/configuration/#fileio>`__.

    >>> table_path = "s3://bucket/path/to/iceberg-table/metadata.json"
    >>> storage_options = {
    ...     "s3.region": "eu-central-1",
    ...     "s3.access-key-id": "THE_AWS_ACCESS_KEY_ID",
    ...     "s3.secret-access-key": "THE_AWS_SECRET_ACCESS_KEY",
    ... }
    >>> pl.scan_iceberg(
    ...     table_path, storage_options=storage_options
    ... ).collect()  # doctest: +SKIP

    Creates a scan for an Iceberg table from Azure.
    Supported options for Azure are available `here
    <https://py.iceberg.apache.org/configuration/#azure-data-lake>`__.

    Following type of table paths are supported:

    * az://<container>/<path>/metadata.json
    * adl://<container>/<path>/metadata.json
    * abfs[s]://<container>/<path>/metadata.json

    >>> table_path = "az://container/path/to/iceberg-table/metadata.json"
    >>> storage_options = {
    ...     "adlfs.account-name": "AZURE_STORAGE_ACCOUNT_NAME",
    ...     "adlfs.account-key": "AZURE_STORAGE_ACCOUNT_KEY",
    ... }
    >>> pl.scan_iceberg(
    ...     table_path, storage_options=storage_options
    ... ).collect()  # doctest: +SKIP

    Creates a scan for an Iceberg table from Google Cloud Storage.
    Supported options for GCS are available `here
    <https://py.iceberg.apache.org/configuration/#google-cloud-storage>`__.

    >>> table_path = "gs://bucket/path/to/iceberg-table/metadata.json"
    >>> storage_options = {
    ...     "gcs.project-id": "my-gcp-project",
    ...     "gcs.oauth2.token": "ya29.dr.AfM...",
    ... }
    >>> pl.scan_iceberg(
    ...     table_path, storage_options=storage_options
    ... ).collect()  # doctest: +SKIP

    Creates a scan for an Iceberg table with additional options.
    In the below example, `without_files` option is used which loads the table without
    file tracking information.

    >>> table_path = "/path/to/iceberg-table/metadata.json"
    >>> storage_options = {"py-io-impl": "pyiceberg.io.fsspec.FsspecFileIO"}
    >>> pl.scan_iceberg(
    ...     table_path, storage_options=storage_options
    ... ).collect()  # doctest: +SKIP

    Creates a scan for an Iceberg table using a specific snapshot ID.

    >>> table_path = "/path/to/iceberg-table/metadata.json"
    >>> snapshot_id = 7051579356916758811
    >>> pl.scan_iceberg(table_path, snapshot_id=snapshot_id).collect()  # doctest: +SKIP

    Creates a scan of a branch or tag, or of the table as it was at a time.

    >>> pl.scan_iceberg(table_path, ref="audit").collect()  # doctest: +SKIP
    >>> pl.scan_iceberg(
    ...     table_path, as_of=datetime(2026, 1, 1, tzinfo=timezone.utc)
    ... ).collect()  # doctest: +SKIP

    Creates an incremental append scan between two snapshots.

    >>> pl.scan_iceberg(
    ...     table_path,
    ...     from_snapshot_id_exclusive=7051579356916758811,
    ...     to_snapshot_id_inclusive=8051579356916758811,
    ... ).collect()  # doctest: +SKIP
    """
    from polars._plr import PyLazyFrame

    if reader_override is not None:
        msg = "the `reader_override` parameter of `scan_iceberg()` is considered unstable."
        issue_unstable_warning(msg)

    if fast_deletion_count is not None:
        msg = "the `fast_deletion_count` parameter of `scan_iceberg()` is considered unstable."
        issue_unstable_warning(msg)
    else:
        fast_deletion_count = False

    for name, value in (("ref", ref), ("as_of", as_of)):
        if value is not None:
            msg = f"the `{name}` parameter of `scan_iceberg()` is considered unstable."
            issue_unstable_warning(msg)

    version = _version(snapshot_id, ref, as_of)
    selected = {"snapshot_id": snapshot_id, "ref": ref, "as_of": as_of}
    if (chosen := next((k for k, v in selected.items() if v is not None), None)) and (
        from_snapshot_id_exclusive is not None or to_snapshot_id_inclusive is not None
    ):
        msg = (
            f"cannot combine `{chosen}` with `from_snapshot_id_exclusive` "
            "or `to_snapshot_id_inclusive`"
        )
        raise ValueError(msg)

    table: pyiceberg.table.Table | None = None

    if _check_for_pyiceberg(source):
        import pyiceberg.table

        if isinstance(source, pyiceberg.table.Table):
            table = source

    if isinstance(catalog, str) and (
        table is not None or "/" in str(source) or "\\" in str(source)
    ):
        msg = "a catalog name requires a table identifier as `source`"
        raise TypeError(msg)

    table_descriptor_: str | IcebergCatalogTableDescriptor | None = None

    if table is None:
        source = str(source)

        if "/" in source or "\\" in source:
            table_descriptor_ = source  # Inferred as static metadata path
        elif isinstance(catalog, str):
            issue_unstable_warning(
                "passing a catalog name to `scan_iceberg` is considered unstable."
            )
            # Resolved where the table is loaded, which may be another process.
            table_descriptor_ = IcebergCatalogTableDescriptor(
                table_identifier=source,
                catalog_config=check_catalog_name(catalog),
            )
        else:
            catalog_config, catalog_instance = (
                IcebergCatalogConfig._from_api_parameter_or_environment_default(
                    catalog,
                    fn_name="scan_iceberg",
                )
            )
            table_descriptor_ = IcebergCatalogTableDescriptor(
                table_identifier=source,
                catalog_config=catalog_config,
                catalog_=NoPickleOption(_reusable_catalog(catalog_instance)),
            )

    dataset = IcebergScanResolver(
        table=IcebergTableWrap(
            table_=NoPickleOption(table),
            table_descriptor_=table_descriptor_,
            serializer=IcebergScanTableSerializer(),
            iceberg_storage_properties=storage_options,
        ),
        snapshot_id=snapshot_id,
        from_snapshot_id_exclusive=from_snapshot_id_exclusive,
        to_snapshot_id_inclusive=to_snapshot_id_inclusive,
        reader_override=reader_override,
        use_metadata_statistics=use_metadata_statistics,
        fast_deletion_count=fast_deletion_count,
        use_pyiceberg_filter=use_pyiceberg_filter,
        row_lineage=row_lineage,
        version=version,
    )

    return wrap_ldf(PyLazyFrame.new_from_dataset_object(dataset))


def _version(
    snapshot_id: int | None, ref: str | None, as_of: datetime | date | None
) -> TableVersion | None:
    """The version of `ref` or `as_of`; at most one of the three may be given."""
    # A time is read on the main branch.
    if as_of is not None and ref == "main":
        ref = None
    given = [
        name
        for name, value in (
            ("snapshot_id", snapshot_id),
            ("ref", ref),
            ("as_of", as_of),
        )
        if value is not None
    ]
    if given == ["ref", "as_of"]:
        msg = (
            "cannot combine `ref` with `as_of`: a time is read on the main branch only"
        )
        raise ValueError(msg)
    if len(given) > 1:
        msg = f"cannot combine `{given[0]}` with `{given[1]}`"
        raise ValueError(msg)
    if ref is not None:
        if not isinstance(ref, str):
            msg = f"`ref` must be a string, got {qualified_type_name(ref)!r}"
            raise TypeError(msg)
        return ("ref", ref)
    if as_of is not None:
        if not isinstance(as_of, datetime):
            as_of = datetime.combine(as_of, time())
        return ("timestamp", datetime_to_int(as_of, "us"))
    return None


def _scan_iceberg_files(
    table: pyiceberg.table.Table,
    tasks: list[pyiceberg.table.FileScanTask],
    storage_options: StorageOptionsDict | None,
    *,
    positions: tuple[str, str] | None = None,
    descriptor: IcebergCatalogTableDescriptor | None = None,
) -> LazyFrame:
    """Scan every row of exactly the files of `tasks`, planned on `table`.

    With `positions` = (file id, position) names, each row also gets the index of its
    task in `tasks` (UInt32) and its physical position in its file, before deletes.
    With `descriptor`, another process loads the table from its catalog, instead of
    from the metadata file of `table` with the storage options only.

    Raises a `ComputeError` when collected if the native reader can't read them.
    """
    from polars._plr import PyLazyFrame

    dataset = IcebergScanResolver(
        table=IcebergTableWrap(
            table_=NoPickleOption(table),
            table_descriptor_=descriptor,
            serializer=IcebergScanTableSerializer(),
            iceberg_storage_properties=storage_options,
        ),
        snapshot_id=None,
        from_snapshot_id_exclusive=None,
        to_snapshot_id_inclusive=None,
        reader_override="native",
        use_metadata_statistics=False,
        fast_deletion_count=False,
        use_pyiceberg_filter=False,
        # A copy: the ids index this list.
        file_tasks=list(tasks),
        file_positions=positions,
    )
    return wrap_ldf(PyLazyFrame.new_from_dataset_object(dataset))


def delete_iceberg(
    target: str | pyiceberg.table.Table,
    predicate: Expr,
    *,
    storage_options: StorageOptionsDict | None = None,
) -> None:
    """
    Delete the rows matching a predicate from an Iceberg table.

    Data files whose rows all match are dropped. The other rows of data files that
    match only partly are written to new files, which replace them in the same
    snapshot (copy-on-write). Rows removed by earlier delete files stay deleted.

    With the table property `write.delete.mode` set to `merge-on-read` on an Iceberg
    v2 table, the matching rows of each such data file are instead written to a
    position delete file, and the data files stay.

    .. warning::
        This functionality is currently considered **unstable**. It may be
        changed at any point without it being considered a breaking change.

    Parameters
    ----------
    target
        Name of the table or the Table object representing an Iceberg table.
    predicate
        Boolean expression selecting the rows to delete. Rows for which it
        evaluates to null are kept, as with :meth:`DataFrame.remove`.
    storage_options
        Extra options for the storage backends supported by `pyiceberg`, used to
        read and write rewritten data files, as with :func:`scan_iceberg`.

    Notes
    -----
    Not supported yet: Iceberg v3 tables, and rewriting a data file whose delete
    files cannot be applied, such as ORC or Avro delete files.

    Examples
    --------
    >>> pl.delete_iceberg(table, pl.col("id").is_in([1, 2, 3]))  # doctest: +SKIP
    """
    from pyiceberg.catalog import load_catalog
    from pyiceberg.expressions import AlwaysFalse

    from polars.io.iceberg._delete import _delete_rows, _WriteBase
    from polars.io.iceberg._row_delta import merge_on_read
    from polars.io.iceberg._utils import predicate_to_pyiceberg_delete_filter

    issue_unstable_warning("`delete_iceberg` is considered unstable.")

    if isinstance(target, str):
        table = load_catalog().load_table(target)
    else:
        table = target

    name = ".".join(table.name())
    if table.format_version > 2:
        msg = (
            f"delete from an Iceberg v{table.format_version} table is not supported "
            f"yet: table '{name}'"
        )
        raise NotImplementedError(msg)
    by_position = merge_on_read(table, "delete")
    delete_filter = predicate_to_pyiceberg_delete_filter(predicate, table)
    if delete_filter == AlwaysFalse():
        return
    _delete_rows(
        _WriteBase.of(table, "main"),
        delete_filter,
        predicate,
        storage_options,
        refused=f"no rows of Iceberg table '{name}' were deleted",
        unknown=(
            f"rows of Iceberg table '{name}' may have been deleted (commit state "
            "unknown)"
        ),
        merge_on_read=by_position,
    )


def _catalog_table_wrap(
    identifier: tuple[str, ...],
    catalog: IcebergCatalogConfig | str,
    catalog_instance: pyiceberg.catalog.Catalog | None,
    *,
    storage_options: StorageOptionsDict | None,
    display_name: str,
) -> IcebergTableWrap:
    """
    The not yet loaded catalog table, for SQL catalogs; scans may share it.

    `catalog` is the catalog's config, or the name to resolve it by.
    """
    return IcebergTableWrap(
        table_=NoPickleOption(None),
        table_descriptor_=IcebergCatalogTableDescriptor(
            table_identifier=identifier,
            catalog_config=catalog,
            catalog_=NoPickleOption(_reusable_catalog(catalog_instance)),
            display_name=display_name,
        ),
        serializer=IcebergScanTableSerializer(),
        iceberg_storage_properties=storage_options,
    )


def _scan_loaded_table(
    table: pyiceberg.table.Table,
    storage_options: StorageOptionsDict | None,
    version: TableVersion | None = None,
) -> LazyFrame:
    """Lazily scan a loaded table, as of `version`."""
    wrap = IcebergTableWrap(
        table_=NoPickleOption(table),
        table_descriptor_=None,
        serializer=IcebergScanTableSerializer(),
        iceberg_storage_properties=storage_options,
    )
    return _scan_catalog_table(wrap, version)


def _scan_catalog_table(
    table: IcebergTableWrap, version: TableVersion | None = None
) -> LazyFrame:
    """Lazily scan a catalog table, as of `version` (resolved where the table loads)."""
    from polars._plr import PyLazyFrame

    dataset = IcebergScanResolver(
        table=table,
        snapshot_id=None,
        from_snapshot_id_exclusive=None,
        to_snapshot_id_inclusive=None,
        reader_override=None,
        use_metadata_statistics=True,
        fast_deletion_count=False,
        use_pyiceberg_filter=True,
        version=version,
    )
    return wrap_ldf(PyLazyFrame.new_from_dataset_object(dataset))
