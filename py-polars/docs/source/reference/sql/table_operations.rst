Table Operations
================

.. list-table::
   :header-rows: 1
   :widths: 20 60

   * - Function
     - Description
   * - :ref:`ALTER TABLE <alter_table>`
     - Change the columns, properties or partitioning of a table in an attached catalog.
   * - :ref:`ATTACH <attach>`
     - Attach an Iceberg REST catalog, to read its tables.
   * - :ref:`CALL <call>`
     - Run a maintenance procedure on a table in an attached catalog.
   * - :ref:`COPY <copy>`
     - Write the result of a query, or a table, to a file, or add the rows of a file to a table.
   * - :ref:`CREATE MACRO <create_macro>`
     - Create a named expression or query with parameters.
   * - :ref:`CREATE SCHEMA <create_schema>`
     - Create a namespace in an attached catalog.
   * - :ref:`CREATE TABLE <create_table>`
     - Create a new table and its columns from a SQL query executed against an existing table.
   * - :ref:`CREATE VIEW <create_view>`
     - Create a named query that is run each time it is read.
   * - :ref:`DELETE FROM <delete_from_table>`
     - Remove specific rows of data from a table using an (optional) constraint.
   * - :ref:`DESCRIBE <describe>`
     - Returns the column names and types of a table, view, file or query.
   * - :ref:`DETACH <detach>`
     - Detach a catalog attached with ``ATTACH``.
   * - :ref:`DROP MACRO <drop_macro>`
     - Deletes the specified macro.
   * - :ref:`DROP SCHEMA <drop_schema>`
     - Drop an empty namespace of an attached catalog.
   * - :ref:`DROP TABLES <drop_tables>`
     - Deletes the specified table, unregistering it.
   * - :ref:`DROP VIEW <drop_view>`
     - Deletes the specified view.
   * - :ref:`EXPLAIN <explain>`
     - Returns the Polars execution plan for a given SQL query.
   * - :ref:`INSERT <insert>`
     - Append rows to a table, or replace its rows.
   * - :ref:`MERGE <merge>`
     - Update, delete and insert rows of a table in an attached catalog from a source.
   * - :ref:`SET <set>`
     - Choose what ``INSERT OVERWRITE`` of a table in an attached catalog replaces.
   * - :ref:`SHOW FUNCTIONS <show_functions>`
     - Returns the names of the SQL functions, optionally those that match a pattern.
   * - :ref:`SHOW SCHEMAS <show_schemas>`
     - Lists the schemas (namespaces) of the attached catalogs.
   * - :ref:`SHOW TABLES <show_tables>`
     - Lists the tables and views registered in the context, or the tables in a catalog schema.
   * - :ref:`INFORMATION_SCHEMA.COLUMNS <information_schema_columns>`
     - A table with a row per column of each table and view registered in the given context.
   * - :ref:`GENERATE_SERIES <generate_series_table_func>`
     - Create a table with one column of values from start to stop, stop included.
   * - :ref:`RANGE <range_table_func>`
     - Create a table with one column of values from start to stop, stop not included.
   * - :ref:`UNNEST <unnest_table_func>`
     - Unnest one or more arrays as columns in a new table object.
   * - :ref:`TRUNCATE <truncate>`
     - Remove all data from a table without actually deleting it.
   * - :ref:`UPDATE <update>`
     - Change rows of a table.
   * - :ref:`USE <use>`
     - Set the default catalog and the current namespace.


.. _alter_table:

ALTER TABLE
-----------
Change a table of a catalog attached with :meth:`SQLContext.register_catalog`, with the
name resolved as in a query. Each statement makes one change, in one commit:

* ``ADD [COLUMN] [IF NOT EXISTS] <name> <type>`` adds a nullable column (``NOT NULL`` is not
  supported, as the existing rows have no value for it);
* ``DROP [COLUMN] [IF EXISTS] <name>`` drops a column (not one that a partition spec of
  the table partitions by, also an older one, nor one that the table's sort order sorts by);
* ``RENAME COLUMN <name> TO <new_name>`` renames a column, keeping its data;
* ``ALTER COLUMN <name> [SET DATA] TYPE <type>`` changes a column's type, as the catalog
  allows (such as ``INT`` to ``BIGINT``, ``FLOAT`` to ``DOUBLE``, or a wider ``DECIMAL``);
* ``ALTER COLUMN <name> DROP NOT NULL`` makes a column nullable;
* ``SET TBLPROPERTIES ('key' = value, ...)`` sets table properties;
* ``SET PARTITIONED BY (<field>, ...)`` sets how new data is partitioned, with the fields of
  ``CREATE TABLE ... PARTITION BY``, in the order written;
* ``RESET PARTITIONED BY`` stops partitioning new data;
* ``SET SORTED BY (<field> [ASC | DESC] [NULLS FIRST | LAST], ...)`` sets how new data is
  sorted, with fields as in ``PARTITION BY``, in the order written (``truncate`` also takes
  decimals);
* ``RESET SORTED BY`` stops sorting new data;
* ``CREATE TAG [IF NOT EXISTS] <name> [AS OF VERSION <snapshot_id>] [RETAIN <n> <unit>]``
  names a snapshot, by default the current one;
* ``CREATE BRANCH [IF NOT EXISTS] <name> [AS OF VERSION <snapshot_id>] [RETAIN <n> <unit>]
  [WITH SNAPSHOT RETENTION <retention>]`` starts a branch at a snapshot, by default the
  current one;
* ``[CREATE OR] REPLACE TAG | BRANCH <name> ...``, with the options of ``CREATE``, points a
  tag or branch at a snapshot, by default also the current one, and can change its
  retention;
* ``DROP TAG | BRANCH [IF EXISTS] <name>`` drops a tag or branch.

Changing the partitioning only changes the table's metadata. Existing data files keep the
partitioning they were written with, and later writes use the new one. A field that the
table had before keeps its name, and an older spec with the same fields is used again. A
statement adds at most one time transform (``year``, ``month``, ``day`` or ``hour``) per
column. Time fields the table has can stay.
Iceberg v1 tables are not supported: upgrade them to v2 first.

Changing the sort order also only changes the table's metadata. Later SQL writes (also
``DELETE``, ``UPDATE`` and ``MERGE``, which rewrite data files) and ``sink_iceberg`` sort
their data by the new order. A field without ``NULLS FIRST`` or ``NULLS LAST`` takes the null order of
``ORDER BY``: nulls last for ``ASC``, first for ``DESC``. Engines differ in this default, so
state the null order in statements that other engines also run. An older sort order with the
same fields is used again.

Tag and branch names are identifiers and keep their case. Quote a name that starts with a
digit or has characters other than letters, digits and ``_``.

* ``CREATE`` fails if a tag or branch has the name, unless with ``IF NOT EXISTS``.
* ``REPLACE`` and ``DROP`` fail if the name is a ref of the other kind.
* ``REPLACE`` keeps the retention the statement does not set. To change only the retention,
  give the ref's own snapshot with ``AS OF VERSION``.
* The ``main`` branch cannot be replaced or dropped, and no tag can take its name.
* ``RETAIN`` sets how long the ref is kept, in ``DAYS``, ``HOURS`` or ``MINUTES``, counted
  from its snapshot's time. A ref on an older snapshot can go at the next expiry.
* ``WITH SNAPSHOT RETENTION`` sets how many snapshots a branch keeps (``<n> SNAPSHOTS``),
  for how long (``<n> <unit>``), or both, in that order.

Retention is only stored: ``CALL expire_snapshots``, or another engine, expires the
snapshots. A table without snapshots has nothing to tag or branch.

Read a tag or branch with ``FOR VERSION AS OF '<name>'`` or as ``<table>.tag_<name>`` /
``<table>.branch_<name>`` (see :ref:`time travel <time_travel>`). The ``$refs`` table lists
them with their snapshots. ``INSERT``, ``UPDATE``, ``DELETE``, ``MERGE`` and ``TRUNCATE`` on
``<table>.branch_<name>``, or on ``<table> FOR VERSION AS OF '<name>'``, change that branch
only. Otherwise they change the ``main`` branch. A tag cannot be written.

Column names are case-sensitive and name top-level columns. ``SET PARTITIONED BY`` and
``SET SORTED BY`` also take fields of struct columns (``s.f``), as
``CREATE TABLE ... PARTITION BY`` does.
``ALTER TABLE IF EXISTS`` does nothing if the table does not exist.

**Example:**

.. code-block:: sql

    ALTER TABLE lake.sales.orders ADD COLUMN discount DOUBLE
    ALTER TABLE lake.sales.orders RENAME COLUMN qty TO quantity
    ALTER TABLE lake.sales.orders ALTER COLUMN quantity SET DATA TYPE BIGINT
    ALTER TABLE lake.sales.orders SET TBLPROPERTIES ('owner' = 'finance')
    ALTER TABLE lake.sales.orders SET PARTITIONED BY (month(ordered_at), bucket(16, id))
    ALTER TABLE lake.sales.orders RESET PARTITIONED BY
    ALTER TABLE lake.sales.orders SET SORTED BY (customer_id, ordered_at DESC NULLS LAST)
    ALTER TABLE lake.sales.orders RESET SORTED BY
    ALTER TABLE lake.sales.orders CREATE TAG "end-of-quarter" RETAIN 365 DAYS
    ALTER TABLE lake.sales.orders CREATE BRANCH audit WITH SNAPSHOT RETENTION 3 SNAPSHOTS
    ALTER TABLE lake.sales.orders DROP TAG IF EXISTS "end-of-quarter"

.. _attach:

ATTACH
------
Attach an Iceberg REST catalog, to read its tables. This functionality is considered **unstable**.

.. code-block:: sql

    ATTACH [OR REPLACE | IF NOT EXISTS] '<warehouse>' AS <name> (
        TYPE iceberg, CATALOG '<entry>' [, AUTHORIZATION_TYPE ...] [, ACCESS_DELEGATION_MODE 'none']
    )
    ATTACH [OR REPLACE | IF NOT EXISTS] '<warehouse>' AS <name> (
        TYPE iceberg, URI '<address>'
        [, TOKEN '<token>'
         | , AUTHORIZATION_TYPE 'sigv4', SIGV4_SERVICE '<service>', SIGV4_REGION '<region>']
        [, ACCESS_DELEGATION_MODE 'none']
    )

* ``<warehouse>`` is the name of the warehouse in the catalog, or ``''`` for its default. With
  ``CATALOG``, ``''`` takes it from the entry, or from ``POLARS_ICEBERG_REST_WAREHOUSE`` for
  ``'default'``, if set there.
* ``URI`` is the address of the catalog, before ``/v1/config``.
* ``CATALOG '<entry>'`` is a catalog of the file ``catalogs.toml`` (see below).
* ``CATALOG 'default'`` takes the address from ``POLARS_ICEBERG_REST_URI`` and the token, if the catalog
  needs one, from ``POLARS_ICEBERG_REST_TOKEN``. The options ``AUTHORIZATION_TYPE``, ``SIGV4_SERVICE``,
  ``SIGV4_REGION`` and ``ACCESS_DELEGATION_MODE`` have a variable of this form too. If
  ``POLARS_ICEBERG_REST_URI`` is not set, it is the entry ``[default]`` of ``catalogs.toml``, and
  none of these variables is used.
* ``TOKEN`` is for development and tests, as other programs may log the SQL text. Polars does not renew it.
* ``AUTHORIZATION_TYPE 'sigv4'`` signs the requests with the AWS credentials of the environment or your
  profile, for Glue (``SIGV4_SERVICE 'glue'``) and S3 Tables (``'s3tables'``). The catalog
  sees your access key ID and session token, but not the secret key.
* ``AUTHORIZATION_TYPE 'oauth2'`` gets tokens from a login server and renews them. It needs a
  ``CATALOG``, with these variables for ``'default'``:

  * ``POLARS_ICEBERG_REST_OAUTH2_SERVER_URI``: the address of the login server.
  * ``POLARS_ICEBERG_REST_CLIENT_SECRET``, and ``POLARS_ICEBERG_REST_CLIENT_ID`` if the server needs it.
  * ``POLARS_ICEBERG_REST_OAUTH2_SCOPE``: the scope, if the server needs one.

* Polars reads the tables with the storage credentials that the catalog sends, and renews them. If the
  catalog sends none, or with ``ACCESS_DELEGATION_MODE 'none'``, they come from the environment, as for
  ``read_parquet`` in SQL.
* Credentials are sent over ``https``, or to this machine. ``POLARS_ICEBERG_REST_ALLOW_HTTP=true``, or
  ``allow_http = true`` in the entry of the catalog, also allows ``http`` when set at ``ATTACH``. The
  storage credentials of a catalog on ``http`` may go over ``http`` too.
* Attach only catalogs that you trust: a catalog can name any file, also one on this machine.
* Tables can only be read. Use :meth:`SQLContext.register_catalog` to write.
* Read another state with ``FOR VERSION AS OF`` a snapshot ID, branch or tag, or
  ``FOR TIMESTAMP AS OF``, with the rules of ``read_iceberg``.
* To see a table's history, read ``lake.sales."orders$snapshots"``, or ``$history``, ``$refs`` or
  ``$metadata_log_entries``. Other metadata tables are not supported yet.
* :ref:`SHOW TABLES <show_tables>` and :ref:`SHOW SCHEMAS <show_schemas>` list the catalog.

**catalogs.toml** holds catalogs with their logins, so that no secret is in SQL. Polars reads it at
``ATTACH`` only: use ``ATTACH OR REPLACE`` after a change.
It is ``~/.config/polars/catalogs.toml`` on Linux (in ``XDG_CONFIG_HOME``, if set),
``~/Library/Application Support/polars/catalogs.toml`` on macOS and
``%LOCALAPPDATA%\polars\catalogs.toml`` on Windows. ``POLARS_CATALOGS_FILE`` names another file, by
its full path or from ``~``, and turns it off when empty.

.. code-block:: toml

    [prod]
    uri = "https://catalog.example.com/iceberg"
    authorization_type = "oauth2"
    oauth2_server_uri = "https://login.example.com/oauth/tokens"
    client_id = "my-id"
    client_secret = { env = "PROD_SECRET" }

    [dev]
    uri = "http://lakekeeper:8181/catalog"
    token = "dev-token"
    allow_http = true

* The keys are the options of ``ATTACH`` in lower case, those shown here, ``oauth2_scope`` and ``warehouse``.
  Options in SQL win.
* ``token``, ``client_id`` and ``client_secret`` take a string, or ``{ env = "<variable>" }``.
* The ``POLARS_ICEBERG_REST_*`` variables are not used for an entry, except ``_ALLOW_HTTP``, which
  ``allow_http`` replaces.
* An entry has no storage login. Two entries cannot use two AWS logins.
* Keep the file private. On Linux and macOS, a file that every user can change is refused.

**Example:**

.. code-block:: sql

    ATTACH 'demo' AS lake (TYPE iceberg, URI 'http://localhost:8181/catalog')
    SELECT * FROM lake.sales.orders

    ATTACH 'sales' AS main (TYPE iceberg, CATALOG 'default')
    SELECT * FROM main.public.orders

    ATTACH 'analytics' AS prod (TYPE iceberg, CATALOG 'prod')
    SELECT * FROM prod.sales.orders

    ATTACH '<account number>' AS glue (
        TYPE iceberg, URI 'https://glue.eu-west-1.amazonaws.com/iceberg',
        AUTHORIZATION_TYPE 'sigv4', SIGV4_SERVICE 'glue', SIGV4_REGION 'eu-west-1'
    )
    SELECT * FROM glue.sales.orders

.. _call:

CALL
----
Run a procedure on a table of a catalog attached with
:meth:`SQLContext.register_catalog`. A ``CALL`` returns a result row.

.. code-block:: sql

    CALL [<catalog>.]system.<procedure>(<arguments>)

* Without ``<catalog>``, the default catalog is used.
* Arguments are given in order, or by name as ``name => value``.
* Argument values are literals: strings, integers, booleans, ``NULL``, ``map('k', 'v')``,
  ``array('a', 'b')`` or ``array(1, 2)``.
* The ``table`` argument is a string with the table's name in that catalog: ``'ns.t'`` or
  ``'t'``. It may start with the catalog's name. ``'t'`` is a table in the current namespace
  (see :ref:`USE <use>`) for the default catalog, and in the ``default_namespace`` for another
  catalog.

**add_files**

Adds existing Parquet files to a table in one commit, as an ``append`` snapshot. The files
are not copied: the table refers to them where they are, and from then on owns them.
Snapshot expiry, ``DROP TABLE ... PURGE`` and rewrites that replace them can delete them.
Only the files' footers are read. To copy the rows instead, use
``INSERT INTO <table> SELECT * FROM read_parquet('<files>')``.

.. list-table::
   :header-rows: 1
   :widths: 20 60

   * - Argument
     - Description
   * - ``table``
     - The table. Required.
   * - ``source_table``
     - ``'parquet.`<path>`'``: a folder, or one file. Required. Files and folders whose
       names start with ``_`` or ``.`` are skipped, except ``_col=value`` folders. A path
       without a scheme is a local path, made absolute. ``?`` and ``#`` are not supported
       in the path.
   * - ``partition_filter``
     - Not supported yet.
   * - ``check_duplicate_files``
     - ``TRUE`` refuses files the table already refers to. Default: ``TRUE``.
   * - ``parallelism``
     - Accepted. Has no effect.

A file's partition value is never guessed:

* Files directly in the folder: the file's column statistics must prove one value per
  partition field, or that the column is NULL in every row. A file whose statistics are
  missing, that mixes NULL with values, or whose partition column is a floating-point
  column, is refused.
* Files in ``col=value`` folders, as written for Hive tables: the folders give the value,
  for a table partitioned by those columns as they are (identity). Values are strings,
  integers, booleans, dates (``2024-06-01``), timestamps (``2024-06-01 10:00:00``, with
  an offset such as ``+01:00`` for a timestamp with time zone) or decimals, written
  exactly. ``__HIVE_DEFAULT_PARTITION__`` is NULL. If a file also holds
  the column, its statistics must agree with the folder. A file may leave the column out
  only if it is an optional top-level column.

Files must not have Iceberg field ids, and their columns must fit the table's schema. The
table's name mapping is set if it has none, as the files are read by column name. A name
mapping the table has must map the files' columns as its schema does. Catalogs that do not
allow that table property refuse the ``CALL``. It
returns ``added_files_count`` and ``changed_partition_count``, the latter from the snapshot
summary, NULL when the summary has none. A folder without files is refused, as a mistyped
path on object storage lists as empty. Files are listed and read with the catalog's
storage configuration for the table. They may be outside the table's location, but the
catalog's credentials then may not reach them. Iceberg v3 tables are not supported yet.

**Example:**

.. code-block:: sql

    -- Add the Parquet files in a landing folder to table `orders` in namespace `sales`
    -- of catalog `lake`, without copying them.
    CALL lake.system.add_files('sales.orders', 'parquet.`s3://bucket/landing/2024-06`')

    -- A Hive-style folder: `.../region=eu/part-0.parquet`, for a table partitioned by
    -- `region`.
    CALL lake.system.add_files(
        table => 'sales.orders',
        source_table => 'parquet.`s3://bucket/hive/orders`'
    )

**expire_snapshots**

Removes old snapshots in one commit, then deletes the files that only they referenced:
data and delete files, manifests, manifest lists and statistics files. Time travel to a
removed snapshot fails afterwards.

.. list-table::
   :header-rows: 1
   :widths: 20 60

   * - Argument
     - Description
   * - ``table``
     - The table. Required.
   * - ``older_than``
     - Snapshots older than this go, unless a ref keeps them. A timestamp, as in
       ``FOR TIMESTAMP AS OF``: without an offset, UTC. Default: now minus
       ``history.expire.max-snapshot-age-ms`` (default 5 days).
   * - ``retain_last``
     - The number of a branch's newest snapshots it keeps whatever their age, at least 1.
       Default: ``history.expire.min-snapshots-to-keep`` (default 1).
   * - ``max_concurrent_deletes``
     - Accepted. Has no effect.
   * - ``stream_results``
     - Accepted. Has no effect.
   * - ``snapshot_ids``
     - Snapshots to remove as well, whatever their age, such as ``array(5781943012)``.
       The snapshot of a kept branch or tag cannot be removed.
   * - ``clean_expired_metadata``
     - ``true`` is not supported yet.

A branch's or tag's own retention (``RETAIN``, ``WITH SNAPSHOT RETENTION``) overrides
``older_than`` and ``retain_last``. A branch or tag older than its ``RETAIN`` (or
``history.expire.max-ref-age-ms``) is removed, never ``main``. Otherwise a tag keeps its
snapshot. Snapshots
that no branch or tag reaches are kept while newer than ``older_than``. A table with
``gc.enabled`` set to false is refused. If another writer moves a branch or tag meanwhile,
the snapshots are chosen again. A branch or tag created meanwhile on a snapshot being
removed can be lost, and a file added again meanwhile (``add_files``) can be deleted: do
neither while snapshots expire. Keep ``older_than`` before the start of any read or write
still running on the table: those may still use the snapshots it removes.

It returns ``deleted_data_files_count``, ``deleted_position_delete_files_count``,
``deleted_equality_delete_files_count``, ``deleted_manifest_files_count``,
``deleted_manifest_lists_count`` and ``deleted_statistics_files_count``. Files are deleted
after the commit, best effort: a file that cannot be deleted is left in place, with a
warning.

**Example:**

.. code-block:: sql

    -- Remove the snapshots of `sales.orders` older than November, keeping at least the
    -- ten newest of each branch, and delete the files only they used.
    CALL lake.system.expire_snapshots(
      table => 'sales.orders',
      older_than => TIMESTAMP '2026-11-01 00:00:00',
      retain_last => 10
    )

**remove_orphan_files**

Deletes the files under the table location that the table no longer references, such as
files of failed writes. A file is referenced if a snapshot uses it (data and delete files,
manifests, manifest lists), or it is a metadata file of the log or a statistics file.

.. list-table::
   :header-rows: 1
   :widths: 20 60

   * - Argument
     - Description
   * - ``table``
     - The table. Required.
   * - ``older_than``
     - Only files modified before this go. A timestamp, as in ``FOR TIMESTAMP AS OF``:
       without an offset, UTC. Default: 3 days ago. It must be at least 24 hours ago,
       except with ``dry_run``.
   * - ``location``
     - The directory to clean: the table location or a directory below it. Default: the
       table location.
   * - ``dry_run``
     - ``true`` lists the files that would go, and deletes nothing. Default: ``false``.
   * - ``equal_schemes``, ``equal_authorities``
     - Schemes and authorities that name the same storage, such as
       ``map('s3a,s3n', 's3')`` (the default for ``equal_schemes``).
   * - ``prefix_mismatch_mode``
     - For a file with the path of a referenced file under another scheme or authority:
       ``'ERROR'`` (the default) refuses the ``CALL``, ``'IGNORE'`` keeps the file.
   * - ``max_concurrent_deletes``, ``prefix_listing``, ``stream_results``
     - Accepted. Have no effect.

Files and directories whose names start with ``_`` or ``.`` are kept. A table with
``gc.enabled`` set to false is refused. Keep ``older_than`` before the start of any write
still running on the table, and do not run ``add_files`` while orphan files are removed:
their files may not be referenced yet.

It returns ``orphan_file_location``: one row per file deleted, or with ``dry_run``, per
file that would be. A file that cannot be deleted is left in place, with a warning.

**Example:**

.. code-block:: sql

    -- List what would go, then delete the files of `sales.orders` that it does not use
    -- and that are older than a week.
    CALL lake.system.remove_orphan_files(table => 'sales.orders', dry_run => true)
    CALL lake.system.remove_orphan_files(
      table => 'sales.orders',
      older_than => TIMESTAMP '2026-11-19 00:00:00'
    )

**rewrite_data_files**

Compacts the data files of a table in one commit, as a ``replace`` snapshot. Small files
are combined, and large ones split, into files of about the target size. Sizes are
estimated from the files read: files that another writer compressed differently can take
a second ``CALL`` to reach the target size. The rows stay the
same: rows that delete files removed are not written again. The new files are written
under the table's current partition spec and sorted by its sort order. Delete files stay.
Files are selected as Iceberg's ``binpack`` strategy does: per partition, a group of files is
rewritten when it has enough small or large files, or files with many deleted rows.

.. list-table::
   :header-rows: 1
   :widths: 20 60

   * - Argument
     - Description
   * - ``table``
     - The table. Required.
   * - ``strategy``
     - ``'binpack'``. Default: ``'binpack'``. ``'sort'`` is not supported yet.
   * - ``sort_order``
     - Not supported yet.
   * - ``options``
     - A ``map('key', 'value', ...)`` of these options:

       * ``rewrite-all``: ``'true'`` rewrites every selected file. Default: ``'false'``.
       * ``target-file-size-bytes``: the size of the new files. Default: the table's
         ``write.target-file-size-bytes``, else 512 MB.
       * ``min-file-size-bytes``, ``max-file-size-bytes``: files outside this range are
         rewritten. Default: 75% and 180% of the target size.
       * ``min-input-files``: the number of such files in a group that is enough for a
         rewrite. Default: 5.
       * ``max-file-group-size-bytes``, ``max-file-group-input-files``: the largest group
         rewritten together. Default: 100 GB, no limit.
       * ``delete-file-threshold``: files with at least this many delete files are
         rewritten. Default: no limit.
       * ``delete-ratio-threshold``: files with at least this share of deleted rows are
         rewritten. Default: 0.3.
   * - ``where``
     - A condition as a string. Only the files that may hold a matching row are
       considered, and they are rewritten whole. ``where`` is a reserved word: give it in
       position, or as ``"where" => '...'``.

It returns ``rewritten_data_files_count``, ``added_data_files_count``,
``rewritten_bytes_count``, ``failed_data_files_count`` and ``removed_delete_files_count``.
The last two are always 0. If no group needs a rewrite, nothing is committed and the counts
are 0. Concurrent appends do not conflict with a compaction. A concurrent change to a
rewritten file, such as a delete, makes it fail. Iceberg v3 tables, and position delete
files that are not of one data file, are not supported yet.

**Example:**

.. code-block:: sql

    -- Compact every data file of table `orders` in namespace `sales` of catalog `lake`,
    -- partition by partition, into files of about 128 MB.
    CALL lake.system.rewrite_data_files(
        table => 'sales.orders',
        options => map('rewrite-all', 'true', 'target-file-size-bytes', '134217728')
    )

    -- Only the files that may hold rows of 2024, by position: the strategy, no sort
    -- order, no options, then the condition.
    CALL lake.system.rewrite_data_files(
        'sales.orders', 'binpack', NULL, NULL, 'ordered_at >= ''2024-01-01'''
    )

**rewrite_manifests**

Rewrites the data manifests of a table in one commit, as a ``replace`` snapshot. The rows
and data files stay the same. The new manifests are sorted by partition and about
``commit.manifest.target-size-bytes`` in size (default 8 MB), so queries skip more of them.
Delete manifests are not changed.

.. list-table::
   :header-rows: 1
   :widths: 20 60

   * - Argument
     - Description
   * - ``table``
     - The table. Required.
   * - ``use_caching``
     - Accepted. Has no effect.
   * - ``spec_id``
     - The partition spec whose manifests are rewritten. Default: the current spec.
   * - ``sort_by``
     - Not supported yet.

It returns ``rewritten_manifests_count`` and ``added_manifests_count``. If there is nothing
to rewrite (no data manifests, or one small enough), nothing is committed and both counts
are 0. Iceberg v3 tables are not supported yet.

**Example:**

.. code-block:: sql

    -- Table `orders` in namespace `sales` of catalog `lake`: rewrite the data manifests of
    -- its current partition spec into fewer manifests, sorted by partition. Rows and data
    -- files stay the same.
    CALL lake.system.rewrite_manifests(table => 'sales.orders')

    -- The same table, given by position. Only the manifests of partition spec 0 are
    -- rewritten, e.g. those written before the table's partitioning changed. Other specs'
    -- manifests stay as they are.
    CALL lake.system.rewrite_manifests('sales.orders', spec_id => 0)

.. _copy:

COPY
----
Write the result of a query, or a table, to a file. :meth:`SQLContext.execute` returns a
``LazyFrame`` that writes the file once it is collected; collecting it gives an empty frame.
``COPY <table> FROM '<file>'`` adds the rows of a file to a table instead, see below.

The format is the one that ``FORMAT`` names, or else the one of the file extension: ``csv``;
``parquet``; ``ipc``, ``arrow`` or ``feather``; ``ndjson`` or ``jsonl``. A CSV file takes the
options ``HEADER`` (written unless set to ``false``), ``DELIMITER``, ``NULL`` and ``QUOTE``.
The path can be a cloud URL, and a leading ``~`` is the home directory.

The directory of the file must exist, and an existing file is replaced. If the query fails
while it runs, a partial file can be left behind, also in the place of a file that existed.

Writing files can be turned off with ``SQLContext(allow_file_writes=False)``.

``COPY <table> [(<column>, ...)] FROM '<file>'`` adds the rows of the file to a registered
table, as :ref:`INSERT <insert>` does: the file's columns go by position into the listed
columns, or into all of them, and the other columns get NULL. As in Postgres, the file is read
at the ``COPY``, so a missing file or a value that does not fit fails there and leaves the
table as it was. The format is chosen as for ``COPY ... TO``. The path names one file: a
directory is refused, and a CSV path is not a glob.

- A CSV file is read into the types of the columns, by position. ``HEADER`` is ``false``
  unless given, as in Postgres; ``HEADER true`` skips the first line, whatever its names.
  ``DELIMITER`` and ``QUOTE`` set the separator and the quote character.
- In a CSV file, an unquoted empty field is NULL and a quoted ``""`` is an empty string. With
  ``NULL '<marker>'``, the marker is NULL, and an empty field of a text column is an empty
  string.
- The CSV file is parsed as ``read_csv`` parses it, which accepts more than Postgres does: a
  quoted marker is NULL too, an empty field of a column of another type is NULL, a row with
  too few fields is filled with NULLs, a number too large for a ``REAL`` or ``DOUBLE`` column
  is infinite, and booleans are ``true`` and ``false`` only.
- A file of another format keeps its own column types, which convert as in ``INSERT``.
- ``COPY ... FROM STDIN`` is not supported. Reading files can be turned off with
  ``SQLContext(allow_file_reads=False)``.

**Example:**

.. code-block:: sql

    COPY (SELECT region, SUM(amount) AS total FROM sales GROUP BY region) TO 'totals.parquet'
    COPY sales (region, amount) TO 'sales.csv'
    COPY sales TO 'sales.txt' (FORMAT csv, DELIMITER '|', HEADER false)
    COPY sales FROM 'sales.csv' (HEADER true)
    COPY contacts (id, name, phone) FROM 'contacts.csv' (FORMAT csv, HEADER true, NULL '\N')

.. _create_macro:

CREATE MACRO
------------
Create a macro: a named expression with parameters (a scalar macro), or a named query with
parameters (a table macro, with ``AS TABLE``). A call is replaced by the body of the macro,
with the parameters replaced by the arguments. ``CREATE FUNCTION`` is the same statement.

- A parameter can have a default (``b := 5``); a call can give arguments by name (``b := 1``).
- A macro can have several definitions, for different numbers of arguments.
- A scalar macro is called like a function; a table macro is called in ``FROM``.
- Outside subqueries, the body of a scalar macro can only use its parameters.
- An argument that reads columns cannot be used in a subquery of the macro body.
- ``OR REPLACE`` replaces an existing macro. ``TEMP``/``TEMPORARY`` is accepted; every
  macro lives in its context. A view uses the macros as they are when it is read.

**Example:**

.. code-block:: sql

    CREATE MACRO add_tax(amount, rate := 0.21) AS amount * (1 + rate)
    CREATE MACRO clamp(a) AS greatest(a, 0),
        (a, hi) AS least(greatest(a, 0), hi)
    CREATE MACRO orders_since(d) AS TABLE SELECT * FROM orders WHERE order_date >= d

    SELECT add_tax(amount), add_tax(amount, rate := 0.09) FROM orders
    SELECT * FROM orders_since('2024-01-01')

.. _create_schema:

CREATE SCHEMA
-------------
Create a namespace in a catalog attached with :meth:`SQLContext.register_catalog`. A name
that starts with an attached catalog is a namespace of that catalog; any other name is one
of the default catalog, not under its ``default_namespace``. An existing namespace raises an
error unless ``IF NOT EXISTS`` is given, which leaves it as it is. ``WITH (...)`` sets the
namespace's properties, such as ``'location'``, where its tables go by default; the catalog
decides which properties it keeps and uses.

**Example:**

.. code-block:: sql

    CREATE SCHEMA lake.sales
    CREATE SCHEMA IF NOT EXISTS lake.sales WITH ('location' = 's3://bucket/sales')

.. _create_table:

CREATE TABLE
------------
Create a new table from a sequence of column definitions,
a SQL query executed against an existing table, or create
an empty table from the schema of an existing table.

**Example:**

.. code-block:: sql

    CREATE TABLE tbl(colx VARCHAR, coly DATE, colz ARRAY<DOUBLE>, cols STRUCT<a INT, b VARCHAR>)

.. code-block:: sql

    CREATE TABLE new_table AS
    SELECT * FROM existing_table WHERE value > 42

.. code-block:: sql

    CREATE TABLE new_table LIKE existing_table

**Existing tables:** a table of the same name, registered or created by SQL, is an error,
unless ``IF NOT EXISTS`` (leave it as it is) or ``OR REPLACE`` (replace it) is given. The
query of ``OR REPLACE`` can read the table it replaces. A view of that name is never
replaced. Postgres has no ``CREATE OR REPLACE TABLE``; there, use ``DROP TABLE IF EXISTS``
first, which works here too.

.. code-block:: sql

    CREATE OR REPLACE TABLE staging AS
    SELECT * FROM staging WHERE value > 42

**Temporary tables:** ``CREATE TEMP TABLE`` (or ``TEMPORARY``) always registers the
table in the context, also when a default catalog is attached, where ``CREATE TABLE``
creates a catalog table.

.. code-block:: sql

    CREATE OR REPLACE TEMP TABLE staging AS
    SELECT * FROM existing_table WHERE value > 42

**Catalog tables:** with an attached Iceberg catalog (see
:meth:`SQLContext.register_catalog`), a name that resolves to the catalog, as in a query,
creates the table in the catalog.

.. code-block:: sql

    CREATE TABLE lake.sales.orders (
        id BIGINT NOT NULL, region VARCHAR, ordered_at TIMESTAMP, amount DECIMAL(10, 2)
    )
    WITH ('format-version' = 2)

.. code-block:: sql

    CREATE TABLE IF NOT EXISTS lake.sales.big_orders
    LOCATION 's3://bucket/big_orders'
    PARTITION BY (region, day(ordered_at), bucket(16, id))
    AS SELECT * FROM lake.sales.orders WHERE amount > 1000

- ``NOT NULL`` makes a column a required field; other constraints are not supported.
- ``PARTITION BY (...)`` sets the partition spec: a column (identity), ``year``,
  ``month``, ``day`` or ``hour`` of a column, ``bucket(N, column)`` or
  ``truncate(W, column)``. A column can also be a field of a struct column: ``s.f`` or
  ``"s"."f"`` is field ``f`` of struct ``s``, never a table-qualified column, and
  ``"s.f"`` is a column named ``s.f``. ``DELETE`` and ``UPDATE`` conditions can use such a
  field only when its struct column is ``NOT NULL``, so not one level deeper, and not in a
  table created with ``AS SELECT``. ``PARTITIONED BY (column, ...)`` takes top-level column
  names only.
- ``LOCATION`` (or the ``'location'`` option) sets the table location; the other
  ``WITH`` options become table properties.
- ``AS SELECT`` commits the rows together with the create, so a failed query creates
  no table. A catalog that cannot stage a create gets an empty table first, dropped
  again if filling it fails, unless another writer changed it. The columns are never required. The rows are written as by
  :meth:`LazyFrame.sink_iceberg`: write properties such as
  ``write.parquet.compression-codec`` are stored, but not applied to them.
- ``IF NOT EXISTS`` leaves an existing table as it is; its query is checked, but not run.
- ``OR REPLACE`` replaces an existing table in one commit, or creates an absent one. The
  query may read the table itself.

  - Replaced: the columns, partitioning (``PARTITION BY``, else none), sort order (none)
    and rows. ``NOT NULL``, identifier fields and column comments come from the
    statement.
  - Kept: the history, branches, tags, and the properties ``WITH`` does not set. A column
    keeps its field id if its type stays the same or widens (``INT`` to ``BIGINT``,
    ``FLOAT`` to ``DOUBLE``, a wider ``DECIMAL`` of the same scale).
  - If another writer changes the table meanwhile, the statement fails: run it again.
  - These need ``DROP TABLE`` and ``CREATE TABLE`` instead:

    - a v3 table, or another ``LOCATION`` or ``'format-version'``
    - new partitioning on a v1 table
    - a column named like another column's partition field, as when an identity
      partition column changes type
    - on a table with a name mapping, a type change that needs a new field id

- ``LIKE`` is not supported for catalog tables.

.. code-block:: sql

    CREATE OR REPLACE TABLE lake.sales.daily_totals
    PARTITION BY (day)
    AS SELECT ordered_at::DATE AS day, SUM(amount) AS total
    FROM lake.sales.orders GROUP BY 1

.. _create_view:

CREATE VIEW
-----------
Create a view: a named query that is planned again each time a statement reads it, so it
reads the tables as they are then. Use ``CREATE TABLE ... AS`` to keep the result of a
query as it is now.

- ``OR REPLACE`` replaces an existing view; ``IF NOT EXISTS`` leaves it as it is.
- A list of column names after the view name renames the columns of the query.
- ``TEMP``/``TEMPORARY`` is accepted; every view lives in its context.
- Tables and views share names, a view cannot read itself, and a view cannot read the
  tables of an attached catalog.

**Example:**

.. code-block:: sql

    CREATE VIEW recent_orders AS SELECT * FROM orders WHERE order_date >= '2024-01-01'
    CREATE OR REPLACE VIEW order_totals (customer, total) AS
      SELECT customer_id, SUM(amount) FROM orders GROUP BY customer_id

.. _delete_from_table:

DELETE
------
Remove specific rows from a table using an (optional) constraint.
Omitting the constraint deletes *all* rows, equivalent to `TRUNCATE`.

On a registered table, it returns the remaining rows, and later statements in the same
context see the table without the deleted rows. Source files and the original frame are
not changed.

The table keeps the condition, not its result. Each read of the table runs the condition
again on the table's source. A subquery of the condition keeps its tables as registered at
the time of the ``DELETE``. A condition whose subquery reads the table itself is computed at
the ``DELETE``, as in Postgres.

- A condition that names a missing column fails at the ``DELETE`` and leaves the table
  unchanged. Other errors in the condition, such as a string compared with an integer or a
  cast of a string that is not a number, show when the table is read, on each read until
  the table is registered again.
- Collecting the result of a ``DELETE`` computes the remaining rows. Leave the result lazy
  when only the change is needed.
- Each ``DELETE`` adds its condition to the table. After many, register the collected rows
  again: ``ctx.register("t", ctx.execute("SELECT * FROM t", eager=True))``.

On a table of an attached catalog, it deletes the matching rows in one commit, as one
snapshot. It returns the statement, not the remaining rows. Rows where the condition is NULL
are kept. On ``<table>.branch_<name>``, or ``<table> FOR VERSION AS OF '<name>'``, it
deletes from that branch only.

The condition compares columns with constants (``=``, ``<>``, ``<``, ``<=``, ``>``, ``>=``,
``IN``, ``BETWEEN``, ``IS [NOT] NULL``, ``LIKE 'prefix%'``), combined with ``AND``, ``OR``
and ``NOT``. On floating-point columns, ``>``, ``>=`` and ``<>`` are not supported. String
constants may only contain letters, digits, spaces, ``-`` and ``_`` for now. Decimal
columns cannot be compared with constants yet.

Data files whose rows all match are dropped. If other files match only partly, the files
that may match are read, and the partly matching ones are rewritten without the deleted
rows (copy-on-write). With the table property ``write.delete.mode`` set to
``merge-on-read``, they stay and get position delete files instead. Not supported yet:

- Iceberg v3 tables.
- Reading a data file that is not Parquet.
- Reading a data file whose delete files cannot be applied, such as ORC or Avro delete
  files.

If another writer commits first:

- ``DELETE`` retries when that writer's rows cannot match the condition.
- Otherwise it fails, unless the table's ``write.delete.isolation-level`` is ``snapshot``.
  The other writer's matching rows are then kept.
- A ``DELETE`` that reads files fails at any isolation level if that writer deleted or
  replaced rows of those files, or changed the table's schema or partition spec.

**Example:**

.. code-block:: sql

    DELETE FROM some_table WHERE value < 0
    DELETE FROM lake.sales.orders WHERE order_date < DATE '2020-01-01'

.. _describe:

DESCRIBE
--------
Returns the column names and data types of a table, a view, a file or the result of a query,
as the columns ``column_name`` and ``column_type``. ``DESC`` is the same, and ``DESCRIBE TABLE t``
is ``DESCRIBE t``. A query is not run.
A file is given by its path in single quotes, as in :ref:`FROM <from>`; only what its columns
are known from is read, such as the metadata of a Parquet file or the first rows of a CSV file.

A type is given by the SQL name that :ref:`CAST <cast>` reads back as that type, with a nested
type in full, such as ``STRUCT<lat DOUBLE PRECISION, lon DOUBLE PRECISION>``. A type that has
no SQL name, such as a fixed-size array, is given by its Polars name in lower case, also inside
a nested type; such a name cannot be used in ``CAST``.

**Example:**

.. code-block:: sql

    DESCRIBE some_table
    DESCRIBE 'data/events.parquet'
    DESCRIBE SELECT a, b * 2 AS c FROM some_table

.. _detach:

DETACH
------
Detach a catalog attached with :ref:`ATTACH <attach>`. If it is the default catalog, there is no
default catalog after it. A catalog attached with :meth:`SQLContext.register_catalog` is detached
with :meth:`SQLContext.unregister_catalog`. A lazy query that you made before keeps
using the catalog and its login.

.. code-block:: sql

    DETACH [IF EXISTS] <name>

.. _drop_macro:

DROP MACRO
----------
Deletes the specified scalar macro, or table macro with ``DROP MACRO TABLE``. ``DROP FUNCTION``
deletes a scalar macro. Dropping a macro that does not exist raises an error unless the
optional ``IF EXISTS`` clause is given.

**Example:**

.. code-block:: sql

    DROP MACRO add_tax
    DROP MACRO TABLE IF EXISTS orders_since

.. _drop_schema:

DROP SCHEMA
-----------
Drop a namespace of an attached catalog, with the name resolved as in
:ref:`CREATE SCHEMA <create_schema>`. Only an empty namespace is dropped: the namespace is
checked for tables and child namespaces before the drop, and raises an error if it has any
(``CASCADE`` is not supported). Dropping a namespace
that does not exist raises an error unless ``IF EXISTS`` is given.

**Example:**

.. code-block:: sql

    DROP SCHEMA lake.sales_old
    DROP SCHEMA IF EXISTS lake.scratch

.. _drop_tables:

DROP TABLES
-----------
Deletes the specified table, unregistering it. Dropping a table that does not
exist raises an error unless the optional ``IF EXISTS`` clause is given, in
which case the statement is a no-op.

**Example:**

.. code-block:: sql

    DROP TABLE actual_table
    DROP TABLE IF EXISTS possible_table

**Catalog tables:** a name that resolves to an attached catalog, and to no registered
table, drops the table from the catalog, permanently. ``PURGE`` also deletes its data
files. Some catalogs drop tables only with ``PURGE``.

.. code-block:: sql

    DROP TABLE lake.sales.orders_old PURGE

.. _drop_view:

DROP VIEW
---------
Deletes the specified views. Dropping a view that does not exist raises an error unless
the optional ``IF EXISTS`` clause is given.

**Example:**

.. code-block:: sql

    DROP VIEW recent_orders
    DROP VIEW IF EXISTS order_totals

.. _explain:

EXPLAIN
-------
Returns the Polars execution plan for a given SQL query, as optimized for the streaming engine,
which runs queries by default.

**Example:**

.. code-block:: sql

    EXPLAIN SELECT * FROM some_table

.. _insert:

INSERT
------
Write rows to a table. ``INSERT INTO`` appends the rows of a ``VALUES`` list or a query.
``INSERT OVERWRITE`` replaces all rows of the table, in every partition. A ``WHERE`` in its
query selects the new rows, not the rows replaced. On a catalog table, ``PARTITION (...)`` can
limit it to the rows of given partition values, and :ref:`SET <set>` to the partitions that the
new rows go to.

Values fill the columns in order, or the listed columns. Other columns get NULL. A
``NOT NULL`` column of a catalog table needs a value. Numbers convert to any numeric type.
A fraction going into an integer column rounds as with ``CAST``: a decimal half away from zero,
a float half to even. Dates and timestamps convert among themselves. Other
conversions need a ``CAST``. A value that does not fit raises an error.

On a registered table, it returns the table with the new rows, and later statements in the
same context see them, as after :ref:`DELETE <delete_from_table>`. Source files and the
original frame are not changed. The rows of a ``VALUES`` list without subqueries are computed
at the ``INSERT``. The rows of a query are not: the table keeps the query, and each read of
the table runs it again, on the tables as they were at the time of the ``INSERT``. A value of
the query that does not fit shows when the table is read, on each read until the table is
registered again. A query that reads the table itself, as in an incremental load
(``INSERT INTO t SELECT ... WHERE id NOT IN (SELECT id FROM t)``), is computed at the
``INSERT``, as in Postgres.

On a table of a catalog attached with :meth:`SQLContext.register_catalog`, it writes the
rows in one commit. If another writer commits first, ``INSERT INTO`` retries.
``INSERT OVERWRITE`` fails if that writer added rows that it may replace: any rows, or after
``SET partition_overwrite = 'dynamic'`` rows that may be in its partitions (see
:ref:`SET <set>`). It does not fail if the table's ``write.delete.isolation-level`` is
``snapshot``.

On a catalog table, ``INSERT OVERWRITE <table> PARTITION (<column> = <value>, ...)`` replaces
only the rows with those values, also in files written before the table's partitioning
changed. If the query gives no rows, those rows are removed. The query gives the other
columns, in table order.

* The columns are the top-level columns of the table's ``identity`` partition fields, with
  their exact names. ``FLOAT``, ``DOUBLE`` and nanosecond timestamp columns are not
  supported. ``UUID``, ``BINARY`` and ``FIXED`` columns only take ``NULL``, and ``UUID``
  columns are not supported after ``SET partition_overwrite = 'dynamic'``.
* A value is a literal of the column's exact type: ``1.555`` for a ``DECIMAL(5, 2)`` column
  is an error, not 1.56. A string may give a number, a date, a timestamp or a time. ``NULL``
  matches the null partition.
* A ``TIME`` column takes a time of day, such as ``TIME '12:00:00.5'``, exact to the
  microsecond.
* A ``TIMESTAMPTZ`` column takes a ``TIMESTAMPTZ`` value with a UTC offset, such as
  ``TIMESTAMPTZ '2026-01-01 10:00:00+00:00'``. A ``TIMESTAMP`` column takes a ``TIMESTAMP``
  value without one.
* A column list is not supported with ``PARTITION``.
* After ``SET partition_overwrite = 'dynamic'``, the values only fill their columns, and an
  entry may have no value, such as ``PARTITION (region)``. Without that setting, such an
  entry is an error.

``INSERT INTO <table>.branch_<name>`` appends to an existing branch of the table, and
``INSERT OVERWRITE`` replaces its rows, with the table's current schema. The ``main`` branch
does not change. A table named ``branch_<name>`` comes first.
``INSERT INTO <table> FOR VERSION AS OF '<name>'`` does the same without that lookup, so it
also works on a catalog that rejects nested namespaces. The clause (``FOR`` is optional)
comes before the column list, takes a branch name, and the table name is then always a
table's.

**Example:**

.. code-block:: sql

    INSERT INTO orders VALUES (1, 10), (2, 20)
    INSERT INTO lake.sales.orders (quantity, id) SELECT qty, order_id FROM staged
    INSERT OVERWRITE lake.sales.orders SELECT * FROM staged
    INSERT OVERWRITE lake.sales.orders PARTITION (day = DATE '2026-01-01')
        SELECT * EXCLUDE (day) FROM staged
    INSERT INTO lake.sales.orders.branch_audit SELECT * FROM staged
    INSERT INTO lake.sales.orders FOR VERSION AS OF 'audit' SELECT * FROM staged

.. _merge:

MERGE
-----
Update, delete and insert rows of a table of a catalog attached with
:meth:`SQLContext.register_catalog` from a source, in one commit. ``ON`` pairs target rows
with source rows. Each target row with a matching source row takes the first
``WHEN MATCHED`` clause whose condition holds: ``UPDATE SET``, ``DELETE`` or
``DO NOTHING``. Each source row that matches no target row takes the first
``WHEN NOT MATCHED`` clause whose condition holds: ``INSERT`` or ``DO NOTHING``. Those
clauses see the source columns only. A row with no applicable clause is left as it is. It
returns the statement. ``MERGE INTO <table>.branch_<name>``, or
``MERGE INTO <table> FOR VERSION AS OF '<name>'``, changes that branch only.

The source can be a catalog table, the target itself, a registered frame, a subquery
(with an alias), ``VALUES`` with column names or a table function. It is read once, so
every clause sees the same source rows. The source columns the statement uses are held in
memory while it runs.

``ON`` must contain a key: ``target_column = source_expression``, alone or joined with
``AND``. Other conditions of ``ON`` and the ``WHEN`` conditions may use both sides. A
NULL key matches nothing. A target row may be updated or deleted by one source row at
most, or the statement fails.

Values convert to the column types as in :ref:`INSERT <insert>`, and only the rows taking
an action must fit. ``INSERT`` without a column list takes a value for every column.
``NOT MATCHED BY SOURCE``, ``UPDATE SET *``, ``INSERT *``, ``RETURNING``, ``DEFAULT``,
subqueries in conditions or values, ``WITH`` before ``MERGE`` and ``ON`` conditions without
a key are not supported yet. Column names are case-sensitive. Registered tables cannot be
merged into.

The data files holding a target row to update or delete are read in full and replaced,
and the inserted rows are added, in one snapshot (copy-on-write). The source's keys select
the files that are read. A merge that changes nothing commits nothing. Iceberg v3 tables,
and files whose delete files cannot be read with them (such as ORC or Avro delete files),
are not supported yet.

With the table property ``write.merge.mode`` set to ``merge-on-read``, the data files stay:
position delete files mark the changed rows, and new data files hold the updated and
inserted rows.

If another writer commits first, ``MERGE`` tries again. It fails instead if that writer

- added rows that may match the source's keys,
- deleted or replaced rows in a file that ``MERGE`` uses,
- changed the table's schema or partition spec, or
- changed the table at all, if the source reads it too (``merge-on-read`` only).

With the isolation level ``snapshot``, only the second and third apply, and a key that both
writers insert can then be in the table twice. The level is set by the table property
``write.merge.isolation-level`` for ``merge-on-read``, else by
``write.update.isolation-level``.

**Example:**

.. code-block:: sql

    MERGE INTO lake.sales.orders AS t
    USING updates AS s
    ON t.id = s.id
    WHEN MATCHED AND s.cancelled THEN DELETE
    WHEN MATCHED THEN UPDATE SET status = s.status
    WHEN NOT MATCHED THEN INSERT (id, status) VALUES (s.id, s.status)

.. _set:

SET
---
Choose what :ref:`INSERT OVERWRITE <insert>` of a catalog table replaces, until the next
``SET`` in the same context (also after a ``with`` block):

* ``SET partition_overwrite = 'static'``, the default, replaces all rows of the table, or with
  ``PARTITION (...)`` the rows with its values;
* ``SET partition_overwrite = 'dynamic'`` replaces the rows of the partitions that the new
  rows go to, and keeps the other partitions. If the query gives no rows, nothing changes.
  An unpartitioned table counts as one partition. A column list must name every column the
  partitions are built from (write ``NULL`` for the null partition). Rows that another writer
  adds to other partitions at the same time do not make it fail, if the column statistics of
  the new files show that they are in other partitions. Column statistics cannot tell buckets
  apart, so with a ``bucket`` partition such rows can make it fail.

``'dynamic'`` supports a table partitioned by columns and by the transforms ``year``,
``month``, ``day``, ``hour`` (for dates in the years 1 to 9999), ``truncate`` and ``bucket``.
It does not support a floating-point column, a ``uuid`` column (except for ``bucket``), a
nanosecond timestamp, or a field of a nullable struct. Nor does it support a partition field
that was removed from a format version 1 table, which stays as a ``void`` field. Registered
tables ignore the setting: ``INSERT OVERWRITE`` replaces all their rows. There are no other
settings.

**Example:**

.. code-block:: python

    ctx.execute("SET partition_overwrite = 'dynamic'")
    ctx.execute("INSERT OVERWRITE lake.sales.orders SELECT * FROM orders_of_today")

.. _show_functions:

SHOW FUNCTIONS
--------------
Returns the names of the SQL functions, table functions such as ``read_csv`` included, in a
column ``name``. ``LIKE`` (or ``ILIKE``) keeps those that match a pattern; function names are
case-insensitive, and so is the pattern.

**Example:**

.. code-block:: sql

    SHOW FUNCTIONS LIKE 'regexp%'

.. _show_schemas:

SHOW SCHEMAS
------------
Lists the schemas (namespaces) of the catalogs attached with :ref:`ATTACH <attach>` or
:meth:`SQLContext.register_catalog`. The result has three columns: ``database_name`` (the
catalog), ``schema_name`` and ``current``. The ``current`` flag marks the schema that
unqualified table names resolve to: the ``default_namespace`` of the default catalog, or the
namespace that :ref:`USE <use>` set.

On its own, ``SHOW SCHEMAS`` lists the top-level schemas of every attached catalog. It is refused
if catalogs are attached both with :ref:`ATTACH <attach>` and with
:meth:`SQLContext.register_catalog`. Use
``IN <catalog>`` to list a single catalog, or ``IN <catalog>.<schema>`` to list the schemas
nested inside a schema. ``FROM`` works the same as ``IN``.

To filter by name, add ``LIKE`` with a pattern (matched as by the ``LIKE`` operator), or
``ILIKE`` to ignore case.

**Example:**

.. code-block:: sql

    SHOW SCHEMAS
    SHOW SCHEMAS IN lake LIKE 'sales%'

.. _show_tables:

SHOW TABLES
-----------
Lists the tables and views registered in the context, in a column ``name``.

To list the tables in a schema of an attached catalog, add ``IN <catalog>.<schema>`` (or
``FROM``). The schema is named the same way as in ``CREATE SCHEMA``, so ``IN <schema>``
uses the default catalog. Views in the catalog are not included. If the schema does not
exist, an error is raised.

To filter by name, add ``LIKE`` with a pattern (matched as by the ``LIKE`` operator), or
``ILIKE`` to ignore case.

**Example:**

.. code-block:: sql

    SHOW TABLES
    SHOW TABLES IN lake.sales
    SHOW TABLES IN lake.sales LIKE 'order%'

.. _information_schema_columns:

INFORMATION_SCHEMA.COLUMNS
--------------------------
A table with a row per column of each table and view registered in the given context, in the
order of their names. Its columns are ``table_name``, ``column_name``, ``ordinal_position``
(starting at 1), ``data_type`` (the Polars data type, as in :ref:`DESCRIBE <describe>`) and
``is_nullable`` (always ``'YES'``). Read in a view, it does not list the views that read it.

**Example:**

.. code-block:: sql

    SELECT column_name, data_type
    FROM information_schema.columns
    WHERE table_name = 'some_table'

.. _generate_series_table_func:

GENERATE_SERIES
---------------
Create a table with one column of values from start to stop, stop included. Takes the
same arguments as the :ref:`GENERATE_SERIES <generate_series>` function; the arguments
must be constants. The column is named ``generate_series`` unless renamed by an alias.

**Example:**

.. code-block:: sql

    SELECT * FROM
      GENERATE_SERIES(DATE '2026-01-01', DATE '2026-12-31', INTERVAL '1 day') AS cal (d)

.. _range_table_func:

RANGE
-----
Like :ref:`GENERATE_SERIES <generate_series_table_func>`, but stop is not included. The
column is named ``range`` unless renamed by an alias.

**Example:**

.. code-block:: sql

    SELECT * FROM RANGE(0, 10, 2)

.. _unnest_table_func:

UNNEST
------
Unnest one or more arrays as columns in a new table object.

**Example:**

.. code-block:: sql

    SELECT * FROM
      UNNEST(
        [1, 2, 3, 4],
        ['ww','xx','yy','zz'],
        [23.0, 24.5, 28.0, 27.5]
      ) AS tbl (x,y,z)

.. _truncate:

TRUNCATE
--------
Remove all data from a table *without* deleting the table itself. Truncating a
table that does not exist raises an error unless the optional ``IF EXISTS``
clause is given, in which case the statement is a no-op.

On a catalog table, it commits once and writes no data files. Like ``INSERT OVERWRITE``,
it fails if another writer added rows. On ``<table>.branch_<name>``, or
``<table> FOR VERSION AS OF '<name>'``, it empties that branch
only, and ``IF EXISTS`` applies to the table: a missing branch fails.

**Example:**

.. code-block:: sql

    TRUNCATE TABLE actual_table
    TRUNCATE TABLE IF EXISTS possible_table

.. _update:

UPDATE
------
Change rows of a table. ``SET`` gives each column a new value, computed from the row as it
was before the update. ``SET (a, b) = (x, y)`` sets several columns at once. Without
``WHERE``, every row is updated. Rows where the condition is NULL are not updated.

Values convert to the column types as in :ref:`INSERT <insert>`, and only the values of
updated rows must fit. A value comes from its own row, so aggregate, window and
set-returning functions are not supported. Subqueries, ``FROM``, ``RETURNING`` and
``DEFAULT`` are not supported either. Column names are case-sensitive.

On a registered table, it returns the table with the new values, and later statements in
the same context see them, as after :ref:`DELETE <delete_from_table>`. Source files and the
original frame are not changed. As with ``DELETE``, the table keeps the change, not its
result: a value that does not fit shows when the table is read, on each read until the table
is registered again.

On a table of a catalog attached with :meth:`SQLContext.register_catalog`, it updates the
rows in one commit, and returns the statement. On ``<table>.branch_<name>``, or
``<table> FOR VERSION AS OF '<name>'``, it updates that
branch only. The condition has the same limits as in
:ref:`DELETE <delete_from_table>`. The data files holding a matching row are read in full
and replaced in one snapshot (copy-on-write). An update that matches no row commits
nothing. Iceberg v3 tables, and files whose delete files cannot be read with them (such as
ORC or Avro delete files), are not supported yet.

With the table property ``write.update.mode`` set to ``merge-on-read``, the data files stay:
position delete files mark the matching rows, and new data files hold them updated.

If another writer commits first, ``UPDATE`` retries when that writer's rows cannot match the
condition. Otherwise it fails, unless the table's ``write.update.isolation-level`` is
``snapshot``. The other writer's matching rows then keep their values. It also fails if that
writer deleted or replaced rows of the files with a matching row, or changed the table's
schema or partition spec.

**Example:**

.. code-block:: sql

    UPDATE orders SET status = 'shipped' WHERE id = 42
    UPDATE lake.sales.orders SET (qty, amount) = (qty + 1, amount * 2) WHERE region = 'EU'

.. _use:

USE
---
Set the catalog and namespace that table names without them refer to. This replaces the default
catalog set with :meth:`SQLContext.register_catalog`.

.. code-block:: sql

    USE <catalog>
    USE <catalog>.<namespace>
    USE <namespace>

* ``USE <catalog>`` sets the default catalog. The current namespace becomes the
  ``default_namespace`` it has from :meth:`SQLContext.register_catalog`.
* ``USE <namespace>`` keeps the default catalog. The name of an attached catalog is read as
  that catalog.
* After ``USE lake.sales``, both ``orders`` and ``lake.orders`` refer to ``lake.sales.orders``,
  in reads and in writes. Registered tables and CTEs come first. If a registered table is
  called ``lake.sales.orders``, the short names are refused, also with ``IF EXISTS``. With
  ``FOR VERSION AS OF``, they refer to the catalog table, except in ``MERGE``.
* The namespace is not looked up: a wrong name shows when a table is used.
* Leaving a ``with`` block of the context restores the default catalog and the current
  namespace from before it. If that catalog was unregistered or registered again within the
  block, there is no default catalog.

**Example:**

.. code-block:: python

    ctx.execute("USE lake.sales")
    ctx.execute("SELECT * FROM orders")
