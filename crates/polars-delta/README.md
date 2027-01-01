# polars-delta

Native Delta Lake scan planning plugin for [Polars](https://github.com/pola-rs/polars). This
unpublished crate is excluded from default workspace builds. The
[Python wheel](../../py-polars/polars-delta) exports the
[`polars.io_plugin.delta.v2` contract](../polars-io-ext-ffi/src/delta_v2.rs).

The `open` callback resolves a snapshot with Delta Kernel and returns its version, table ID, reader
protocol, partition columns and Arrow schema. The `plan` callback reopens that exact version and
produces the file list. Both callbacks use host storage to read the transaction log.

File plans can return all available statistics or restrict the returned statistics to selected
top-level indexed, non-partition columns. An empty selection or a selection with no matching columns
omits minimum, maximum and null count statistics. Physical row counts and deletion vector
descriptors remain available.

The host owns the storage credentials. The plugin sorts listed keys before passing them to Kernel. A
storage refusal ends planning. For a catalog-managed table, a path and a requested version alone
cannot establish which commits the catalog has approved.
