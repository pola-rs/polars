# polars-delta

Native Delta Lake scan planning plugin for [Polars](https://github.com/pola-rs/polars).
This unpublished crate is excluded from default workspace builds.

`plan_schema` opens a Delta snapshot with Delta Kernel and returns its version,
table ID, reader protocol, partition columns and Arrow schema. It reads the
transaction log through the host storage callbacks in
[`polars.io_plugin.delta.v1`](../polars-io-ext-ffi/src/delta_v1.rs).
It does not read data files or produce a file list.

The host owns the storage credentials. The plugin sorts listed keys before
passing them to Kernel. A storage refusal ends planning. For a catalog-managed
table, a path and a requested version alone cannot establish which commits
the catalog has approved.
