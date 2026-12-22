# polars-delta

Native Delta Lake scan planning plugin for [Polars](https://github.com/pola-rs/polars). Unpublished
prototype; builds of the Polars workspace exclude it by default.

The plugin implements the contract `polars.io_plugin.delta.v1` of
[`polars-io-ext-ffi`](../polars-io-ext-ffi). This crate so far holds the storage adapter: an
`object_store::ObjectStore` whose calls go to the host's storage functions, and the only plugin code
that does IO. The planner and the Python package follow.
