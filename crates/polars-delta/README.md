# polars-delta

Native Delta Lake scan planning plugin for [Polars](https://github.com/pola-rs/polars), released to
PyPI as `polars-delta` (Python module `polars_delta`). Unpublished prototype.

Polars loads the plugin through the contract `polars.io_plugin.delta.v1` of
[`polars-io-ext-ffi`](../polars-io-ext-ffi). The plugin plans with delta-kernel-rs (public API only)
over an `object_store::ObjectStore` adapter whose calls go to the host's storage functions; the
adapter is the only plugin code that does IO. The Python package is built from
`py-polars/polars-delta`.
