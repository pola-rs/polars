# polars-delta

Native Delta Lake support for Polars. This crate currently holds `polars_delta::codec`, a pure-Rust
decoder for Delta deletion vectors (Z85, CRC frame and portable Roaring-64 bitmap) that produces an
Arrow-compatible keep mask. It does no I/O and is not linked into the main `polars` package.

The Python distribution and import module `polars-delta` and `polars_delta` are built from
`py-polars/polars-delta`: its `polars-delta-python` crate enables the `python` feature of this crate,
which exposes the `polars.io_plugin.delta_dv.v1` contract as a PyCapsule. `make build-polars-delta`
installs it with maturin.
