# polars-delta

Native Delta Lake support for Polars. This crate currently holds `polars_delta::codec`, a pure-Rust
decoder for Delta deletion vectors (Z85, CRC frame and portable Roaring-64 bitmap) that produces an
Arrow-compatible keep mask. It does no I/O and is not linked into the main `polars` package.
