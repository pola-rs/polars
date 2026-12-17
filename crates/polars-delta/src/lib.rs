//! Native Delta Lake scan planning plugin for Polars.
//!
//! It implements the contract `polars.io_plugin.delta.v1` of `polars_io_ext_ffi`. So far the crate
//! holds the object store over host storage, in [`delta`].

pub mod delta;
