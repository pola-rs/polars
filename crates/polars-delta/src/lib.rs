//! Native Delta Lake scan planning plugin for Polars, released as the Python package
//! `polars-delta`.
//!
//! Polars loads it through the contract `polars.io_plugin.delta.v1` of `polars_io_ext_ffi`; the
//! planner (delta-kernel-rs over host storage) lives in [`delta`].

pub mod delta;
