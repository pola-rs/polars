//! Native Delta Lake scan planning plugin for Polars.
//!
//! The snapshot planner in [`delta`] uses Kernel over the host storage of
//! `polars.io_plugin.delta.v1`.

pub mod delta;
