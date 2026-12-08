//! Delta Lake scan planning over host storage, for the contract `polars.io_plugin.delta.v1`.
//!
//! Planning goes over an `object_store` adapter whose calls go to the host's storage functions
//! ([`store`]); nothing else in the plugin does IO.
// Used by the planner of the next change.
#[allow(dead_code)]
mod host;
#[allow(dead_code)]
mod store;
#[cfg(test)]
mod test_host;
