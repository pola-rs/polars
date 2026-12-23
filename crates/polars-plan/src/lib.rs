#![recursion_limit = "256"]
#![cfg_attr(docsrs, feature(doc_cfg))]
#![cfg_attr(feature = "nightly", allow(clippy::needless_pass_by_ref_mut))] // remove once stable
#![cfg_attr(feature = "nightly", allow(clippy::blocks_in_conditions))] // Remove once stable.
extern crate core;

pub mod callback;
#[cfg(feature = "polars_cloud_client")]
pub mod client;
pub mod constants;
pub mod dsl;
pub mod frame;
pub mod plans;
pub mod prelude;
pub mod traversal;
#[cfg(feature = "type-system")]
pub mod type_system;
pub mod utils;

polars_utils::define_unique_column_name!("PLAN");
