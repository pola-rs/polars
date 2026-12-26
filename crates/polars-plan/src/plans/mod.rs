use std::sync::Arc;

use polars_core::prelude::*;

use crate::prelude::*;

pub(crate) mod aexpr;
pub(crate) mod anonymous_scan;
pub(crate) mod ir;

mod apply;
mod builder_ir;
pub(crate) mod conversion;
#[cfg(feature = "debugging")]
pub(crate) mod debug;
#[cfg(feature = "parquet")]
pub(crate) mod encryption_sharing;
pub mod expr_ir;
mod functions;
pub mod hive;
pub(crate) mod iterator;
mod lit;
pub mod optimizer;
pub mod options;
#[cfg(feature = "parquet")]
pub(crate) mod parquet_footers;
#[cfg(feature = "python")]
pub mod python;
#[cfg(feature = "python")]
pub use python::*;
pub mod prune;
mod schema;
mod stats;
#[cfg(all(feature = "strings", feature = "temporal", feature = "timezones"))]
mod temporal_strings;
mod time_zones;
mod to_description;
pub mod visitor;

pub use aexpr::*;
pub use anonymous_scan::*;
pub use apply::*;
pub use builder_ir::*;
pub use conversion::*;
pub(crate) use expr_ir::*;
pub use functions::*;
pub use ir::*;
pub use iterator::*;
pub use lit::*;
pub use optimizer::*;
pub use schema::*;
pub use stats::*;
#[cfg(all(feature = "strings", feature = "temporal", feature = "timezones"))]
pub use temporal_strings::*;
pub use time_zones::*;
pub use to_description::*;
