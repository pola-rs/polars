// Scaffolding: the log model is only reached through the planner that arrives next.
#![allow(dead_code)]

use polars_io_ext_ffi::common::{FfiError, FfiErrorKind, FfiResult};
use polars_io_ext_ffi::delta_v1;

mod actions;
mod checkpoint;
mod error;
mod files;
mod host;
mod log;
mod runtime;
mod schema;
mod snapshot;
mod stats;
mod values;

pub static PLUGIN_V1: delta_v1::Plugin = delta_v1::Plugin {
    plan,
    decode_inline: crate::ffi::decode_inline,
    decode_frame: crate::ffi::decode_frame,
    check_file_version: crate::ffi::check_file_version,
};

// Planning arrives with the native planner; until then the plugin only decodes deletion vectors
// and refuses to plan, which makes the host fall back on its own planner.
unsafe extern "C" fn plan(
    _host: *const delta_v1::Host,
    _request: *const delta_v1::FfiRequest,
) -> FfiResult<delta_v1::Output> {
    Err(FfiError::new(
        FfiErrorKind::NOT_IMPLEMENTED,
        "this polars_delta build cannot plan Delta scans",
    ))
    .into()
}
