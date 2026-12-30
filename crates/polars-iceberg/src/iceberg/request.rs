//! The `iceberg.v1` and `iceberg.v2` requests.
use polars_io_ext_ffi::common::{FfiError, FfiErrorKind};
use polars_io_ext_ffi::iceberg_v1::FfiRequest;
pub use polars_io_ext_ffi::iceberg_v1::Request;
use polars_io_ext_ffi::iceberg_v2;

use crate::iceberg::host::PluginResult;
use crate::iceberg::planner::SnapshotSelection;

fn invalid(msg: &str) -> FfiError {
    FfiError::new(FfiErrorKind::INVALID_ARGUMENT, msg)
}

/// # Safety
/// `request` must point to a valid request for the duration of the call.
pub unsafe fn parse(request: *const FfiRequest) -> PluginResult<Request> {
    let request = unsafe { request.as_ref() }.ok_or_else(|| invalid("request is null"))?;
    Request::from_ffi(request).map_err(|e| invalid(&format!("request string is not UTF-8: {e}")))
}

/// # Safety
/// `request` must point to a valid request for the duration of the call.
pub unsafe fn parse_v2(
    request: *const iceberg_v2::FfiRequest,
) -> PluginResult<iceberg_v2::Request> {
    let request = unsafe { request.as_ref() }.ok_or_else(|| invalid("request is null"))?;
    iceberg_v2::Request::from_ffi(request)
        .map_err(|e| invalid(&format!("request string is not UTF-8: {e}")))
}

pub fn selection(request: &Request, schema_id: Option<i32>) -> SnapshotSelection {
    SnapshotSelection {
        snapshot_id: request.snapshot_id,
        from_snapshot_id_exclusive: request.from_snapshot_id_exclusive,
        to_snapshot_id_inclusive: request.to_snapshot_id_inclusive,
        schema_id,
    }
}
