use delta_kernel::arrow::datatypes::Schema;
use delta_kernel::arrow::ffi::FFI_ArrowSchema;
use delta_kernel::arrow::ffi_stream::FFI_ArrowArrayStream;
use delta_kernel::arrow::record_batch::RecordBatchIterator;
use polars_io_ext_ffi::common::{ArrowArrayStream, ArrowSchema, FfiError, FfiErrorKind, FfiResult};
use polars_io_ext_ffi::delta_v2::{
    FfiPlanRequest, FfiRequest, Host, OpenOutput, Output, PlanRequest, Plugin, Request,
};

use super::host::{Host as PluginHost, PluginResult};
use super::{files_at, plan_schema, snapshot};

pub static PLUGIN_V2: Plugin = Plugin { open, plan };

unsafe extern "C" fn open(host: *const Host, request: *const FfiRequest) -> FfiResult<OpenOutput> {
    crate::catch_panic(|| {
        // SAFETY: non-null arguments are valid for this call.
        let (host, request) = unsafe { call_args(host, request)? };
        let request = Request::from_ffi(request).map_err(other)?;
        let (header, schema) = unsafe { plan_schema(host, &request)? };
        Ok(OpenOutput {
            header: header.into_ffi(),
            schema: export_schema(&schema)?,
        })
    })
    .into()
}

unsafe extern "C" fn plan(host: *const Host, request: *const FfiPlanRequest) -> FfiResult<Output> {
    crate::catch_panic(|| {
        // SAFETY: non-null arguments are valid for this call.
        let (host, request) = unsafe { call_args(host, request)? };
        let request = PlanRequest::from_ffi(request).map_err(other)?;
        let pin = Request {
            table_uri: request.table_uri,
            version: Some(request.version),
            timestamp_ms: None,
            verbose: request.verbose,
        };
        let host = unsafe { PluginHost::from_raw(host)? };
        let opened = snapshot::replay(host, &pin)?;
        let plan = files_at(
            host,
            opened,
            request.statistics_columns.as_deref(),
            pin.verbose,
        )?;
        let schema = export_schema(&plan.schema)?;
        let reader = RecordBatchIterator::new(plan.batches.into_iter().map(Ok), plan.file_schema);
        let files = FFI_ArrowArrayStream::new(Box::new(reader));
        Ok(Output {
            header: plan.header.into_ffi(),
            schema,
            // SAFETY: both stream structs implement the Arrow C Stream Interface.
            files: unsafe { ArrowArrayStream::transmute_from(files) },
        })
    })
    .into()
}

unsafe fn call_args<'a, T>(
    host: *const Host,
    request: *const T,
) -> PluginResult<(&'a Host, &'a T)> {
    let host = unsafe { host.as_ref() }.ok_or_else(|| other("host passed a null host struct"))?;
    let request = unsafe { request.as_ref() }.ok_or_else(|| other("host passed a null request"))?;
    Ok((host, request))
}

fn other(error: impl ToString) -> FfiError {
    FfiError::new(FfiErrorKind::OTHER, error.to_string())
}

fn export_schema(schema: &Schema) -> PluginResult<ArrowSchema> {
    let schema = FFI_ArrowSchema::try_from(schema).map_err(other)?;
    // SAFETY: both schema structs implement the Arrow C Data Interface.
    Ok(unsafe { ArrowSchema::transmute_from(schema) })
}
