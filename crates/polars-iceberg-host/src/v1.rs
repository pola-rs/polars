//! Host of the contract `polars.io_plugin.iceberg.v1`.
use polars_io_ext_ffi::iceberg_v1::{Plugin, Request};
use polars_plan::dsl::DslPlan;

use crate::host::call_plugin;
use crate::{HostResult, PLUGIN_NAME, ScanOptions, convert};

/// Plan the scan with the plugin.
pub(crate) fn scan(
    plugin: &Plugin,
    request: &Request,
    options: ScanOptions,
) -> HostResult<DslPlan> {
    let ScanOptions {
        cloud_options,
        metadata_cache,
        cast_columns_policy,
        name_mapping,
        // Refused by `Planner::check_supported`.
        row_lineage: _,
    } = options;
    let output = call_plugin(
        PLUGIN_NAME,
        request.verbose,
        cloud_options.clone(),
        metadata_cache,
        name_mapping.metadata_file(),
        // SAFETY: The host functions and the request are valid for the call.
        |host| request.with_ffi(|request| unsafe { (plugin.plan)(host, request) }),
    )?;
    let name_mapping = name_mapping.resolve()?;
    let scan = convert::import_output(output)?;
    Ok(convert::build_scan(
        scan,
        cloud_options,
        cast_columns_policy,
        name_mapping,
    )?)
}
