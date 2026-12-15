//! Host of the contract `polars.io_plugin.iceberg.v1`.
use polars::prelude::{CastColumnsPolicy, DslPlan};
use polars_error::PolarsResult;
use polars_io::cloud::CloudOptions;
use polars_io_ext_ffi::iceberg_v1::{Plugin, Request};
use polars_utils::aliases::PlHashMap;
use polars_utils::pl_str::PlSmallStr;

use super::convert;
use super::host::call_plugin;
use super::metadata_cache::ScopedMetadataCache;

/// Plan the scan with the plugin. Blocks; must be called without the GIL.
pub(super) fn scan(
    plugin: &Plugin,
    plugin_name: &str,
    request: &Request,
    cloud_options: Option<CloudOptions>,
    metadata_cache: Option<ScopedMetadataCache>,
    cast_columns_policy: CastColumnsPolicy,
    name_mapping: Option<PlHashMap<u32, Vec<PlSmallStr>>>,
) -> PolarsResult<DslPlan> {
    let output = call_plugin(
        plugin_name,
        request.verbose,
        cloud_options.clone(),
        metadata_cache,
        // SAFETY: The host functions and the request are valid for the call.
        |host| request.with_ffi(|request| unsafe { (plugin.plan)(host, request) }),
    )?;
    let scan = convert::import_output(output)?;
    convert::build_scan(scan, cloud_options, cast_columns_policy, name_mapping)
}
