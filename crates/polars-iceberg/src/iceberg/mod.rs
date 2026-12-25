//! Native Iceberg scan planning, loaded by Polars as an I/O plugin.
//!
//! Implements the contracts `polars.io_plugin.iceberg.v1` ([`PLUGIN_V1`]) and
//! `polars.io_plugin.iceberg.v2` ([`PLUGIN_V2`]). Polars calls them from a
//! blocking thread without the GIL. Planning runs on the plugin's own runtime ([`runtime`]); all
//! storage IO goes through the host, which executes it on the Polars IO runtime.
//!
//! Planning is implemented here (no dependency on another Iceberg library): [`metadata`] parses
//! table metadata, [`spec`] has the types, schemas and partition specs, [`avro`] and [`manifest`]
//! decode manifest lists and manifests, [`planner`] selects snapshots and assigns delete files, and
//! [`resolve`] builds the output.
use polars_io_ext_ffi::common::FfiResult;
use polars_io_ext_ffi::{iceberg_v1, iceberg_v2};

use crate::catch_panic;
use crate::iceberg::host::Host;
use crate::iceberg::resolve::Contract;

mod arrow_types;
mod avro;
mod error;
mod expr;
mod host;
mod json;
mod manifest;
mod metadata;
mod output;
mod planner;
mod prune;
mod request;
mod resolve;
mod runtime;
mod spec;
mod values;

pub static PLUGIN_V1: iceberg_v1::Plugin = iceberg_v1::Plugin { plan: plan_v1 };

unsafe extern "C" fn plan_v1(
    host: *const iceberg_v1::Host,
    request: *const iceberg_v1::FfiRequest,
) -> FfiResult<iceberg_v1::Output> {
    catch_panic(|| {
        let request = unsafe { request::parse(request)? };
        let host = unsafe { Host::from_raw(host, request.verbose)? };
        runtime::block_on(
            request.max_threads,
            resolve::resolve(host, &request, None, Contract::V1),
        )?
        .into_ffi_v1()
    })
    .into()
}

pub static PLUGIN_V2: iceberg_v2::Plugin = iceberg_v2::Plugin { plan: plan_v2 };

unsafe extern "C" fn plan_v2(
    host: *const iceberg_v2::Host,
    request: *const iceberg_v2::FfiRequest,
) -> FfiResult<iceberg_v2::Output> {
    catch_panic(|| {
        let request = unsafe { request::parse_v2(request)? };
        let host = unsafe { Host::from_raw(host, request.v1.verbose)? };
        runtime::block_on(
            request.v1.max_threads,
            resolve::resolve(host, &request.v1, request.schema_id, Contract::V2),
        )?
        .into_ffi_v2()
    })
    .into()
}
