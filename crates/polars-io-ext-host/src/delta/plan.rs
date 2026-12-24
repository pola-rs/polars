use std::sync::Arc;

use polars_arrow::datatypes::ArrowDataType;
use polars_arrow::{array, ffi};
use polars_core::prelude::{DataFrame, Schema, Series};
use polars_error::{PolarsError, PolarsResult, polars_ensure, polars_err};
use polars_io::cloud::CloudOptions;
use polars_io::io_plugin_ffi::{ffi_err_to_polars, import_struct_schema};
use polars_io_ext_ffi::common::{ArrowArrayStream, FfiError, FfiErrorKind};
use polars_io_ext_ffi::delta_v1::{self, OutputHeader, Request};
use polars_io_ext_ffi::registry;

use super::{DeltaStorage, HostCtx};

const PLUGIN_NAME: &str = "polars_delta";

/// The results of planning one snapshot. Consumers must check the protocol in the header
/// before using the file list to scan.
pub struct Plan {
    pub header: OutputHeader,
    pub schema: Schema,
    pub files: DataFrame,
    pub(super) storage: Arc<DeltaStorage>,
}

/// Planning errors the caller needs to distinguish when reporting or choosing a fallback.
#[derive(Debug)]
pub enum PlanError {
    PluginUnavailable(String),
    InvalidInput(String),
    Unsupported(String),
    /// The table is malformed, or the read was refused and fallback is forbidden.
    MalformedTable(String),
    Polars(PolarsError),
}

impl From<PolarsError> for PlanError {
    fn from(error: PolarsError) -> Self {
        Self::Polars(error)
    }
}

/// Plan a snapshot with the Delta plugin installed in the I/O plugin registry.
/// This is a blocking call. Python callers must release the GIL.
pub fn plan(request: &Request, cloud_options: Option<CloudOptions>) -> Result<Plan, PlanError> {
    // SAFETY: the plugin ID fixes the struct type.
    let plugin = unsafe { registry::lookup(PLUGIN_NAME, delta_v1::ID) }
        .map_err(PlanError::PluginUnavailable)?;
    plan_with(plugin, request, cloud_options)
}

fn plan_with(
    plugin: &delta_v1::Plugin,
    request: &Request,
    cloud_options: Option<CloudOptions>,
) -> Result<Plan, PlanError> {
    let storage = DeltaStorage::new(&request.table_uri, cloud_options)
        .map_err(|error| plan_error(error, None))?;
    let ctx = HostCtx::new(Arc::new(storage));
    let host = ctx.host();
    // SAFETY: the host and request outlive the call.
    let output = request
        .with_ffi(|request| unsafe { (plugin.plan)(&host, request) })
        .into_result()
        .map_err(|error| {
            let io_kind = ctx.io_error_kind(&error.message());
            plan_error(error, io_kind)
        });
    output
        .and_then(|output| {
            let header = OutputHeader::from_ffi(&output.header);
            let schema = import_struct_schema(output.schema, PLUGIN_NAME)?;
            let files = import_files(output.files)?;
            if header
                .reader_features
                .as_ref()
                .is_some_and(|features| features.iter().any(|f| f == "deletionVectors"))
                && files.column("deletion_vector").is_err()
            {
                return Err(
                    polars_err!(ComputeError: "Delta plan is missing the deletion_vector column")
                        .into(),
                );
            }
            Ok(Plan {
                header,
                schema,
                files,
                storage: ctx.storage.clone(),
            })
        })
        .map_err(|error| match ctx.io_error_kinds.refusal() {
            Some(refusal) => PlanError::MalformedTable(format!("{PLUGIN_NAME}: {refusal}")),
            None => error,
        })
}

fn plan_error(error: FfiError, io_kind: Option<std::io::ErrorKind>) -> PlanError {
    let kind = error.kind();
    match kind {
        FfiErrorKind::INVALID_INPUT => PlanError::InvalidInput(error.message().to_string()),
        FfiErrorKind::INVALID_OPERATION => {
            PlanError::Unsupported(format!("{PLUGIN_NAME}: {}", error.message()))
        },
        FfiErrorKind::INVALID_ARGUMENT => {
            PlanError::MalformedTable(format!("{PLUGIN_NAME}: {}", error.message()))
        },
        FfiErrorKind::NOT_FOUND | FfiErrorKind::IO => PlanError::Polars(PolarsError::IO {
            error: Arc::new(std::io::Error::new(
                io_kind.unwrap_or_else(|| {
                    if kind == FfiErrorKind::NOT_FOUND {
                        std::io::ErrorKind::NotFound
                    } else {
                        std::io::ErrorKind::Other
                    }
                }),
                format!("{PLUGIN_NAME}: {}", error.message()),
            )),
            msg: None,
        }),
        _ => PlanError::Polars(ffi_err_to_polars(error, PLUGIN_NAME)),
    }
}

fn import_files(stream: ArrowArrayStream) -> PolarsResult<DataFrame> {
    // SAFETY: the contract uses the Arrow C stream layout.
    let stream: ffi::ArrowArrayStream = unsafe { stream.transmute_into() };
    let mut reader = unsafe { ffi::ArrowArrayStreamReader::try_new(Box::new(stream))? };
    polars_ensure!(
        matches!(&reader.field().dtype, ArrowDataType::Struct(fields) if !fields.is_empty()),
        ComputeError: "{PLUGIN_NAME}: the file list must be a struct with columns"
    );
    let mut arrays = Vec::new();
    while let Some(array) = unsafe { reader.next() } {
        arrays.push(array?);
    }
    let field = reader.field();
    if arrays.is_empty() {
        // An empty snapshot still carries the file list schema.
        arrays.push(array::new_empty_array(field.dtype.clone()));
    }
    let files = Series::try_from((field, arrays))?;
    let columns = files.struct_()?.fields_as_columns();
    DataFrame::new(files.len(), columns)
}

#[cfg(test)]
mod tests {
    use polars_arrow::datatypes::Field;
    use polars_error::PolarsErrorKind;
    use polars_io_ext_ffi::common::{ArrowSchema, FfiResult, FfiStr};
    use polars_io_ext_ffi::delta_v1::{FfiRequest, Host, Output, Plugin};

    use super::*;

    #[test]
    fn imports_an_empty_snapshot_and_preserves_invalid_input() {
        unsafe extern "C" fn fixture(
            _host: *const Host,
            request: *const FfiRequest,
        ) -> FfiResult<Output> {
            if unsafe { (*request).version }.into_option().is_some() {
                return FfiResult::from(Err(FfiError::new(
                    FfiErrorKind::INVALID_INPUT,
                    "version does not exist".to_owned(),
                )));
            }
            let field = |name: &'static str, dtype| {
                Field::new(
                    "".into(),
                    ArrowDataType::Struct(vec![Field::new(name.into(), dtype, false)]),
                    false,
                )
            };
            let schema = ffi::export_field_to_c(&field("data", ArrowDataType::Int64));
            let files = ffi::export_iterator(
                Box::new(std::iter::empty()),
                field("path", ArrowDataType::Utf8View),
            );
            // SAFETY: these Arrow values share the contract's C layouts.
            FfiResult::from(Ok(Output {
                header: OutputHeader {
                    version: 1,
                    ..Default::default()
                }
                .into_ffi(),
                schema: unsafe { ArrowSchema::transmute_from(schema) },
                files: unsafe { ArrowArrayStream::transmute_from(files) },
            }))
        }
        static PLUGIN: Plugin = Plugin { plan: fixture };
        assert!(registry::set_locator(Box::new(|package, id| {
            assert_eq!(package, PLUGIN_NAME);
            assert_eq!(id, delta_v1::ID);
            Ok((&raw const PLUGIN).cast())
        })));
        let mut request = Request {
            table_uri: "file:///unused".to_owned(),
            ..Default::default()
        };
        let planned = plan(&request, None).unwrap();
        assert_eq!(planned.header.version, 1);
        assert!(planned.schema.contains("data"));
        assert_eq!(planned.files.height(), 0);
        assert!(planned.files.column("path").is_ok());
        request.version = Some(2);
        assert!(matches!(
            plan(&request, None),
            Err(PlanError::InvalidInput(message)) if message == "version does not exist"
        ));
    }
    #[test]
    fn rejects_http_tables_before_calling_the_plugin() {
        unsafe extern "C" fn unused(_: *const Host, _: *const FfiRequest) -> FfiResult<Output> {
            unreachable!()
        }
        let plugin = Plugin { plan: unused };
        for table_uri in ["http://host/t/", "https://host/t/?token=secret"] {
            let request = Request {
                table_uri: table_uri.to_owned(),
                ..Default::default()
            };
            assert!(matches!(
                plan_with(&plugin, &request, None),
                Err(PlanError::Unsupported(message))
                    if message.contains("HTTP storage cannot list the transaction log")
                        && !message.contains("secret")
            ));
        }
    }

    #[test]
    fn confinement_refusal_overrides_plugin_and_import_errors() {
        unsafe extern "C" fn fixture(
            host: *const Host,
            request: *const FfiRequest,
        ) -> FfiResult<Output> {
            let host = unsafe { &*host };
            let rt = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap();
            let version = unsafe { (*request).version }.into_option();
            let error = if version.is_some() {
                let handle = rt
                    .block_on(unsafe {
                        (host.get_storage)(host.ctx, FfiStr::new("s3://bucket/table/"))
                    })
                    .into_result()
                    .unwrap();
                let failure = rt
                    .block_on(unsafe {
                        (host.storage_get)(handle, FfiStr::new("s3://bucket/outside"))
                    })
                    .into_result()
                    .err()
                    .unwrap();
                unsafe { (host.storage_release)(handle) };
                failure
            } else {
                rt.block_on(unsafe {
                    (host.get_storage)(host.ctx, FfiStr::new("s3://bucket/outside"))
                })
                .into_result()
                .err()
                .unwrap()
            };
            assert_eq!(error.kind(), FfiErrorKind::INVALID_ARGUMENT);
            if version == Some(1) {
                return FfiResult::from(Ok(Output {
                    header: OutputHeader::default().into_ffi(),
                    schema: ArrowSchema::empty(),
                    // SAFETY: both streams use the Arrow C stream layout.
                    files: unsafe {
                        ArrowArrayStream::transmute_from(ffi::ArrowArrayStream::empty())
                    },
                }));
            }
            FfiResult::from(Err(FfiError::new(
                FfiErrorKind::IO,
                "kernel I/O failure".to_owned(),
            )))
        }
        let plugin = Plugin { plan: fixture };
        let mut request = Request {
            table_uri: "s3://bucket/table/".to_owned(),
            ..Default::default()
        };
        for version in [None, Some(0), Some(1)] {
            request.version = version;
            assert!(matches!(
                plan_with(&plugin, &request, None),
                Err(PlanError::MalformedTable(message))
                    if message.contains("storage requested outside the Delta table root")
            ));
        }
    }

    #[test]
    fn maps_plugin_errors_for_fallback_and_reporting() {
        let error = |kind, io_kind| plan_error(FfiError::new(kind, "failure".to_owned()), io_kind);
        for (kind, io_kind, expected) in [
            (
                FfiErrorKind::IO,
                Some(std::io::ErrorKind::PermissionDenied),
                std::io::ErrorKind::PermissionDenied,
            ),
            (FfiErrorKind::IO, None, std::io::ErrorKind::Other),
            (FfiErrorKind::NOT_FOUND, None, std::io::ErrorKind::NotFound),
        ] {
            assert!(matches!(
                error(kind, io_kind),
                PlanError::Polars(e) if e.kind() == PolarsErrorKind::IO(expected)
            ));
        }
        assert!(matches!(
            error(FfiErrorKind::INVALID_ARGUMENT, None),
            PlanError::MalformedTable(message) if message == "polars_delta: failure"
        ));
        assert!(matches!(
            error(FfiErrorKind::INVALID_OPERATION, None),
            PlanError::Unsupported(message) if message == "polars_delta: failure"
        ));
    }
}
