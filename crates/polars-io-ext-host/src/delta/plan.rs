use std::collections::BTreeSet;
use std::sync::Arc;

use polars_arrow::datatypes::ArrowDataType;
use polars_arrow::{array, ffi};
use polars_core::prelude::{DataFrame, Schema, Series};
use polars_error::{PolarsError, PolarsResult, polars_ensure, polars_err};
use polars_io::cloud::CloudOptions;
use polars_io::io_plugin_ffi::{ffi_err_to_polars, import_struct_schema};
use polars_io_ext_ffi::common::{ArrowArrayStream, FfiError, FfiErrorKind, FfiResult};
use polars_io_ext_ffi::delta_v2::{self, OutputHeader, PlanRequest, Request};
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

/// The resolved version and logical schema of a Delta table.
pub struct Opened {
    plugin: &'static delta_v2::Plugin,
    table_uri: String,
    header: OutputHeader,
    schema: Schema,
    storage: Arc<DeltaStorage>,
    verbose: bool,
}

impl Opened {
    pub fn header(&self) -> &OutputHeader {
        &self.header
    }

    pub fn schema(&self) -> &Schema {
        &self.schema
    }

    /// Replay this exact snapshot and import the requested file statistics.
    /// This is a blocking call. Python callers must release the GIL.
    pub fn plan(&self, statistics_columns: Option<Vec<String>>) -> Result<Plan, PlanError> {
        let ctx = HostCtx::new(self.storage.clone());
        let host = ctx.host();
        let request = PlanRequest {
            table_uri: self.table_uri.clone(),
            version: self.header.version,
            statistics_columns,
            verbose: self.verbose,
        };
        // SAFETY: the host and request outlive the call.
        let output = request.with_ffi(|request| unsafe { (self.plugin.plan)(&host, request) });
        let output = call_result(&ctx, output)?;
        let header = OutputHeader::from_ffi(&output.header);
        if self.header.table_id != header.table_id {
            return Err(PlanError::SnapshotUnavailable(format!(
                "{PLUGIN_NAME}: Delta version {} is no longer available because the table ID changed",
                self.header.version
            )));
        }
        if !same_snapshot_metadata(&self.header, &header) {
            return Err(PlanError::MalformedTable(format!(
                "{PLUGIN_NAME}: Delta snapshot header changed during replay"
            )));
        }
        let schema = import_struct_schema(output.schema, PLUGIN_NAME)?;
        if self.schema != schema {
            return Err(PlanError::MalformedTable(format!(
                "{PLUGIN_NAME}: Delta snapshot schema changed during replay"
            )));
        }
        let files = import_files(output.files);
        check_refusal(&ctx)?;
        let files = files?;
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
            header: self.header.clone(),
            schema,
            files,
            storage: self.storage.clone(),
        })
    }
}

fn same_snapshot_metadata(pinned: &OutputHeader, replayed: &OutputHeader) -> bool {
    fn feature_set(features: &[String]) -> BTreeSet<&String> {
        features.iter().collect()
    }
    pinned.version == replayed.version
        && pinned.min_reader_version == replayed.min_reader_version
        && pinned.partition_columns == replayed.partition_columns
        && pinned.reader_features.as_deref().map(feature_set)
            == replayed.reader_features.as_deref().map(feature_set)
}

/// Planning errors the caller needs to distinguish when reporting or choosing a fallback.
#[derive(Debug)]
pub enum PlanError {
    PluginUnavailable(String),
    InvalidInput(String),
    Unsupported(String),
    /// The previously opened snapshot cannot be replayed. Fallback is forbidden.
    SnapshotUnavailable(String),
    /// The snapshot is inconsistent, the table is malformed, or storage refused a read.
    /// Fallback is forbidden.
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
    open(request, cloud_options)?.plan(None)
}

/// Resolve a snapshot and import its header and schema.
/// This is a blocking call. Python callers must release the GIL.
pub fn open(request: &Request, cloud_options: Option<CloudOptions>) -> Result<Opened, PlanError> {
    // SAFETY: the plugin ID fixes the struct type.
    let plugin = unsafe { registry::lookup(PLUGIN_NAME, delta_v2::ID) }
        .map_err(PlanError::PluginUnavailable)?;
    open_with(plugin, request, cloud_options)
}

fn open_with(
    plugin: &'static delta_v2::Plugin,
    request: &Request,
    cloud_options: Option<CloudOptions>,
) -> Result<Opened, PlanError> {
    let storage = DeltaStorage::new(&request.table_uri, cloud_options)
        .map_err(|error| plan_error(error, None))?;
    let ctx = HostCtx::new(Arc::new(storage));
    let host = ctx.host();
    // SAFETY: the host and request outlive the call.
    let output = request.with_ffi(|request| unsafe { (plugin.open)(&host, request) });
    let output = call_result(&ctx, output)?;
    let header = OutputHeader::from_ffi(&output.header);
    if let Some(version) = request.version
        && header.version != version
    {
        return Err(PlanError::MalformedTable(format!(
            "{PLUGIN_NAME}: Delta open returned version {} for requested version {version}",
            header.version
        )));
    }
    let schema = import_struct_schema(output.schema, PLUGIN_NAME)?;
    // The plugin validated the URI. Strip the same leading and trailing characters
    // as the URL parser before putting the URI in directory form.
    let mut table_uri = request.table_uri.trim_matches(|c| c <= ' ').to_owned();
    if !table_uri.ends_with('/') {
        table_uri.push('/');
    }
    Ok(Opened {
        plugin,
        table_uri,
        header,
        schema,
        storage: ctx.storage.clone(),
        verbose: request.verbose,
    })
}

fn check_refusal(ctx: &HostCtx) -> Result<(), PlanError> {
    if let Some(refusal) = ctx.io_error_kinds.refusal() {
        return Err(PlanError::MalformedTable(format!(
            "{PLUGIN_NAME}: {refusal}"
        )));
    }
    Ok(())
}

fn call_result<T>(ctx: &HostCtx, output: FfiResult<T>) -> Result<T, PlanError> {
    check_refusal(ctx)?;
    output.into_result().map_err(|error| {
        let io_kind = ctx.io_error_kind(&error.message());
        plan_error(error, io_kind)
    })
}

fn plan_error(error: FfiError, io_kind: Option<std::io::ErrorKind>) -> PlanError {
    let kind = error.kind();
    match kind {
        FfiErrorKind::INVALID_INPUT => PlanError::InvalidInput(error.message().to_string()),
        FfiErrorKind::NOT_IMPLEMENTED => {
            PlanError::Unsupported(format!("{PLUGIN_NAME}: {}", error.message()))
        },
        FfiErrorKind::SNAPSHOT_UNAVAILABLE => {
            PlanError::SnapshotUnavailable(format!("{PLUGIN_NAME}: {}", error.message()))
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
    use polars_io_ext_ffi::common::{ArrowSchema, FfiResult, FfiStr};
    use polars_io_ext_ffi::delta_v2::{
        FfiPlanRequest, FfiRequest, Host, OpenOutput, Output, Plugin,
    };

    use super::*;

    fn struct_field(columns: &[(&str, ArrowDataType)]) -> Field {
        Field::new(
            "".into(),
            ArrowDataType::Struct(
                columns
                    .iter()
                    .map(|(name, dtype)| Field::new((*name).into(), dtype.clone(), false))
                    .collect(),
            ),
            false,
        )
    }

    fn schema(reversed: bool) -> ArrowSchema {
        let mut fields = [
            ("data", ArrowDataType::Int64),
            ("other", ArrowDataType::Int64),
        ];
        if reversed {
            fields.reverse();
        }
        let schema = ffi::export_field_to_c(&struct_field(&fields));
        // SAFETY: both types use the Arrow C schema layout.
        unsafe { ArrowSchema::transmute_from(schema) }
    }

    unsafe extern "C" fn open_fixture(
        _host: *const Host,
        request: *const FfiRequest,
    ) -> FfiResult<OpenOutput> {
        if unsafe { (*request).version }.into_option() == Some(2) {
            return FfiResult::Err(FfiError::new(
                FfiErrorKind::INVALID_INPUT,
                "version does not exist".to_owned(),
            ));
        }
        FfiResult::Ok(OpenOutput {
            header: fixture_header().into_ffi(),
            schema: schema(false),
        })
    }

    fn fixture_header() -> OutputHeader {
        OutputHeader {
            version: 1,
            min_reader_version: 3,
            reader_features: Some(vec!["a".into(), "b".into()]),
            ..Default::default()
        }
    }

    unsafe extern "C" fn replay_fixture(
        _host: *const Host,
        request: *const FfiPlanRequest,
    ) -> FfiResult<Output> {
        let request = PlanRequest::from_ffi(unsafe { &*request }).unwrap();
        assert_eq!(request.version, 1);
        assert_eq!(request.table_uri, "file:///unused/");
        assert!(request.verbose);

        let mut header = fixture_header();
        let features = header.reader_features.as_mut().unwrap();
        features.reverse();
        let columns = request.statistics_columns;
        let changed_features = columns.as_ref().is_some_and(Vec::is_empty);
        let changed_schema = columns.is_some_and(|columns| columns == ["other"]);
        if changed_features {
            features.pop();
        }
        let files = if changed_schema || changed_features {
            // Replay drift must be reported before importing the stream.
            ffi::ArrowArrayStream::empty()
        } else {
            ffi::export_iterator(
                Box::new(std::iter::empty()),
                struct_field(&[("path", ArrowDataType::Utf8View)]),
            )
        };
        FfiResult::Ok(Output {
            header: header.into_ffi(),
            schema: schema(changed_schema),
            // SAFETY: both types use the Arrow C stream layout.
            files: unsafe { ArrowArrayStream::transmute_from(files) },
        })
    }

    static PLUGIN: Plugin = Plugin {
        open: open_fixture,
        plan: replay_fixture,
    };

    #[test]
    fn imports_an_empty_snapshot_and_preserves_invalid_input() {
        assert!(registry::set_locator(Box::new(|package, id| {
            assert_eq!(package, PLUGIN_NAME);
            assert_eq!(id, delta_v2::ID);
            Ok((&raw const PLUGIN).cast())
        })));
        let mut request = Request {
            table_uri: "file:///unused".to_owned(),
            verbose: true,
            ..Default::default()
        };
        let planned = plan(&request, None).unwrap();
        assert_eq!(planned.header, fixture_header());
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
    fn validates_exact_version_and_replay_identity() {
        let mut request = Request {
            table_uri: "file:///unused".to_owned(),
            version: Some(1),
            verbose: true,
            ..Default::default()
        };
        let opened = open_with(&PLUGIN, &request, None).unwrap();
        assert_eq!(opened.header(), &fixture_header());
        assert!(opened.schema().contains("data"));
        for (columns, changed) in [(vec![], "header"), (vec!["other".into()], "schema")] {
            assert!(matches!(
                opened.plan(Some(columns)),
                Err(PlanError::MalformedTable(message))
                    if message.contains(&format!("snapshot {changed} changed"))
            ));
        }
        request.version = Some(3);
        assert!(matches!(
            open_with(&PLUGIN, &request, None),
            Err(PlanError::MalformedTable(message)) if message.contains("requested version 3")
        ));
        assert!(!same_snapshot_metadata(
            &OutputHeader::default(),
            &OutputHeader {
                reader_features: Some(vec![]),
                ..Default::default()
            },
        ));
    }

    #[test]
    fn rejects_http_tables_before_calling_the_plugin() {
        for table_uri in ["http://host/t/", "https://host/t/?token=secret"] {
            let request = Request {
                table_uri: table_uri.to_owned(),
                ..Default::default()
            };
            assert!(matches!(
                open_with(&PLUGIN, &request, None),
                Err(PlanError::Unsupported(message))
                    if message.contains("HTTP storage cannot list the transaction log")
                        && !message.contains("secret")
            ));
        }
    }

    #[test]
    fn confinement_refusal_overrides_plugin_and_import_errors() {
        unsafe extern "C" fn refuse_open(
            host: *const Host,
            request: *const FfiRequest,
        ) -> FfiResult<OpenOutput> {
            if unsafe { (*request).version }.into_option().is_some() {
                return unsafe { open_fixture(host, request) };
            }
            let host = unsafe { &*host };
            let rt = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap();
            let error = rt
                .block_on(unsafe {
                    (host.get_storage)(host.ctx, FfiStr::new("s3://bucket/outside"))
                })
                .into_result()
                .err()
                .unwrap();
            assert_eq!(error.kind(), FfiErrorKind::INVALID_ARGUMENT);
            FfiResult::Err(FfiError::new(
                FfiErrorKind::IO,
                "kernel I/O failure".to_owned(),
            ))
        }

        unsafe extern "C" fn refuse_replay(
            host: *const Host,
            request: *const FfiPlanRequest,
        ) -> FfiResult<Output> {
            let host = unsafe { &*host };
            let request = unsafe { &*request };
            let rt = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap();
            let handle = rt
                .block_on(unsafe { (host.get_storage)(host.ctx, request.table_uri) })
                .into_result()
                .unwrap();
            let error = rt
                .block_on(unsafe { (host.storage_get)(handle, FfiStr::new("s3://bucket/outside")) })
                .into_result()
                .err()
                .unwrap();
            unsafe { (host.storage_release)(handle) };
            assert_eq!(error.kind(), FfiErrorKind::INVALID_ARGUMENT);
            FfiResult::Ok(Output {
                header: fixture_header().into_ffi(),
                schema: ArrowSchema::empty(),
                // SAFETY: both types use the Arrow C stream layout.
                files: unsafe { ArrowArrayStream::transmute_from(ffi::ArrowArrayStream::empty()) },
            })
        }

        static REFUSING_PLUGIN: Plugin = Plugin {
            open: refuse_open,
            plan: refuse_replay,
        };
        let mut request = Request {
            table_uri: "s3://bucket/table/".to_owned(),
            ..Default::default()
        };
        assert!(matches!(
            open_with(&REFUSING_PLUGIN, &request, None),
            Err(PlanError::MalformedTable(message))
                if message.contains("storage requested outside the Delta table root")
        ));
        request.version = Some(1);
        let opened = open_with(&REFUSING_PLUGIN, &request, None).unwrap();
        assert!(matches!(
            opened.plan(None),
            Err(PlanError::MalformedTable(message))
                if message.contains("storage requested outside the Delta table root")
        ));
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
                PlanError::Polars(PolarsError::IO { error, .. }) if error.kind() == expected
            ));
        }
        assert!(matches!(
            error(FfiErrorKind::INVALID_ARGUMENT, None),
            PlanError::MalformedTable(message) if message == "polars_delta: failure"
        ));
        assert!(matches!(
            error(FfiErrorKind::NOT_IMPLEMENTED, None),
            PlanError::Unsupported(message) if message == "polars_delta: failure"
        ));
    }
}
