use polars::prelude::{CloudScheme, PolarsError, Schema};
use polars_io_ext_ffi::delta_v2::Request;
use polars_io_ext_host::delta::{Plan, PlanError, plan};
use pyo3::exceptions::{PyImportError, PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::conversion::Wrap;
use crate::dataframe::PyDataFrame;
use crate::error::PyPolarsErr;
use crate::io::cloud_options::OptPyCloudOptions;
use crate::utils::EnterPolarsExt;

pyo3::create_exception!(
    polars._plr,
    _DeltaMalformedTableError,
    crate::exceptions::ComputeError,
    "The Delta table is malformed or the read was refused."
);

impl From<PlanError> for PyPolarsErr {
    fn from(error: PlanError) -> Self {
        match error {
            PlanError::PluginUnavailable(msg) => Self::Python(PyImportError::new_err(msg)),
            PlanError::InvalidInput(msg) => Self::Python(PyValueError::new_err(msg)),
            PlanError::SnapshotUnavailable(msg) => {
                Self::Polars(PolarsError::ComputeError(msg.into()))
            },
            PlanError::Unsupported(msg) => Self::Python(PyNotImplementedError::new_err(msg)),
            PlanError::MalformedTable(msg) => Self::Python(_DeltaMalformedTableError::new_err(msg)),
            PlanError::Polars(error) => Self::Polars(error),
        }
    }
}

/// Plan one Delta snapshot. Returns the protocol header, logical schema, and file list.
#[pyfunction]
#[pyo3(signature = (*, table_uri, version, timestamp_ms, storage_options, verbose, credential_provider=None))]
pub fn _delta_plugin_plan<'py>(
    py: Python<'py>,
    table_uri: String,
    version: Option<i64>,
    timestamp_ms: Option<i64>,
    storage_options: OptPyCloudOptions<'py>,
    verbose: bool,
    credential_provider: Option<Py<PyAny>>,
) -> PyResult<(Bound<'py, PyDict>, Wrap<Schema>, PyDataFrame)> {
    let cloud_options = storage_options
        .extract_opt_cloud_options(CloudScheme::from_path(&table_uri), credential_provider)?;
    let request = Request {
        table_uri,
        version,
        timestamp_ms,
        verbose,
    };
    crate::io::io_plugin::install_locator();
    let Plan {
        header,
        schema,
        files,
        ..
    } = py.enter_polars(move || plan(&request, cloud_options))?;

    let dict = PyDict::new(py);
    dict.set_item("table_id", header.table_id)?;
    dict.set_item("version", header.version)?;
    dict.set_item("min_reader_version", header.min_reader_version)?;
    dict.set_item("reader_features", header.reader_features)?;
    dict.set_item("partition_columns", header.partition_columns)?;
    Ok((dict, Wrap(schema), PyDataFrame::new(files)))
}
