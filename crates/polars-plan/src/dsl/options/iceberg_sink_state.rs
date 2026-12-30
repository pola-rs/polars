use std::collections::BTreeMap;

use polars_utils::pl_str::PlSmallStr;
#[cfg(feature = "python")]
use polars_utils::python_function::PythonObject;

use super::iceberg_properties::IcebergProperties;

/// `class IcebergSinkState` in Python
#[derive(Clone, PartialEq, Debug, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
#[cfg_attr(feature = "python", derive(pyo3::IntoPyObject, pyo3::FromPyObject))]
pub struct IcebergSinkState {
    /// Python class module. `None` means it will be lazily resolved using the catalog_name.
    pub py_catalog_class_module: Option<PlSmallStr>,
    /// Python class qualname. `None` means it will be lazily resolved using the catalog_name.
    pub py_catalog_class_qualname: Option<PlSmallStr>,

    pub catalog_name: PlSmallStr,
    pub catalog_properties: IcebergProperties,

    pub table_name: PlSmallStr,
    pub mode: IcebergCommitMode,
    pub schema_mode: Option<IcebergSchemaMode>,
    #[cfg(feature = "python")]
    pub overwrite_filter: Option<PythonObject>, // pyiceberg.expressions.BooleanExpression
    pub dynamic_partition_overwrite: bool,
    pub create_if_not_exists: bool,
    pub create_namespace_if_not_exists: bool,
    pub snapshot_properties: BTreeMap<PlSmallStr, PlSmallStr>,
    pub iceberg_storage_properties: IcebergProperties,
    pub compression: PlSmallStr,
    pub compression_level: Option<i32>,
    pub row_group_size: Option<usize>,
    pub maintain_order: bool,
    pub sort_order_id: Option<i32>,
    pub partition_spec_id: Option<i32>,
    pub table_uuid: Option<PlSmallStr>,
    pub schema_id: Option<i32>,
    pub last_column_id: Option<i32>,
    pub require_empty_table: bool,
    pub branch: PlSmallStr,

    pub sink_uuid_str: String,
    /// The sink does not commit its files itself: they are committed together with those of the
    /// other sinks that have the same `sink_uuid_str`.
    #[cfg_attr(feature = "serde", serde(default))]
    pub grouped_commit: bool,

    #[cfg(feature = "python")]
    pub table_: Option<PythonObject>, // NoPickleOption[pyiceberg.table.Table]

    #[cfg(feature = "python")]
    pub catalog_: Option<PythonObject>, // NoPickleOption[pyiceberg.catalog.Catalog]

    #[cfg(feature = "python")]
    pub source_schema: Option<PythonObject>, // pyarrow.Schema

    #[cfg(feature = "python")]
    pub commit_result_df: Option<PythonObject>, // NoPickleOption[pl.DataFrame]

    #[cfg(feature = "python")]
    pub write_dirs: Option<PythonObject>, // _WriteDirs: the directories cleanup may remove

    #[cfg(feature = "python")]
    pub replace_files: Option<PythonObject>, // _ReplaceFiles: the data files a commit replaces
}

#[derive(Copy, Clone, PartialEq, Debug, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub enum IcebergCommitMode {
    Append,
    Overwrite,
}

#[derive(Copy, Clone, PartialEq, Debug, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub enum IcebergSchemaMode {
    Merge,
    Overwrite,
}

#[cfg(feature = "python")]
mod _python_impl {
    use std::convert::Infallible;

    use polars_core::error::PolarsResult;
    use pyo3::exceptions::PyValueError;
    use pyo3::pybacked::PyBackedStr;
    use pyo3::types::PyString;
    use pyo3::{Borrowed, Bound, FromPyObject, IntoPyObject, Py, PyAny, PyErr, PyResult, intern};

    use super::{IcebergCommitMode, IcebergSchemaMode, IcebergSinkState};
    use crate::dsl::sink::{SinkedPathsCallbackArgs, commit_sinked_files};

    impl IcebergSinkState {
        /// Commits the sinked files to the table, returning the id of the snapshot
        /// the commit created.
        ///
        /// The id is `None` when the commit created no snapshot, or when that
        /// snapshot has expired.
        pub fn commit(&self, args: SinkedPathsCallbackArgs) -> PolarsResult<Option<i64>> {
            let state = self.clone().into_sink_state_obj()?;
            commit_sinked_files("Iceberg", &state, args)?;
            polars_utils::python_stack::attach(|py| {
                let snapshot_id = state.call_method0(py, intern!(py, "committed_snapshot_id"))?;
                Ok(snapshot_id.extract(py)?)
            })
        }

        pub(crate) fn into_sink_state_obj(self) -> PyResult<Py<PyAny>> {
            polars_utils::python_stack::attach(|py| {
                polars_utils::python_convert_registry::get_python_convert_registry()
                    .py_iceberg_sink_state_class(py)
                    .call(py, (), Some(&self.into_pyobject(py)?))
            })
        }
    }

    impl<'py> IntoPyObject<'py> for IcebergCommitMode {
        type Target = PyString;
        type Output = Bound<'py, Self::Target>;
        type Error = Infallible;

        fn into_pyobject(self, py: pyo3::Python<'py>) -> Result<Self::Output, Self::Error> {
            match self {
                Self::Append => "append",
                Self::Overwrite => "overwrite",
            }
            .into_pyobject(py)
        }
    }

    impl<'a, 'py> FromPyObject<'a, 'py> for IcebergCommitMode {
        type Error = PyErr;

        fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
            Ok(match &*ob.extract::<PyBackedStr>()? {
                "append" => Self::Append,
                "overwrite" => Self::Overwrite,
                v => {
                    return Err(PyValueError::new_err(format!(
                        "invalid iceberg commit mode: '{v}'"
                    )));
                },
            })
        }
    }

    impl<'py> IntoPyObject<'py> for IcebergSchemaMode {
        type Target = PyString;
        type Output = Bound<'py, Self::Target>;
        type Error = Infallible;

        fn into_pyobject(self, py: pyo3::Python<'py>) -> Result<Self::Output, Self::Error> {
            match self {
                Self::Merge => "merge",
                Self::Overwrite => "overwrite",
            }
            .into_pyobject(py)
        }
    }

    impl<'a, 'py> FromPyObject<'a, 'py> for IcebergSchemaMode {
        type Error = PyErr;

        fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
            Ok(match &*ob.extract::<PyBackedStr>()? {
                "merge" => Self::Merge,
                "overwrite" => Self::Overwrite,
                v => {
                    return Err(PyValueError::new_err(format!(
                        "invalid iceberg schema mode: '{v}'"
                    )));
                },
            })
        }
    }
}
