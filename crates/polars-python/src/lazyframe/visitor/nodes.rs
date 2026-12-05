use polars::prelude::deletion::DeletionFilesList;
use polars::prelude::python_dsl::PythonScanSource;
use polars::prelude::{
    CastColumnsPolicy, ColumnMapping, ExtraColumnsPolicy, MissingColumnsPolicy, PredicateFileSkip,
};
use polars_core::prelude::IdxSize;
use polars_core::schema::iceberg::{IcebergColumn, IcebergColumnType, IcebergSchema};
#[cfg(feature = "asof_join")]
use polars_defs::join::AsofStrategy;
use polars_defs::join::JoinType;
use polars_io::HiveOptions;
use polars_io::cloud::CloudOptions;
use polars_io::external_reader::ExternalReaderBuilder;
use polars_plan::dsl::default_values::{DefaultFieldValues, IcebergDefaultFieldValues};
use polars_plan::dsl::deletion::IcebergPositionDeletes;
use polars_plan::plans::{HintIR, IR};
use polars_plan::prelude::{
    FileScanIR, FileWriteFormat, FunctionIR, JoinTypeOptionsIR, PythonPredicate, SinkTypeIR,
    UnifiedScanArgs,
};
use polars_utils::pl_str::PlSmallStr;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};

use super::expr_nodes::PyGroupbyOptions;
use crate::error::PyPolarsErr;
use crate::lazyframe::visit::PyExprIR;
use crate::series::PySeries;
use crate::{PyDataFrame, Wrap};

/// Reject sink options that can't be passed on to the visitor.
fn check_sink_supported(payload: &SinkTypeIR) -> PyResult<()> {
    let file_format = match payload {
        SinkTypeIR::File(options) => &options.file_format,
        SinkTypeIR::Partitioned(options) => &options.file_format,
        SinkTypeIR::Memory | SinkTypeIR::Callback(_) => return Ok(()),
    };
    match file_format {
        #[cfg(feature = "parquet")]
        FileWriteFormat::Parquet(options) if options.encryption.is_some() => {
            Err(PyNotImplementedError::new_err("parquet encryption"))
        },
        _ => Ok(()),
    }
}

fn scan_type_to_pyobject(
    py: Python<'_>,
    scan_type: &FileScanIR,
    cloud_options: &Option<CloudOptions>,
) -> PyResult<Py<PyAny>> {
    match scan_type {
        #[cfg(feature = "csv")]
        FileScanIR::Csv { options } => {
            let options = serde_json::to_string(options)
                .map_err(|err| PyValueError::new_err(format!("{err:?}")))?;
            let cloud_options = serde_json::to_string(cloud_options)
                .map_err(|err| PyValueError::new_err(format!("{err:?}")))?;
            Ok(("csv", options, cloud_options).into_py_any(py)?)
        },
        #[cfg(feature = "parquet")]
        FileScanIR::Parquet { options, .. } => {
            if options.decryption.is_some() {
                return Err(PyNotImplementedError::new_err("parquet decryption"));
            }
            let options = serde_json::to_string(options)
                .map_err(|err| PyValueError::new_err(format!("{err:?}")))?;
            let cloud_options = serde_json::to_string(cloud_options)
                .map_err(|err| PyValueError::new_err(format!("{err:?}")))?;
            Ok(("parquet", options, cloud_options).into_py_any(py)?)
        },
        #[cfg(feature = "ipc")]
        FileScanIR::Ipc { .. } => Err(PyNotImplementedError::new_err("ipc scan")),
        #[cfg(feature = "json")]
        FileScanIR::NDJson { options, .. } => {
            let options = serde_json::to_string(options)
                .map_err(|err| PyValueError::new_err(format!("{err:?}")))?;
            Ok(("ndjson", options).into_py_any(py)?)
        },
        #[cfg(feature = "scan_lines")]
        FileScanIR::Lines { name } => Ok(("lines", name.as_str()).into_py_any(py)?),
        FileScanIR::ExpandedPaths { name } => {
            Ok(("expanded-paths", name.as_str()).into_py_any(py)?)
        },
        FileScanIR::ExternalReaderBuilder { external } => match external {
            ExternalReaderBuilder::Python(object) => {
                Ok(("external-reader", object).into_py_any(py)?)
            },
            #[cfg(feature = "io_plugin_ffi")]
            ExternalReaderBuilder::Ffi(_) => Err(PyNotImplementedError::new_err("I/O plugin scan")),
            ExternalReaderBuilder::Rust(()) => unreachable!(),
        },
        FileScanIR::PythonDataset { .. } => {
            Err(PyNotImplementedError::new_err("python dataset scan"))
        },
        FileScanIR::Anonymous { .. } => Err(PyNotImplementedError::new_err("anonymous scan")),
    }
}

#[pyclass(frozen)]
/// Scan a table with an optional predicate from a python function
pub struct PythonScan {
    #[pyo3(get)]
    options: Py<PyAny>,
}

#[pyclass(frozen)]
/// Slice the table
pub struct Slice {
    #[pyo3(get)]
    input: usize,
    #[pyo3(get)]
    offset: i64,
    #[pyo3(get)]
    len: IdxSize,
}

#[pyclass(frozen)]
/// Filter the table with a boolean expression
pub struct Filter {
    #[pyo3(get)]
    input: usize,
    #[pyo3(get)]
    predicate: PyExprIR,
}

#[pyclass(frozen)]
#[derive(Clone)]
pub struct PyFileOptions {
    inner: UnifiedScanArgs,
}

#[pymethods]
impl PyFileOptions {
    // TODO: @3.0: Expose a slice that runs to the end with a `None` length.
    #[getter]
    fn n_rows(&self) -> Option<(i64, IdxSize)> {
        self.inner
            .pre_slice
            .map(|slice| slice.to_legacy_signed_offset_len())
    }
    #[getter]
    fn with_columns(&self) -> Option<Vec<&str>> {
        self.inner
            .projection
            .as_ref()?
            .iter()
            .map(|x| x.as_str())
            .collect::<Vec<_>>()
            .into()
    }
    #[getter]
    fn cache(&self, _py: Python<'_>) -> bool {
        self.inner.cache
    }
    #[getter]
    fn row_index(&self) -> Option<(&str, IdxSize)> {
        self.inner
            .row_index
            .as_ref()
            .map(|n| (n.name.as_str(), n.offset))
    }
    #[getter]
    fn rechunk(&self, _py: Python<'_>) -> bool {
        self.inner.rechunk
    }
    #[getter]
    fn hive_options(&self) -> Option<Wrap<HiveOptions>> {
        let hive_options = &self.inner.hive_options;

        (hive_options.enabled == Some(true)).then(|| Wrap(hive_options.clone()))
    }
    #[getter]
    fn include_file_paths(&self, _py: Python<'_>) -> Option<&str> {
        self.inner.include_file_paths.as_deref()
    }

    /// One of:
    /// * None
    /// * (
    ///     "iceberg",
    ///     (
    ///         dict[int, list[str]],  # position deletes
    ///         dict[int, str],        # deletion vectors
    ///     ),
    /// )
    ///
    /// Raises for Iceberg equality deletes.
    #[getter]
    fn deletion_files(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(match &self.inner.deletion_files {
            None => py.None().into_any(),
            Some(DeletionFilesList::Iceberg(deletes)) => {
                deletes.validate(None).map_err(PyPolarsErr::from)?;
                if deletes.has_equality_deletes() {
                    return Err(PyNotImplementedError::new_err(
                        "iceberg equality deletes are not supported by the visitor",
                    ));
                }

                let position_deletes = PyDict::new(py);
                let deletion_vectors = PyDict::new(py);

                for (k, v) in deletes
                    .by_source
                    .iter()
                    .filter_map(|(k, d)| d.position.as_ref().map(|p| (k, p)))
                {
                    match v {
                        IcebergPositionDeletes::PositionDeletes { delete_files, .. } => {
                            // The output has no data file path to filter shared files by.
                            if delete_files.iter().any(|f| f.shared) {
                                return Err(PyNotImplementedError::new_err(
                                    "iceberg position delete files of several data files",
                                ));
                            }

                            let py_paths = PyList::empty(py);

                            for f in delete_files.iter() {
                                py_paths.append(f.path.as_str())?;
                            }

                            position_deletes.set_item(*k, py_paths)?;
                        },
                        IcebergPositionDeletes::DeletionVector { path, .. } => {
                            deletion_vectors.set_item(*k, path.as_str())?
                        },
                    }
                }

                ("iceberg", (position_deletes, deletion_vectors))
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()
            },
            Some(DeletionFilesList::Delta(vectors)) => {
                use polars_plan::dsl::deletion::DeltaDeletionVectorLocation;
                let out = PyDict::new(py);
                for (key, vector) in vectors.iter() {
                    let (location, offset): (Py<PyAny>, u64) = match &vector.location {
                        DeltaDeletionVectorLocation::Inline(bytes) => {
                            (pyo3::types::PyBytes::new(py, bytes).into_any().unbind(), 0)
                        },
                        DeltaDeletionVectorLocation::File { path, offset } => (
                            path.as_str().into_pyobject(py)?.into_any().unbind(),
                            *offset,
                        ),
                    };
                    out.set_item(
                        key,
                        (location, offset, vector.size_in_bytes, vector.cardinality),
                    )?;
                }
                ("delta-deletion-vector-native", out)
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()
            },
            Some(DeletionFilesList::DeltaPythonCallback(provider)) => {
                ("delta-deletion-vector", provider.callback().0.clone_ref(py))
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()
            },
        })
    }

    /// One of:
    /// * None
    /// * ("iceberg-column-mapping", dict[int, column])
    #[getter]
    fn column_mapping(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(match &self.inner.column_mapping {
            None => py.None().into_any(),

            Some(ColumnMapping::Delta { schema, by_name }) => (
                if *by_name {
                    "delta-name-mapping"
                } else {
                    "delta-id-mapping"
                },
                iceberg_schema_to_pyobject(py, schema)?,
            )
                .into_pyobject(py)?
                .into_any()
                .unbind(),
            Some(ColumnMapping::Iceberg { schema, .. }) => (
                "iceberg-column-mapping",
                iceberg_schema_to_pyobject(py, schema)?,
            )
                .into_pyobject(py)?
                .into_any()
                .unbind(),
        })
    }

    /// One of:
    /// * None
    /// * (
    ///     "iceberg",
    ///     (
    ///       dict[int, Series | str],  # identity transformed partition fields
    ///       dict[int, Series],        # V3 initial-default values
    ///     )
    ///   )
    ///
    #[getter]
    fn default_values(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        Ok(match &self.inner.default_values {
            None => py.None().into_any(),

            Some(DefaultFieldValues::Iceberg(default_values)) => {
                let IcebergDefaultFieldValues {
                    identity_transformed_partition_fields,
                    identity_partition_present: _,
                    initial_defaults,
                } = default_values.as_ref();

                let partition_fields = PyDict::new(py);

                for (physical_id, value) in identity_transformed_partition_fields.iter() {
                    let value = match value {
                        Ok(column) => PySeries::new(column.as_materialized_series().clone())
                            .into_py_any(py)?,
                        Err(err_msg) => err_msg.into_py_any(py)?,
                    };

                    partition_fields.set_item(*physical_id, value)?;
                }

                let defaults = PyDict::new(py);

                for (physical_id, scalar) in initial_defaults.iter() {
                    defaults.set_item(
                        *physical_id,
                        PySeries::new(scalar.clone().into_series(PlSmallStr::EMPTY)),
                    )?;
                }

                ("iceberg", (partition_fields, defaults))
                    .into_pyobject(py)?
                    .into_any()
                    .unbind()
            },
        })
    }

    #[getter]
    fn table_statistics(&self) -> Option<PyDataFrame> {
        self.inner
            .table_statistics
            .as_ref()
            .map(|table_statistics| PyDataFrame::new(table_statistics.0.as_ref().clone()))
    }

    #[getter]
    fn row_count(&self) -> Option<(u64, u64)> {
        self.inner.row_count
    }

    #[getter]
    fn missing_columns_policy(&self) -> Wrap<MissingColumnsPolicy> {
        Wrap(self.inner.missing_columns_policy)
    }

    #[getter]
    fn extra_columns_policy(&self) -> Wrap<ExtraColumnsPolicy> {
        Wrap(self.inner.extra_columns_policy)
    }

    #[getter]
    fn cast_columns_policy(&self) -> Wrap<CastColumnsPolicy> {
        Wrap(self.inner.cast_columns_policy.clone())
    }
}

fn iceberg_schema_to_pyobject(py: Python<'_>, schema: &IcebergSchema) -> PyResult<Py<PyAny>> {
    let out = PyDict::new(py);

    for (physical_id, column) in schema.iter() {
        out.set_item(*physical_id, iceberg_column_to_pyobject(py, column)?)?;
    }

    Ok(out.into_any().unbind())
}

fn iceberg_column_to_pyobject(py: Python<'_>, column: &IcebergColumn) -> PyResult<Py<PyAny>> {
    let IcebergColumn {
        name,
        physical_id,
        type_,
        mapped_names: _,
        is_delta_variant: _,
    } = column;

    let type_ = match type_ {
        IcebergColumnType::Primitive { dtype } => {
            ("primitive", Wrap(dtype.clone())).into_py_any(py)?
        },
        IcebergColumnType::List(inner) => {
            ("list", iceberg_column_to_pyobject(py, inner)?).into_py_any(py)?
        },
        IcebergColumnType::FixedSizeList(inner, width) => (
            "fixed-size-list",
            iceberg_column_to_pyobject(py, inner)?,
            *width,
        )
            .into_py_any(py)?,
        IcebergColumnType::Map(key, value) => (
            "map",
            iceberg_column_to_pyobject(py, key)?,
            iceberg_column_to_pyobject(py, value)?,
        )
            .into_py_any(py)?,
        IcebergColumnType::Struct(fields) => {
            ("struct", iceberg_schema_to_pyobject(py, fields)?).into_py_any(py)?
        },
    };

    (name.as_str(), *physical_id, type_).into_py_any(py)
}

#[pyclass(frozen)]
/// Scan a table from file
pub struct Scan {
    #[pyo3(get)]
    paths: Py<PyAny>,
    #[pyo3(get)]
    file_info: Py<PyAny>,
    #[pyo3(get)]
    hive_parts: Option<PyDataFrame>,
    #[pyo3(get)]
    predicate: Option<PyExprIR>,
    #[pyo3(get)]
    file_options: PyFileOptions,
    #[pyo3(get)]
    scan_type: Py<PyAny>,
    #[pyo3(get)]
    source_sizes: Option<Vec<u64>>,
}

#[pyclass(frozen)]
/// Scan a table from an existing dataframe
pub struct DataFrameScan {
    #[pyo3(get)]
    df: PyDataFrame,
    #[pyo3(get)]
    projection: Py<PyAny>,
    #[pyo3(get)]
    selection: Option<PyExprIR>,
}

#[pyclass(frozen)]
/// Project out columns from a table
pub struct SimpleProjection {
    #[pyo3(get)]
    input: usize,
}

#[pyclass(frozen)]
/// Column selection
pub struct Select {
    #[pyo3(get)]
    input: usize,
    #[pyo3(get)]
    expr: Vec<PyExprIR>,
    #[pyo3(get)]
    should_broadcast: bool,
}

#[pyclass(frozen)]
/// Sort the table
pub struct Sort {
    #[pyo3(get)]
    input: usize,
    #[pyo3(get)]
    by_column: Vec<PyExprIR>,
    #[pyo3(get)]
    sort_options: (bool, Vec<bool>, Vec<bool>),
    #[pyo3(get)]
    slice: Option<(i64, usize, Option<u128>)>,
}

#[pyclass(frozen)]
/// Cache the input at this point in the LP
pub struct Cache {
    #[pyo3(get)]
    input: usize,
    #[pyo3(get)]
    id_: u128,
}

#[pyclass(frozen)]
/// Groupby aggregation
pub struct GroupBy {
    #[pyo3(get)]
    input: usize,
    #[pyo3(get)]
    keys: Vec<PyExprIR>,
    #[pyo3(get)]
    aggs: Vec<PyExprIR>,
    #[pyo3(get)]
    apply: (),
    #[pyo3(get)]
    maintain_order: bool,
    #[pyo3(get)]
    options: Py<PyAny>,
}

#[pyclass(frozen)]
/// Join operation
pub struct Join {
    #[pyo3(get)]
    input_left: usize,
    #[pyo3(get)]
    input_right: usize,
    #[pyo3(get)]
    left_on: Vec<PyExprIR>,
    #[pyo3(get)]
    right_on: Vec<PyExprIR>,
    #[pyo3(get)]
    predicate: Option<PyExprIR>,
    #[pyo3(get)]
    options: Py<PyAny>,
}

#[pyclass(frozen)]
/// Join operation
pub struct Gather {
    #[pyo3(get)]
    input: usize,
    #[pyo3(get)]
    idxs: usize,
    #[pyo3(get)]
    null_on_oob: bool,
}

#[pyclass(frozen)]
/// Merge sorted operation
pub struct MergeSorted {
    #[pyo3(get)]
    input_left: usize,
    #[pyo3(get)]
    input_right: usize,
    #[pyo3(get)]
    key: Vec<String>,
    #[pyo3(get)]
    maintain_order: bool,
}

#[pyclass(frozen)]
/// Adding columns to the table without a Join
pub struct HStack {
    #[pyo3(get)]
    input: usize,
    #[pyo3(get)]
    exprs: Vec<PyExprIR>,
    #[pyo3(get)]
    should_broadcast: bool,
}

#[pyclass(frozen)]
/// Like Select, but all operations produce a single row.
pub struct Reduce {
    #[pyo3(get)]
    input: usize,
    #[pyo3(get)]
    exprs: Vec<PyExprIR>,
}

#[pyclass(frozen)]
/// Remove duplicates from the table
pub struct Distinct {
    #[pyo3(get)]
    input: usize,
    #[pyo3(get)]
    options: Py<PyAny>,
}
#[pyclass(frozen)]
/// A (User Defined) Function
pub struct MapFunction {
    #[pyo3(get)]
    input: usize,
    #[pyo3(get)]
    function: Py<PyAny>,
}
#[pyclass(frozen)]
pub struct Union {
    #[pyo3(get)]
    inputs: Vec<usize>,
    #[pyo3(get)]
    slice: Option<(i64, usize)>,
    #[pyo3(get)]
    rows: (Option<usize>, usize),
    #[pyo3(get)]
    maintain_order: bool,
}
#[pyclass(frozen)]
/// Horizontal concatenation of multiple plans
pub struct HConcat {
    #[pyo3(get)]
    inputs: Vec<usize>,
    #[pyo3(get)]
    options: Py<PyAny>,
}

#[pyclass(frozen)]
pub struct Sink {
    #[pyo3(get)]
    input: usize,
    #[pyo3(get)]
    payload: Py<PyAny>,
}

pub(crate) fn into_py(py: Python<'_>, plan: &IR) -> PyResult<Py<PyAny>> {
    match plan {
        IR::PythonScan { options } => {
            let python_src = match options.python_source {
                PythonScanSource::Pyarrow => "pyarrow",
                PythonScanSource::Cuda => "cuda",
                PythonScanSource::IOPlugin => "io_plugin",
            };

            PythonScan {
                options: (
                    options
                        .scan_fn
                        .as_ref()
                        .map_or_else(|| py.None(), |s| s.0.clone_ref(py)),
                    options.with_columns.as_ref().map_or_else(
                        || Ok(py.None()),
                        |cols| {
                            cols.iter()
                                .map(|x| x.as_str())
                                .collect::<Vec<_>>()
                                .into_py_any(py)
                        },
                    )?,
                    python_src,
                    match &options.predicate {
                        PythonPredicate::None => py.None(),
                        PythonPredicate::PyArrow(p) => (
                            "pyarrow",
                            format!("{:?}", p),
                            "has_residual",
                            p.has_residual,
                        )
                            .into_py_any(py)?,
                        PythonPredicate::Polars(e) => ("polars", e.node().0).into_py_any(py)?,
                    },
                    options
                        .n_rows
                        .map_or_else(|| Ok(py.None()), |s| s.into_py_any(py))?,
                )
                    .into_py_any(py)?,
            }
            .into_py_any(py)
        },
        IR::Slice { input, slice } => {
            // TODO: @3.0: Expose a slice that runs to the end with a `None` length.
            let (offset, len) = slice.to_legacy_signed_offset_len();
            Slice {
                input: input.0,
                offset,
                len,
            }
            .into_py_any(py)
        },
        IR::Filter { input, predicate } => Filter {
            input: input.0,
            predicate: predicate.into(),
        }
        .into_py_any(py),
        IR::Scan {
            sources,
            file_info: _,
            hive_parts,
            predicate,
            predicate_file_skip_applied,
            output_schema: _,
            scan_type,
            unified_scan_args,
            maintain_order: _,
        } => {
            Scan {
                paths: {
                    let paths = sources
                        .into_paths()
                        .ok_or_else(|| PyNotImplementedError::new_err("scan with BytesIO"))?;

                    let out = PyList::new(py, [] as [(); 0])?;

                    // Manual conversion to preserve `uri://...` - converting Rust `Path` to `PosixPath`
                    // will corrupt to `uri:/...`
                    for path in paths.iter() {
                        out.append(path.as_str())?;
                    }

                    out.into_py_any(py)?
                },
                // TODO: file info
                file_info: py.None(),
                hive_parts: hive_parts
                    .as_ref()
                    .map(|h| PyDataFrame::new(h.df().clone())),
                predicate: predicate
                    .as_ref()
                    .filter(|_| {
                        !matches!(
                            predicate_file_skip_applied,
                            Some(PredicateFileSkip {
                                no_residual_predicate: true,
                                original_len: _,
                            })
                        )
                    })
                    .map(|e| e.into()),
                file_options: PyFileOptions {
                    inner: (**unified_scan_args).clone(),
                },
                scan_type: scan_type_to_pyobject(py, scan_type, &unified_scan_args.cloud_options)?,
                source_sizes: {
                    let bytes_per_source = match &**scan_type {
                        #[cfg(feature = "parquet")]
                        FileScanIR::Parquet {
                            bytes_per_source, ..
                        } => bytes_per_source.as_ref(),
                        _ => None,
                    };

                    bytes_per_source
                        .or(unified_scan_args.source_sizes.as_ref())
                        .map(|sizes| sizes.iter().copied().collect())
                },
            }
        }
        .into_py_any(py),
        IR::DataFrameScan {
            df,
            schema: _,
            output_schema,
        } => DataFrameScan {
            df: PyDataFrame::new((**df).clone()),
            projection: output_schema.as_ref().map_or_else(
                || Ok(py.None()),
                |s| {
                    s.iter_names()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>()
                        .into_py_any(py)
                },
            )?,
            selection: None,
        }
        .into_py_any(py),
        IR::SimpleProjection { input, columns: _ } => {
            SimpleProjection { input: input.0 }.into_py_any(py)
        },
        IR::Select {
            input,
            expr,
            schema: _,
            options,
        } => Select {
            expr: expr.iter().map(|e| e.into()).collect(),
            input: input.0,
            should_broadcast: options.should_broadcast,
        }
        .into_py_any(py),
        IR::Sort {
            input,
            by_column,
            slice,
            sort_options,
        } => Sort {
            input: input.0,
            by_column: by_column.iter().map(|e| e.into()).collect(),
            sort_options: (
                sort_options.maintain_order,
                sort_options.nulls_last.clone(),
                sort_options.descending.clone(),
            ),
            slice: slice.as_ref().map(|(slice, dyn_pred)| {
                let (offset, len) = slice.to_legacy_signed_offset_len();
                (
                    offset,
                    len as usize,
                    dyn_pred.as_ref().map(|p| p.id().as_u128()),
                )
            }),
        }
        .into_py_any(py),
        IR::Cache { input, id } => Cache {
            input: input.0,
            id_: id.as_u128(),
        }
        .into_py_any(py),
        IR::GroupBy {
            input,
            keys,
            aggs,
            schema: _,
            apply,
            maintain_order,
            options,
        } => {
            if options
                .dynamic
                .as_ref()
                .is_some_and(|dynamic| dynamic.placement.is_some())
                || options
                    .rolling
                    .as_ref()
                    .is_some_and(|rolling| rolling.placement.is_some())
            {
                return Err(PyNotImplementedError::new_err(
                    "Not expecting to see a window placement in a user query",
                ));
            }
            GroupBy {
                input: input.0,
                keys: keys.iter().map(|e| e.into()).collect(),
                aggs: aggs.iter().map(|e| e.into()).collect(),
                apply: apply.as_ref().map_or(Ok(()), |_| {
                    Err(PyNotImplementedError::new_err(format!(
                        "apply inside GroupBy {plan:?}"
                    )))
                })?,
                maintain_order: *maintain_order,
                options: PyGroupbyOptions::new(options.as_ref().clone()).into_py_any(py)?,
            }
            .into_py_any(py)
        },
        IR::Join {
            input_left,
            input_right,
            schema: _,
            options,
        } => {
            Join {
                input_left: input_left.0,
                input_right: input_right.0,
                left_on: options.options.left_on().map(|e| e.into()).collect(),
                right_on: options.options.right_on().map(|e| e.into()).collect(),
                predicate: match &options.options {
                    JoinTypeOptionsIR::CrossAndFilter { predicate } => Some(predicate.into()),
                    _ => options.options.fused_predicate().map(|e| e.into()),
                },
                options: {
                    let how = &options.args.how;
                    let name = Into::<&str>::into(how).into_pyobject(py)?;
                    (
                        match how {
                            #[cfg(feature = "asof_join")]
                            JoinType::AsOf(asof_options) => {
                                let strategy = match asof_options.strategy {
                                    AsofStrategy::Backward => "backward",
                                    AsofStrategy::Forward => "forward",
                                    AsofStrategy::Nearest => "nearest",
                                };
                                let left_by = asof_options.left_by.as_ref().map(|cols| {
                                    cols.iter().map(|c| c.as_str()).collect::<Vec<_>>()
                                });
                                let right_by = asof_options.right_by.as_ref().map(|cols| {
                                    cols.iter().map(|c| c.as_str()).collect::<Vec<_>>()
                                });
                                (
                                    name,
                                    strategy,
                                    asof_options.tolerance.as_ref().map_or_else(
                                        || Ok(py.None()),
                                        |t| crate::Wrap(t.as_any_value()).into_py_any(py),
                                    )?,
                                    asof_options.tolerance_str.as_ref().map(|s| s.as_str()),
                                    left_by,
                                    right_by,
                                    asof_options.allow_eq,
                                    asof_options.check_sortedness,
                                )
                                    .into_py_any(py)?
                            },
                            #[cfg(feature = "iejoin")]
                            JoinType::IEJoin => {
                                let JoinTypeOptionsIR::IEJoin { ie_options, .. } = &options.options
                                else {
                                    unreachable!()
                                };
                                (
                                    name,
                                    crate::Wrap(ie_options.operator1).into_py_any(py)?,
                                    ie_options.operator2.as_ref().map_or_else(
                                        || Ok(py.None()),
                                        |op| crate::Wrap(*op).into_py_any(py),
                                    )?,
                                )
                                    .into_py_any(py)?
                            },
                            _ => match &options.options {
                                // An outer join whose ON condition was rewritten to inequalities.
                                #[cfg(feature = "iejoin")]
                                JoinTypeOptionsIR::IEJoin { ie_options, .. } => (
                                    name,
                                    crate::Wrap(ie_options.operator1).into_py_any(py)?,
                                    ie_options.operator2.as_ref().map_or_else(
                                        || Ok(py.None()),
                                        |op| crate::Wrap(*op).into_py_any(py),
                                    )?,
                                )
                                    .into_py_any(py)?,
                                // Shown in IR::explain as NESTED LOOP JOIN.
                                JoinTypeOptionsIR::CrossAndFilter { .. } => {
                                    (name, "cross_and_filter").into_py_any(py)?
                                },
                                _ if options.options.has_fused_predicate() => {
                                    (name, "fused_predicate").into_py_any(py)?
                                },
                                _ => name.into_any().unbind(),
                            },
                        },
                        options.args.nulls_equal,
                        legacy_slice(options.args.slice),
                        options.args.suffix().as_str(),
                        options.args.coalesce.coalesce(how),
                        Into::<&str>::into(options.args.maintain_order),
                    )
                        .into_py_any(py)?
                },
            }
            .into_py_any(py)
        },
        IR::Gather {
            input,
            idxs,
            null_on_oob,
        } => Gather {
            input: input.0,
            idxs: idxs.0,
            null_on_oob: *null_on_oob,
        }
        .into_py_any(py),
        IR::HStack {
            input,
            exprs,
            schema: _,
            options,
        } => HStack {
            input: input.0,
            exprs: exprs.iter().map(|e| e.into()).collect(),
            should_broadcast: options.should_broadcast,
        }
        .into_py_any(py),
        IR::Window { input, exprs, .. } => HStack {
            input: input.0,
            exprs: exprs.iter().map(|e| e.into()).collect(),
            should_broadcast: true,
        }
        .into_py_any(py),
        IR::Distinct { input, options } => Distinct {
            input: input.0,
            options: (
                Into::<&str>::into(options.keep_strategy),
                options.subset.as_ref().map_or_else(
                    || Ok(py.None()),
                    |f| {
                        f.iter()
                            .map(|s| s.as_ref())
                            .collect::<Vec<&str>>()
                            .into_py_any(py)
                    },
                )?,
                options.maintain_order,
                legacy_slice(options.slice),
            )
                .into_py_any(py)?,
        }
        .into_py_any(py),
        IR::MapFunction { input, function } => MapFunction {
            input: input.0,
            function: match function {
                FunctionIR::OpaquePython(_) => {
                    return Err(PyNotImplementedError::new_err("opaque python mapfunction"));
                },
                FunctionIR::Opaque {
                    function: _,
                    schema: _,
                    predicate_pd: _,
                    projection_pd: _,
                    streamable: _,
                    fmt_str: _,
                } => return Err(PyNotImplementedError::new_err("opaque rust mapfunction")),
                FunctionIR::Unnest { columns, separator } => (
                    "unnest",
                    columns.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
                    separator.as_ref().map(|s| s.to_string()),
                )
                    .into_py_any(py)?,
                FunctionIR::Rechunk => ("rechunk",).into_py_any(py)?,
                FunctionIR::Explode {
                    columns,
                    options,
                    schema: _,
                } => (
                    "explode",
                    columns.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
                    options.empty_as_null,
                    options.keep_nulls,
                )
                    .into_py_any(py)?,
                #[cfg(feature = "pivot")]
                FunctionIR::Unpivot { args, schema: _ } => (
                    "unpivot",
                    args.index.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
                    args.on.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
                    args.variable_name.as_str().into_py_any(py)?,
                    args.value_name.as_str().into_py_any(py)?,
                )
                    .into_py_any(py)?,
                FunctionIR::RowIndex {
                    name,
                    schema: _,
                    offset,
                } => ("row_index", name.to_string(), offset.unwrap_or(0)).into_py_any(py)?,
                FunctionIR::FastCount {
                    sources,
                    scan_type,
                    alias,
                    ..
                } => {
                    let sources = sources
                        .into_paths()
                        .ok_or_else(|| {
                            PyNotImplementedError::new_err("FastCount with BytesIO sources")
                        })?
                        .iter()
                        .map(|p| p.as_str())
                        .collect::<Vec<_>>()
                        .into_py_any(py)?;

                    // FastCount does not support cloud options.
                    let cloud_options = None;

                    let scan_type = scan_type_to_pyobject(py, scan_type, &cloud_options)?;

                    let alias = alias
                        .as_ref()
                        .map(|a| a.as_str())
                        .map_or_else(|| Ok(py.None()), |s| s.into_py_any(py))?;

                    ("fast_count", sources, scan_type, alias).into_py_any(py)?
                },
                FunctionIR::Hint(hint) => match hint {
                    HintIR::Sorted(sorted_vec) => {
                        let sorted_info: Vec<_> = sorted_vec
                            .iter()
                            .map(|s| (s.column.as_str(), s.descending, s.nulls_last))
                            .collect();
                        ("hint_sorted", sorted_info).into_py_any(py)?
                    },
                },
            },
        }
        .into_py_any(py),
        IR::Union { inputs, options } => Union {
            inputs: inputs.iter().map(|n| n.0).collect(),
            // Remaining options are implementation detail, not logical
            slice: legacy_slice(options.slice),
            rows: options.rows,
            maintain_order: options.maintain_order,
        }
        .into_py_any(py),
        IR::HConcat {
            inputs,
            schema: _,
            options,
        } => HConcat {
            inputs: inputs.iter().map(|n| n.0).collect(),
            options: (
                options.parallel,
                options.strict,
                options.broadcast_unit_length,
            )
                .into_py_any(py)?,
        }
        .into_py_any(py),
        IR::Sink { input, payload } => {
            check_sink_supported(payload)?;
            Sink {
                input: input.0,
                payload: PyString::new(
                    py,
                    &serde_json::to_string(payload)
                        .map_err(|err| PyValueError::new_err(format!("{err:?}")))?,
                )
                .into(),
            }
            .into_py_any(py)
        },
        IR::SinkMultiple { .. } => Err(PyNotImplementedError::new_err(
            "Not expecting to see a SinkMultiple node",
        )),
        #[cfg(feature = "merge_sorted")]
        IR::MergeSorted {
            input_left,
            input_right,
            key,
            maintain_order,
        } => MergeSorted {
            input_left: input_left.0,
            input_right: input_right.0,
            key: key.iter().map(|k| k.to_string()).collect(),
            maintain_order: *maintain_order,
        }
        .into_py_any(py),
        IR::UnoptimizedDispatch { .. } => Err(PyNotImplementedError::new_err(
            "Not expecting to see a UnoptimizedDispatch node",
        )),
        IR::Resolver { .. } => Err(PyNotImplementedError::new_err(
            "not implemented: IR::Resolver to Python conversion",
        )),
        IR::Recursive { .. } | IR::WorkingTableScan { .. } => {
            Err(PyNotImplementedError::new_err("recursive query"))
        },
        IR::Invalid => Err(PyNotImplementedError::new_err("Invalid")),
    }
}

// TODO: @3.0: Expose a slice that runs to the end with a `None` length.
pub(crate) fn legacy_slice(slice: Option<polars_utils::slice_enum::Slice>) -> Option<(i64, usize)> {
    slice.map(|slice| {
        let (offset, len) = slice.to_legacy_signed_offset_len();
        (offset, len as usize)
    })
}
