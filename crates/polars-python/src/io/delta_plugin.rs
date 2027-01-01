use std::sync::Mutex;

use polars::prelude::{CloudScheme, DataFrame, IdxCa, IdxSize, PlSmallStr, Schema, Series};
use polars_arrow::array::{BooleanArray, ListArray};
use polars_arrow::bitmap::{Bitmap, BitmapBuilder};
use polars_arrow::datatypes::{ArrowDataType, Field};
use polars_error::{PolarsError, PolarsResult, polars_ensure, polars_err};
use polars_io_ext_ffi::delta_v2::Request;
use polars_io_ext_host::delta::{DeletionVectorReader, Plan, PlanError, open};
use polars_utils::aliases::{PlHashMap, PlHashSet};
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

pyo3::create_exception!(
    polars._plr,
    _DeltaPluginUnavailableError,
    PyImportError,
    "The Delta planner plugin is unavailable."
);
pyo3::create_exception!(
    polars._plr,
    _DeltaUnsupportedError,
    PyNotImplementedError,
    "The Delta planner does not support this scan."
);

impl From<PlanError> for PyPolarsErr {
    fn from(error: PlanError) -> Self {
        match error {
            PlanError::PluginUnavailable(msg) => {
                Self::Python(_DeltaPluginUnavailableError::new_err(msg))
            },
            PlanError::InvalidInput(msg) => Self::Python(PyValueError::new_err(msg)),
            PlanError::Unsupported(msg) => Self::Python(_DeltaUnsupportedError::new_err(msg)),
            PlanError::SnapshotUnavailable(msg) => {
                Self::Polars(PolarsError::ComputeError(msg.into()))
            },
            PlanError::MalformedTable(msg) => Self::Python(_DeltaMalformedTableError::new_err(msg)),
            PlanError::Polars(error) => Self::Polars(error),
        }
    }
}

#[pyclass(frozen, module = "polars._plr", name = "_DeltaDeletionVectorReader")]
pub struct PyDeltaDeletionVectorReader {
    reader: DeletionVectorReader,
    descriptors: DataFrame,
    path_index: PlHashMap<String, IdxSize>,
    masks: Mutex<PlHashMap<IdxSize, Option<Bitmap>>>,
}

impl PyDeltaDeletionVectorReader {
    fn from_plan(plan: &Plan) -> Result<Option<Self>, PlanError> {
        let files = &plan.files;
        let mut path_index = PlHashMap::default();
        for (index, path) in files.column("path")?.str()?.iter().enumerate() {
            let path = path.ok_or_else(|| {
                PlanError::MalformedTable("Delta plan has a null file path".to_owned())
            })?;
            if path_index
                .insert(path.to_owned(), index as IdxSize)
                .is_some()
            {
                return Err(PlanError::MalformedTable(
                    "Delta plan has a duplicate file path".to_owned(),
                ));
            }
        }
        if files.get_column_index("deletion_vector").is_none()
            || files.column("deletion_vector")?.struct_()?.null_count() == files.height()
        {
            return Ok(None);
        }
        let reader = plan.deletion_vector_reader();
        reader.preflight(files)?;
        Ok(Some(Self {
            reader,
            descriptors: files.select(["deletion_vector", "num_records"])?,
            path_index,
            masks: Mutex::default(),
        }))
    }

    fn selected_rows(&self, requested_paths: &DataFrame) -> PolarsResult<Vec<IdxSize>> {
        let paths = requested_paths.column("path")?.str()?;
        let mut seen = PlHashSet::default();
        let mut rows = Vec::with_capacity(paths.len());
        for path in paths.iter() {
            let row = path.and_then(|path| self.path_index.get(path)).ok_or_else(|| {
                polars_err!(ComputeError: "Delta deletion vector request contains a path absent from the plan")
            })?;
            polars_ensure!(seen.insert(*row), ComputeError: "Delta deletion vector request contains a duplicate path");
            rows.push(*row);
        }
        Ok(rows)
    }

    fn masks_for_rows(&self, rows: &[IdxSize]) -> PolarsResult<Vec<Option<Bitmap>>> {
        // Preflight bounds the total bitmap payload across all rows of this pinned plan.
        let mut masks = vec![None; rows.len()];
        let mut misses = Vec::new();
        {
            let cached = self.masks.lock().unwrap();
            for (index, &row) in rows.iter().enumerate() {
                if let Some(mask) = cached.get(&row) {
                    masks[index] = mask.clone();
                } else {
                    misses.push(index);
                }
            }
        }
        if !misses.is_empty() {
            let miss_rows = misses.iter().map(|&index| rows[index]).collect();
            let descriptors = self
                .descriptors
                .take(&IdxCa::from_vec("".into(), miss_rows))?;
            let loaded = self.reader.masks_blocking(&descriptors)?;
            let mut cached = self.masks.lock().unwrap();
            for (index, mask) in misses.into_iter().zip(loaded) {
                masks[index] = cached.entry(rows[index]).or_insert(mask).clone();
            }
        }
        Ok(masks)
    }
}

#[pymethods]
impl PyDeltaDeletionVectorReader {
    fn masks(&self, py: Python<'_>, requested_paths: PyDataFrame) -> PyResult<PyDataFrame> {
        py.enter_polars_df(|| {
            let rows = self.selected_rows(&requested_paths.df.read())?;
            let masks = self.masks_for_rows(&rows)?;

            let mut values =
                BitmapBuilder::with_capacity(masks.iter().flatten().map(|mask| mask.len()).sum());
            let mut validity = BitmapBuilder::with_capacity(masks.len());
            let mut offsets = Vec::with_capacity(masks.len() + 1);
            offsets.push(0i64);
            for mask in masks {
                validity.push(mask.is_some());
                if let Some(mask) = mask {
                    values.extend_from_bitmap(&mask);
                }
                offsets.push(values.len() as i64);
            }
            let dtype = ArrowDataType::LargeList(Box::new(Field::new(
                "item".into(),
                ArrowDataType::Boolean,
                true,
            )));
            let values = BooleanArray::new(ArrowDataType::Boolean, values.freeze(), None);
            let array = ListArray::<i64>::new(
                dtype,
                offsets.try_into()?,
                Box::new(values),
                validity.into_opt_validity(),
            );
            let name = PlSmallStr::from_static("selection_vector");
            let masks = Series::try_from((name, array.boxed()))?;
            DataFrame::new(rows.len(), vec![masks.into()])
        })
    }
}

type PlanResult<'py> = (
    Bound<'py, PyDict>,
    Wrap<Schema>,
    PyDataFrame,
    Option<PyDeltaDeletionVectorReader>,
);

/// Plan one Delta snapshot and return its header, schema, files, and deletion vector reader.
#[pyfunction]
#[pyo3(signature = (*, table_uri, version, timestamp_ms, storage_options, verbose, credential_provider=None, restored_pin=false))]
pub fn _delta_plugin_plan<'py>(
    py: Python<'py>,
    table_uri: String,
    version: Option<i64>,
    timestamp_ms: Option<i64>,
    storage_options: OptPyCloudOptions<'py>,
    verbose: bool,
    credential_provider: Option<Py<PyAny>>,
    restored_pin: bool,
) -> PyResult<PlanResult<'py>> {
    let cloud_options = storage_options
        .extract_opt_cloud_options(CloudScheme::from_path(&table_uri), credential_provider)?;
    let request = Request {
        table_uri,
        version,
        timestamp_ms,
        verbose,
    };
    crate::io::io_plugin::install_locator();
    let (
        Plan {
            header,
            schema,
            files,
            ..
        },
        reader,
    ) = py.enter_polars(move || {
        let opened = open(&request, cloud_options).map_err(|error| {
            match (restored_pin, version, timestamp_ms, error) {
                // The serialized pin already opened with this URI and version.
                (true, Some(version), None, PlanError::InvalidInput(message)) => {
                    polars_err!(ComputeError: "pinned Delta version {version} is unavailable: {message}")
                        .into()
                },
                (_, _, _, error) => PyPolarsErr::from(error),
            }
        })?;
        let plan = opened.plan(None)?;
        let reader = PyDeltaDeletionVectorReader::from_plan(&plan)?;
        Ok::<_, PyPolarsErr>((plan, reader))
    })?;

    let dict = PyDict::new(py);
    dict.set_item("table_id", header.table_id)?;
    dict.set_item("version", header.version)?;
    dict.set_item("min_reader_version", header.min_reader_version)?;
    dict.set_item("reader_features", header.reader_features)?;
    dict.set_item("partition_columns", header.partition_columns)?;
    Ok((dict, Wrap(schema), PyDataFrame::new(files), reader))
}
