//! Note: Currently only used for Iceberg / Delta.
use std::sync::Arc;

use polars::prelude::{DslPlan, PlSmallStr, Schema};
use polars_core::config;
use polars_error::PolarsResult;
use polars_plan::dsl::PruningFilterFn;
use polars_plan::plans::PyScanResolveThreadPool;
use polars_utils::python_function::PythonObject;
use pyo3::conversion::FromPyObject;
use pyo3::exceptions::PyValueError;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyAnyMethods, PyDict, PyList, PyListMethods};
use pyo3::{Py, PyAny, PyResult, Python, intern};

use crate::interned;
use crate::interop::arrow::to_rust::field_to_rust;
use crate::prelude::{Wrap, get_lf};

pub fn name(dataset_object: &PythonObject) -> PlSmallStr {
    let name = |py: Python<'_>| {
        PyResult::Ok(PlSmallStr::from_str(
            &dataset_object
                .getattr(py, interned::DUNDER_CLASS.get(py))?
                .getattr(py, interned::DUNDER_NAME.get(py))?
                .extract::<PyBackedStr>(py)?,
        ))
    };
    polars_utils::python_stack::attach(|py| name(py).unwrap())
}

pub fn schema(
    dataset_object: &PythonObject,
    py_scan_resolve_threadpool: &PyScanResolveThreadPool,
) -> PolarsResult<Arc<Schema>> {
    polars_utils::python_stack::attach(|py| {
        extract_schema(
            py,
            py_scan_resolve_threadpool.spawn_call(
                py,
                &dataset_object.getattr(py, "schema")?,
                (),
                None,
            )?,
        )
    })
    .map_err(Into::into)
}

pub fn has_tight_statistics(dataset_object: &PythonObject) -> PolarsResult<bool> {
    polars_utils::python_stack::attach(|py| {
        let name = intern!(py, "has_tight_statistics");
        let object = dataset_object.bind(py);
        if !object.hasattr(name)? {
            return Ok(false);
        }
        object.call_method0(name)?.extract::<bool>()
    })
    .map_err(Into::into)
}

/// Gives Iceberg expressions, if the provider has a `takes_iceberg_filter` that is true.
pub fn pruning_filter(dataset_object: &PythonObject) -> PolarsResult<Option<PruningFilterFn>> {
    #[cfg(all(feature = "cloud", feature = "parquet"))]
    if polars_utils::python_stack::attach(|py| {
        let name = intern!(py, "takes_iceberg_filter");
        let object = dataset_object.bind(py);
        PyResult::Ok(object.hasattr(name)? && object.call_method0(name)?.extract::<bool>()?)
    })? {
        return Ok(Some(polars_iceberg_host::pruning_filter));
    }
    let _ = dataset_object;
    Ok(None)
}

pub fn extract_schema(py: Python<'_>, schema_obj: Py<PyAny>) -> PolarsResult<Arc<Schema>> {
    let pyarrow_schema_cls = py
        .import("pyarrow")
        .ok()
        .and_then(|pa| pa.getattr("Schema").ok());

    let schema_cls = schema_obj.getattr(py, interned::DUNDER_CLASS.get(py))?;

    // PyIceberg returns arrow schemas, we convert them here.
    if let Some(pyarrow_schema_cls) = pyarrow_schema_cls {
        if schema_cls.is(&pyarrow_schema_cls) {
            if config::verbose() {
                eprintln!("python dataset: convert from arrow schema");
            }

            let mut iter = schema_obj
                .bind(py)
                .try_iter()?
                .map(|x| x.and_then(field_to_rust));

            let mut last_err = None;

            let schema =
                Schema::from_iter_check_duplicates(std::iter::from_fn(|| match iter.next() {
                    Some(Ok(v)) => Some(v),
                    Some(Err(e)) => {
                        last_err = Some(e);
                        None
                    },
                    None => None,
                }))?;

            if let Some(last_err) = last_err {
                return Err(last_err.into());
            }

            return Ok(Arc::new(schema));
        }
    }

    let Wrap(schema) = Wrap::<Schema>::extract(schema_obj.bind_borrowed(py))?;

    Ok(Arc::new(schema))
}

pub fn to_dataset_scan(
    dataset_object: &PythonObject,
    existing_resolved_version_key: Option<&str>,
    limit: Option<usize>,
    projection: Option<&[PlSmallStr]>,
    filter_columns: Option<&[PlSmallStr]>,
    statistics_columns: Option<&[PlSmallStr]>,
    pyarrow_predicate: Option<&str>,
    table_filter: Option<&str>,
    py_scan_resolve_threadpool: &PyScanResolveThreadPool,
) -> PolarsResult<Option<(DslPlan, PlSmallStr)>> {
    polars_utils::python_stack::attach(|py| {
        let kwargs = PyDict::new(py);

        kwargs.set_item(
            intern!(py, "existing_resolved_version_key"),
            existing_resolved_version_key,
        )?;

        if let Some(limit) = limit {
            kwargs.set_item(intern!(py, "limit"), limit)?;
        }

        if let Some(projection) = projection {
            let projection_list = PyList::empty(py);

            for name in projection {
                projection_list.append(name.as_str())?;
            }

            kwargs.set_item(intern!(py, "projection"), projection_list)?;
        }

        if let Some(filter_columns) = filter_columns {
            let filter_columns_list = PyList::empty(py);

            for name in filter_columns {
                filter_columns_list.append(name.as_str())?;
            }

            kwargs.set_item(intern!(py, "filter_columns"), filter_columns_list)?;
        }

        if let Some(statistics_columns) = statistics_columns {
            let statistics_columns_list = PyList::empty(py);

            for name in statistics_columns {
                statistics_columns_list.append(name.as_str())?;
            }

            kwargs.set_item(intern!(py, "statistics_columns"), statistics_columns_list)?;
        }

        if let Some(pyarrow_predicate) = pyarrow_predicate {
            kwargs.set_item(intern!(py, "pyarrow_predicate"), pyarrow_predicate)?;
        }

        if let Some(table_filter) = table_filter {
            kwargs.set_item(intern!(py, "iceberg_filter"), table_filter)?;
        }

        let Some((scan, version)): Option<(Py<PyAny>, Wrap<PlSmallStr>)> =
            py_scan_resolve_threadpool
                .spawn_call(
                    py,
                    &dataset_object.getattr(py, intern!(py, "to_dataset_scan"))?,
                    (),
                    Some(&kwargs),
                )?
                .extract(py)?
        else {
            return Ok(None);
        };

        let Ok(lf) = get_lf(scan.bind(py)) else {
            return Err(
                PyValueError::new_err(format!("cannot extract LazyFrame from {}", scan)).into(),
            );
        };

        Ok(Some((lf.logical_plan, version.0)))
    })
}
