use std::fmt::Debug;
use std::sync::{Arc, OnceLock};

use polars_core::error::PolarsResult;
use polars_core::schema::Schema;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::python_function::PythonObject;

use crate::dsl::{DslPlan, PruningFilterFn};
use crate::plans::PyScanResolveThreadPool;

/// This is for `polars-python` to inject so that the implementation can be done there:
/// * The impls for converting from Python objects are there.
pub static DATASET_PROVIDER_VTABLE: OnceLock<PythonDatasetProviderVTable> = OnceLock::new();

pub struct PythonDatasetProviderVTable {
    pub name: fn(dataset_object: &PythonObject) -> PlSmallStr,

    pub schema: fn(
        dataset_object: &PythonObject,
        py_scan_resolve_threadpool: &PyScanResolveThreadPool,
    ) -> PolarsResult<Arc<Schema>>,

    pub has_tight_statistics: fn(dataset_object: &PythonObject) -> PolarsResult<bool>,

    /// Translates a filter to an Iceberg expression. `None` if the provider only takes PyArrow
    /// code. No IO.
    pub pruning_filter: fn(dataset_object: &PythonObject) -> PolarsResult<Option<PruningFilterFn>>,

    #[expect(clippy::type_complexity)]
    pub to_dataset_scan: fn(
        dataset_object: &PythonObject,
        existing_resolved_version_key: Option<&str>,
        limit: Option<usize>,
        projection: Option<&[PlSmallStr]>,
        filter_columns: Option<&[PlSmallStr]>,
        statistics_columns: Option<&[PlSmallStr]>,
        pyarrow_predicate: Option<&str>,
        table_filter: Option<&str>,
        py_scan_resolve_threadpool: &PyScanResolveThreadPool,
    ) -> PolarsResult<Option<(DslPlan, PlSmallStr)>>,
}

pub fn dataset_provider_vtable() -> Result<&'static PythonDatasetProviderVTable, &'static str> {
    DATASET_PROVIDER_VTABLE
        .get()
        .ok_or("DATASET_PROVIDER_VTABLE not initialized")
}

/// Currently intended only for Iceberg support
#[derive(Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct PythonDatasetProvider {
    dataset_object: PythonObject,
}

impl PythonDatasetProvider {
    pub fn new(dataset_object: PythonObject) -> Self {
        Self { dataset_object }
    }

    pub fn name(&self) -> PlSmallStr {
        (dataset_provider_vtable().unwrap().name)(&self.dataset_object)
    }

    pub fn schema(
        &self,
        py_scan_resolve_threadpool: &PyScanResolveThreadPool,
    ) -> PolarsResult<Arc<Schema>> {
        (dataset_provider_vtable().unwrap().schema)(
            &self.dataset_object,
            py_scan_resolve_threadpool,
        )
    }

    /// Whether the expansion may have tight statistics, to answer aggregates from. False for
    /// providers that do not say.
    pub fn has_tight_statistics(&self) -> PolarsResult<bool> {
        (dataset_provider_vtable().unwrap().has_tight_statistics)(&self.dataset_object)
    }

    pub fn pruning_filter(&self) -> PolarsResult<Option<PruningFilterFn>> {
        (dataset_provider_vtable().unwrap().pruning_filter)(&self.dataset_object)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn to_dataset_scan(
        &self,
        existing_resolved_version_key: Option<&str>,
        limit: Option<usize>,
        projection: Option<&[PlSmallStr]>,
        filter_columns: Option<&[PlSmallStr]>,
        statistics_columns: Option<&[PlSmallStr]>,
        pyarrow_predicate: Option<&str>,
        table_filter: Option<&str>,
        py_scan_resolve_threadpool: &PyScanResolveThreadPool,
    ) -> PolarsResult<Option<(DslPlan, PlSmallStr)>> {
        (dataset_provider_vtable().unwrap().to_dataset_scan)(
            &self.dataset_object,
            existing_resolved_version_key,
            limit,
            projection,
            filter_columns,
            statistics_columns,
            pyarrow_predicate,
            table_filter,
            py_scan_resolve_threadpool,
        )
    }
}
