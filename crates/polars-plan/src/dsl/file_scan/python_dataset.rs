use std::fmt::Debug;
use std::sync::OnceLock;

use polars_core::error::PolarsResult;
use polars_core::schema::SchemaRef;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::python_function::PythonObject;

use crate::dsl::DslPlan;
use crate::plans::PyScanResolveThreadPool;

/// This is for `polars-python` to inject so that the implementation can be done there:
/// * The impls for converting from Python objects are there.
pub static DATASET_PROVIDER_VTABLE: OnceLock<PythonDatasetProviderVTable> = OnceLock::new();

pub struct PythonDatasetProviderVTable {
    pub name: fn(dataset_object: &PythonObject) -> PlSmallStr,

    /// The `_pyarrow_predicate_target` the dataset declares (`None`: it does not).
    pub pyarrow_predicate_target: fn(dataset_object: &PythonObject) -> Option<PlSmallStr>,

    pub schema: fn(
        dataset_object: &PythonObject,
        py_scan_resolve_threadpool: &PyScanResolveThreadPool,
    ) -> PolarsResult<SchemaRef>,

    pub has_tight_statistics: fn(dataset_object: &PythonObject) -> PolarsResult<bool>,

    #[expect(clippy::type_complexity)]
    pub to_dataset_scan: fn(
        dataset_object: &PythonObject,
        existing_resolved_version_key: Option<&str>,
        limit: Option<usize>,
        projection: Option<&[PlSmallStr]>,
        filter_columns: Option<&[PlSmallStr]>,
        statistics_columns: Option<&[PlSmallStr]>,
        pyarrow_predicate: Option<&str>,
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

    /// The `_pyarrow_predicate_target` the dataset declares, `"iceberg"` for Iceberg.
    pub fn pyarrow_predicate_target(&self) -> Option<PlSmallStr> {
        (dataset_provider_vtable().unwrap().pyarrow_predicate_target)(&self.dataset_object)
    }

    pub fn schema(
        &self,
        py_scan_resolve_threadpool: &PyScanResolveThreadPool,
    ) -> PolarsResult<SchemaRef> {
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

    #[allow(clippy::too_many_arguments)]
    pub fn to_dataset_scan(
        &self,
        existing_resolved_version_key: Option<&str>,
        limit: Option<usize>,
        projection: Option<&[PlSmallStr]>,
        filter_columns: Option<&[PlSmallStr]>,
        statistics_columns: Option<&[PlSmallStr]>,
        pyarrow_predicate: Option<&str>,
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
            py_scan_resolve_threadpool,
        )
    }
}
