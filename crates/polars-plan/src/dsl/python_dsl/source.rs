use std::sync::Arc;

use either::Either;
use polars_core::error::{PolarsResult, polars_err};
use polars_core::schema::Schema;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::python_function::PythonFunction;
use pyo3::prelude::*;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::dsl::SpecialEq;

#[derive(Clone, PartialEq, Eq, Debug, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct PythonOptionsDsl {
    /// A function that returns a Python Generator.
    /// The generator should produce Polars DataFrame's.
    pub scan_fn: Option<PythonFunction>,
    /// Either the schema fn or schema is set.
    #[allow(clippy::type_complexity)]
    pub schema_fn: Option<SpecialEq<Arc<Either<PythonFunction, Arc<Schema>>>>>,
    pub python_source: PythonScanSource,
    /// Fields known to be natively typed Arrow timestamp[ms/us/ns] or date32, before importing
    /// the schema (which loses the physical type of date64, timestamp[s] and extensions).
    pub arrow_native_temporal_fields: Option<Arc<[PlSmallStr]>>,
    /// Fields whose physical Arrow type is an extension type, which loads as its storage type but
    /// which PyArrow cannot compare with a scalar of that type. Never pushed to PyArrow.
    pub arrow_extension_fields: Option<Arc<[PlSmallStr]>>,
    pub validate_schema: bool,
    pub is_pure: bool,
    /// Optional custom name to display in explain output, eg: PYTHON[<name>].
    pub explain_name: Option<PlSmallStr>,
    /// Optional single-line detail to include under the scan header.
    pub explain_detail: Option<PlSmallStr>,
}

impl PythonOptionsDsl {
    pub fn get_schema(&self) -> PolarsResult<Arc<Schema>> {
        match self.schema_fn.as_ref().expect("should be set").as_ref() {
            Either::Left(func) => Python::attach(|py| {
                let schema = func
                    .0
                    .call0(py)
                    .map_err(|e| polars_err!(ComputeError: "schema callable failed: {}", e))?;
                crate::plans::python::python_schema_to_rust(py, schema.into_bound(py))
            }),
            Either::Right(schema) => Ok(schema.clone()),
        }
    }
}

#[derive(Clone, PartialEq, Eq, Debug, Default, Hash, strum_macros::IntoStaticStr)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub enum PythonScanSource {
    Pyarrow,
    Cuda,
    #[default]
    IOPlugin,
}
