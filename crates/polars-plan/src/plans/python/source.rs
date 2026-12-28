use std::sync::Arc;

use polars_core::schema::Schema;
use polars_utils::python_function::PythonFunction;
#[cfg(feature = "ir_serde")]
use serde::{Deserialize, Serialize};

use super::arrow_predicate::ArrowPredicate;
use crate::dsl::python_dsl::PythonScanSource;
use crate::plans::{ExprIR, PlSmallStr};

#[derive(Clone, PartialEq, Debug, Default)]
#[cfg_attr(feature = "ir_serde", derive(Serialize, Deserialize))]
pub struct PythonOptions {
    /// A function that returns a Python Generator.
    /// The generator should produce Polars DataFrame's.
    pub scan_fn: Option<PythonFunction>,
    /// Schema of the file.
    pub schema: Arc<Schema>,
    /// Schema the reader will produce when the file is read.
    pub output_schema: Option<Arc<Schema>>,
    // Projected column names.
    pub with_columns: Option<Arc<[PlSmallStr]>>,
    // Which interface is the python function.
    pub python_source: PythonScanSource,
    /// Fields known to be natively typed Arrow timestamp[ms/us/ns] or date32, before importing
    /// the schema (which loses the physical type of date64, timestamp[s] and extensions).
    pub arrow_native_temporal_fields: Option<Arc<[PlSmallStr]>>,
    /// Fields whose physical Arrow type is an extension type (see the DSL options).
    pub arrow_extension_fields: Option<Arc<[PlSmallStr]>>,
    /// A `head` call passed to the reader.
    pub n_rows: Option<usize>,
    /// Optional predicate the reader must apply.
    pub predicate: PythonPredicate,
    /// Validate if the source gives the proper schema.
    pub validate_schema: bool,
    /// Whether this scan is free of side effects (allows for CSE when that is the case).
    pub is_pure: bool,
    /// Optional custom name for explain header.
    pub explain_name: Option<PlSmallStr>,
    /// Optional single-line detail to include in explain.
    pub explain_detail: Option<PlSmallStr>,
}

#[derive(Clone, PartialEq, Debug, Default)]
#[cfg_attr(feature = "ir_serde", derive(Serialize, Deserialize))]
pub enum PythonPredicate {
    PyArrow(ArrowPredicate),
    Polars(ExprIR),
    #[default]
    None,
}
