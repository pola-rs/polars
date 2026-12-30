use polars_io::predicates::ScanIOPredicate;

#[derive(Debug, Clone)]
pub struct Predicate {
    pub scan_io_predicate: ScanIOPredicate,
    /// Whether the predicate may raise on some value (see `is_infallible_predicate_rec`). A
    /// fallible predicate runs after equality deletes remove rows.
    pub fallible: bool,
    #[cfg(feature = "python")]
    pub py_filter_exprs: Option<std::sync::Arc<pyo3::Py<pyo3::PyAny>>>,
}
