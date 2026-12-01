use polars_io::predicates::ScanIOPredicate;

#[derive(Debug, Clone)]
pub struct Predicate {
    pub scan_io_predicate: ScanIOPredicate,
    /// The result of `is_simple_predicate_rec`. Such a predicate cannot raise, so it may run
    /// before equality deletes remove rows.
    pub simple: bool,
    #[cfg(feature = "python")]
    pub py_filter_exprs: Option<std::sync::Arc<pyo3::Py<pyo3::PyAny>>>,
}
