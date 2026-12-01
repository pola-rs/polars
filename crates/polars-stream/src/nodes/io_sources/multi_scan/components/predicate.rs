use polars_io::predicates::ScanIOPredicate;

#[derive(Debug, Clone)]
pub struct Predicate {
    pub scan_io_predicate: ScanIOPredicate,
    /// `is_simple_predicate_rec`: raises on no row, so it may see rows that equality deletes remove.
    pub simple: bool,
    #[cfg(feature = "python")]
    pub py_filter_exprs: Option<std::sync::Arc<pyo3::Py<pyo3::PyAny>>>,
}
