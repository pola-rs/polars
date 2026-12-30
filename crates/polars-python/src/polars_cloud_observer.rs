use std::string::ToString;
use std::sync::Arc;

use polars_error::PolarsError;
use polars_observer::{
    NoopQueryMetrics, PlannedQuery, QueryExecutionGuard, QueryMetricsSnapshotter, QueryObserver,
    QueryObserverFactory, register_query_observer_factory,
};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use uuid::Uuid;

const POLARS_CLOUD_OBSERVER_CLASS_NAME: &str = "QueryCloudObserver";

/// Class provided by polars_nanook which allows for query status reporting.
type PolarsCloudQueryObserver = Arc<Py<PyAny>>;
/// Class returned by polars_nanook with a 'close' method, to be called when query ended.
type PolarsCloudQueryFinishedGuard = Py<PyAny>;

/// This wrapper is passed back to polars_nanook to expose the [CloudStreamingMetricsHandle::snapshot_query_metrics] function to allow for metric polling.
#[pyclass(name = "CloudStreamingMetricsHandle")]
pub struct CloudStreamingMetricsHandle {
    metrics: Box<dyn QueryMetricsSnapshotter>,
}

#[pymethods]
impl CloudStreamingMetricsHandle {
    fn snapshot_query_metrics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyBytes>> {
        let snapshot = self.metrics.snapshot();
        let bytes = rmp_serde::to_vec_named(&snapshot)
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(PyBytes::new(py, &bytes))
    }
}

struct CloudObserverFactory {
    observer: PolarsCloudQueryObserver,
}

impl QueryObserverFactory for CloudObserverFactory {
    fn new_observer(&self) -> Box<dyn QueryObserver> {
        Box::new(PolarsCloudObserver::new(self.observer.clone()))
    }
}

pub type QueryId = Uuid;

struct PolarsCloudObserver {
    observer: PolarsCloudQueryObserver,
    query_id: QueryId,
}

impl PolarsCloudObserver {
    fn new(observer: PolarsCloudQueryObserver) -> Self {
        Self {
            observer,
            query_id: Uuid::now_v7(),
        }
    }
}

struct CloudObserverGuard {
    py_guard: Option<PolarsCloudQueryFinishedGuard>,
}

impl Drop for CloudObserverGuard {
    fn drop(&mut self) {
        let Some(guard) = self.py_guard.take() else {
            return;
        };
        polars_utils::python_stack::attach(|py| {
            let _ = guard.call_method0(py, "close").inspect_err(|err| {
                eprintln!("[PolarsCloudObserver]: query finished guard close failed: {err}");
            });
        });
    }
}

impl QueryObserver for PolarsCloudObserver {
    fn on_query_started(&self) {
        polars_utils::python_stack::attach(|py| {
            let _ = self
                .observer
                .call_method1(py, "on_query_started", (self.query_id,))
                .inspect_err(|err| {
                    eprintln!("[PolarsCloudObserver]: on_query_started failed: {err}");
                });
        });
    }

    fn on_query_planned(&self, query: PlannedQuery) -> QueryExecutionGuard {
        let ir_bytes = rmp_serde::to_vec_named(&query.ir).unwrap_or_default();
        let phys_bytes = rmp_serde::to_vec_named(&query.physical).unwrap_or_default();

        let py_guard: Option<PolarsCloudQueryFinishedGuard> =
            polars_utils::python_stack::attach(|py| {
                let metric_poller_handle = CloudStreamingMetricsHandle {
                    metrics: query
                        .metrics_snapshotter
                        .unwrap_or_else(|| Box::new(NoopQueryMetrics)),
                };

                let ir_py = PyBytes::new(py, &ir_bytes);
                let phys_py = PyBytes::new(py, &phys_bytes);

                self.observer
                    .call_method1(
                        py,
                        "on_query_planned",
                        (self.query_id, metric_poller_handle, ir_py, phys_py),
                    )
                    .inspect_err(|err| {
                        eprintln!("[PolarsCloudObserver]: on_query_planned failed: {err}");
                    })
                    .ok()
                    .filter(|guard| !guard.is_none(py))
            });

        Box::new(CloudObserverGuard { py_guard })
    }

    fn on_query_failed(&self, err: &PolarsError) {
        polars_utils::python_stack::attach(|py| {
            let _ = self
                .observer
                .call_method1(py, "on_query_failed", (self.query_id, err.to_string()))
                .inspect_err(|err| {
                    eprintln!("[PolarsCloudObserver]: on_query_failed failed: {err}");
                });
        });
    }
}

/// Register the `polars_nanook` query observer. `workspace` and `organization` select
/// where query metrics are sent to, each given as a name or an id; `None` uses the
/// default workspace or organization of the account.
#[pyfunction]
#[pyo3(signature = (enable, workspace=None, organization=None))]
pub fn set_query_monitoring(
    py: Python<'_>,
    enable: bool,
    workspace: Option<&str>,
    organization: Option<&str>,
) -> PyResult<()> {
    if !enable {
        register_query_observer_factory(None);
        return Ok(());
    }

    let package_name: String = py
        .import("polars._dependencies")?
        .getattr("polars_cloud")?
        .getattr("__name__")?
        .extract()?;
    let module = py.import(package_name.as_str()).map_err(|e| {
        PyRuntimeError::new_err(format!(
            "query monitoring requires the `{package_name}>=0.13.0` package, which could not be imported. \
             Install it into this environment (e.g. `pip install 'polars-nanook>=0.13.0'`). ({e})",
        ))
    })?;
    let cls = module
        .getattr(POLARS_CLOUD_OBSERVER_CLASS_NAME)
        .map_err(|_| {
            PyRuntimeError::new_err(format!(
                "the installed `{package_name}` is incompatible with this Polars build. \
             Ensure the {package_name} and polars versions match.",
            ))
        })?;
    // Only the arguments that are set are passed, as keywords, so that older
    // `polars_nanook` versions whose observer does not take them keep working.
    let kwargs = PyDict::new(py);
    if let Some(workspace) = workspace {
        kwargs.set_item("workspace", workspace)?;
    }
    if let Some(organization) = organization {
        kwargs.set_item("organization", organization)?;
    }
    let observer = cls
        .call((), Some(&kwargs))
        .map_err(|e| {
            PyRuntimeError::new_err(format!(
                "failed to construct the Polars Nanook observer: {e}"
            ))
        })?
        .unbind();

    register_query_observer_factory(Some(Arc::new(CloudObserverFactory {
        observer: Arc::new(observer),
    })));
    Ok(())
}
