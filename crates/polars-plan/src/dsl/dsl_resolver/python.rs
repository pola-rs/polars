use std::pin::Pin;
#[cfg(feature = "python")]
use std::sync::Arc;
use std::sync::OnceLock;

use polars_buffer::Buffer;
use polars_core::runtime::ASYNC;
use polars_core::schema::{Schema, SchemaRef};
use polars_error::PolarsResult;
use polars_utils::arena::{Arena, Node};
use polars_utils::async_utils::tokio_handle_ext::AbortOnDropHandle;
use polars_utils::itertools::Itertools;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::python_function::PythonObject;
use polars_utils::python_interns;
use polars_utils::python_thread_pool::{PyThreadPool, bind_caller_context};
use pyo3::pybacked::PyBackedStr;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyAnyMethods, PyDict, PyList, PyListMethods, PyModule, PyTypeMethods};
use pyo3::{Bound, IntoPyObjectExt, Py, PyAny, PyResult, Python, intern};

use crate::dsl::Expr;
#[cfg(feature = "python")]
use crate::dsl::dsl_resolver::DslResolverVariant;
use crate::dsl::dsl_resolver::{DslResolver, DslResolverTrait, ResolveDslArgs, ResolvedDsl};
use crate::plans::pyarrow::{aexpr_to_pyarrow, predicate_to_pa};
use crate::plans::{AExpr, ExprIR};

pub static PY_DSL_RESOLVER_VTABLE: OnceLock<PyDslResolverVTable> = OnceLock::new();

fn py_dsl_resolver_vtable() -> &'static PyDslResolverVTable {
    PY_DSL_RESOLVER_VTABLE
        .get()
        .unwrap_or_else(|| panic!("PY_DSL_RESOLVER_VTABLE not initialized"))
}

pub struct PyDslResolverVTable {
    pub extract_schema: fn(py: Python<'_>, schema: Py<PyAny>) -> PolarsResult<SchemaRef>,
    pub to_py_plexpr: fn(py: Python<'_>, expr: Expr) -> Py<PyAny>,
    pub extract_py_resolved_dsl:
        fn(py: Python<'_>, py_resolved_node: Py<PyAny>) -> PolarsResult<ResolvedDsl>,
}

#[derive(Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct PythonDslResolver {
    resolver: PythonObject,
}

impl PythonDslResolver {
    pub(crate) fn shares_schema(&self) -> PolarsResult<bool> {
        static CLS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

        Python::attach(|py| {
            let cls = CLS.get_or_try_init(py, || {
                py.import("polars.lazyframe.resolver._resolver")?
                    .getattr("_SharedSchemaResolver")
                    .map(Bound::unbind)
            })?;
            let resolver = self.resolver.bind(py);
            if !resolver.get_type().is_subclass(cls.bind(py))? {
                return Ok(false);
            }
            Ok(resolver
                .call_method0(intern!(py, "_should_share_schema"))?
                .extract::<bool>()?)
        })
    }

    /// The shared schema, if the resolver has one. If it has none, also the unshared one, got in
    /// the same blocking task: a second one started right after the first can need a new thread
    /// while that one is not idle yet, and so hit the limit of blocking threads.
    pub(crate) async fn shared_or_unshared_schema(
        &self,
        pool: Arc<PyThreadPool>,
    ) -> PolarsResult<(Option<SchemaRef>, Option<SchemaRef>)> {
        // Bound here, on the caller's thread: the worker runs them in the caller's context.
        let (shared_fn, unshared_fn) = Python::attach(|py| {
            PolarsResult::Ok((
                bind_caller_context(py, self.resolver.getattr(py, "_try_shared_schema")?)?,
                bind_caller_context(py, self.resolver.getattr(py, "_unshared_schema")?)?,
            ))
        })?;
        let extract = py_dsl_resolver_vtable().extract_schema;

        AbortOnDropHandle(ASYNC.spawn_blocking(move || {
            Python::attach(|py| {
                let shared = pool.spawn_call(py, &shared_fn, (), None)?;
                if !shared.is_none(py) {
                    return Ok((Some(extract(py, shared)?), None));
                }
                let unshared = pool.spawn_call(py, &unshared_fn, (), None)?;
                Ok((None, Some(extract(py, unshared)?)))
            })
        }))
        .await
        .unwrap()
    }

    pub(crate) async fn unshared_schema(&self, pool: Arc<PyThreadPool>) -> PolarsResult<SchemaRef> {
        self.call_schema(
            pool,
            "_unshared_schema",
            py_dsl_resolver_vtable().extract_schema,
        )?
        .await
    }

    fn call_schema<T: Send + 'static>(
        &self,
        pool: Arc<PyThreadPool>,
        method: &str,
        extract: fn(Python<'_>, Py<PyAny>) -> PolarsResult<T>,
    ) -> PolarsResult<impl Future<Output = PolarsResult<T>> + Send + use<T>> {
        // Bound here, on the caller's thread: the worker runs it in the caller's context.
        let schema_fn =
            Python::attach(|py| bind_caller_context(py, self.resolver.getattr(py, method)?))?;

        let fut = AbortOnDropHandle(ASYNC.spawn_blocking(move || {
            Python::attach(|py| {
                let schema = pool.spawn_call(py, &schema_fn, (), None)?;
                extract(py, schema)
            })
        }));

        Ok(async move { fut.await.unwrap() })
    }
}

impl std::hash::Hash for PythonDslResolver {
    fn hash<H: std::hash::Hasher>(&self, _state: &mut H) {}
}

impl DslResolver {
    pub fn new_python(dsl_resolver: PythonObject) -> Self {
        Self {
            variant: DslResolverVariant::Python(PythonDslResolver {
                resolver: dsl_resolver,
            }),
        }
    }
}

pub fn expr_to_py_filter_expr(
    py: Python<'_>,
    expr: &Expr,
    ae_node: Node,
    expr_arena: &Arena<AExpr>,
    pyarrow_compute: &PyResult<Bound<'_, PyModule>>,
    resolver_schema: &Schema,
) -> PyResult<Py<PyAny>> {
    let kwargs = PyDict::new(py);
    kwargs.set_item(
        intern!(py, "expr"),
        (py_dsl_resolver_vtable().to_py_plexpr)(py, expr.clone()),
    )?;
    kwargs.set_item(
        intern!(py, "_pyarrow_expr"),
        match pyarrow_compute.as_ref() {
            Ok(pc) => {
                aexpr_to_pyarrow(py, pc, ae_node, expr_arena, resolver_schema).into_py_any(py)?
            },
            Err(e) => e.into_py_any(py)?,
        },
    )?;
    kwargs.set_item(
        intern!(py, "pyarrow_str"),
        predicate_to_pa(ae_node, expr_arena, resolver_schema),
    )?;

    return py_filter_dataclass(py).call(py, (), Some(&kwargs));

    fn py_filter_dataclass(py: Python<'_>) -> &'static Py<PyAny> {
        static CLS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

        CLS.get_or_init(py, || {
            py.import("polars.lazyframe.resolver")
                .unwrap()
                .getattr("FilterExpr")
                .unwrap()
                .unbind()
        })
    }
}

fn to_py_resolve_dsl_args<'py>(
    py: Python<'py>,
    resolve_dsl_args: &ResolveDslArgs,
    existing_resolved_version_key: Option<&str>,
    filters_eir: &[ExprIR],
    expr_arena: &Arena<AExpr>,
    resolver_schema: &Schema,
) -> PolarsResult<Bound<'py, PyDict>> {
    let ResolveDslArgs {
        projection,
        slice,
        filters,
        filter_columns,
        filter_drop_columns_idx,
    } = resolve_dsl_args;

    let py_resolve_dsl_kwargs: Bound<'py, PyDict> = PyDict::new(py);

    py_resolve_dsl_kwargs.set_item(
        intern!(py, "existing_resolved_version_key"),
        existing_resolved_version_key,
    )?;
    py_resolve_dsl_kwargs.set_item(intern!(py, "projection"), projection.as_deref())?;

    let limit = slice.and_then(|slice| slice.end_position());

    py_resolve_dsl_kwargs.set_item(intern!(py, "limit"), limit)?;

    let py_dsl_filters = PyList::empty(py);
    let pyarrow_compute = py.import("pyarrow.compute");

    for (expr, eir) in filters.iter().zip_eq(filters_eir.iter()) {
        py_dsl_filters.append(expr_to_py_filter_expr(
            py,
            expr,
            eir.node(),
            expr_arena,
            &pyarrow_compute,
            resolver_schema,
        )?)?;
    }

    py_resolve_dsl_kwargs.set_item(intern!(py, "filters"), PyList::new(py, py_dsl_filters)?)?;
    py_resolve_dsl_kwargs.set_item(intern!(py, "filter_columns"), filter_columns.as_slice())?;
    py_resolve_dsl_kwargs.set_item(
        intern!(py, "filter_drop_columns_idx"),
        filter_drop_columns_idx,
    )?;

    Ok(py_resolve_dsl_kwargs)
}

impl DslResolverTrait for PythonDslResolver {
    fn name(&self) -> PolarsResult<PlSmallStr> {
        Python::attach(|py| {
            Ok(PlSmallStr::from_str(
                &self
                    .resolver
                    .getattr(py, python_interns::DUNDER_CLASS.get(py))?
                    .getattr(py, python_interns::DUNDER_NAME.get(py))?
                    .extract::<PyBackedStr>(py)?,
            ))
        })
    }

    fn schema(
        &self,
        py_dsl_resolve_threadpool: Arc<PyThreadPool>,
    ) -> PolarsResult<Pin<Box<dyn Future<Output = PolarsResult<SchemaRef>> + Send>>> {
        Ok(Box::pin(self.call_schema(
            py_dsl_resolve_threadpool,
            "schema",
            py_dsl_resolver_vtable().extract_schema,
        )?))
    }

    fn resolve_dsl(
        &self,
        args: ResolveDslArgs,
        filters_eir: Buffer<ExprIR>,
        existing_resolved_version_key: Option<PlSmallStr>,
        expr_arena: &Arena<AExpr>,
        resolver_schema: SchemaRef,
        #[cfg(feature = "python")] py_dsl_resolve_threadpool: Arc<
            polars_utils::python_thread_pool::PyThreadPool,
        >,
    ) -> PolarsResult<Pin<Box<dyn Future<Output = PolarsResult<ResolvedDsl>> + Send>>> {
        let (resolve_dsl_fn, kwargs) = Python::attach(|py| {
            PolarsResult::Ok((
                // Bound here, on the caller's thread: the worker runs it in the caller's context.
                bind_caller_context(
                    py,
                    self.resolver
                        .getattr(py, intern!(py, "resolve_lazyframe"))?,
                )?,
                to_py_resolve_dsl_args(
                    py,
                    &args,
                    existing_resolved_version_key.as_deref(),
                    &filters_eir,
                    expr_arena,
                    &resolver_schema,
                )?
                .unbind(),
            ))
        })?;

        let fut = AbortOnDropHandle(ASYNC.spawn_blocking(move || {
            Python::attach(|py| {
                let py_resolved_dsl = py_dsl_resolve_threadpool.spawn_call(
                    py,
                    &resolve_dsl_fn,
                    (),
                    Some(kwargs.bind(py)),
                )?;

                (py_dsl_resolver_vtable().extract_py_resolved_dsl)(py, py_resolved_dsl)
            })
        }));

        Ok(Box::pin(async move { fut.await.unwrap() }))
    }

    fn resolve_before_join_order(&self) -> PolarsResult<bool> {
        static CLS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

        Python::attach(|py| {
            let cls = CLS.get_or_try_init(py, || {
                py.import("polars.lazyframe.resolver._resolver")?
                    .getattr("_ResolveBeforeJoinOrder")
                    .map(Bound::unbind)
            })?;
            let resolver = self.resolver.bind(py);
            // An explicit opt-in through the mixin: no lookup of the method by name.
            if !resolver.get_type().is_subclass(cls.bind(py))? {
                return Ok(false);
            }
            Ok(resolver
                .call_method0(intern!(py, "_should_resolve_before_join_order"))?
                .extract::<bool>()?)
        })
    }

    fn after_resolve(&self) -> PolarsResult<()> {
        Python::attach(|py| {
            self.resolver
                .call_method0(py, intern!(py, "_after_resolve"))
                .map(drop)
        })
        .map_err(Into::into)
    }

    fn cse_eq(&self, other: &Self) -> PolarsResult<bool> {
        Python::attach(|py| {
            // Run in the caller's context, as the schema and resolution callbacks do.
            let eq = bind_caller_context(py, self.resolver.getattr(py, intern!(py, "cse_eq"))?)?;
            PolarsResult::Ok(eq.call1(py, (&other.resolver,))?.extract::<bool>(py)?)
        })
    }
}
