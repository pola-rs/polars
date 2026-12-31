#![allow(unsafe_op_in_unsafe_fn)]
use std::any::Any;
use std::sync::OnceLock;

use polars::chunked_array::object::ObjectArray;
use polars::prelude::file_provider::FileProviderReturn;
use polars::prelude::*;
use polars_arrow::array::Array;
use polars_core::chunked_array::object::builder::ObjectChunkedBuilder;
use polars_core::chunked_array::object::registry::AnonymousObjectBuilder;
use polars_core::chunked_array::object::{registry, set_polars_allow_extension};
use polars_core::runtime::ASYNC;
use polars_error::PolarsWarning;
use polars_error::abort::register_polars_abort_mechanism;
use polars_ffi::version_0::SeriesExport;
use polars_plan::plans::python_df_to_rust;
use polars_utils::python_convert_registry::{FromPythonConvertRegistry, PythonConvertRegistry};
use polars_utils::version::{
    set_polars_lib_build_commit, set_polars_lib_name, set_polars_lib_version,
};
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use pyo3::types::PyCFunction;

use crate::Wrap;
use crate::dataframe::PyDataFrame;
use crate::expr::PyExpr;
use crate::lazyframe::PyLazyFrame;
use crate::map::lazy::call_lambda_with_series;
use crate::prelude::ObjectValue;
use crate::py_modules::{pl_df, polars, polars_rs};
use crate::series::PySeries;
use crate::utils::{EnterPolarsExt, to_py_err};

fn python_function_caller_series(
    s: &[Column],
    output_dtype: Option<DataType>,
    lambda: &Py<PyAny>,
) -> PolarsResult<Column> {
    ASYNC.block_in_place(|| {
        polars_utils::python_stack::attach(|py| {
            call_lambda_with_series(py, s, output_dtype, lambda)
        })
    })
}

fn python_function_caller_df(df: DataFrame, lambda: &Py<PyAny>) -> PolarsResult<DataFrame> {
    ASYNC.block_in_place(|| {
        polars_utils::python_stack::attach(|py| {
            let pypolars = polars(py).bind(py);

            // create a PySeries struct/object for Python
            let pydf = PyDataFrame::new(df);
            // Wrap this PySeries object in the python side Series wrapper
            let mut python_df_wrapper = pypolars
                .getattr("wrap_df")
                .unwrap()
                .call1((pydf.clone(),))
                .unwrap();

            if !python_df_wrapper
                .getattr("_df")
                .unwrap()
                .is_instance(polars_rs(py).getattr(py, "PyDataFrame").unwrap().bind(py))
                .unwrap()
            {
                let pldf = pl_df(py).bind(py);
                let width = pydf.width();
                // Don't resize the Vec to avoid calling SeriesExport's Drop impl
                // The import takes ownership and is responsible for dropping
                let mut columns: Vec<SeriesExport> = Vec::with_capacity(width);
                unsafe {
                    pydf._export_columns(columns.as_mut_ptr() as usize);
                }
                // Wrap this PyDataFrame object in the python side DataFrame wrapper
                python_df_wrapper = pldf
                    .getattr("_import_columns")
                    .unwrap()
                    .call1((columns.as_mut_ptr() as usize, width))
                    .unwrap();
            }
            // call the lambda and get a python side df wrapper
            let result_df_wrapper = lambda.call1(py, (python_df_wrapper,))?;

            // unpack the wrapper in a PyDataFrame
            let py_pydf = result_df_wrapper.getattr(py, "_df").map_err(|_| {
                let pytype = result_df_wrapper.bind(py).get_type();
                PolarsError::ComputeError(
                    format!("Expected 'LazyFrame.map' to return a 'DataFrame', got a '{pytype}'",)
                        .into(),
                )
            })?;
            // Downcast to Rust
            match py_pydf.extract::<PyDataFrame>(py) {
                Ok(pydf) => Ok(pydf.df.into_inner()),
                Err(_) => python_df_to_rust(py, result_df_wrapper.into_bound(py)),
            }
        })
    })
}

fn warning_function(msg: &str, warning: PolarsWarning) {
    polars_utils::python_stack::attach(|py| {
        let Some(warn_fn) = WARN_FUNCTION.get() else {
            eprintln!("{msg}");
            return;
        };

        if let Err(e) = warn_fn
            .bind(py)
            .call1((msg, Wrap(warning).into_pyobject(py).unwrap()))
        {
            eprintln!("{e}")
        }
    });
}

static POLARS_REGISTRY_INIT_LOCK: OnceLock<()> = OnceLock::new();
static WARN_FUNCTION: OnceLock<Py<PyAny>> = OnceLock::new();

/// # Safety
/// Caller must ensure that no other threads read the objects set by this registration.
pub unsafe fn register_startup_deps(catch_keyboard_interrupt: bool, warn_function: Py<PyAny>) {
    // TODO: should we throw an error if we try to initialize while already initialized?
    POLARS_REGISTRY_INIT_LOCK.get_or_init(|| {
        set_polars_lib_name("Polars (python)");
        set_polars_lib_version(crate::PYPOLARS_VERSION);
        set_polars_lib_build_commit(crate::PYPOLARS_BUILD_COMMIT);

        WARN_FUNCTION.set(warn_function).unwrap();
        set_polars_allow_extension(true);

        // I/O plugins are found through their Python packages, also in deserialized plans.
        #[cfg(feature = "io_plugin_ffi")]
        crate::io::io_plugin::install_locator();

        // Stack frames can get really large in debug mode.
        #[cfg(debug_assertions)]
        {
            recursive::set_minimum_stack_size(1024 * 1024);
            recursive::set_stack_allocation_size(1024 * 1024 * 16);
        }

        #[cfg(feature = "backtrace_filter")]
        {
            use std::path::Path;

            use color_backtrace::termcolor::{Color, ColorSpec};
            use color_backtrace::{
                BacktracePrinter, ColorScheme, Frame, default_is_dependency_frame,
                default_output_stream,
            };

            let polars_base_path = || {
                let on_startup = Path::new(file!()).canonicalize().ok()?;
                let src = on_startup.parent()?;
                let polars_python = src.parent()?;
                let crates = polars_python.parent()?;
                let root = crates.parent()?;
                Some(root.to_path_buf())
            };

            let mut btp = BacktracePrinter::default();
            if let Some(bp) = polars_base_path() {
                let is_non_polars_frame = Box::new(move |frame: &Frame| -> bool {
                    if let Some(file) = frame.filename.as_ref().and_then(|f| f.canonicalize().ok())
                    {
                        !file.starts_with(&bp)
                    } else {
                        default_is_dependency_frame(frame)
                    }
                });
                btp = btp.dependency_predicate(is_non_polars_frame.clone());

                btp = btp.path_display(Box::new(move |path: &Path, frame: &Frame| {
                    // Remove ./ from the start of relative paths, regularly breaks VS Code ctrl+click fuzzy find.
                    let p = path.to_string_lossy();
                    let p = p.strip_prefix("./").unwrap_or(&p).to_owned();

                    // Dim paths of non-Polars frames.
                    let color = is_non_polars_frame(frame).then(|| {
                        let mut color = ColorSpec::new();
                        color.set_dimmed(true);
                        color
                    });
                    (p, color)
                }));
            }

            let mut color_scheme = ColorScheme::classic();
            color_scheme.dependency_code = ColorSpec::new();
            color_scheme.dependency_code.set_dimmed(true);
            color_scheme.dependency_code = color_scheme.dependency_code_hash.clone();
            color_scheme.crate_code = ColorSpec::new();
            color_scheme.crate_code.set_fg(Some(Color::Blue));
            color_scheme.crate_code_hash = color_scheme.crate_code.clone();

            btp.color_scheme(color_scheme)
                .install(default_output_stream());
        }

        // Register object type builder.
        let object_builder = Box::new(|name: PlSmallStr, capacity: usize| {
            Box::new(ObjectChunkedBuilder::<ObjectValue>::new(name, capacity))
                as Box<dyn AnonymousObjectBuilder>
        });

        let object_converter = Arc::new(|av: AnyValue| {
            let object = polars_utils::python_stack::attach(|py| ObjectValue {
                inner: Wrap(av).into_py_any(py).unwrap(),
            });
            Box::new(object) as Box<dyn Any>
        });
        fn object_array_getter(arr: &dyn Array, idx: usize) -> Option<AnyValue<'_>> {
            let arr = arr
                .as_any()
                .downcast_ref::<ObjectArray<ObjectValue>>()
                .unwrap();
            arr.get(idx).map(|v| AnyValue::Object(v))
        }
        fn with_gil(f: &mut dyn FnMut()) {
            polars_utils::python_stack::attach(|_| f())
        }

        polars_utils::python_convert_registry::register_converters(PythonConvertRegistry {
            from_py: FromPythonConvertRegistry {
                file_provider_result: Arc::new(|py_f| {
                    polars_utils::python_stack::attach(|py| {
                        Ok(Box::new(py_f.extract::<Wrap<FileProviderReturn>>(py)?.0) as _)
                    })
                }),
                series: Arc::new(|py_f| {
                    polars_utils::python_stack::attach(|py| {
                        Ok(Box::new(py_f.extract::<PySeries>(py)?.series.into_inner()) as _)
                    })
                }),
                df: Arc::new(|py_f| {
                    polars_utils::python_stack::attach(|py| {
                        Ok(Box::new(py_f.extract::<PyDataFrame>(py)?.df.into_inner()) as _)
                    })
                }),
                dsl_plan: Arc::new(|py_f| {
                    polars_utils::python_stack::attach(|py| {
                        Ok(Box::new(
                            py_f.extract::<PyLazyFrame>(py)?
                                .ldf
                                .into_inner()
                                .logical_plan,
                        ) as _)
                    })
                }),
                schema: Arc::new(|py_f| {
                    polars_utils::python_stack::attach(|py| {
                        Ok(Box::new(py_f.extract::<Wrap<polars_core::schema::Schema>>(py)?.0) as _)
                    })
                }),
                expr: Arc::new(|py_f| {
                    polars_utils::python_stack::attach(|py| Ok(Box::new(py_f.extract::<PyExpr>(py)?.inner) as _))
                }),
                dtype: Arc::new(|py_f| {
                    polars_utils::python_stack::attach(|py| Ok(Box::new(py_f.extract::<Wrap<DataType>>(py)?.0) as _))
                }),
            },
            to_py: polars_utils::python_convert_registry::ToPythonConvertRegistry {
                df: Arc::new(|df| {
                    polars_utils::python_stack::attach(|py| {
                        PyDataFrame::new(df.downcast_ref::<DataFrame>().unwrap().clone())
                            .into_py_any(py)
                    })
                }),
                series: Arc::new(|series| {
                    polars_utils::python_stack::attach(|py| {
                        PySeries::new(series.downcast_ref::<Series>().unwrap().clone())
                            .into_py_any(py)
                    })
                }),
                dsl_plan: Arc::new(|dsl_plan| {
                    polars_utils::python_stack::attach(|py| {
                        PyLazyFrame::from(LazyFrame::from(
                            dsl_plan
                                .downcast_ref::<polars_plan::dsl::DslPlan>()
                                .unwrap()
                                .clone(),
                        ))
                        .into_py_any(py)
                    })
                }),
                schema: Arc::new(|schema| {
                    polars_utils::python_stack::attach(|py| {
                        Wrap(
                            schema
                                .downcast_ref::<polars_core::schema::Schema>()
                                .unwrap()
                                .clone(),
                        )
                        .into_py_any(py)
                    })
                }),
                expr: Arc::new(|expr| {
                    polars_utils::python_stack::attach(|py| {
                        PyExpr::from(expr.downcast_ref::<Expr>().unwrap().clone()).into_py_any(py)
                    })
                }),
                dtype: Arc::new(|dtype| {
                    polars_utils::python_stack::attach(|py| {
                        (&Wrap(dtype.downcast_ref::<DataType>().unwrap().clone())).into_py_any(py)
                    })
                }),
            },
        });

        let object_size = size_of::<ObjectValue>();
        let physical_dtype = ArrowDataType::FixedSizeBinary(object_size);
        registry::register_object_builder(
            object_builder,
            object_converter,
            physical_dtype,
            Arc::new(object_array_getter),
            Arc::new(with_gil),
        );

        use crate::dataset::dataset_provider_funcs;

        polars_plan::dsl::dsl_resolver::python::PY_DSL_RESOLVER_VTABLE.get_or_init(|| {
            polars_plan::dsl::dsl_resolver::python::PyDslResolverVTable {
                extract_schema: dataset_provider_funcs::extract_schema,
                to_py_plexpr: crate::expr::expr_to_py_plexpr,
                extract_py_resolved_dsl: crate::conversion::extract_py_resolved_dsl,
            }
        });

        polars_stream::nodes::io_sources::external_python::PY_EXTERNAL_READER_VTABLE.get_or_init(
            || polars_stream::nodes::io_sources::external_python::PyExternalReaderVTable {
                extract_schema: dataset_provider_funcs::extract_schema,
                enter_polars_send_df: |py, df, tx: &polars_stream::nodes::io_sources::external_python::ExternalPythonReaderDataFrameTx| py.enter_polars_ok(|| tx.send_df_(df)).unwrap(),
                extract_df: |py, py_df| python_df_to_rust(py, py_df).map_err(to_py_err),
            },
        );

        polars_plan::dsl::DATASET_PROVIDER_VTABLE.get_or_init(|| PythonDatasetProviderVTable {
            name: dataset_provider_funcs::name,
            schema: dataset_provider_funcs::schema,
            has_tight_statistics: dataset_provider_funcs::has_tight_statistics,
            pruning_filter: dataset_provider_funcs::pruning_filter,
            to_dataset_scan: dataset_provider_funcs::to_dataset_scan,
        });

        use crate::delta::dv_provider_funcs;

        polars_plan::dsl::deletion::DELTA_DV_PROVIDER_VTABLE.get_or_init(|| {
            polars_plan::dsl::deletion::DeltaDeletionVectorProviderVTable {
                call: dv_provider_funcs::call,
            }
        });

        // Register SERIES UDF.
        python_dsl::CALL_PYTHON_COLUMNS_UDF
            .set(python_function_caller_series)
            .unwrap();
        // Register DATAFRAME UDF.
        python_dsl::CALL_PYTHON_DF_UDF
            .set(python_function_caller_df)
            .unwrap();
        // Register warning function for `polars_warn!`.
        polars_error::set_warning_function(warning_function);

        // Makes `DslPlan::SQL` resolvable, also for plans deserialized without an
        // `SQLContext` being constructed here.
        #[cfg(feature = "sql")]
        polars::sql::register_sql_resolver();
        #[cfg(all(feature = "sql", feature = "cloud", feature = "parquet"))]
        crate::io::iceberg_plugin::register_table_open();
        #[cfg(all(feature = "cloud", feature = "parquet"))]
        crate::io::iceberg_plugin::register_find_address();

        if catch_keyboard_interrupt {
            register_polars_abort_mechanism();
        }

        use polars_core::datatypes::extension::UnknownExtensionTypeBehavior;
        let behavior = match std::env::var("POLARS_UNKNOWN_EXTENSION_TYPE_BEHAVIOR").as_deref() {
            Ok("load_as_storage") => UnknownExtensionTypeBehavior::LoadAsStorage,
            Ok("load_as_extension") => UnknownExtensionTypeBehavior::LoadAsGeneric,
            _ => UnknownExtensionTypeBehavior::LoadAsGeneric,
        };
        polars_core::datatypes::extension::set_unknown_extension_type_behavior(behavior);

        // Out-of-core cleaning.
        polars_ooc::init_ooc_cleaner();
        polars_utils::python_stack::attach(|py| {
            let atexit = py.import("atexit").unwrap();
            let flush_fn = PyCFunction::new_closure(py, None, None, |_args, _kwargs| {
                polars_ooc::flush_ooc_cleanup();
                PyResult::Ok(())
            })
            .unwrap();
            atexit.call_method1("register", (flush_fn,)).unwrap();
        });
    });
}
