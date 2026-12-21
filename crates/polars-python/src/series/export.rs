use polars_ffi::version_0::SeriesExport;
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyList, PyString};

use super::PySeries;
use crate::error::PyPolarsErr;
use crate::interop;
use crate::interop::arrow::to_py::column_to_stream;
use crate::prelude::*;
use crate::utils::EnterPolarsExt;

#[pymethods]
impl PySeries {
    /// Convert this Series to a Python list.
    /// This operation copies data.
    pub fn to_list<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        // A dictionary column converts each used value once, not each row, and keeps its codes.
        let dictionary = match &*self.column.read() {
            Column::Dictionary(d) => Some(d.clone()),
            _ => None,
        };
        if let Some(d) = dictionary {
            let values = d.dict().values();
            // A slice keeps the whole dictionary: index by code only when the rows are not
            // far fewer than its values, else by a map, so the cost follows the rows.
            let string = |code: u32| PyString::new(py, values.value(code as usize));
            let mut dense: Vec<Option<Bound<'py, PyString>>> = if d.len() * 4 >= values.len() {
                vec![None; values.len()]
            } else {
                Vec::new()
            };
            let mut sparse = std::collections::HashMap::<u32, Bound<'py, PyString>>::new();
            let mut out = Vec::with_capacity(d.len());
            for code in d.codes().iter() {
                out.push(match code {
                    None => py.None().into_bound(py),
                    Some(code) if !dense.is_empty() => dense[code as usize]
                        .get_or_insert_with(|| string(code))
                        .clone()
                        .into_any(),
                    Some(code) => sparse
                        .entry(code)
                        .or_insert_with(|| string(code))
                        .clone()
                        .into_any(),
                });
            }
            return Ok(PyList::new(py, out)?.into_any());
        }
        let series = &self.series();

        fn to_list_recursive<'py>(py: Python<'py>, series: &Series) -> PyResult<Bound<'py, PyAny>> {
            let pylist = match series.dtype() {
                DataType::Boolean => {
                    PyList::new(py, series.bool().map_err(PyPolarsErr::from)?.iter())?
                },
                DataType::UInt8 => PyList::new(py, series.u8().map_err(PyPolarsErr::from)?.iter())?,
                DataType::UInt16 => {
                    PyList::new(py, series.u16().map_err(PyPolarsErr::from)?.iter())?
                },
                DataType::UInt32 => {
                    PyList::new(py, series.u32().map_err(PyPolarsErr::from)?.iter())?
                },
                DataType::UInt64 => {
                    PyList::new(py, series.u64().map_err(PyPolarsErr::from)?.iter())?
                },
                DataType::UInt128 => {
                    PyList::new(py, series.u128().map_err(PyPolarsErr::from)?.iter())?
                },
                DataType::Int8 => PyList::new(py, series.i8().map_err(PyPolarsErr::from)?.iter())?,
                DataType::Int16 => {
                    PyList::new(py, series.i16().map_err(PyPolarsErr::from)?.iter())?
                },
                DataType::Int32 => {
                    PyList::new(py, series.i32().map_err(PyPolarsErr::from)?.iter())?
                },
                DataType::Int64 => {
                    PyList::new(py, series.i64().map_err(PyPolarsErr::from)?.iter())?
                },
                DataType::Int128 => {
                    PyList::new(py, series.i128().map_err(PyPolarsErr::from)?.iter())?
                },
                DataType::Float16 => {
                    PyList::new(py, series.f16().map_err(PyPolarsErr::from)?.iter())?
                },
                DataType::Float32 => {
                    PyList::new(py, series.f32().map_err(PyPolarsErr::from)?.iter())?
                },
                DataType::Float64 => {
                    PyList::new(py, series.f64().map_err(PyPolarsErr::from)?.iter())?
                },
                DataType::Categorical(_, _) | DataType::Enum(_, _) => {
                    with_match_categorical_physical_type!(series.dtype().cat_physical().unwrap(), |$C| {
                        PyList::new(py, series.cat::<$C>().unwrap().iter_str())?
                    })
                },
                #[cfg(feature = "object")]
                DataType::Object(_) => {
                    let v = PyList::empty(py);
                    for i in 0..series.len() {
                        let obj: Option<&ObjectValue> = series.get_object(i).map(|any| any.into());
                        v.append(obj)?;
                    }
                    v
                },
                DataType::List(_) => {
                    let v = PyList::empty(py);
                    let ca = series.list().map_err(PyPolarsErr::from)?;
                    for opt_s in ca.amortized_iter() {
                        match opt_s {
                            None => {
                                v.append(py.None())?;
                            },
                            Some(s) => {
                                let pylst = to_list_recursive(py, s.as_ref())?;
                                v.append(pylst)?;
                            },
                        }
                    }
                    v
                },
                DataType::Array(_, _) => {
                    let v = PyList::empty(py);
                    let ca = series.array().map_err(PyPolarsErr::from)?;
                    for opt_s in ca.amortized_iter() {
                        match opt_s {
                            None => {
                                v.append(py.None())?;
                            },
                            Some(s) => {
                                let pylst = to_list_recursive(py, s.as_ref())?;
                                v.append(pylst)?;
                            },
                        }
                    }
                    v
                },
                DataType::Date => {
                    let ca = series.date().map_err(PyPolarsErr::from)?;
                    return Wrap(ca).into_bound_py_any(py);
                },
                DataType::Time => {
                    let ca = series.time().map_err(PyPolarsErr::from)?;
                    return Wrap(ca).into_bound_py_any(py);
                },
                DataType::Datetime(_, _) => {
                    let ca = series.datetime().map_err(PyPolarsErr::from)?;
                    return Wrap(ca).into_bound_py_any(py);
                },
                DataType::Decimal(_, _) => {
                    let ca = series.decimal().map_err(PyPolarsErr::from)?;
                    return Wrap(ca).into_bound_py_any(py);
                },
                DataType::String => {
                    let ca = series.str().map_err(PyPolarsErr::from)?;
                    return Wrap(ca).into_bound_py_any(py);
                },
                DataType::Struct(_) => {
                    let ca = series.struct_().map_err(PyPolarsErr::from)?;
                    return Wrap(ca).into_bound_py_any(py);
                },
                DataType::Duration(_) => {
                    let ca = series.duration().map_err(PyPolarsErr::from)?;
                    return Wrap(ca).into_bound_py_any(py);
                },
                DataType::Binary => {
                    let ca = series.binary().map_err(PyPolarsErr::from)?;
                    return Wrap(ca).into_bound_py_any(py);
                },
                DataType::Null => {
                    let null: Option<u8> = None;
                    let n = series.len();
                    let iter = std::iter::repeat_n(null, n);
                    use std::iter::RepeatN;
                    struct NullIter {
                        iter: RepeatN<Option<u8>>,
                        n: usize,
                    }
                    impl Iterator for NullIter {
                        type Item = Option<u8>;

                        fn next(&mut self) -> Option<Self::Item> {
                            self.iter.next()
                        }
                        fn size_hint(&self) -> (usize, Option<usize>) {
                            (self.n, Some(self.n))
                        }
                    }
                    impl ExactSizeIterator for NullIter {}

                    PyList::new(py, NullIter { iter, n })?
                },
                DataType::Unknown(_) => {
                    panic!("to_list not implemented for unknown")
                },
                DataType::BinaryOffset => {
                    unreachable!()
                },
                DataType::Map(_, _) => {
                    let ca = series.map().map_err(PyPolarsErr::from)?;
                    PyList::new(py, ca.any_value_iter().map(Wrap))?
                },
                DataType::Extension(_, _) => {
                    return to_list_recursive(py, series.ext().unwrap().storage());
                },
                DataType::Union(_) => PyList::new(py, series.iter().map(Wrap))?,
            };
            Ok(pylist.into_any())
        }

        to_list_recursive(py, series)
    }

    /// Return the underlying Arrow array.
    #[allow(clippy::wrong_self_convention)]
    fn to_arrow(&self, py: Python<'_>, compat_level: PyCompatLevel) -> PyResult<Py<PyAny>> {
        self.rechunk(py, true)?;
        let pyarrow = py.import("pyarrow")?;

        // Export out of the lock: `to_py_array` calls into Python, and holding the read
        // lock across that lets any thread blocking on the write lock (which it does while
        // holding the GIL) deadlock against us.
        let (array, field) = py.enter_polars(|| {
            let column = self.column.read().clone();
            // A dictionary column gathers its values without filling its shared cache.
            if let Column::Dictionary(d) = &column
                && d.lazy_as_materialized_series().is_none()
            {
                let field = column.field().to_arrow(compat_level.0);
                let array = column
                    .slice((0i64, column.len()))
                    .rechunk_to_arrow(compat_level.0);
                return PolarsResult::Ok((array, field));
            }
            let s = column.take_materialized_series();
            PolarsResult::Ok((
                s.try_to_arrow(0, compat_level.0)?,
                s.field().to_arrow(compat_level.0),
            ))
        })?;

        interop::arrow::to_py::to_py_array(array, &field, &pyarrow)
    }

    #[allow(unused_variables)]
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_stream__<'py>(
        &self,
        py: Python<'py>,
        requested_schema: Option<Py<PyAny>>,
    ) -> PyResult<Bound<'py, PyCapsule>> {
        let column = self.column.read().clone();
        column_to_stream(&column, py)
    }

    pub fn _export(&self, _py: Python<'_>, location: usize) {
        let export = polars_ffi::version_0::export_series(&self.series());
        unsafe {
            (location as *mut SeriesExport).write(export);
        }
    }
}
