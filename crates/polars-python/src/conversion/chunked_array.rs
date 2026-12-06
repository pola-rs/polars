use chrono::NaiveTime;
use polars_compute::decimal::DecimalFmtBuffer;
use pyo3::BoundObject;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList, PyNone};

use super::datetime::{
    datetime_to_py_object, days_to_naive_date, elapsed_offset_to_timedelta,
    nanos_since_midnight_to_naivetime,
};
use super::struct_dict;
use crate::interned;
use crate::prelude::*;
use crate::py_modules::pl_utils;

/// A list item whose conversion to Python can fail.
struct TryIntoPy<T>(PyResult<T>);

impl<'py, T> IntoPyObject<'py> for TryIntoPy<T>
where
    T: IntoPyObject<'py>,
    T::Error: Into<PyErr>,
{
    type Target = T::Target;
    type Output = T::Output;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        self.0?.into_pyobject(py).map_err(Into::into)
    }
}

impl<'py> IntoPyObject<'py> for &Wrap<&StringChunked> {
    type Target = PyList;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let iter = self.0.iter();
        PyList::new(py, iter)
    }
}

impl<'py> IntoPyObject<'py> for &Wrap<&BinaryChunked> {
    type Target = PyList;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let iter = self
            .0
            .iter()
            .map(|opt_bytes| opt_bytes.map(|bytes| PyBytes::new(py, bytes)));
        PyList::new(py, iter)
    }
}

impl<'py> IntoPyObject<'py> for &Wrap<&StructChunked> {
    type Target = PyList;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;
    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let s = self.0.clone().into_series();
        let iter = s
            .iter()
            .map(|av| match av {
                AnyValue::Struct(_, _, flds) => {
                    struct_dict(py, av._iter_struct_av(), flds).map(|d| d.into_any())
                },
                AnyValue::Null => Ok(PyNone::get(py).into_bound().into_any()),
                _ => unreachable!(),
            })
            .collect::<PyResult<Vec<_>>>()?;

        PyList::new(py, iter)
    }
}

impl<'py> IntoPyObject<'py> for &Wrap<&DurationChunked> {
    type Target = PyList;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let time_unit = self.0.time_unit();
        let iter = self
            .0
            .physical()
            .iter()
            .map(|opt_v| opt_v.map(|v| TryIntoPy(elapsed_offset_to_timedelta(v, time_unit))));
        PyList::new(py, iter)
    }
}

impl<'py> IntoPyObject<'py> for &Wrap<&DatetimeChunked> {
    type Target = PyList;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let time_zone = self.0.time_zone().as_ref();
        let time_unit = self.0.time_unit();
        let iter = self.0.physical().iter().map(|opt_v| {
            opt_v.map(|v| TryIntoPy(datetime_to_py_object(py, v, time_unit, time_zone)))
        });
        PyList::new(py, iter)
    }
}

impl<'py> IntoPyObject<'py> for &Wrap<&TimeChunked> {
    type Target = PyList;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let iter = time_to_pyobject_iter(self.0);
        PyList::new(py, iter)
    }
}

pub(crate) fn time_to_pyobject_iter(
    ca: &TimeChunked,
) -> impl '_ + ExactSizeIterator<Item = Option<NaiveTime>> {
    ca.phys
        .iter()
        .map(move |opt_v| opt_v.map(nanos_since_midnight_to_naivetime))
}

impl<'py> IntoPyObject<'py> for &Wrap<&DateChunked> {
    type Target = PyList;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let iter = self
            .0
            .physical()
            .iter()
            .map(|opt_v| opt_v.map(|v| TryIntoPy(days_to_naive_date(v))));
        PyList::new(py, iter)
    }
}

impl<'py> IntoPyObject<'py> for &Wrap<&DecimalChunked> {
    type Target = PyList;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;
    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        let iter = decimal_to_pyobject_iter(py, self.0)?;
        PyList::new(py, iter)
    }
}

pub(crate) fn decimal_to_pyobject_iter<'py>(
    py: Python<'py>,
    ca: &DecimalChunked,
) -> PyResult<Vec<Option<Bound<'py, PyAny>>>> {
    let utils = pl_utils(py).bind(py);
    let convert = utils.getattr(interned::TO_PY_DECIMAL.get(py))?;
    let py_precision = ca.precision().into_pyobject(py)?;
    let mut buf = DecimalFmtBuffer::new();
    ca.physical()
        .iter()
        .map(|opt_v| {
            opt_v
                .map(|v| {
                    let s = buf.format_dec128(v, ca.scale(), false, false);
                    convert.call1((&py_precision, s))
                })
                .transpose()
        })
        .collect()
}
