use std::borrow::{Borrow, Cow};
use std::sync::{Arc, Mutex};

use chrono::{DateTime, Datelike, NaiveDate, NaiveDateTime, NaiveTime, TimeDelta, Timelike};
use chrono_tz::Tz;
use hashbrown::HashMap;
use num_traits::ToPrimitive;
#[cfg(feature = "object")]
use polars::chunked_array::object::PolarsObjectSafe;
#[cfg(feature = "object")]
use polars::datatypes::OwnedObject;
use polars::datatypes::{DataType, Field, TimeUnit};
use polars::prelude::{AnyValue, PlSmallStr, Schema, Series, TimeZone};
use polars_compute::decimal::{DEC128_MAX_PREC, DecimalFmtBuffer, dec128_fits};
use polars_core::datatypes::time_unit::time_unit_conversion_error;
use polars_core::prelude::{pack_map_entries, try_unpack_map_entries};
use polars_core::utils::any_values_to_supertype_and_n_dtypes;
#[cfg(feature = "dtype-map")]
use polars_core::utils::polars_arrow::array::{MAP_KEY_NAME, MAP_VALUE_NAME};
use polars_core::utils::polars_arrow::temporal_conversions::{date32_to_date, date32_to_date_opt};
use polars_error::polars_err;
use polars_utils::aliases::PlFixedStateQuality;
use pyo3::exceptions::{PyOverflowError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::sync::PyOnceLock;
use pyo3::types::{
    IntoPyDict, PyBool, PyBytes, PyDate, PyDateAccess, PyDateTime, PyDelta, PyDict, PyFloat, PyInt,
    PyList, PyMapping, PyRange, PySequence, PyString, PyTime, PyTimeAccess, PyTuple, PyType,
    PyTzInfo,
};
use pyo3::{IntoPyObjectExt, PyTypeCheck, intern};

use super::datetime::{
    datetime_to_py_object, elapsed_offset_to_timedelta, nanos_since_midnight_to_naivetime,
};
use super::{ObjectValue, Wrap, struct_dict};
use crate::error::PyPolarsErr;
use crate::interned;
use crate::py_modules::{pl_series, pl_utils};
use crate::series::PySeries;
use crate::series::construction::construction_error;

impl<'py> IntoPyObject<'py> for Wrap<AnyValue<'_>> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        any_value_into_py_object(self.0, py)
    }
}

impl<'py> IntoPyObject<'py> for &Wrap<AnyValue<'_>> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        self.clone().into_pyobject(py)
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for Wrap<AnyValue<'static>> {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        py_object_to_any_value(&ob.to_owned(), true, true, None).map(Wrap)
    }
}

pub(crate) fn any_value_into_py_object<'py>(
    av: AnyValue<'_>,
    py: Python<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let utils = pl_utils(py).bind(py);
    match av {
        AnyValue::UInt8(v) => v.into_bound_py_any(py),
        AnyValue::UInt16(v) => v.into_bound_py_any(py),
        AnyValue::UInt32(v) => v.into_bound_py_any(py),
        AnyValue::UInt64(v) => v.into_bound_py_any(py),
        AnyValue::UInt128(v) => v.into_bound_py_any(py),
        AnyValue::Int8(v) => v.into_bound_py_any(py),
        AnyValue::Int16(v) => v.into_bound_py_any(py),
        AnyValue::Int32(v) => v.into_bound_py_any(py),
        AnyValue::Int64(v) => v.into_bound_py_any(py),
        AnyValue::Int128(v) => v.into_bound_py_any(py),
        AnyValue::Float16(v) => v.to_f32().into_bound_py_any(py),
        AnyValue::Float32(v) => v.into_bound_py_any(py),
        AnyValue::Float64(v) => v.into_bound_py_any(py),
        AnyValue::Null => py.None().into_bound_py_any(py),
        AnyValue::Boolean(v) => v.into_bound_py_any(py),
        AnyValue::String(v) => v.into_bound_py_any(py),
        AnyValue::StringOwned(v) => v.into_bound_py_any(py),
        AnyValue::Categorical(cat, map) | AnyValue::Enum(cat, map) => unsafe {
            map.cat_to_str_unchecked(cat).into_bound_py_any(py)
        },
        AnyValue::CategoricalOwned(cat, map) | AnyValue::EnumOwned(cat, map) => unsafe {
            map.cat_to_str_unchecked(cat).into_bound_py_any(py)
        },
        AnyValue::Date(v) => {
            let date = date32_to_date(v);
            date.into_bound_py_any(py)
        },
        AnyValue::Datetime(v, time_unit, time_zone) => {
            datetime_to_py_object(py, v, time_unit, time_zone)
        },
        AnyValue::DatetimeOwned(v, time_unit, time_zone) => {
            datetime_to_py_object(py, v, time_unit, time_zone.as_ref().map(AsRef::as_ref))
        },
        AnyValue::Duration(v, time_unit) => {
            let time_delta = elapsed_offset_to_timedelta(v, time_unit);
            time_delta.into_bound_py_any(py)
        },
        AnyValue::Time(v) => nanos_since_midnight_to_naivetime(v).into_bound_py_any(py),
        AnyValue::Array(v, _) | AnyValue::List(v) => PySeries::new(v).to_list(py),
        AnyValue::Map(entries) => Ok(map_dict(py, &entries)?.into_any()),
        ref av @ AnyValue::Struct(_, _, flds) => {
            Ok(struct_dict(py, av._iter_struct_av(), flds)?.into_any())
        },
        AnyValue::StructOwned(payload) => {
            Ok(struct_dict(py, payload.0.into_iter(), &payload.1)?.into_any())
        },
        #[cfg(feature = "object")]
        AnyValue::Object(v) => {
            let object = v.as_any().downcast_ref::<ObjectValue>().unwrap();
            Ok(object.inner.clone_ref(py).into_bound(py))
        },
        #[cfg(feature = "object")]
        AnyValue::ObjectOwned(v) => {
            let object = v.0.as_any().downcast_ref::<ObjectValue>().unwrap();
            Ok(object.inner.clone_ref(py).into_bound(py))
        },
        AnyValue::Binary(v) => PyBytes::new(py, v).into_bound_py_any(py),
        AnyValue::BinaryOwned(v) => PyBytes::new(py, &v).into_bound_py_any(py),
        AnyValue::Decimal(v, prec, scale) => {
            let convert = utils.getattr(interned::TO_PY_DECIMAL.get(py))?;
            let mut buf = DecimalFmtBuffer::new();
            let s = buf.format_dec128(v, scale, false, false);
            convert.call1((prec, s))
        },
    }
}

/// Holds a Python type object and implements hashing / equality based on the pointer address of the
/// type object. This is used as a hashtable key instead of only the `usize` pointer value, as we
/// need to hold a ref to the Python type object to keep it alive.
#[derive(Debug)]
pub struct TypeObjectKey {
    #[allow(unused)]
    type_object: Py<PyType>,
    /// We need to store this in a field for `Borrow<usize>`
    address: usize,
}

impl TypeObjectKey {
    fn new(type_object: Py<PyType>) -> Self {
        let address = type_object.as_ptr() as usize;
        Self {
            type_object,
            address,
        }
    }
}

impl PartialEq for TypeObjectKey {
    fn eq(&self, other: &Self) -> bool {
        self.address == other.address
    }
}

impl Eq for TypeObjectKey {}

impl std::borrow::Borrow<usize> for TypeObjectKey {
    fn borrow(&self) -> &usize {
        &self.address
    }
}

impl std::hash::Hash for TypeObjectKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        let v: &usize = self.borrow();
        v.hash(state)
    }
}

type InitFn = fn(&Bound<'_, PyAny>, bool) -> PyResult<AnyValue<'static>>;
type HintInitFn = fn(&Bound<'_, PyAny>, bool, &mut Option<DataType>) -> PyResult<AnyValue<'static>>;

#[derive(Clone, Copy)]
pub(crate) enum Conversion {
    Plain(InitFn),
    WithHint(HintInitFn),
}

pub(crate) static LUT: Mutex<HashMap<TypeObjectKey, Conversion, PlFixedStateQuality>> =
    Mutex::new(HashMap::with_hasher(PlFixedStateQuality::with_seed(0)));

/// Build the entries of one `Map` row from a Python mapping.
#[cfg(feature = "dtype-map")]
fn get_map(
    ob: &Bound<'_, PyAny>,
    strict: bool,
    key_dtype: &DataType,
    value_dtype: &DataType,
) -> PyResult<AnyValue<'static>> {
    let py = ob.py();
    let items = ob.cast::<PyMapping>()?.items()?;

    let mut keys = Vec::with_capacity(items.len());
    let mut values = Vec::with_capacity(keys.capacity());
    for item in items.try_iter()? {
        let item = item?.cast_into::<PyTuple>()?;
        keys.push(item.get_item(0)?);
        values.push(item.get_item(1)?);
    }

    // We must call the Python constructor in order to preserve the Python casting rules.
    let keys = py_series_of(py, MAP_KEY_NAME, keys, key_dtype, strict)?;
    let values = py_series_of(py, MAP_VALUE_NAME, values, value_dtype, strict)?;

    // Series construction, which every caller feeds, deduplicates the keys.
    Ok(AnyValue::Map(pack_map_entries(&keys, &values)))
}

#[cfg(feature = "dtype-map")]
fn py_series_of<'py>(
    py: Python<'py>,
    name: PlSmallStr,
    values: impl IntoPyObject<'py>,
    dtype: &DataType,
    strict: bool,
) -> PyResult<Series> {
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", &Wrap(dtype.clone()))?;
    kwargs.set_item("strict", strict)?;
    let s = pl_series(py).call(py, (name.as_str(), values), Some(&kwargs))?;
    super::get_series(s.bind(py))
}

/// Row-oriented DataFrame construction bypasses Python container recursion, so rebuild one
/// value through `Series` to preserve nested Maps.
#[cfg(feature = "dtype-map")]
fn get_container_of_map(
    ob: &Bound<'_, PyAny>,
    dtype: &DataType,
    strict: bool,
) -> PyResult<AnyValue<'static>> {
    let py = ob.py();
    let values = PyList::new(py, [ob])?;
    let s = py_series_of(py, PlSmallStr::EMPTY, values.as_any(), dtype, strict)?;
    Ok(s.get(0).map_err(PyPolarsErr::from)?.into_static())
}

/// Whether `ob` is the entries form of a `Map`: a sequence of `{key, value}` mappings.
#[cfg(feature = "dtype-map")]
fn is_map_entries(ob: &Bound<'_, PyAny>) -> PyResult<bool> {
    if !(ob.is_instance_of::<PyList>() || ob.is_instance_of::<PyTuple>()) {
        return Ok(false);
    }
    for entry in ob.try_iter()? {
        let Ok(entry) = entry?.cast_into::<PyMapping>() else {
            return Ok(false);
        };
        if entry.len()? != 2
            || !entry.contains(MAP_KEY_NAME.as_str())?
            || !entry.contains(MAP_VALUE_NAME.as_str())?
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// Render a map's entries as a Python dict.
fn map_dict<'py>(py: Python<'py>, entries: &Series) -> PyResult<Bound<'py, PyDict>> {
    let (keys, values) = try_unpack_map_entries(entries).map_err(PyPolarsErr::from)?;
    if keys.dtype().is_nested() {
        return Err(PyTypeError::new_err(format!(
            "cannot convert a Map with key dtype `{}` to a Python dict: \
             a nested key is not hashable",
            keys.dtype(),
        )));
    }

    keys.iter()
        .zip(values.iter())
        .map(|(key, value)| (Wrap(key), Wrap(value)))
        .into_py_dict(py)
}

/// Collect overflow hints separately from the values used for normal inference.
pub(crate) fn merge_temporal_hint(hints: &mut Option<DataType>, hint: Option<DataType>) {
    let Some(hint) = hint else { return };
    if let Some(dtype) = hints {
        merge_hint(dtype, hint);
    } else {
        *hints = Some(hint);
    }

    fn merge_hint(dtype: &mut DataType, hint: DataType) {
        match (dtype, hint) {
            (DataType::Datetime(unit, zone), DataType::Datetime(hint, hint_zone))
                if *zone == hint_zone =>
            {
                *unit = (*unit).min(hint);
            },
            (DataType::Duration(unit), DataType::Duration(hint)) => *unit = (*unit).min(hint),
            (DataType::List(inner), DataType::List(hint)) => merge_hint(inner, *hint),
            (DataType::Struct(fields), DataType::Struct(hints)) => {
                let fields = Arc::make_mut(fields);
                for (name, hint) in Arc::unwrap_or_clone(hints) {
                    if let Some(dtype) = fields.get_mut(&name) {
                        merge_hint(dtype, hint);
                    } else {
                        fields.with_column(name, hint);
                    }
                }
            },
            (dtype @ DataType::Date, hint @ DataType::Datetime(..)) => *dtype = hint,
            (DataType::Date | DataType::Datetime(..), DataType::Date) => {},
            // Conflicting hints give no information at this position.
            (dtype, _) => *dtype = DataType::Null,
        }
    }
}

/// Use a hint to fill a null dtype or to refine the unit of a compatible temporal dtype.
/// Refine units only when all values are available and can fit the new units.
pub(crate) fn apply_temporal_hint<'a>(
    dtype: &mut DataType,
    hint: Option<&DataType>,
    values: impl IntoIterator<Item = &'a AnyValue<'static>>,
    complete_sample: bool,
) {
    fn refine(dtype: &mut DataType, hint: &DataType, fill_only: bool) {
        match (dtype, hint) {
            (dtype @ DataType::Null, hint) => *dtype = hint.clone(),
            (DataType::Datetime(unit, zone), DataType::Datetime(hint, hint_zone))
                if !fill_only && *zone == *hint_zone =>
            {
                *unit = (*unit).min(*hint);
            },
            (DataType::Duration(unit), DataType::Duration(hint)) if !fill_only => {
                *unit = (*unit).min(*hint);
            },
            (DataType::List(inner), DataType::List(hint)) => refine(inner, hint, fill_only),
            (DataType::Struct(fields), DataType::Struct(hints)) => {
                let fields = Arc::make_mut(fields);
                for (name, hint) in hints.iter() {
                    if let Some(dtype) = fields.get_mut(name) {
                        refine(dtype, hint, fill_only);
                    }
                }
            },
            _ => {},
        }
    }

    if let Some(hint) = hint {
        if !complete_sample {
            refine(dtype, hint, true);
            return;
        }
        let mut candidate = dtype.clone();
        refine(&mut candidate, hint, false);
        if candidate == *dtype {
            return;
        }

        let has_nanos = candidate.contains_time_unit(|unit| unit == TimeUnit::Nanoseconds);
        // Date-to-datetime conversion can also overflow at nanosecond resolution.
        // cast_time_units_like only checks sources that already have a time unit.
        let safe = !dtype.contains_time_unit(|_| true)
            || values.into_iter().all(|value| {
                !(has_nanos
                    && value
                        .dtype()
                        .satisfies_recursive(|dt| matches!(dt, DataType::Date)))
                    && value.clone().cast_time_units_like(&candidate, true).is_ok()
            });
        if safe {
            *dtype = candidate;
        } else {
            refine(dtype, hint, true);
        }
    }
}

/// Convert a Python object to an [`AnyValue`].
///
/// When known, `dtype` disambiguates Map dictionaries and containers holding nested Maps.
pub(crate) fn py_object_to_any_value(
    ob: &Bound<'_, PyAny>,
    strict: bool,
    allow_object: bool,
    dtype: Option<&DataType>,
) -> PyResult<AnyValue<'static>> {
    py_object_to_any_value_with_hint(ob, strict, allow_object, dtype, &mut None)
}

#[cfg_attr(not(feature = "dtype-map"), expect(unused_variables))]
pub(crate) fn py_object_to_any_value_with_hint(
    ob: &Bound<'_, PyAny>,
    strict: bool,
    allow_object: bool,
    dtype: Option<&DataType>,
    hint: &mut Option<DataType>,
) -> PyResult<AnyValue<'static>> {
    // Conversion functions.
    fn get_null(_ob: &Bound<'_, PyAny>, _strict: bool) -> PyResult<AnyValue<'static>> {
        Ok(AnyValue::Null)
    }

    fn get_bool(ob: &Bound<'_, PyAny>, _strict: bool) -> PyResult<AnyValue<'static>> {
        let b = ob.extract::<bool>()?;
        Ok(AnyValue::Boolean(b))
    }

    fn get_int(ob: &Bound<'_, PyAny>, strict: bool) -> PyResult<AnyValue<'static>> {
        if let Ok(v) = ob.extract::<i64>() {
            Ok(AnyValue::Int64(v))
        } else if let Ok(v) = ob.extract::<i128>() {
            Ok(AnyValue::Int128(v))
        } else if let Ok(v) = ob.extract::<u64>() {
            Ok(AnyValue::UInt64(v))
        } else if let Ok(v) = ob.extract::<u128>() {
            Ok(AnyValue::UInt128(v))
        } else if !strict {
            Ok(AnyValue::Null)
        } else {
            Err(PyOverflowError::new_err(format!(
                "int value too large for Polars integer types: {ob}"
            )))
        }
    }

    fn get_float(ob: &Bound<'_, PyAny>, _strict: bool) -> PyResult<AnyValue<'static>> {
        Ok(AnyValue::Float64(ob.extract::<f64>()?))
    }

    fn get_str(ob: &Bound<'_, PyAny>, _strict: bool) -> PyResult<AnyValue<'static>> {
        Ok(AnyValue::StringOwned(PlSmallStr::from(
            ob.extract::<&str>()?,
        )))
    }

    fn get_bytes(ob: &Bound<'_, PyAny>, _strict: bool) -> PyResult<AnyValue<'static>> {
        let value = ob.extract::<Vec<u8>>()?;
        Ok(AnyValue::BinaryOwned(value))
    }

    fn get_date(ob: &Bound<'_, PyAny>, _strict: bool) -> PyResult<AnyValue<'static>> {
        const UNIX_EPOCH: NaiveDate = DateTime::UNIX_EPOCH.naive_utc().date();
        let date = ob.extract::<NaiveDate>()?;
        let elapsed = date.signed_duration_since(UNIX_EPOCH);
        Ok(AnyValue::Date(elapsed.num_days() as i32))
    }

    /// The kinds of (non-null) `tzinfo`, with the names of named time zones.
    enum TzKind<'py> {
        /// A `datetime.timezone` (a fixed offset, such as UTC).
        Fixed,
        /// A `pytz` time zone (its `zone`).
        Pytz(Bound<'py, PyAny>),
        /// A `zoneinfo` (or `dateutil` >= 4) time zone (its `key`).
        Named(Bound<'py, PyAny>),
        /// Anything else (including zones loaded from a file, which have no `key`).
        Other,
    }

    #[inline(always)]
    fn tz_kind<'py>(tzinfo: &Bound<'py, PyAny>) -> PyResult<TzKind<'py>> {
        static ZONEINFO_TYPE: PyOnceLock<Py<PyType>> = PyOnceLock::new();
        let py = tzinfo.py();
        // (failed attribute lookups are comparatively expensive, so fixed offsets and `zoneinfo`
        // time zones are identified by type, before looking for `pytz` time zones)
        if tzinfo.get_type().is(PyTzInfo::utc(py)?.get_type()) {
            return Ok(TzKind::Fixed);
        }
        if !tzinfo.is_instance(ZONEINFO_TYPE.import(py, "zoneinfo", "ZoneInfo")?)?
            && let Some(zone) = tzinfo.getattr_opt(intern!(py, "zone"))?
            && !zone.is_none()
        {
            return Ok(TzKind::Pytz(zone));
        }
        let key = tzinfo.getattr_opt(intern!(py, "key"))?;
        Ok(key
            .filter(|key| !key.is_none())
            .map_or(TzKind::Other, TzKind::Named))
    }

    /// The wall time of a `datetime`, ignoring any `tzinfo` (as pyo3's chrono conversions read it).
    fn naive_datetime(dt: &Bound<'_, PyDateTime>) -> PyResult<NaiveDateTime> {
        NaiveDate::from_ymd_opt(dt.get_year(), dt.get_month().into(), dt.get_day().into())
            .and_then(|date| {
                date.and_hms_micro_opt(
                    dt.get_hour().into(),
                    dt.get_minute().into(),
                    dt.get_second().into(),
                    dt.get_microsecond(),
                )
            })
            .ok_or_else(|| PyValueError::new_err("invalid or out-of-range datetime"))
    }

    /// The microseconds since the Unix epoch of an aware `datetime`, as Python computes them:
    /// `ob - EPOCH_UTC` applies `ob.utcoffset()` exactly (including sub-second offsets) and,
    /// unlike `ob.astimezone(UTC)`, cannot overflow at either end of the `datetime` range.
    fn aware_timestamp(ob: &Bound<'_, PyAny>) -> PyResult<i64> {
        static EPOCH_UTC: PyOnceLock<Py<PyDateTime>> = PyOnceLock::new();
        let py = ob.py();
        let epoch = EPOCH_UTC.get_or_try_init(py, || {
            let utc = PyTzInfo::utc(py)?;
            PyDateTime::new(py, 1970, 1, 1, 0, 0, 0, 0, Some(&utc)).map(Bound::unbind)
        })?;
        let delta = ob.sub(epoch.bind(py))?.extract::<TimeDelta>()?;
        // (always representable: a `datetime` is within ~10,000 years of the epoch)
        Ok(delta.num_microseconds().unwrap())
    }

    fn get_datetime(ob: &Bound<'_, PyAny>, _strict: bool) -> PyResult<AnyValue<'static>> {
        let py = ob.py();
        let tzinfo = ob.getattr(intern!(py, "tzinfo"))?;
        let unix_epoch = DateTime::UNIX_EPOCH.naive_utc();

        if tzinfo.is_none() {
            // (pyo3's `NaiveDateTime` conversion would look up `tzinfo` again)
            let delta = naive_datetime(ob.cast::<PyDateTime>()?)? - unix_epoch;
            let timestamp = delta.num_microseconds().unwrap();
            return Ok(AnyValue::Datetime(timestamp, TimeUnit::Microseconds, None));
        }

        let (timestamp, tz) = match tz_kind(&tzinfo)? {
            TzKind::Named(_) => {
                let datetime = ob.extract::<DateTime<Tz>>()?;
                // SAFETY: chrono-tz names are valid time zones.
                let tz = unsafe { TimeZone::from_static(datetime.timezone().name()) };
                let timestamp = if datetime.year() >= 2100 {
                    // chrono-tz does not support dates after 2100
                    // https://github.com/chronotope/chrono-tz/issues/135
                    aware_timestamp(ob)?
                } else {
                    let delta = datetime.to_utc() - DateTime::UNIX_EPOCH;
                    delta.num_microseconds().unwrap()
                };
                (timestamp, tz)
            },
            // (Python applies the offset that the `pytz` zone was localized to)
            TzKind::Pytz(zone) => (aware_timestamp(ob)?, parse_time_zone(&zone)?),
            // (fixed offsets become UTC)
            TzKind::Fixed => (aware_timestamp(ob)?, TimeZone::UTC),
            TzKind::Other => {
                // (keeping any sub-second part of the offset)
                let offset = fixed_utcoffset(&tzinfo)?;
                let local = naive_datetime(ob.cast::<PyDateTime>()?)? - unix_epoch;
                let utc = local - offset.extract::<TimeDelta>()?;
                (utc.num_microseconds().unwrap(), TimeZone::UTC)
            },
        };

        Ok(AnyValue::DatetimeOwned(
            timestamp,
            TimeUnit::Microseconds,
            Some(Arc::new(tz)),
        ))
    }

    fn get_timedelta(ob: &Bound<'_, PyAny>, _strict: bool) -> PyResult<AnyValue<'static>> {
        let timedelta = ob.extract::<TimeDelta>()?;
        if let Some(micros) = timedelta.num_microseconds() {
            Ok(AnyValue::Duration(micros, TimeUnit::Microseconds))
        } else {
            Ok(AnyValue::Duration(
                timedelta.num_milliseconds(),
                TimeUnit::Milliseconds,
            ))
        }
    }

    fn get_numpy_datetime(
        ob: &Bound<'_, PyAny>,
        strict: bool,
        hint: &mut Option<DataType>,
    ) -> PyResult<AnyValue<'static>> {
        get_numpy_temporal(ob, true, strict, hint)
    }

    fn get_numpy_timedelta(
        ob: &Bound<'_, PyAny>,
        strict: bool,
        hint: &mut Option<DataType>,
    ) -> PyResult<AnyValue<'static>> {
        get_numpy_temporal(ob, false, strict, hint)
    }

    /// Converts a NumPy datetime64/timedelta64 scalar using the unit stored in the value;
    /// values that are out of range raise if `strict`, else become null.
    fn get_numpy_temporal(
        ob: &Bound<'_, PyAny>,
        is_datetime: bool,
        strict: bool,
        hint: &mut Option<DataType>,
    ) -> PyResult<AnyValue<'static>> {
        let py = ob.py();
        static DATETIME_DATA: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
        let np_dtype = ob.getattr(intern!(py, "dtype"))?;
        let (unit, count): (String, i64) = DATETIME_DATA
            .import(py, "numpy", "datetime_data")?
            .call1((&np_dtype,))?
            .extract()?;
        let value: i64 = ob
            .call_method1(intern!(py, "astype"), (intern!(py, "int64"),))?
            .extract()?;
        // NaT
        if value == i64::MIN {
            return Ok(AnyValue::Null);
        }

        let (time_unit, factor) = match &*unit {
            "D" if is_datetime => (None, 1),
            "ns" => (Some(TimeUnit::Nanoseconds), 1),
            "us" => (Some(TimeUnit::Microseconds), 1),
            "ms" => (Some(TimeUnit::Milliseconds), 1),
            "s" => (Some(TimeUnit::Milliseconds), 1000),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "cannot convert NumPy value {ob} with unit '{unit}'\n\n\
                    'D' (datetime64 only), 's', 'ms', 'us' and 'ns' units are supported."
                )));
            },
        };
        let ticks = count.checked_mul(factor).and_then(|f| value.checked_mul(f));
        let av = match time_unit {
            None => ticks
                .and_then(|v| i32::try_from(v).ok())
                .map(AnyValue::Date),
            Some(tu) if is_datetime => ticks.map(|v| AnyValue::Datetime(v, tu, None)),
            Some(tu) => ticks.map(|v| AnyValue::Duration(v, tu)),
        };
        // (dates and datetimes must also be within the calendar range, ~±262,000 years)
        let beyond_calendar = match &av {
            Some(AnyValue::Date(days)) => date32_to_date_opt(*days).is_none(),
            Some(AnyValue::Datetime(v, tu, _)) => tu.timestamp_to_datetime_opt(*v).is_none(),
            _ => false,
        };
        let dtype = || match time_unit {
            None => DataType::Date,
            Some(tu) if is_datetime => DataType::Datetime(tu, None),
            Some(tu) => DataType::Duration(tu),
        };
        match av {
            Some(av) if !beyond_calendar => return Ok(av),
            _ if !strict => {
                *hint = Some(dtype());
                return Ok(AnyValue::Null);
            },
            _ => {},
        }
        // (NumPy can't format some values with a unit multiple, eg: `datetime64[10ms]`)
        let value = ob
            .str()
            .map_or_else(|_| value.to_string(), |s| s.to_string());
        if beyond_calendar {
            let err = polars_err!(
                InvalidOperation: "{value} is beyond the supported calendar range (~±262,000 years)"
            );
            return Err(PyPolarsErr::from(err).into());
        }
        // (out-of-range values raise the same error as other temporal conversions)
        let from = np_dtype.getattr(intern!(py, "name"))?;
        Err(PyPolarsErr::from(time_unit_conversion_error(from, &dtype(), value)).into())
    }

    /// A pandas `Timestamp` (as a naive datetime) or `Timedelta`, at its own resolution (except
    /// that seconds become milliseconds); values that are out of range raise if `strict`, else
    /// become null.
    fn get_pandas_temporal(
        ob: &Bound<'_, PyAny>,
        is_datetime: bool,
        strict: bool,
        hint: &mut Option<DataType>,
    ) -> PyResult<AnyValue<'static>> {
        let py = ob.py();
        let temporal = |ticks, tu| match is_datetime {
            true => AnyValue::Datetime(ticks, tu, None),
            false => AnyValue::Duration(ticks, tu),
        };
        // Older pandas versions have no `unit` attribute (always "ns")
        let Some(unit) = ob.getattr_opt(intern!(py, "unit"))? else {
            let ns = ob.getattr(intern!(py, "value"))?.extract::<i64>()?;
            return Ok(temporal(ns, TimeUnit::Nanoseconds));
        };
        let unit = unit.extract::<PyBackedStr>()?;
        let time_unit = match &*unit {
            "ns" => TimeUnit::Nanoseconds,
            "us" => TimeUnit::Microseconds,
            "ms" | "s" => TimeUnit::Milliseconds,
            unit => {
                return Err(PyValueError::new_err(format!(
                    "unsupported time unit for {}: {unit}",
                    ob.get_type().name()?
                )));
            },
        };
        // `value` (always nanoseconds) is much cheaper than `asm8`, but overflows
        // for values outside the nanosecond range
        match ob.getattr(intern!(py, "value")) {
            Ok(ns) => {
                return Ok(temporal(
                    time_unit.from_nsecs(ns.extract::<i64>()?),
                    time_unit,
                ));
            },
            Err(err) if !err.is_instance_of::<PyOverflowError>(py) => return Err(err),
            Err(_) => {},
        }
        // (otherwise, as its NumPy value)
        get_numpy_temporal(&ob.getattr(intern!(py, "asm8"))?, is_datetime, strict, hint)
    }

    /// The polars time zone of a (non-null) `tzinfo`; named (`zoneinfo`/`pytz`/`dateutil`) zones
    /// keep their name, fixed offsets become UTC, and others raise (as in `get_datetime`).
    fn get_time_zone(tzinfo: &Bound<'_, PyAny>) -> PyResult<TimeZone> {
        match tz_kind(tzinfo)? {
            TzKind::Fixed => Ok(TimeZone::UTC),
            TzKind::Pytz(name) | TzKind::Named(name) => parse_time_zone(&name),
            TzKind::Other => fixed_utcoffset(tzinfo).map(|_| TimeZone::UTC),
        }
    }

    /// The offset of a fixed-offset `tzinfo` (other zones raise, as in pyo3's `FixedOffset`
    /// conversion).
    fn fixed_utcoffset<'py>(tzinfo: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = tzinfo.py();
        let offset = tzinfo.call_method1(intern!(py, "utcoffset"), (py.None(),))?;
        if offset.is_none() {
            return Err(PyTypeError::new_err(format!(
                "{tzinfo:?} is not a fixed offset timezone"
            )));
        }
        Ok(offset)
    }

    /// The polars time zone of a (`zoneinfo` or `pytz`) time zone name.
    fn parse_time_zone(name: &Bound<'_, PyAny>) -> PyResult<TimeZone> {
        let tz = name
            .extract::<PyBackedStr>()?
            .parse::<Tz>()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        // SAFETY: chrono-tz names are valid time zones.
        Ok(unsafe { TimeZone::from_static(tz.name()) })
    }

    fn get_pandas_timedelta(
        ob: &Bound<'_, PyAny>,
        strict: bool,
        hint: &mut Option<DataType>,
    ) -> PyResult<AnyValue<'static>> {
        get_pandas_temporal(ob, false, strict, hint)
    }

    fn get_pandas_timestamp(
        ob: &Bound<'_, PyAny>,
        strict: bool,
        hint: &mut Option<DataType>,
    ) -> PyResult<AnyValue<'static>> {
        let av = get_pandas_temporal(ob, true, strict, hint)?;
        let tzinfo = ob.getattr(intern!(ob.py(), "tzinfo"))?;
        if tzinfo.is_none() {
            return Ok(av);
        }
        let tz = get_time_zone(&tzinfo)?;
        if let AnyValue::Datetime(ticks, time_unit, _) = av {
            Ok(AnyValue::DatetimeOwned(
                ticks,
                time_unit,
                Some(Arc::new(tz)),
            ))
        } else {
            if let Some(DataType::Datetime(_, zone)) = hint {
                *zone = Some(tz);
            }
            Ok(av)
        }
    }

    fn get_pandas_nat(_ob: &Bound<'_, PyAny>, _strict: bool) -> PyResult<AnyValue<'static>> {
        Err(PyTypeError::new_err(
            "cannot convert pandas NaT; use None for missing values",
        ))
    }

    fn get_time(ob: &Bound<'_, PyAny>, _strict: bool) -> PyResult<AnyValue<'static>> {
        let time = ob.extract::<NaiveTime>()?;

        Ok(AnyValue::Time(
            (time.num_seconds_from_midnight() as i64) * 1_000_000_000 + time.nanosecond() as i64,
        ))
    }

    fn get_decimal(ob: &Bound<'_, PyAny>, _strict: bool) -> PyResult<AnyValue<'static>> {
        fn abs_decimal_from_digits(
            digits: impl IntoIterator<Item = u8>,
            exp: i32,
        ) -> Option<(i128, usize)> {
            let mut v = 0_i128;
            for d in digits {
                v = v.checked_mul(10)?.checked_add(d as i128)?;
            }
            let scale = if exp > 0 {
                v = 10_i128.checked_pow(exp as u32)?.checked_mul(v)?;
                0
            } else {
                (-exp) as usize
            };
            dec128_fits(v, DEC128_MAX_PREC).then_some((v, scale))
        }

        // Note: Using Vec<u8> is not the most efficient thing here (input is a tuple)
        let (sign, digits, exp): (i8, Vec<u8>, i32) = ob
            .call_method0(intern!(ob.py(), "as_tuple"))
            .unwrap()
            .extract()
            .unwrap();
        let (mut v, scale) = abs_decimal_from_digits(digits, exp).ok_or_else(|| {
            PyErr::from(PyPolarsErr::Other(
                "Decimal is too large to fit in Decimal128".into(),
            ))
        })?;
        if sign > 0 {
            v = -v; // Won't overflow since -i128::MAX > i128::MIN
        }
        Ok(AnyValue::Decimal(v, DEC128_MAX_PREC, scale))
    }

    fn get_list(
        ob: &Bound<'_, PyAny>,
        strict: bool,
        hint: &mut Option<DataType>,
    ) -> PyResult<AnyValue<'static>> {
        fn get_list_with_constructor(
            ob: &Bound<'_, PyAny>,
            strict: bool,
        ) -> PyResult<AnyValue<'static>> {
            // Use the dedicated constructor.
            // This constructor is able to go via dedicated type constructors
            // so it can be much faster.
            let py = ob.py();
            let kwargs = PyDict::new(py);
            kwargs.set_item("strict", strict)?;
            let s = pl_series(py).call(py, (ob,), Some(&kwargs))?;
            get_list_from_series(s.bind(py), strict)
        }

        if ob.is_empty()? {
            Ok(AnyValue::List(Series::new_empty(
                PlSmallStr::EMPTY,
                &DataType::Null,
            )))
        } else if ob.is_instance_of::<PyList>() | ob.is_instance_of::<PyTuple>() {
            let list = ob.cast::<PySequence>()?;

            // Try to find first non-null.
            let length = list.len()?;
            let mut iter = list.try_iter()?;
            let mut avs = Vec::new();
            let mut inner_hint = None;
            let mut convert = |item| {
                let mut hint = None;
                let av = py_object_to_any_value_with_hint(&item, strict, true, None, &mut hint)?;
                merge_temporal_hint(&mut inner_hint, hint);
                Ok::<_, PyErr>(av)
            };
            for item in &mut iter {
                let av = convert(item?)?;
                let is_null = av.is_null();
                avs.push(av);
                if is_null {
                    break;
                }
            }

            // Try to use a faster converter.
            if let Some(av) = avs.last()
                && !av.is_null()
                && av.dtype().is_primitive()
            {
                // Always use strict, we will filter the error if we're not
                // strict and try again using a slower converter with supertype.
                match get_list_with_constructor(ob, true) {
                    Ok(ret) => return Ok(ret),
                    Err(e) => {
                        if strict {
                            return Err(e);
                        }
                    },
                }
            }

            // Push the rest of the anyvalues and use slower converter.
            avs.reserve(length);
            for item in &mut iter {
                avs.push(convert(item?)?);
            }

            let (dtype, _n_dtypes) = any_values_to_supertype_and_n_dtypes(&avs)
                .map_err(|e| PyTypeError::new_err(e.to_string()))?;
            let s = Series::from_any_values_and_dtype(PlSmallStr::EMPTY, &avs, &dtype, strict)
                .map_err(construction_error)?;
            *hint = inner_hint.map(|dtype| DataType::List(Box::new(dtype)));
            Ok(AnyValue::List(s))
        } else {
            // range will take this branch
            get_list_with_constructor(ob, strict)
        }
    }

    fn get_list_from_series(ob: &Bound<'_, PyAny>, _strict: bool) -> PyResult<AnyValue<'static>> {
        let s = super::get_series(ob)?;
        Ok(AnyValue::List(s))
    }

    fn get_mapping(
        ob: &Bound<'_, PyAny>,
        strict: bool,
        hint: &mut Option<DataType>,
    ) -> PyResult<AnyValue<'static>> {
        let mapping = ob.cast::<PyMapping>()?;
        let len = mapping.len()?;
        let mut keys = Vec::with_capacity(len);
        let mut vals = Vec::with_capacity(len);
        let mut field_hints = Schema::default();

        for item in mapping.items()?.try_iter()? {
            let item = item?.cast_into::<PyTuple>()?;
            let (key_py, val_py) = (item.get_item(0)?, item.get_item(1)?);

            let key: Cow<str> = key_py.extract()?;
            let mut field_hint = None;
            let val =
                py_object_to_any_value_with_hint(&val_py, strict, true, None, &mut field_hint)?;
            if let Some(dtype) = field_hint {
                field_hints.with_column(key.as_ref().into(), dtype);
            }

            keys.push(Field::new(key.as_ref().into(), val.dtype()));
            vals.push(val);
        }
        let keys = Schema::from_iter_check_duplicate_fields(keys).map_err(PyPolarsErr::from)?;
        let keys = Arc::new(keys);
        if !field_hints.is_empty() {
            *hint = Some(DataType::Struct(Arc::new(field_hints)));
        }
        Ok(AnyValue::StructOwned(Box::new((vals, keys))))
    }

    fn get_struct(
        ob: &Bound<'_, PyAny>,
        strict: bool,
        hint: &mut Option<DataType>,
    ) -> PyResult<AnyValue<'static>> {
        let dict = ob.cast::<PyDict>().unwrap();
        let len = dict.len();
        let mut keys = Vec::with_capacity(len);
        let mut vals = Vec::with_capacity(len);
        let mut field_hints = Schema::default();
        for (k, v) in dict.into_iter() {
            let key = k.extract::<Cow<str>>()?;
            let mut field_hint = None;
            let val = py_object_to_any_value_with_hint(&v, strict, true, None, &mut field_hint)?;
            if let Some(dtype) = field_hint {
                field_hints.with_column(key.as_ref().into(), dtype);
            }
            let dtype = val.dtype();
            keys.push(Field::new(key.as_ref().into(), dtype));
            vals.push(val)
        }
        let keys = Schema::from_iter_check_duplicate_fields(keys).map_err(PyPolarsErr::from)?;
        let keys = Arc::new(keys);
        if !field_hints.is_empty() {
            *hint = Some(DataType::Struct(Arc::new(field_hints)));
        }
        Ok(AnyValue::StructOwned(Box::new((vals, keys))))
    }

    fn get_namedtuple(
        ob: &Bound<'_, PyAny>,
        strict: bool,
        hint: &mut Option<DataType>,
    ) -> PyResult<AnyValue<'static>> {
        let tuple = ob.cast::<PyTuple>().unwrap();
        let len = tuple.len();
        let fields = ob
            .getattr(intern!(ob.py(), "_fields"))?
            .cast_into::<PyTuple>()?;
        let mut keys = Vec::with_capacity(len);
        let mut vals = Vec::with_capacity(len);
        let mut field_hints = Schema::default();
        for (k, v) in fields.into_iter().zip(tuple.into_iter()) {
            let key = k.extract::<Cow<str>>()?;
            let mut field_hint = None;
            let val = py_object_to_any_value_with_hint(&v, strict, true, None, &mut field_hint)?;
            if let Some(dtype) = field_hint {
                field_hints.with_column(key.as_ref().into(), dtype);
            }
            let dtype = val.dtype();
            keys.push(Field::new(key.as_ref().into(), dtype));
            vals.push(val)
        }
        let keys = Schema::from_iter_check_duplicate_fields(keys).map_err(PyPolarsErr::from)?;
        let keys = Arc::new(keys);
        if !field_hints.is_empty() {
            *hint = Some(DataType::Struct(Arc::new(field_hints)));
        }
        Ok(AnyValue::StructOwned(Box::new((vals, keys))))
    }

    fn get_object(ob: &Bound<'_, PyAny>, _strict: bool) -> PyResult<AnyValue<'static>> {
        #[cfg(feature = "object")]
        {
            // This is slow, but hey don't use objects.
            let v = &ObjectValue {
                inner: ob.clone().unbind(),
            };
            Ok(AnyValue::ObjectOwned(OwnedObject(v.to_boxed())))
        }
        #[cfg(not(feature = "object"))]
        panic!("activate object")
    }

    /// Whether `py_type` is (a subclass of) the pandas type with the given name.
    fn is_pandas_type(py_type: &Bound<'_, PyType>, name: &str) -> PyResult<bool> {
        let py = py_type.py();
        for base in py_type.mro() {
            let base = base.cast_into::<PyType>()?;
            if base.name()?.to_str()? != name {
                continue;
            }
            let module = base
                .getattr(intern!(py, "__module__"))?
                .extract::<PyBackedStr>()?;
            if &*module == "pandas" || module.starts_with("pandas.") {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Determine which conversion function to use for the given object.
    ///
    /// Note: This function is only ran if the object's type is not already in the
    /// lookup table.
    fn get_conversion_function(ob: &Bound<'_, PyAny>, allow_object: bool) -> PyResult<Conversion> {
        let py = ob.py();
        if ob.is_none() {
            Ok(Conversion::Plain(get_null))
        }
        // bool must be checked before int because Python bool is an instance of int.
        else if ob.is_instance_of::<PyBool>() {
            Ok(Conversion::Plain(get_bool))
        } else if ob.is_instance_of::<PyInt>() {
            Ok(Conversion::Plain(get_int))
        } else if ob.is_instance_of::<PyFloat>() {
            Ok(Conversion::Plain(get_float))
        } else if ob.is_instance_of::<PyString>() {
            Ok(Conversion::Plain(get_str))
        } else if ob.is_instance_of::<PyBytes>() {
            Ok(Conversion::Plain(get_bytes))
        } else if ob.is_instance_of::<PyTuple>() {
            // NamedTuple-like object?
            if ob.hasattr(intern!(py, "_fields"))? {
                Ok(Conversion::WithHint(get_namedtuple))
            } else {
                Ok(Conversion::WithHint(get_list))
            }
        } else if ob.is_instance_of::<PyList>() {
            Ok(Conversion::WithHint(get_list))
        } else if ob.is_instance_of::<PyDict>() {
            Ok(Conversion::WithHint(get_struct))
        } else if PyMapping::type_check(ob) {
            Ok(Conversion::WithHint(get_mapping))
        }
        // note: datetime must be checked *before* date
        // (as python datetime is an instance of date)
        else if PyDateTime::type_check(ob) {
            let py_type = ob.get_type();
            if is_pandas_type(&py_type, "Timestamp")? {
                return Ok(Conversion::WithHint(get_pandas_timestamp));
            }
            // (pandas `NaT` is a datetime subclass)
            if is_pandas_type(&py_type, "NaTType")? {
                return Ok(Conversion::Plain(get_pandas_nat));
            }
            Ok(Conversion::Plain(get_datetime))
        } else if PyDate::type_check(ob) {
            Ok(Conversion::Plain(get_date))
        } else if PyTime::type_check(ob) {
            Ok(Conversion::Plain(get_time))
        } else if PyDelta::type_check(ob) {
            if is_pandas_type(&ob.get_type(), "Timedelta")? {
                return Ok(Conversion::WithHint(get_pandas_timedelta));
            }
            Ok(Conversion::Plain(get_timedelta))
        } else if ob.is_instance_of::<PyRange>() {
            Ok(Conversion::WithHint(get_list))
        } else if ob.is_instance(pl_series(py).bind(py))? {
            Ok(Conversion::Plain(get_list_from_series))
        } else {
            static NDARRAY_TYPE: PyOnceLock<Py<PyType>> = PyOnceLock::new();
            if let Ok(ndarray_type) = NDARRAY_TYPE.import(py, "numpy", "ndarray") {
                if ob.is_instance(ndarray_type)? {
                    // will convert via Series -> mmap_numpy_array
                    return Ok(Conversion::WithHint(get_list));
                }
                static BOOL_TYPE: PyOnceLock<Py<PyType>> = PyOnceLock::new();
                if ob.is_instance(BOOL_TYPE.import(py, "numpy", "bool_")?)? {
                    return Ok(Conversion::Plain(get_bool));
                }
                static DATETIME64_TYPE: PyOnceLock<Py<PyType>> = PyOnceLock::new();
                if ob.is_instance(DATETIME64_TYPE.import(py, "numpy", "datetime64")?)? {
                    return Ok(Conversion::WithHint(get_numpy_datetime));
                }
                static TIMEDELTA64_TYPE: PyOnceLock<Py<PyType>> = PyOnceLock::new();
                if ob.is_instance(TIMEDELTA64_TYPE.import(py, "numpy", "timedelta64")?)? {
                    return Ok(Conversion::WithHint(get_numpy_timedelta));
                }
            }
            static DECIMAL_TYPE: PyOnceLock<Py<PyType>> = PyOnceLock::new();
            if ob.is_instance(DECIMAL_TYPE.import(py, "decimal", "Decimal")?)? {
                return Ok(Conversion::Plain(get_decimal));
            }

            // support NumPy scalars
            if ob.extract::<i64>().is_ok() || ob.extract::<u64>().is_ok() {
                return Ok(Conversion::Plain(get_int));
            } else if ob.extract::<f64>().is_ok() {
                return Ok(Conversion::Plain(get_float));
            }

            if allow_object {
                Ok(Conversion::Plain(get_object))
            } else {
                Err(PyValueError::new_err(format!("Cannot convert {ob}")))
            }
        }
    }

    // A dict can be a Struct or a Map, so we decide using the target dtype.
    #[cfg(feature = "dtype-map")]
    if let Some(dtype) = dtype.filter(|dt| dt.contains_map()) {
        if ob.is_none() {
            return Ok(AnyValue::Null);
        }
        match dtype {
            DataType::Map(key_dtype, value_dtype)
                if ob.is_instance_of::<PyDict>() || PyMapping::type_check(ob) =>
            {
                return get_map(ob, strict, key_dtype, value_dtype);
            },
            DataType::List(_) | DataType::Struct(_) | DataType::Extension(_, _) => {
                return get_container_of_map(ob, dtype, strict);
            },
            #[cfg(feature = "dtype-array")]
            DataType::Array(_, _) => return get_container_of_map(ob, dtype, strict),
            // The only way to construct a Map whose key dtype contains a type that is not hashable in Python
            DataType::Map(_, _) if is_map_entries(ob)? => {
                return get_container_of_map(ob, &dtype.map_storage_dtype().unwrap(), strict);
            },
            // A Map target that is neither a mapping nor well-formed entries. Fall through
            // to the untargeted conversion, which reports the mismatch.
            _ => {},
        }
    }

    let py_type = ob.get_type();
    let py_type_address = py_type.as_ptr() as usize;

    let conversion_func = {
        if let Some(cached_func) = LUT.lock().unwrap().get(&py_type_address) {
            *cached_func
        } else {
            let k = TypeObjectKey::new(py_type.clone().unbind());
            assert_eq!(k.address, py_type_address);

            let func = get_conversion_function(ob, allow_object)?;
            LUT.lock().unwrap().insert(k, func);
            func
        }
    };

    match conversion_func {
        Conversion::Plain(convert) => convert(ob, strict),
        Conversion::WithHint(convert) => convert(ob, strict, hint),
    }
}
