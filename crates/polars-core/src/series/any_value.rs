#[cfg(feature = "dtype-struct")]
use std::borrow::Cow;
use std::fmt::Write;

use num_traits::AsPrimitive;
use polars_arrow::bitmap::Bitmap;
use polars_compute::cast::SerPrimitive;

#[cfg(feature = "dtype-categorical")]
use crate::chunked_array::builder::CategoricalChunkedBuilder;
use crate::chunked_array::builder::{AnonymousOwnedListBuilder, get_list_builder};
#[cfg(any(feature = "dtype-datetime", feature = "dtype-duration"))]
use crate::datatypes::time_unit::time_unit_conversion_error;
#[cfg(feature = "dtype-struct")]
use crate::prelude::any_value::arr_to_any_value;
use crate::prelude::*;
use crate::utils::{any_values_to_supertype, match_struct_fields};

/// How values that do not match the target dtype are converted.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Strictness {
    /// They raise.
    Strict,
    /// They convert as with `NonStrict`, but raise where they would become null.
    Checked,
    /// They convert, or become null.
    NonStrict,
}

impl From<bool> for Strictness {
    fn from(strict: bool) -> Self {
        if strict {
            Self::Strict
        } else {
            Self::NonStrict
        }
    }
}

impl<'a, T: AsRef<[AnyValue<'a>]>> NamedFrom<T, [AnyValue<'a>]> for Series {
    /// Construct a new [`Series`] from a collection of [`AnyValue`].
    ///
    /// # Panics
    ///
    /// Panics if the values do not all share the same data type (with the exception
    /// of [`DataType::Null`], which is always allowed).
    ///
    /// [`AnyValue`]: crate::datatypes::AnyValue
    fn new(name: PlSmallStr, values: T) -> Self {
        let values = values.as_ref();
        Series::from_any_values(name, values, true).expect("data types of values should match")
    }
}

impl Series {
    /// Construct a new [`Series`] from a slice of AnyValues.
    ///
    /// The data type of the resulting Series is determined by the `values`
    /// and the `strict` parameter:
    /// - If `strict` is `true`, the data type is equal to the data type of the
    ///   first non-null value. If any other non-null values do not match this
    ///   data type, an error is raised. If the first non-null value is a
    ///   decimal the slice is scanned for the maximum precision and scale possible.
    ///   If it is a struct, fields of all struct values are merged (in first-seen order).
    /// - If `strict` is `false`, the data type is the supertype of the `values`.
    ///   An error is returned if no supertype can be determined.
    ///   **WARNING**: A full pass over the values is required to determine the supertype.
    /// - If no values were passed, the resulting data type is `Null`.
    pub fn from_any_values(
        name: PlSmallStr,
        values: &[AnyValue],
        strict: bool,
    ) -> PolarsResult<Self> {
        fn get_first_non_null_dtype(values: &[AnyValue]) -> DataType {
            let mut all_flat_null = true;
            let first_non_null = values.iter().find(|av| {
                if !av.is_null() {
                    all_flat_null = false
                };
                !av.is_nested_null()
            });
            match first_non_null {
                Some(av) => av.dtype(),
                None => {
                    if all_flat_null {
                        DataType::Null
                    } else {
                        // Second pass to check for the nested null value that
                        // toggled `all_flat_null` to false, e.g. a List(Null).
                        let first_nested_null = values.iter().find(|av| !av.is_null()).unwrap();
                        first_nested_null.dtype()
                    }
                },
            }
        }
        let dtype = if strict {
            match get_first_non_null_dtype(values) {
                #[cfg(feature = "dtype-decimal")]
                DataType::Decimal(mut prec, mut scale) => {
                    for v in values {
                        if let DataType::Decimal(p, s) = v.dtype() {
                            prec = prec.max(p);
                            scale = scale.max(s);
                        }
                    }
                    DataType::Decimal(prec, scale)
                },
                #[cfg(feature = "dtype-struct")]
                DataType::Struct(_) => {
                    return any_values_to_struct(values, None, strict.into())
                        .with_context(|| format!("while constructing Series '{name}'"))
                        .map(|s| s.with_name(name));
                },
                // Use the finest time unit(s), so that mixed-unit values can be
                // represented without loss of precision (top-level datetimes and
                // durations resolve this while building, avoiding a separate pass).
                mut dt if dt.is_nested() && dt.contains_time_unit(|_| true) => {
                    dt.merge_finest_time_units_from(
                        values.iter().filter(|v| !v.is_null()).map(|v| v.dtype()),
                    );
                    dt
                },
                dt => dt,
            }
        } else {
            any_values_to_supertype(values)?
        };

        // (the strict dtype is that of the first non-null value, so finer top-level time units
        // are found while building; the non-strict supertype already has the finest units)
        Self::from_any_values_and_dtype_unnamed(values, &dtype, strict.into(), strict)
            .with_context(|| format!("while constructing Series '{name}'"))
            .map(|s| s.with_name(name))
    }

    /// Construct a new [`Series`] with the given `dtype` from a slice of AnyValues.
    ///
    /// If `strict` is `true`, an error is returned if the values do not match the given
    /// data type. If `strict` is `false`, values that do not match the given data type
    /// are cast. If casting is not possible, the values are set to null instead.
    pub fn from_any_values_and_dtype(
        name: PlSmallStr,
        values: &[AnyValue],
        dtype: &DataType,
        strict: bool,
    ) -> PolarsResult<Self> {
        Self::from_any_values_and_dtype_with(name, values, dtype, strict.into())
    }

    /// Construct a new [`Series`] with the given `dtype` from a slice of AnyValues, converting
    /// them as with `strict = false`, but raising where a non-null value would become null.
    pub(crate) fn from_any_values_and_dtype_checked(
        values: &[AnyValue],
        dtype: &DataType,
    ) -> PolarsResult<Self> {
        Self::from_any_values_and_dtype_unnamed(values, dtype, Strictness::Checked, false)
    }

    fn from_any_values_and_dtype_with(
        name: PlSmallStr,
        values: &[AnyValue],
        dtype: &DataType,
        mode: Strictness,
    ) -> PolarsResult<Self> {
        Self::from_any_values_and_dtype_unnamed(values, dtype, mode, false)
            .with_context(|| format!("while constructing Series '{name}'"))
            .map(|s| s.with_name(name))
    }

    /// If `infer_time_units`, top-level datetimes/durations use the finest time unit found.
    fn from_any_values_and_dtype_unnamed(
        values: &[AnyValue],
        dtype: &DataType,
        mode: Strictness,
        infer_time_units: bool,
    ) -> PolarsResult<Self> {
        if values.is_empty() {
            return Ok(Self::new_empty(PlSmallStr::EMPTY, dtype));
        }
        if mode == Strictness::Checked && !dtype.is_nested() {
            let n_null = values.iter().filter(|av| av.is_null()).count();
            return any_values_to_leaf_checked(values, dtype, n_null);
        }
        let strict = mode != Strictness::NonStrict;

        Ok(match dtype {
            #[cfg(feature = "dtype-i8")]
            DataType::Int8 => any_values_to_integer::<Int8Type>(values, strict)?.into_series(),
            #[cfg(feature = "dtype-i16")]
            DataType::Int16 => any_values_to_integer::<Int16Type>(values, strict)?.into_series(),
            DataType::Int32 => any_values_to_integer::<Int32Type>(values, strict)?.into_series(),
            DataType::Int64 => any_values_to_integer::<Int64Type>(values, strict)?.into_series(),
            #[cfg(feature = "dtype-i128")]
            DataType::Int128 => any_values_to_integer::<Int128Type>(values, strict)?.into_series(),
            #[cfg(feature = "dtype-u8")]
            DataType::UInt8 => any_values_to_integer::<UInt8Type>(values, strict)?.into_series(),
            #[cfg(feature = "dtype-u16")]
            DataType::UInt16 => any_values_to_integer::<UInt16Type>(values, strict)?.into_series(),
            DataType::UInt32 => any_values_to_integer::<UInt32Type>(values, strict)?.into_series(),
            DataType::UInt64 => any_values_to_integer::<UInt64Type>(values, strict)?.into_series(),
            #[cfg(feature = "dtype-u128")]
            DataType::UInt128 => {
                any_values_to_integer::<UInt128Type>(values, strict)?.into_series()
            },
            #[cfg(feature = "dtype-f16")]
            DataType::Float16 => any_values_to_f16(values, strict)?.into_series(),
            DataType::Float32 => any_values_to_f32(values, strict)?.into_series(),
            DataType::Float64 => any_values_to_f64(values, strict)?.into_series(),
            DataType::Boolean => any_values_to_bool(values, strict)?.into_series(),
            DataType::String => any_values_to_string(values, strict)?.into_series(),
            DataType::Binary => any_values_to_binary(values, strict)?.into_series(),
            DataType::BinaryOffset => any_values_to_binary_offset(values, strict)?.into_series(),
            #[cfg(feature = "dtype-date")]
            DataType::Date => any_values_to_date(values, strict)?.into_series(),
            #[cfg(feature = "dtype-time")]
            DataType::Time => any_values_to_time(values, strict)?.into_series(),
            #[cfg(feature = "dtype-datetime")]
            DataType::Datetime(tu, tz) => {
                any_values_to_datetime(values, *tu, tz.clone(), strict, infer_time_units)?
                    .into_series()
            },
            #[cfg(feature = "dtype-duration")]
            DataType::Duration(tu) => {
                any_values_to_duration(values, *tu, strict, infer_time_units)?.into_series()
            },
            #[cfg(feature = "dtype-categorical")]
            dt @ (DataType::Categorical(_, _) | DataType::Enum(_, _)) => {
                any_values_to_categorical(values, dt, strict)?
            },
            #[cfg(feature = "dtype-decimal")]
            DataType::Decimal(precision, scale) => {
                any_values_to_decimal(values, *precision, *scale, strict)?.into_series()
            },
            #[cfg(feature = "dtype-map")]
            DataType::Map(_, _) => {
                let entries_dtype = dtype.map_entries_dtype().unwrap();
                let entries = values
                    .iter()
                    .map(|av| match av {
                        AnyValue::Map(entries) => Ok(AnyValue::List(entries.clone())),
                        // An empty list of entries carries no field information.
                        AnyValue::List(entries) if entries.dtype().is_nested_null() => {
                            Ok(AnyValue::List(entries.clone()))
                        },
                        AnyValue::List(entries) => {
                            ensure_map_entries_dtype(entries.dtype())?;
                            Ok(AnyValue::List(entries.clone()))
                        },
                        av => Ok(av.clone()),
                    })
                    .collect::<PolarsResult<Vec<AnyValue>>>()?;
                let storage = any_values_to_list(&entries, &entries_dtype, strict)?.into_series();
                MapChunked::try_from_storage(dtype.clone(), storage)?.into_series()
            },
            #[cfg(feature = "dtype-extension")]
            DataType::Extension(typ, storage) => {
                Series::from_any_values_and_dtype_unnamed(values, storage, mode, false)?
                    .into_extension(typ.clone())
            },
            DataType::List(inner) => any_values_to_list(values, inner, strict)?.into_series(),
            #[cfg(feature = "dtype-array")]
            DataType::Array(inner, size) => any_values_to_array(values, inner, strict, *size)?
                .into_series()
                .cast(&DataType::Array(inner.clone(), *size))?,
            #[cfg(feature = "dtype-struct")]
            DataType::Struct(fields) => any_values_to_struct(values, Some(fields), mode)?,
            #[cfg(feature = "dtype-union")]
            DataType::Union(fields) => any_values_to_union(values, dtype, fields, mode)?,
            #[cfg(feature = "object")]
            DataType::Object(_) => any_values_to_object(values)?,
            DataType::Null => any_values_to_null(values, strict)?,
            dt => {
                polars_bail!(
                    InvalidOperation:
                    "constructing a Series with data type {dt:?} from AnyValues is not supported"
                )
            },
        })
    }
}

/// Converts non-nested `values` (`n_null` of them null) non-strictly, raising for a non-null
/// value that became null.
fn any_values_to_leaf_checked(
    values: &[AnyValue],
    dtype: &DataType,
    n_null: usize,
) -> PolarsResult<Series> {
    let out =
        Series::from_any_values_and_dtype_unnamed(values, dtype, Strictness::NonStrict, false)?;
    if out.null_count() != n_null {
        let nulled = values
            .iter()
            .zip(out.is_null().iter())
            .find(|(av, is_null)| *is_null == Some(true) && !av.is_null());
        if let Some((av, _)) = nulled {
            return Err(invalid_value_error(dtype, av));
        }
    }
    Ok(out)
}

fn any_values_to_primitive_nonstrict<T: PolarsNumericType>(values: &[AnyValue]) -> ChunkedArray<T> {
    values
        .iter()
        .map(|av| av.extract::<T::Native>())
        .collect_trusted()
}

fn any_values_to_integer<T: PolarsIntegerType>(
    values: &[AnyValue],
    strict: bool,
) -> PolarsResult<ChunkedArray<T>> {
    fn any_values_to_integer_strict<T: PolarsIntegerType>(
        values: &[AnyValue],
    ) -> PolarsResult<ChunkedArray<T>> {
        let mut builder = PrimitiveChunkedBuilder::<T>::new(PlSmallStr::EMPTY, values.len());
        for av in values {
            match &av {
                av if av.is_integer() => {
                    let opt_val = av.extract::<T::Native>();
                    let val = match opt_val {
                        Some(v) => v,
                        None => return Err(invalid_value_error(&T::get_static_dtype(), av)),
                    };
                    builder.append_value(val)
                },
                AnyValue::Null => builder.append_null(),
                av => return Err(invalid_value_error(&T::get_static_dtype(), av)),
            }
        }
        Ok(builder.finish())
    }

    if strict {
        any_values_to_integer_strict::<T>(values)
    } else {
        Ok(any_values_to_primitive_nonstrict::<T>(values))
    }
}

#[cfg(feature = "dtype-f16")]
fn any_values_to_f16(values: &[AnyValue], strict: bool) -> PolarsResult<Float16Chunked> {
    fn any_values_to_f16_strict(values: &[AnyValue]) -> PolarsResult<Float16Chunked> {
        let mut builder =
            PrimitiveChunkedBuilder::<Float16Type>::new(PlSmallStr::EMPTY, values.len());
        for av in values {
            match av {
                AnyValue::Float16(i) => builder.append_value(*i),
                AnyValue::Null => builder.append_null(),
                av => return Err(invalid_value_error(&DataType::Float16, av)),
            }
        }
        Ok(builder.finish())
    }
    if strict {
        any_values_to_f16_strict(values)
    } else {
        Ok(any_values_to_primitive_nonstrict::<Float16Type>(values))
    }
}

fn any_values_to_f32(values: &[AnyValue], strict: bool) -> PolarsResult<Float32Chunked> {
    fn any_values_to_f32_strict(values: &[AnyValue]) -> PolarsResult<Float32Chunked> {
        let mut builder =
            PrimitiveChunkedBuilder::<Float32Type>::new(PlSmallStr::EMPTY, values.len());
        for av in values {
            match av {
                AnyValue::Float32(i) => builder.append_value(*i),
                AnyValue::Float16(i) => builder.append_value(i.as_()),
                AnyValue::Null => builder.append_null(),
                av => return Err(invalid_value_error(&DataType::Float32, av)),
            }
        }
        Ok(builder.finish())
    }
    if strict {
        any_values_to_f32_strict(values)
    } else {
        Ok(any_values_to_primitive_nonstrict::<Float32Type>(values))
    }
}
fn any_values_to_f64(values: &[AnyValue], strict: bool) -> PolarsResult<Float64Chunked> {
    fn any_values_to_f64_strict(values: &[AnyValue]) -> PolarsResult<Float64Chunked> {
        let mut builder =
            PrimitiveChunkedBuilder::<Float64Type>::new(PlSmallStr::EMPTY, values.len());
        for av in values {
            match av {
                AnyValue::Float64(i) => builder.append_value(*i),
                AnyValue::Float32(i) => builder.append_value(*i as f64),
                AnyValue::Float16(i) => builder.append_value(i.as_()),
                AnyValue::Null => builder.append_null(),
                av => return Err(invalid_value_error(&DataType::Float64, av)),
            }
        }
        Ok(builder.finish())
    }
    if strict {
        any_values_to_f64_strict(values)
    } else {
        Ok(any_values_to_primitive_nonstrict::<Float64Type>(values))
    }
}

fn any_values_to_null(values: &[AnyValue], strict: bool) -> PolarsResult<Series> {
    if strict {
        if let Some(av) = values.iter().find(|av| !av.is_null()) {
            return Err(invalid_value_error(&DataType::Null, av));
        }
    }
    Ok(Series::new_null(PlSmallStr::EMPTY, values.len()))
}

fn any_values_to_bool(values: &[AnyValue], strict: bool) -> PolarsResult<BooleanChunked> {
    let mut builder = BooleanChunkedBuilder::new(PlSmallStr::EMPTY, values.len());
    for av in values {
        match av {
            AnyValue::Boolean(b) => builder.append_value(*b),
            AnyValue::Null => builder.append_null(),
            av => {
                if strict {
                    return Err(invalid_value_error(&DataType::Boolean, av));
                }
                match av.cast(&DataType::Boolean) {
                    AnyValue::Boolean(b) => builder.append_value(b),
                    _ => builder.append_null(),
                }
            },
        }
    }
    Ok(builder.finish())
}

fn any_values_to_string(values: &[AnyValue], strict: bool) -> PolarsResult<StringChunked> {
    fn any_values_to_string_strict(values: &[AnyValue]) -> PolarsResult<StringChunked> {
        let mut builder = StringChunkedBuilder::new(PlSmallStr::EMPTY, values.len());
        for av in values {
            match av {
                AnyValue::String(s) => builder.append_value(s),
                AnyValue::StringOwned(s) => builder.append_value(s),
                AnyValue::Null => builder.append_null(),
                av => return Err(invalid_value_error(&DataType::String, av)),
            }
        }
        Ok(builder.finish())
    }
    fn any_values_to_string_nonstrict(values: &[AnyValue]) -> StringChunked {
        fn _write_any_value(av: &AnyValue<'_>, buffer: &mut String) {
            match av {
                AnyValue::String(s) => buffer.push_str(s),
                AnyValue::Float64(f) => {
                    SerPrimitive::write(unsafe { buffer.as_mut_vec() }, *f);
                },
                AnyValue::Float32(f) => {
                    SerPrimitive::write(unsafe { buffer.as_mut_vec() }, *f);
                },
                #[cfg(feature = "dtype-f16")]
                AnyValue::Float16(f) => {
                    SerPrimitive::write(unsafe { buffer.as_mut_vec() }, *f);
                },
                #[cfg(feature = "dtype-struct")]
                AnyValue::StructOwned(payload) => {
                    buffer.push('{');
                    let mut iter = payload.0.iter().peekable();
                    while let Some(child) = iter.next() {
                        _write_any_value(child, buffer);
                        if iter.peek().is_some() {
                            buffer.push(',')
                        }
                    }
                    buffer.push('}');
                },
                #[cfg(feature = "dtype-struct")]
                AnyValue::Struct(_, _, flds) => {
                    let mut vals = Vec::with_capacity(flds.len());
                    av._materialize_struct_av(&mut vals);

                    buffer.push('{');
                    let mut iter = vals.iter().peekable();
                    while let Some(child) = iter.next() {
                        _write_any_value(child, buffer);
                        if iter.peek().is_some() {
                            buffer.push(',')
                        }
                    }
                    buffer.push('}');
                },
                #[cfg(feature = "dtype-array")]
                AnyValue::Array(vals, _) => {
                    buffer.push('[');
                    let mut iter = vals.iter().peekable();
                    while let Some(child) = iter.next() {
                        _write_any_value(&child, buffer);
                        if iter.peek().is_some() {
                            buffer.push(',');
                        }
                    }
                    buffer.push(']');
                },
                AnyValue::List(vals) => {
                    buffer.push('[');
                    let mut iter = vals.iter().peekable();
                    while let Some(child) = iter.next() {
                        _write_any_value(&child, buffer);
                        if iter.peek().is_some() {
                            buffer.push(',');
                        }
                    }
                    buffer.push(']');
                },
                av => {
                    write!(buffer, "{av}").unwrap();
                },
            }
        }

        let mut builder = StringChunkedBuilder::new(PlSmallStr::EMPTY, values.len());
        let mut owned = String::new(); // Amortize allocations.
        for av in values {
            owned.clear();

            match av {
                AnyValue::String(s) => builder.append_value(s),
                AnyValue::StringOwned(s) => builder.append_value(s),
                AnyValue::Null => builder.append_null(),
                AnyValue::Binary(_) | AnyValue::BinaryOwned(_) => builder.append_null(),

                // Explicitly convert and dump floating-point values to strings
                // to preserve as much precision as possible.
                // Using write!(..., "{av}") steps through Display formatting
                // which rounds to an arbitrary precision thus losing information.
                av => {
                    _write_any_value(av, &mut owned);
                    builder.append_value(&owned);
                },
            }
        }
        builder.finish()
    }
    if strict {
        any_values_to_string_strict(values)
    } else {
        Ok(any_values_to_string_nonstrict(values))
    }
}

fn any_values_to_binary(values: &[AnyValue], strict: bool) -> PolarsResult<BinaryChunked> {
    fn any_values_to_binary_strict(values: &[AnyValue]) -> PolarsResult<BinaryChunked> {
        let mut builder = BinaryChunkedBuilder::new(PlSmallStr::EMPTY, values.len());
        for av in values {
            match av {
                AnyValue::Binary(s) => builder.append_value(*s),
                AnyValue::BinaryOwned(s) => builder.append_value(&**s),
                AnyValue::Null => builder.append_null(),
                av => return Err(invalid_value_error(&DataType::Binary, av)),
            }
        }
        Ok(builder.finish())
    }
    fn any_values_to_binary_nonstrict(values: &[AnyValue]) -> BinaryChunked {
        values
            .iter()
            .map(|av| match av {
                AnyValue::Binary(b) => Some(*b),
                AnyValue::BinaryOwned(b) => Some(&**b),
                AnyValue::String(s) => Some(s.as_bytes()),
                AnyValue::StringOwned(s) => Some(s.as_bytes()),
                _ => None,
            })
            .collect_trusted()
    }
    if strict {
        any_values_to_binary_strict(values)
    } else {
        Ok(any_values_to_binary_nonstrict(values))
    }
}

fn any_values_to_binary_offset(
    values: &[AnyValue],
    strict: bool,
) -> PolarsResult<BinaryOffsetChunked> {
    let mut builder = MutableBinaryArray::<i64>::new();
    for av in values {
        match av {
            AnyValue::Binary(s) => builder.push(Some(*s)),
            AnyValue::BinaryOwned(s) => builder.push(Some(&**s)),
            AnyValue::Null => builder.push_null(),
            av => {
                if strict {
                    return Err(invalid_value_error(&DataType::Binary, av));
                } else {
                    builder.push_null();
                };
            },
        }
    }
    Ok(BinaryOffsetChunked::with_chunk(
        Default::default(),
        builder.into(),
    ))
}

#[cfg(feature = "dtype-date")]
fn any_values_to_date(values: &[AnyValue], strict: bool) -> PolarsResult<DateChunked> {
    let mut builder = PrimitiveChunkedBuilder::<Int32Type>::new(PlSmallStr::EMPTY, values.len());
    for av in values {
        match av {
            AnyValue::Date(i) => builder.append_value(*i),
            AnyValue::Null => builder.append_null(),
            av => {
                if strict {
                    return Err(invalid_value_error(&DataType::Date, av));
                }
                match av.cast(&DataType::Date) {
                    AnyValue::Date(i) => builder.append_value(i),
                    _ => builder.append_null(),
                }
            },
        }
    }
    Ok(builder.finish().into_date())
}

#[cfg(feature = "dtype-time")]
fn any_values_to_time(values: &[AnyValue], strict: bool) -> PolarsResult<TimeChunked> {
    let mut builder = PrimitiveChunkedBuilder::<Int64Type>::new(PlSmallStr::EMPTY, values.len());
    for av in values {
        match av {
            AnyValue::Time(i) => builder.append_value(*i),
            AnyValue::Null => builder.append_null(),
            av => {
                if strict {
                    return Err(invalid_value_error(&DataType::Time, av));
                }
                match av.cast(&DataType::Time) {
                    AnyValue::Time(i) => builder.append_value(i),
                    _ => builder.append_null(),
                }
            },
        }
    }
    Ok(builder.finish().into_time())
}

/// If `infer_time_units`, a finer time unit found among the values is used instead.
#[cfg(feature = "dtype-datetime")]
fn any_values_to_datetime(
    values: &[AnyValue],
    time_unit: TimeUnit,
    time_zone: Option<TimeZone>,
    strict: bool,
    infer_time_units: bool,
) -> PolarsResult<DatetimeChunked> {
    let mut builder = PrimitiveChunkedBuilder::<Int64Type>::new(PlSmallStr::EMPTY, values.len());
    let target_dtype = DataType::Datetime(time_unit, time_zone.clone());
    for av in values {
        match av {
            AnyValue::Datetime(i, tu, _) if *tu == time_unit => builder.append_value(*i),
            AnyValue::DatetimeOwned(i, tu, _) if *tu == time_unit => builder.append_value(*i),
            AnyValue::Datetime(i, tu, _) | AnyValue::DatetimeOwned(i, tu, _) => {
                // (restarting is rare, and cheaper than a separate pass to find the finest unit)
                if infer_time_units && *tu < time_unit {
                    return any_values_to_datetime(values, *tu, time_zone, strict, true);
                }
                // Note: support mixed time units, even in 'strict' mode (only overflow is an error)
                match tu.rescale_to(time_unit).datetime_value(*i) {
                    Some(v) => builder.append_value(v),
                    None if strict => {
                        return Err(time_unit_conversion_error(av.dtype(), &target_dtype, av));
                    },
                    None => builder.append_null(),
                }
            },
            AnyValue::Null => builder.append_null(),
            av => {
                if strict {
                    return Err(invalid_value_error(&target_dtype, av));
                }
                match av.cast(&target_dtype) {
                    AnyValue::Datetime(i, _, _) => builder.append_value(i),
                    AnyValue::DatetimeOwned(i, _, _) => builder.append_value(i),
                    _ => builder.append_null(),
                }
            },
        }
    }
    Ok(builder.finish().into_datetime(time_unit, time_zone))
}

/// If `infer_time_units`, a finer time unit found among the values is used instead.
#[cfg(feature = "dtype-duration")]
fn any_values_to_duration(
    values: &[AnyValue],
    time_unit: TimeUnit,
    strict: bool,
    infer_time_units: bool,
) -> PolarsResult<DurationChunked> {
    let mut builder = PrimitiveChunkedBuilder::<Int64Type>::new(PlSmallStr::EMPTY, values.len());
    let target_dtype = DataType::Duration(time_unit);
    for av in values {
        match av {
            AnyValue::Duration(i, tu) if *tu == time_unit => builder.append_value(*i),
            AnyValue::Duration(i, tu) => {
                // (restarting is rare, and cheaper than a separate pass to find the finest unit)
                if infer_time_units && *tu < time_unit {
                    return any_values_to_duration(values, *tu, strict, true);
                }
                // Note: support mixed time units, even in 'strict' mode (only overflow is an error)
                match tu.rescale_to(time_unit).duration_value(*i) {
                    Some(v) => builder.append_value(v),
                    None if strict => {
                        return Err(time_unit_conversion_error(av.dtype(), &target_dtype, av));
                    },
                    None => builder.append_null(),
                }
            },
            AnyValue::Null => builder.append_null(),
            av => {
                if strict {
                    return Err(invalid_value_error(&target_dtype, av));
                }
                match av.cast(&target_dtype) {
                    AnyValue::Duration(i, _) => builder.append_value(i),
                    _ => builder.append_null(),
                }
            },
        }
    }
    Ok(builder.finish().into_duration(time_unit))
}

#[cfg(feature = "dtype-categorical")]
fn any_values_to_categorical(
    values: &[AnyValue],
    dtype: &DataType,
    strict: bool,
) -> PolarsResult<Series> {
    with_match_categorical_physical_type!(dtype.cat_physical().unwrap(), |$C| {
        let mut builder = CategoricalChunkedBuilder::<$C>::new(PlSmallStr::EMPTY, dtype.clone());

        let mut owned = String::new(); // Amortize allocations.
        for av in values {
            let ret = match av {
                AnyValue::String(s) => builder.append_str(s),
                AnyValue::StringOwned(s) => builder.append_str(s),

                &AnyValue::Enum(cat, &ref map) |
                &AnyValue::EnumOwned(cat, ref map) |
                &AnyValue::Categorical(cat, &ref map) |
                &AnyValue::CategoricalOwned(cat, ref map) => builder.append_cat(cat, map),

                AnyValue::Binary(_) | AnyValue::BinaryOwned(_) if !strict => {
                    builder.append_null();
                    Ok(())
                },
                AnyValue::Null => {
                    builder.append_null();
                    Ok(())
                }

                av => {
                    if strict {
                        return Err(invalid_value_error(&DataType::String, av));
                    }

                    owned.clear();
                    write!(owned, "{av}").unwrap();
                    builder.append_str(&owned)
                },
            };

            if let Err(e) = ret {
                if strict {
                    return Err(e);
                } else {
                    builder.append_null();
                }
            }
        }

        let ca = builder.finish();
        Ok(ca.into_series())
    })
}

#[cfg(feature = "dtype-decimal")]
fn any_values_to_decimal(
    values: &[AnyValue],
    precision: usize,
    scale: usize,
    strict: bool,
) -> PolarsResult<DecimalChunked> {
    let target_dtype = DataType::Decimal(precision, scale);

    let mut builder = PrimitiveChunkedBuilder::<Int128Type>::new(PlSmallStr::EMPTY, values.len());
    for av in values {
        match av {
            // Allow equal or less scale. We do want to support different scales even in 'strict' mode.
            AnyValue::Decimal(v, p, s) if *s <= scale => {
                if *p <= precision && *s == scale {
                    builder.append_value(*v)
                } else {
                    match av.strict_cast(&target_dtype) {
                        Some(AnyValue::Decimal(i, _, _)) => builder.append_value(i),
                        _ => builder.append_null(),
                    }
                }
            },
            AnyValue::Null => builder.append_null(),
            av => {
                if strict {
                    return Err(invalid_value_error(&target_dtype, av));
                }
                match av.strict_cast(&target_dtype) {
                    Some(AnyValue::Decimal(i, _, _)) => builder.append_value(i),
                    _ => builder.append_null(),
                }
            },
        };
    }

    // Build the array and do a precision check if needed.
    builder.finish().into_decimal(precision, scale)
}

/// Casts the values of one list to `dtype`, raising if `strict` and a non-null value, at any
/// nesting level, becomes null.
fn cast_list_values(values: &Series, dtype: &DataType, strict: bool) -> PolarsResult<Series> {
    if !strict {
        return values.cast(dtype);
    }
    // A strict cast rejects structs with other fields, which building from values accepts.
    let shape = match_struct_fields(values.dtype(), dtype, true);
    if &shape == values.dtype() {
        values.strict_cast(dtype)
    } else {
        values.cast(&shape)?.strict_cast(dtype)
    }
}

fn any_values_to_list(
    avs: &[AnyValue],
    inner_type: &DataType,
    strict: bool,
) -> PolarsResult<ListChunked> {
    // GB:
    // Lord forgive for the sins I have committed in this function. The amount of strange
    // exceptions that need to happen for this to work are insane and I feel like I am going crazy.
    //
    // This function is essentially a copy of the `<ListChunked as FromIterator>` where it does not
    // sample the datatype from the first element and instead we give it explicitly. This allows
    // this function to properly assign a datatype if `avs` starts with a `null` value. Previously,
    // this was solved by assigning the `dtype` again afterwards, but why? We should not link the
    // implementation of these functions. We still need to assign the dtype of the ListArray and
    // such, anyways.
    //
    // Then, `collect_ca_with_dtype` does not possess the necessary exceptions shown in this
    // function to use that. I have tried adding the exceptions there and it broke other things. I
    // really do feel like this is the simplest solution.

    let mut valid = true;
    let capacity = avs.len();

    let ca = match inner_type {
        // AnyValues with empty lists in python can create
        // Series of an unknown dtype.
        // We use the anonymousbuilder without a dtype
        // the empty arrays is then not added (we add an extra offset instead)
        // the next non-empty series then must have the correct dtype.
        DataType::Null => {
            let mut builder = AnonymousOwnedListBuilder::new(PlSmallStr::EMPTY, capacity, None);
            for av in avs {
                match av {
                    AnyValue::List(b) => builder.append_series(b)?,
                    AnyValue::Null => builder.append_null(),
                    _ => {
                        valid = false;
                        builder.append_null();
                    },
                }
            }
            builder.finish()
        },

        #[cfg(feature = "object")]
        DataType::Object(_) => polars_bail!(nyi = "Nested object types"),

        _ => {
            let mut builder =
                get_list_builder(inner_type, capacity * 5, capacity, PlSmallStr::EMPTY);
            for av in avs {
                match av {
                    AnyValue::List(b) => {
                        // (if strict, values that overflow a time unit raise, at any nesting level)
                        let rescaled;
                        let b = if strict && inner_type.contains_time_unit(|_| true) {
                            rescaled = b.cast_time_units_like(inner_type, true)?;
                            &rescaled
                        } else {
                            b
                        };
                        match cast_list_values(b, inner_type, strict) {
                            Ok(casted) => builder.append_series(&casted)?,
                            Err(_) => {
                                valid = false;
                                for _ in 0..b.len() {
                                    builder.append_null();
                                }
                            },
                        }
                    },
                    AnyValue::Null => builder.append_null(),
                    _ => {
                        valid = false;
                        builder.append_null()
                    },
                }
            }

            builder.finish()
        },
    };

    if strict && !valid {
        polars_bail!(SchemaMismatch: "unexpected value while building Series of type {:?}", DataType::List(Box::new(inner_type.clone())));
    }

    Ok(ca)
}

#[cfg(feature = "dtype-array")]
fn any_values_to_array(
    avs: &[AnyValue],
    inner_type: &DataType,
    strict: bool,
    width: usize,
) -> PolarsResult<ArrayChunked> {
    fn to_arr(s: &Series) -> Option<ArrayRef> {
        if s.chunks().len() > 1 {
            let s = s.rechunk();
            Some(s.chunks()[0].clone())
        } else {
            Some(s.chunks()[0].clone())
        }
    }

    let target_dtype = DataType::Array(Box::new(inner_type.clone()), width);

    if strict
        && avs
            .iter()
            .any(|av| matches!(av, AnyValue::List(b) | AnyValue::Array(b, _) if b.len() != width))
    {
        polars_bail!(ComputeError: "not all elements have the specified width {width}");
    }

    // This is handled downstream. The builder will choose the first non null type.
    let mut valid = true;
    #[allow(unused_mut)]
    let mut out: ArrayChunked = if inner_type == &DataType::Null {
        avs.iter()
            .map(|av| match av {
                AnyValue::List(b) | AnyValue::Array(b, _) if !strict && b.len() != width => None,
                AnyValue::List(b) | AnyValue::Array(b, _) => to_arr(b),
                AnyValue::Null => None,
                _ => {
                    valid = false;
                    None
                },
            })
            .collect_ca_with_dtype(PlSmallStr::EMPTY, target_dtype.clone())
    }
    // Make sure that wrongly inferred AnyValues don't deviate from the datatype.
    else {
        avs.iter()
            .map(|av| match av {
                AnyValue::List(b) | AnyValue::Array(b, _) if !strict && b.len() != width => None,
                AnyValue::List(b) | AnyValue::Array(b, _) => {
                    if b.dtype() == inner_type {
                        to_arr(b)
                    } else {
                        let s = match cast_list_values(b, inner_type, strict) {
                            Ok(out) => out,
                            Err(_) => {
                                valid = false;
                                Series::full_null(b.name().clone(), b.len(), inner_type)
                            },
                        };
                        to_arr(&s)
                    }
                },
                AnyValue::Null => None,
                _ => {
                    valid = false;
                    None
                },
            })
            .collect_ca_with_dtype(PlSmallStr::EMPTY, target_dtype.clone())
    };

    if strict && !valid {
        polars_bail!(SchemaMismatch: "unexpected value while building Series of type {:?}", target_dtype);
    }

    // Ensure the logical type is correct for nested types.
    #[cfg(feature = "dtype-struct")]
    if !matches!(inner_type, DataType::Null) && out.inner_dtype().is_nested() {
        unsafe {
            out.set_dtype(target_dtype);
        };
    }

    Ok(out)
}

/// A Struct's Fields, compared and hashed by name.
#[cfg(feature = "dtype-struct")]
#[derive(Clone, Copy)]
struct FieldsByName<'a>(&'a Schema);

#[cfg(feature = "dtype-struct")]
impl Eq for FieldsByName<'_> {}

#[cfg(feature = "dtype-struct")]
impl PartialEq for FieldsByName<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len() && self.0.iter_names().eq(other.0.iter_names())
    }
}

#[cfg(feature = "dtype-struct")]
impl std::hash::Hash for FieldsByName<'_> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.iter_names().for_each(|name| name.hash(state));
    }
}

/// Resolves the fields of struct values (by name) against those of the struct
/// being built, once per distinct ordered sequence of field names.
#[cfg(feature = "dtype-struct")]
struct StructFieldResolver<'a> {
    target: Option<&'a Schema>,
    fields: PlIndexMap<&'a str, Option<&'a DataType>>,
    ordering_ids: PlHashMap<FieldsByName<'a>, usize>,
    last: (FieldsByName<'a>, usize),
    indexes: Vec<usize>,
    offsets: Vec<usize>,
}

#[cfg(feature = "dtype-struct")]
impl<'a> StructFieldResolver<'a> {
    fn new(target: Option<&'a Schema>) -> Self {
        static NO_FIELDS: std::sync::LazyLock<Schema> = std::sync::LazyLock::new(Schema::default);
        // Values without fields (or that aren't structs) have ordering id 0.
        let no_fields = FieldsByName(&NO_FIELDS);
        let to_entry = |(name, dtype): (&'a PlSmallStr, &'a DataType)| (name.as_str(), Some(dtype));
        Self {
            target,
            fields: target
                .map(|t| t.iter().map(to_entry).collect())
                .unwrap_or_default(),
            ordering_ids: PlHashMap::from_iter([(no_fields, 0)]),
            last: (no_fields, 0),
            indexes: Vec::new(),
            offsets: vec![0],
        }
    }

    /// Returns the ordering id of `av_fields` (potentially merging dtypes).
    #[inline]
    fn resolve(&mut self, av_fields: &'a Schema) -> usize {
        // Values from the same struct array share (already resolved) fields.
        if std::ptr::eq(av_fields, self.last.0.0) {
            return self.last.1;
        }
        let av_fields = FieldsByName(av_fields);
        if self.last.0 != av_fields {
            let next_id = self.ordering_ids.len();
            let id = *self.ordering_ids.entry(av_fields).or_insert_with(|| {
                self.offsets.push(self.indexes.len());
                for (name, dtype) in av_fields.0.iter() {
                    let entry = self.fields.entry(name.as_str());
                    self.indexes.push(entry.index());
                    entry.or_insert(Some(dtype));
                }
                next_id
            });
            self.last = (av_fields, id);
        }
        let id = self.last.1;
        if self.target.is_none() {
            let indexes = &self.indexes[self.offsets[id]..];
            for (fld_dtype, &idx) in av_fields.0.iter_values().zip(indexes) {
                let dtype = &mut self.fields[idx];
                if !fld_dtype.is_null()
                    && let Some(dt) = *dtype
                    && dt != fld_dtype
                {
                    // `Null` data type gives way to the first non-null one
                    *dtype = dt.is_null().then_some(fld_dtype);
                }
            }
        }
        id
    }

    /// Returns the struct's fields, and the position (if any) of each in each ordering.
    fn finish(mut self) -> (Cow<'a, Schema>, Vec<Option<usize>>) {
        let fields = match self.target {
            Some(fields) => Cow::Borrowed(fields),
            None => {
                let to_field = |(name, dtype): (&str, Option<&DataType>)| {
                    Field::new(name.into(), dtype.cloned().unwrap_or(DataType::Null))
                };
                Cow::Owned(self.fields.into_iter().map(to_field).collect())
            },
        };
        let n_fields = fields.len();
        self.offsets.push(self.indexes.len());
        let mut positions = vec![None; (self.offsets.len() - 1) * n_fields];
        for (id, range) in self.offsets.windows(2).enumerate() {
            for (j, &idx) in self.indexes[range[0]..range[1]].iter().enumerate() {
                // With a `target`, `fields` also has the values' other fields (after its own).
                if idx < n_fields {
                    positions[id * n_fields + idx].get_or_insert(j);
                }
            }
        }
        (fields, positions)
    }
}

/// Builds a struct Series from `values` with the given `fields` or, if `None`,
/// with the fields of all struct `values` (see [`StructFieldResolver`]).
#[cfg(feature = "dtype-struct")]
fn any_values_to_struct(
    values: &[AnyValue],
    fields: Option<&Schema>,
    mode: Strictness,
) -> PolarsResult<Series> {
    let strict = mode != Strictness::NonStrict;
    let mut field_resolver = StructFieldResolver::new(fields);
    let av_field_order_ids: Vec<usize> = values
        .iter()
        .map(|av| match av {
            AnyValue::StructOwned(payload) => field_resolver.resolve(&payload.1),
            AnyValue::Struct(_, _, av_fields) => field_resolver.resolve(av_fields),
            _ => 0,
        })
        .collect();
    let target_schema = fields;
    let (fields, field_positions) = field_resolver.finish();

    if strict && let Some(target) = target_schema {
        for av in values {
            let av_fields: Option<&Schema> = match av {
                AnyValue::StructOwned(payload) => Some(&payload.1),
                AnyValue::Struct(_, _, av_fields) => Some(av_fields),
                _ => None,
            };
            if let Some(av_fields) = av_fields
                && let Some((extra_name, _)) = av_fields
                    .iter()
                    .find(|(name, _)| target.get(name.as_str()).is_none())
            {
                return Err(polars_err!(
                    SchemaMismatch:
                    "unexpected struct field `{}` for target schema {:?}",
                    extra_name,
                    target
                ));
            }
        }
    }
    // Values other than structs here (or lists/arrays of their fields)
    // are null (or invalid if `strict`).
    let n_fields = fields.len();
    let is_valid = |av: &AnyValue| match av {
        AnyValue::StructOwned(_) | AnyValue::Struct(..) => true,
        AnyValue::List(s) => s.len() == n_fields,
        #[cfg(feature = "dtype-array")]
        AnyValue::Array(s, _) => s.len() == n_fields,
        _ => false,
    };
    if strict && let Some(av) = values.iter().find(|av| !av.is_null() && !is_valid(av)) {
        let dtype = DataType::Struct(fields.into_owned().into());
        return Err(invalid_value_error(&dtype, av));
    }

    // Empty struct fast path (no fields, but outer validity still required).
    if n_fields == 0 {
        let mut out = StructChunked::from_series(PlSmallStr::EMPTY, values.len(), [].iter())?;
        out.set_outer_validity(Bitmap::opt_from_iter(values.iter().map(is_valid)));
        return Ok(out.into_series());
    }

    // The physical series fields of the struct.
    let mut series_fields = Vec::with_capacity(n_fields);
    let mut field_avs = Vec::with_capacity(values.len());
    for (i, field) in fields.iter_field_refs().enumerate() {
        field_avs.clear();
        let mut n_null = 0;

        for (av, &field_order_id) in values.iter().zip(&av_field_order_ids) {
            let position = field_positions[field_order_id * n_fields + i];
            let field_av = match av {
                AnyValue::StructOwned(payload) => {
                    let av_values = &payload.0;
                    position.map_or(AnyValue::Null, |j| av_values[j].as_borrowed())
                },
                AnyValue::Struct(idx, arr, av_fields) => position.map_or(AnyValue::Null, |j| {
                    // SAFETY: `idx` and `j` are in bounds; `av_fields[j]` describes this child.
                    let dtype = av_fields.field_at(j).unwrap().dtype;
                    unsafe { arr_to_any_value(&*arr.values()[j], *idx, dtype) }
                }),
                AnyValue::List(s) if s.len() == n_fields => unsafe { s.get_unchecked(i) },
                #[cfg(feature = "dtype-array")]
                AnyValue::Array(s, _) if s.len() == n_fields => unsafe { s.get_unchecked(i) },
                _ => AnyValue::Null,
            };
            n_null += field_av.is_null() as usize;
            field_avs.push(field_av);
        }
        // If the inferred dtype is null, we let auto inference work.
        let s = if matches!(field.dtype, DataType::Null) {
            Series::from_any_values(field.name().clone(), &field_avs, mode == Strictness::Strict)?
        } else if mode == Strictness::Checked && !field.dtype.is_nested() {
            any_values_to_leaf_checked(&field_avs, field.dtype, n_null)
                .with_context(|| format!("while constructing Series '{}'", field.name()))?
                .with_name(field.name().clone())
        } else {
            Series::from_any_values_and_dtype_with(
                field.name().clone(),
                &field_avs,
                field.dtype,
                mode,
            )?
        };
        series_fields.push(s)
    }

    let mut out =
        StructChunked::from_series(PlSmallStr::EMPTY, values.len(), series_fields.iter())?;
    let validity = Bitmap::opt_from_iter(values.iter().map(is_valid));
    if validity.is_some() {
        out.set_outer_validity(validity);
    }
    Ok(out.into_series())
}

#[cfg(feature = "object")]
fn any_values_to_object(values: &[AnyValue]) -> PolarsResult<Series> {
    use crate::chunked_array::object::registry;
    let converter = registry::get_object_converter();
    let mut builder = registry::get_object_builder(PlSmallStr::EMPTY, values.len());
    for av in values {
        match av {
            AnyValue::Object(val) => builder.append_value(val.as_any()),
            AnyValue::Null => builder.append_null(),
            _ => {
                // This is needed because in Python users can send mixed types.
                // This only works if you set a global converter.
                let any = converter(av.as_borrowed());
                builder.append_value(&*any)
            },
        }
    }

    Ok(builder.to_series())
}

#[cfg(feature = "dtype-union")]
fn any_values_to_union(
    values: &[AnyValue],
    dtype: &DataType,
    fields: &UnionFields,
    mode: Strictness,
) -> PolarsResult<Series> {
    use polars_arrow::array::LargeUnionArray;

    let strict = mode != Strictness::NonStrict;

    let mut types = Vec::with_capacity(values.len());
    let mut offsets = Vec::with_capacity(values.len());
    let mut child_values: Vec<Vec<AnyValue>> = vec![Vec::new(); fields.len()];
    for av in values {
        let av_fields = match av {
            AnyValue::Union(_, _, f) => Some(*f),
            AnyValue::UnionOwned(payload) => Some(&payload.2),
            _ => None,
        };
        let same_variants = av_fields.is_some_and(|f| f.iter_names().eq(fields.iter_names()));
        let (tag, value) = match av.union_parts() {
            Some((tag, value)) if same_variants => (tag, value.clone()),
            _ if av.is_null() => (0, AnyValue::Null),
            Some(_) if strict => return Err(invalid_value_error(dtype, av)),
            Some(_) => (0, AnyValue::Null),
            None => match union_variant_of_kind(fields, &av.dtype()) {
                Some(tag) => (tag, av.clone()),
                None if strict => return Err(no_variant_of_kind_error(dtype, fields, av)),
                None => (0, AnyValue::Null),
            },
        };
        types.push(tag as i8);
        offsets.push(child_values[tag].len() as i64);
        child_values[tag].push(value);
    }

    let children = child_values
        .iter()
        .zip(fields.iter())
        .map(|(values, field)| {
            // Python values arrive in their own dtype (a `float` as `Float64`), so they convert
            // as in a Series of the variant's dtype, but strictly no value may become null.
            let mode = if strict {
                Strictness::Checked
            } else {
                Strictness::NonStrict
            };
            let s = Series::from_any_values_and_dtype_unnamed(values, field.dtype(), mode, false)
                .with_context(|| {
                format!("while building variant `{}` of `{dtype}`", field.name())
            })?;
            Ok(s.to_physical_repr().rechunk().chunks()[0].clone())
        })
        .collect::<PolarsResult<Vec<_>>>()?;

    // A slot is valid iff its child value is: that covers nulls and failed non-strict casts.
    let validity = Bitmap::opt_from_iter(
        types
            .iter()
            .zip(&offsets)
            .map(|(&t, &o)| children[t as usize].is_valid(o as usize)),
    );

    let arr = LargeUnionArray::try_new(
        dtype.to_physical_arrow(CompatLevel::newest()),
        types.into(),
        offsets.into(),
        children,
        validity,
    )?;
    // SAFETY: the chunk has the physical arrow dtype of `dtype`.
    Ok(unsafe {
        Series::from_chunks_and_dtype_unchecked(PlSmallStr::EMPTY, vec![arr.boxed()], dtype)
    })
}

/// The variant of `fields` that takes a value of dtype `value` given without a variant: the only
/// one of the value's kind, so that integers go to the integer variant and strings to the
/// string-like one.
#[cfg(feature = "dtype-union")]
pub fn union_variant_of_kind(fields: &UnionFields, value: &DataType) -> Option<usize> {
    let mut matches = variants_of_kind(fields, value);
    match (matches.next(), matches.next()) {
        (Some(tag), None) => Some(tag),
        _ => None,
    }
}

#[cfg(feature = "dtype-union")]
fn variants_of_kind<'a>(
    fields: &'a UnionFields,
    value: &'a DataType,
) -> impl Iterator<Item = usize> + 'a {
    fields
        .iter()
        .enumerate()
        .filter(move |(_, f)| takes_kind_of(f.dtype(), value))
        .map(|(tag, _)| tag)
}

#[cfg(feature = "dtype-union")]
fn no_variant_of_kind_error(dtype: &DataType, fields: &UnionFields, av: &AnyValue) -> PolarsError {
    let value = av.dtype();
    let names = variants_of_kind(fields, &value)
        .map(|tag| format!("`{}`", fields.variant(tag).name()))
        .collect::<Vec<_>>();
    let which = if names.is_empty() {
        "none of its variants".to_string()
    } else {
        format!("more than one of its variants ({})", names.join(", "))
    };
    polars_err!(
        SchemaMismatch:
        "cannot tell which variant of `{dtype}` the value {av} of type `{value}` belongs \
        to: {which} take values of that kind; use `union_value` to pick one"
    )
}

/// Whether a variant of dtype `variant` takes values of dtype `value`; a nested union takes them
/// if exactly one of its variants does.
#[cfg(feature = "dtype-union")]
fn takes_kind_of(variant: &DataType, value: &DataType) -> bool {
    use DataType as D;
    match (variant, value) {
        (D::Union(fields), v) if !matches!(v, D::Union(_)) => {
            union_variant_of_kind(fields, v).is_some()
        },
        (_, v) if v.is_integer() => variant.is_integer(),
        (_, v) if v.is_float() => variant.is_float(),
        (_, D::String) => variant.is_string() || variant.is_categorical() || variant.is_enum(),
        (_, D::List(_)) => variant.is_list() || variant.is_array(),
        // Both are written as a dict in Python.
        #[cfg(any(feature = "dtype-struct", feature = "dtype-map"))]
        (_, v) if is_dict_like(v) => is_dict_like(variant),
        (_, v) => std::mem::discriminant(v) == std::mem::discriminant(variant),
    }
}

#[cfg(all(
    feature = "dtype-union",
    any(feature = "dtype-struct", feature = "dtype-map")
))]
fn is_dict_like(dtype: &DataType) -> bool {
    match dtype {
        #[cfg(feature = "dtype-struct")]
        DataType::Struct(_) => true,
        #[cfg(feature = "dtype-map")]
        DataType::Map(..) => true,
        _ => false,
    }
}

fn invalid_value_error(dtype: &DataType, value: &AnyValue) -> PolarsError {
    polars_err!(
        SchemaMismatch:
        "unexpected value while building Series of type {:?}; found value of type {:?}: {}",
        dtype,
        value.dtype(),
        value
    )
}
