use std::cmp::Ordering;

use chrono::Duration as ChronoDuration;
use polars_arrow::array::{PrimitiveArray, Splitable};
use polars_arrow::bitmap::Bitmap;
use polars_arrow::compute::utils::combine_validities_and;
use polars_arrow::temporal_conversions::{NANOSECONDS, NANOSECONDS_IN_DAY};
use polars_compute::min_max::MinMaxKernel;
use polars_utils::broadcast::broadcast_len;

use crate::chunked_array::ops::arity::{broadcast_binary_elementwise, unary_elementwise};
use crate::fmt::{fmt_duration_string, iso_duration_string};
use crate::prelude::DataType::Duration;
use crate::prelude::*;

impl DurationChunked {
    pub fn time_unit(&self) -> TimeUnit {
        match &self.dtype {
            DataType::Duration(tu) => *tu,
            _ => unreachable!(),
        }
    }

    /// Change the underlying [`TimeUnit`]. And update the data accordingly
    /// (values that overflow the new time unit become null).
    #[must_use]
    pub fn cast_time_unit(&self, tu: TimeUnit) -> Self {
        let current_unit = self.time_unit();
        let mut out = self.clone();
        out.set_time_unit(tu);

        match current_unit.rescale_to(tu) {
            TimeUnitRescale::Unchanged => {},
            TimeUnitRescale::Multiply(k) => out.phys = (&self.phys).checked_mul_scalar(k),
            TimeUnitRescale::Divide(k) => out.phys = (&self.phys).wrapping_trunc_div_scalar(k),
        }
        out
    }

    /// Change the underlying [`TimeUnit`]. This does not modify the data.
    pub fn set_time_unit(&mut self, tu: TimeUnit) {
        self.dtype = Duration(tu);
    }

    /// Convert from [`Duration`] to String; note that `strftime` format
    /// strings are not supported, only the specifiers 'iso' and 'polars'.
    pub fn to_string(&self, format: &str) -> PolarsResult<StringChunked> {
        match format {
            "iso" | "iso:strict" => Ok(self.phys.apply_into_string_amortized(|v, buf| {
                iso_duration_string(buf, v, self.time_unit())
            })),
            "polars" => Ok(self.phys.apply_into_string_amortized(|v, buf| {
                fmt_duration_string(buf, v, self.time_unit()).expect("failed to format duration")
            })),
            _ => {
                polars_bail!(
                    InvalidOperation: "format {:?} not supported for Duration type (expected one of 'iso' or 'polars')",
                    format
                )
            },
        }
    }

    /// Construct a new [`DurationChunked`] from an iterator over [`ChronoDuration`].
    pub fn from_duration<I: IntoIterator<Item = ChronoDuration>>(
        name: PlSmallStr,
        v: I,
        tu: TimeUnit,
    ) -> Self {
        let func = match tu {
            TimeUnit::Nanoseconds => |v: ChronoDuration| v.num_nanoseconds().unwrap(),
            TimeUnit::Microseconds => |v: ChronoDuration| v.num_microseconds().unwrap(),
            TimeUnit::Milliseconds => |v: ChronoDuration| v.num_milliseconds(),
        };
        let vals = v.into_iter().map(func).collect::<Vec<_>>();
        Int64Chunked::from_vec(name, vals).into_duration(tu)
    }

    /// Construct a new [`DurationChunked`] from an iterator over optional [`ChronoDuration`].
    pub fn from_duration_options<I: IntoIterator<Item = Option<ChronoDuration>>>(
        name: PlSmallStr,
        v: I,
        tu: TimeUnit,
    ) -> Self {
        let func = match tu {
            TimeUnit::Nanoseconds => |v: ChronoDuration| v.num_nanoseconds().unwrap(),
            TimeUnit::Microseconds => |v: ChronoDuration| v.num_microseconds().unwrap(),
            TimeUnit::Milliseconds => |v: ChronoDuration| v.num_milliseconds(),
        };
        let vals = v.into_iter().map(|opt| opt.map(func));
        Int64Chunked::from_iter_options(name, vals).into_duration(tu)
    }
}

/// Nanoseconds in each (weeks, days, hours, minutes, seconds, milliseconds,
/// microseconds, nanoseconds) component of [`impl_duration`].
const COMPONENT_NS: [i64; 8] = [
    7 * NANOSECONDS_IN_DAY,
    NANOSECONDS_IN_DAY,
    3_600 * NANOSECONDS,
    60 * NANOSECONDS,
    NANOSECONDS,
    TimeUnit::Milliseconds.nanoseconds(),
    TimeUnit::Microseconds.nanoseconds(),
    1,
];

/// The duration in `time_unit` of the (weeks, days, hours, minutes, seconds, milliseconds,
/// microseconds, nanoseconds) inputs: the exact integer sum plus the float sum (summed in float
/// precision), truncated once; null where the total does not fit. Integer inputs must fit Int64
/// (the type coercion and the literal fold both cast them to it).
pub fn impl_duration(s: &[Column], time_unit: TimeUnit) -> PolarsResult<Column> {
    polars_ensure!(
        s.len() == 8 && s.iter().all(|c| c.dtype().is_integer() || c.dtype().is_float()),
        InvalidOperation: "duration expects 8 integer or float inputs"
    );
    let name = s[0].name().clone();
    let dtype = Duration(time_unit);
    let unit_ns = time_unit.nanoseconds();
    // (an empty input only broadcasts against scalars)
    let len = broadcast_len(s.iter())?;
    if len == 0 {
        return Ok(Column::new_empty(name, &dtype));
    }

    // (a null scalar makes every result null)
    let is_scalar = |c: &Column| c.len() == 1 || matches!(c, Column::Scalar(_));
    if s.iter().any(|c| is_scalar(c) && c.has_nulls()) {
        return Ok(Column::full_null(name, len, &dtype));
    }

    // The inputs other than zero scalars, with their units
    let is_zero = |c: &Column| is_scalar(c) && c.get(0).is_ok_and(|v| v.extract() == Some(0.0));
    let (ints, floats): (Vec<_>, Vec<_>) = s
        .iter()
        .zip(COMPONENT_NS)
        .filter(|(c, _)| !is_zero(c))
        .partition(|(c, _)| c.dtype().is_integer());

    // Floats are rescaled to `time_unit` (dividing exactly, unlike `Column / f64`) and summed
    let mut float_sum = None;
    for (c, component_ns) in floats {
        let c = c.cast(&DataType::Float64)?;
        let c = c.as_materialized_series_maintain_scalar().f64()?.clone();
        let term = match component_ns.cmp(&unit_ns) {
            Ordering::Equal => c,
            Ordering::Greater => &c * (component_ns / unit_ns) as f64,
            Ordering::Less => {
                let divisor = (unit_ns / component_ns) as f64;
                c.apply_values(|v| v / divisor)
            },
        };
        float_sum = Some(match float_sum {
            Some(sum) => &sum + &term,
            None => term,
        });
    }

    // Integers are summed exactly, then truncated to `time_unit` together with the floats.
    let total = match (ints.as_slice(), float_sum) {
        ([], Some(sum)) => sum.into_column(),
        ([], None) => Column::new_scalar(name.clone(), 0i64.into(), len),
        (ints, float_sum) => {
            let int_len = if ints.iter().all(|(c, _)| is_scalar(c)) {
                1
            } else {
                len
            };
            integer_sum(ints, unit_ns, int_len, float_sum.as_ref())?
        },
    };
    let mut duration = total.cast(&dtype)?;
    duration.broadcast_in_place_to(len)?;
    Ok(duration.with_name(name))
}

/// The exact sum of the integer `terms` in the finest unit that they need (so that rescaling
/// them only multiplies), plus `floats`, truncated once to `time_unit`; null where the final
/// duration does not fit.
fn integer_sum(
    terms: &[(&Column, i64)],
    unit_ns: i64,
    len: usize,
    floats: Option<&Float64Chunked>,
) -> PolarsResult<Column> {
    // Sum scalar integers once, then broadcast over the float column if present.
    if len == 1 {
        let mut total_ns = 0i128;
        for &(c, component_ns) in terms {
            let c = c.strict_cast(&DataType::Int64)?;
            total_ns += c.get(0)?.extract::<i64>().unwrap() as i128 * component_ns as i128;
        }
        let q = total_ns / unit_ns as i128;
        let r = (total_ns % unit_ns as i128) as i64;
        let Some(f) = floats else {
            let scalar = Scalar::new(DataType::Int64, i64::try_from(q).ok().into());
            return Ok(scalar.into_column(PlSmallStr::EMPTY));
        };
        let out: Int64Chunked = unary_elementwise(f, |value| add_float(q, r, unit_ns, value?));
        return Ok(out.into_column());
    }

    let finest_ns = terms
        .iter()
        .map(|(_, component_ns)| *component_ns)
        .fold(unit_ns, Ord::min);
    let k = unit_ns / finest_ns;
    // (a lone unscaled input needs no arithmetic)
    if let &[(c, component_ns)] = terms
        && component_ns == finest_ns
    {
        return finish_integer_sum(c.strict_cast(&DataType::Int64)?, k, floats);
    }

    let cast_terms: Vec<_> = terms
        .iter()
        .map(|&(c, component_ns)| {
            let c = c.strict_cast(&DataType::Int64)?;
            Ok((
                c.as_materialized_series_maintain_scalar().i64()?.clone(),
                component_ns / finest_ns,
            ))
        })
        .collect::<PolarsResult<_>>()?;
    // Sum chunk by chunk (so only chunks with an overflowing row take the slower i128 path), split
    // at every input's chunk boundaries, so that slicing the inputs to them never copies
    let mut bounds: Vec<usize> = cast_terms
        .iter()
        .map(|(c, _)| (c.len(), c.chunk_lengths()))
        .chain(floats.map(|f| (f.len(), f.chunk_lengths())))
        .filter(|(n, _)| *n == len)
        .flat_map(|(_, lengths)| {
            lengths.scan(0, |end, n| {
                *end += n;
                Some(*end)
            })
        })
        .chain([0])
        .collect();
    bounds.sort_unstable();
    bounds.dedup();
    let lengths: Vec<_> = bounds.windows(2).map(|w| w[1] - w[0]).collect();
    let mut term_chunks: Vec<_> = cast_terms
        .iter()
        .map(|(c, m)| (split_chunks(c, &lengths).into_iter(), *m))
        .collect();
    let mut float_chunks = floats.map(|f| split_chunks(f, &lengths).into_iter());
    let mut out: Option<Column> = None;
    for &chunk_len in &lengths {
        let arrays: Vec<_> = term_chunks
            .iter_mut()
            .map(|(chunks, m)| (chunks.next().unwrap(), *m))
            .collect();
        let floats = float_chunks
            .as_mut()
            .map(|chunks| Float64Chunked::with_chunk(PlSmallStr::EMPTY, chunks.next().unwrap()));
        let part = integer_sum_chunk(&arrays, chunk_len, k, floats.as_ref())?;
        match &mut out {
            Some(out) => {
                out.append_owned(part)?;
            },
            None => out = Some(part),
        }
    }
    Ok(out.unwrap())
}

/// The arrays of `ca` split into the chunk `lengths` (which split at each of its own chunk
/// boundaries, so nothing is copied); a single value is repeated, to be broadcast.
fn split_chunks<T: PolarsNumericType>(
    ca: &ChunkedArray<T>,
    lengths: &[usize],
) -> Vec<PrimitiveArray<T::Native>> {
    if ca.len() == 1 {
        return vec![ca.rechunk().downcast_as_array().clone(); lengths.len()];
    }
    let mut chunks = ca.downcast_iter().cloned();
    let mut rest = chunks.next().unwrap();
    lengths
        .iter()
        .map(|&n| {
            while rest.is_empty() {
                rest = chunks.next().unwrap();
            }
            let (chunk, tail) = rest.split_at(n);
            rest = tail;
            chunk
        })
        .collect()
}

/// Sum a contiguous span of integer input arrays in i64 (in the finest unit), redoing the whole
/// span row by row in i128 if the sum of a non-null row might not fit i64.
fn integer_sum_chunk(
    arrays: &[(PrimitiveArray<i64>, i64)],
    len: usize,
    k: i64,
    floats: Option<&Float64Chunked>,
) -> PolarsResult<Column> {
    // Sum in i64, flagging overflow (in any slot, including null ones); bounds-check the
    // multiplications, as `overflowing_mul` does not vectorise
    let mut validity = None;
    let mut sum = None;
    let mut overflow = false;
    for (arr, m) in arrays {
        if arr.len() == len {
            validity = combine_validities_and(validity.as_ref(), arr.validity());
        }

        // (NEON and AVX2 have no 64-bit vector multiply, so unscaled terms skip it)
        let (m, max, min) = (*m, i64::MAX / m, i64::MIN / m);
        overflow |= if m == 1 {
            accumulate(&mut sum, arr.values(), len, |v| (v, false))
        } else {
            accumulate(&mut sum, arr.values(), len, move |v| {
                (v.wrapping_mul(m), (v > max) | (v < min))
            })
        };
    }
    if overflow {
        // (the wrapped sum is still exact if the non-null values cannot overflow, e.g. if only
        // masked null slots did)
        let (lo, hi) = arrays.iter().fold((0, 0), |(lo, hi), (arr, m)| {
            let (min, max) = arr.min_max_ignore_nan_kernel().unwrap_or((0, 0));
            (lo + min as i128 * *m as i128, hi + max as i128 * *m as i128)
        });
        if lo < i64::MIN as i128 || hi > i64::MAX as i128 {
            // Most rows fit i64 even when a few wide rows require i128.
            let divide = |v: i128| match i64::try_from(v) {
                Ok(v) => ((v / k) as i128, v % k),
                Err(_) => (v / k as i128, (v % k as i128) as i64),
            };
            // (k == 1 gets its own copy, as skipping the division saves 5-20%)
            return Ok(if k == 1 {
                exact_integer_sum(arrays, validity, len, k, floats, |v| (v, 0))
            } else {
                exact_integer_sum(arrays, validity, len, k, floats, divide)
            });
        }
    }
    let sum = Int64Chunked::from_vec_validity(PlSmallStr::EMPTY, sum.unwrap(), validity);
    finish_integer_sum(sum.into_column(), k, floats)
}

fn finish_integer_sum(
    sum: Column,
    k: i64,
    floats: Option<&Float64Chunked>,
) -> PolarsResult<Column> {
    let Some(floats) = floats else {
        return Ok(if k == 1 {
            sum
        } else {
            sum.wrapping_trunc_div_scalar(k)
        });
    };
    let sum = sum.as_materialized_series_maintain_scalar();
    let out: Int64Chunked = if k == 1 {
        broadcast_binary_elementwise(sum.i64()?, floats, |v, f| add_float(v? as i128, 0, 1, f?))
    } else {
        broadcast_binary_elementwise(sum.i64()?, floats, |v, f| {
            let v = v?;
            add_float((v / k) as i128, v % k, k, f?)
        })
    };
    Ok(out.into_column())
}

/// [`integer_sum`] when it overflows i64: summed row by row in i128 (which cannot overflow,
/// as there are at most eight terms, each below 2^113).
#[cold]
fn exact_integer_sum(
    arrays: &[(PrimitiveArray<i64>, i64)],
    validity: Option<Bitmap>,
    len: usize,
    k: i64,
    floats: Option<&Float64Chunked>,
    divide: impl Fn(i128) -> (i128, i64),
) -> Column {
    let sum = |i: usize| -> i128 {
        let value = |arr: &PrimitiveArray<i64>| arr.value(i.min(arr.len() - 1)) as i128;
        arrays.iter().map(|(arr, m)| value(arr) * *m as i128).sum()
    };
    let floats = floats.map(|f| f.downcast_as_array());
    let is_valid = |i: usize| validity.as_ref().is_none_or(|valid| valid.get_bit(i));
    let out: Int64Chunked = (0..len)
        .map(|i| {
            if !is_valid(i) {
                return None;
            }
            let (q, r) = divide(sum(i));
            match &floats {
                Some(f) => add_float(q, r, k, f.get(i.min(f.len() - 1))?),
                None => i64::try_from(q).ok(),
            }
        })
        .collect();
    out.into_column()
}

/// The integer quotient `q` (with remainder `r / k`) plus `f`, truncated towards zero. The integer
/// parts are added exactly, so only the fractional parts are rounded (to float precision).
#[inline]
fn add_float(q: i128, r: i64, k: i64, f: f64) -> Option<i64> {
    // The total is `q + t + fl` plus `g - fl` in [0, 1), where only `g` (in (-2, 2)) is rounded
    let t = f.trunc();
    let g = (f - t) + r as f64 / k as f64;
    let fl = g.floor();
    // (i64 arithmetic is much faster, and almost always suffices)
    if let Ok(q) = i64::try_from(q)
        && t.abs() < i64::MAX as f64
        && let Some(n) = q
            .checked_add(t as i64)
            .and_then(|n| n.checked_add(fl as i64))
    {
        // (truncating towards zero, a negative total with a fraction is one more than its floor)
        return Some(n + (n < 0 && g != fl) as i64);
    }
    add_float_wide(q, t, g, fl)
}

/// [`add_float`] in i128, when i64 does not suffice.
#[cold]
fn add_float_wide(q: i128, t: f64, g: f64, fl: f64) -> Option<i64> {
    // (|q| < 2^116, so no total fits if |t| >= 2^126, or if `t` is NaN or infinite)
    if t.abs() < (1u128 << 126) as f64 {
        let n = q + t as i128 + fl as i128;
        i64::try_from(n + (n < 0 && g != fl) as i128).ok()
    } else {
        None
    }
}

/// Add the (`scale`d) `values` (a single value is broadcast to `len`) into `sum`, returning
/// whether any operation overflowed.
#[inline(always)]
fn accumulate(
    sum: &mut Option<Vec<i64>>,
    values: &[i64],
    len: usize,
    scale: impl Fn(i64) -> (i64, bool),
) -> bool {
    // (explicit loops with a local overflow flag, so that they vectorise)
    let mut overflow = false;
    match (sum.as_mut(), values) {
        (None, &[v]) => {
            let (v, o) = scale(v);
            *sum = Some(vec![v; len]);
            overflow = o;
        },
        (None, values) => {
            let out = values
                .iter()
                .map(|&v| {
                    let (v, o) = scale(v);
                    overflow |= o;
                    v
                })
                .collect();
            *sum = Some(out);
        },
        (Some(sum), &[v]) => {
            let (v, o) = scale(v);
            overflow = o;
            for s in sum.iter_mut() {
                let (r, o) = s.overflowing_add(v);
                *s = r;
                overflow |= o;
            }
        },
        (Some(sum), values) => {
            for (s, &v) in sum.iter_mut().zip(values) {
                let (v, o1) = scale(v);
                let (r, o2) = s.overflowing_add(v);
                *s = r;
                overflow |= o1 | o2;
            }
        },
    }
    overflow
}
