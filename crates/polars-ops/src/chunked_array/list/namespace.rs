use std::fmt::Write;

use polars_compute::gather::sublist::list::{index_is_oob, sublist_get};
#[cfg(feature = "list_sample")]
use polars_core::chunked_array::builder::get_list_builder;
#[cfg(feature = "diff")]
use polars_core::series::ops::NullBehavior;
use polars_core::utils::{CustomIterTools, try_get_supertype};

use super::*;
use crate::chunked_array::list::min_max::{list_max_function, list_min_function};
use crate::chunked_array::list::sum_mean::sum_with_nulls;
#[cfg(feature = "diff")]
use crate::prelude::diff;
use crate::prelude::list::sum_mean::{mean_list_numerical, sum_list_numerical};
use crate::series::ArgAgg;
use crate::series::concat_list::concat_list;

pub(super) fn has_inner_nulls(ca: &ListChunked) -> bool {
    for arr in ca.downcast_iter() {
        if arr.values().null_count() > 0 {
            return true;
        }
    }
    false
}

fn cast_rhs(other: &mut [Column], inner_type: &DataType, dtype: &DataType) -> PolarsResult<()> {
    for s in other.iter_mut() {
        // make sure that inner types match before we coerce into list
        if !matches!(s.dtype(), DataType::List(_)) {
            *s = s.cast(inner_type)?
        }
        if !matches!(s.dtype(), DataType::List(_)) && s.dtype() == inner_type {
            // coerce to list JIT
            *s = s
                .reshape_list(&[ReshapeDimension::Infer, ReshapeDimension::new_dimension(1)])
                .unwrap();
        }
        if s.dtype() != dtype {
            *s = s.cast(dtype).map_err(|e| {
                polars_err!(
                    SchemaMismatch:
                    "cannot concat `{}` into a list of `{}`: {}",
                    s.dtype(),
                    dtype,
                    e
                )
            })?;
        }
    }
    Ok(())
}

pub trait ListNameSpaceImpl: AsList {
    /// In case the inner dtype [`DataType::String`], the individual items will be joined into a
    /// single string separated by `separator`.
    fn lst_join(
        &self,
        separator: &StringChunked,
        ignore_nulls: bool,
    ) -> PolarsResult<StringChunked> {
        let ca = self.as_list();
        match ca.inner_dtype() {
            DataType::String => match separator.len() {
                1 => match separator.get(0) {
                    Some(separator) => self.join_literal(separator, ignore_nulls),
                    _ => Ok(StringChunked::full_null(ca.name().clone(), ca.len())),
                },
                _ => self.join_many(separator, ignore_nulls),
            },
            dt => polars_bail!(op = "`lst.join`", got = dt, expected = "String"),
        }
    }

    fn join_literal(&self, separator: &str, ignore_nulls: bool) -> PolarsResult<StringChunked> {
        let ca = self.as_list();
        // used to amortize heap allocs
        let mut buf = String::with_capacity(128);
        let mut builder = StringChunkedBuilder::new(ca.name().clone(), ca.len());

        ca.for_each_amortized(|opt_s| {
            let opt_val = opt_s.and_then(|s| {
                // make sure that we don't write values of previous iteration
                buf.clear();
                let ca = s.as_ref().str().unwrap();

                if ca.null_count() != 0 && !ignore_nulls {
                    return None;
                }

                for arr in ca.downcast_iter() {
                    for val in arr.non_null_values_iter() {
                        buf.write_str(val).unwrap();
                        buf.write_str(separator).unwrap();
                    }
                }

                // last value should not have a separator, so slice that off
                // saturating sub because there might have been nothing written.
                Some(&buf[..buf.len().saturating_sub(separator.len())])
            });
            builder.append_option(opt_val)
        });
        Ok(builder.finish())
    }

    fn join_many(
        &self,
        separator: &StringChunked,
        ignore_nulls: bool,
    ) -> PolarsResult<StringChunked> {
        let ca = self.as_list();
        // used to amortize heap allocs
        let mut buf = String::with_capacity(128);
        let mut builder = StringChunkedBuilder::new(ca.name().clone(), ca.len());
        {
            ca.amortized_iter()
                .zip(separator.iter())
                .for_each(|(opt_s, opt_sep)| match opt_sep {
                    Some(separator) => {
                        let opt_val = opt_s.and_then(|s| {
                            // make sure that we don't write values of previous iteration
                            buf.clear();
                            let ca = s.as_ref().str().unwrap();

                            if ca.null_count() != 0 && !ignore_nulls {
                                return None;
                            }

                            for arr in ca.downcast_iter() {
                                for val in arr.non_null_values_iter() {
                                    buf.write_str(val).unwrap();
                                    buf.write_str(separator).unwrap();
                                }
                            }

                            // last value should not have a separator, so slice that off
                            // saturating sub because there might have been nothing written.
                            Some(&buf[..buf.len().saturating_sub(separator.len())])
                        });
                        builder.append_option(opt_val)
                    },
                    _ => builder.append_null(),
                })
        }
        Ok(builder.finish())
    }

    fn lst_max(&self) -> PolarsResult<Series> {
        list_max_function(self.as_list())
    }

    fn lst_min(&self) -> PolarsResult<Series> {
        list_min_function(self.as_list())
    }

    fn lst_sum(&self) -> PolarsResult<Series> {
        let ca = self.as_list();

        if has_inner_nulls(ca) {
            return sum_with_nulls(ca, ca.inner_dtype());
        };

        match ca.inner_dtype() {
            DataType::Boolean => Ok(count_boolean_bits(ca).into_series()),
            dt if dt.is_primitive_numeric() => Ok(sum_list_numerical(ca, dt)),
            dt => sum_with_nulls(ca, dt),
        }
    }

    fn lst_mean(&self) -> Series {
        let ca = self.as_list();

        if has_inner_nulls(ca) {
            return sum_mean::mean_with_nulls(ca);
        };

        match ca.inner_dtype() {
            dt if dt.is_primitive_numeric() => mean_list_numerical(ca, dt),
            _ => sum_mean::mean_with_nulls(ca),
        }
    }

    fn lst_median(&self) -> Series {
        let ca = self.as_list();
        dispersion::median_with_nulls(ca)
    }

    fn lst_std(&self, ddof: u8) -> Series {
        let ca = self.as_list();
        dispersion::std_with_nulls(ca, ddof)
    }

    fn lst_var(&self, ddof: u8) -> PolarsResult<Series> {
        let ca = self.as_list();
        dispersion::var_with_nulls(ca, ddof)
    }

    fn same_type(&self, out: ListChunked) -> ListChunked {
        let ca = self.as_list();
        let dtype = ca.dtype();
        if out.dtype() != dtype {
            out.cast(ca.dtype()).unwrap().list().unwrap().clone()
        } else {
            out
        }
    }

    fn lst_sort(&self, options: SortOptions) -> PolarsResult<ListChunked> {
        let ca = self.as_list();
        // SAFETY: `sort_with`` doesn't change the dtype
        let out = unsafe { ca.try_apply_amortized_same_type(|s| s.as_ref().sort_with(options))? };
        Ok(self.same_type(out))
    }

    fn lst_arg_min(&self) -> IdxCa {
        let ca = self.as_list();
        if let Some(out) = min_max::list_arg_min_max_flat(ca, false) {
            return out;
        }
        ca.apply_amortized_generic(|opt_s| {
            opt_s.and_then(|s| s.as_ref().arg_min().map(|idx| idx as IdxSize))
        })
    }

    fn lst_arg_max(&self) -> IdxCa {
        let ca = self.as_list();
        if let Some(out) = min_max::list_arg_min_max_flat(ca, true) {
            return out;
        }
        ca.apply_amortized_generic(|opt_s| {
            opt_s.and_then(|s| s.as_ref().arg_max().map(|idx| idx as IdxSize))
        })
    }

    #[cfg(feature = "diff")]
    fn lst_diff(&self, n: i64, null_behavior: NullBehavior) -> PolarsResult<ListChunked> {
        let ca = self.as_list();
        // `diff` changes the inner dtype (for example `UInt32` -> `Int64`,
        // `Datetime` -> `Duration`). Pass that dtype into the builder so an
        // all-null chunk does not fall back to `List(Null)`.
        let inner = list_diff_inner_dtype(ca.inner_dtype());
        ca.try_apply_amortized(&inner, |s| diff(s.as_ref(), n, null_behavior))
    }

    fn lst_shift(&self, periods: &Column) -> PolarsResult<ListChunked> {
        let ca = self.as_list();
        let periods_s = periods.cast(&DataType::Int64)?;
        let periods = periods_s.i64()?;

        polars_ensure!(
            ca.len() == periods.len() || ca.len() == 1 || periods.len() == 1,
            length_mismatch = "list.shift",
            ca.len(),
            periods.len()
        );

        let target_len = periods.len();
        if ca.len() == 1 && target_len > 1 {
            let single_list = ca.get_as_series(0);
            let out = shift_broadcast_list(
                single_list,
                periods,
                target_len,
                ca.name().clone(),
                ca.inner_dtype(),
            );
            return Ok(self.same_type(out));
        }

        let out = match periods.len() {
            1 => {
                if let Some(periods) = periods.get(0) {
                    // SAFETY: `shift` doesn't change the dtype
                    unsafe { ca.apply_amortized_same_type(|s| s.as_ref().shift(periods)) }
                } else {
                    ListChunked::full_null_with_dtype(ca.name().clone(), ca.len(), ca.inner_dtype())
                }
            },
            _ => ca.zip_and_apply_amortized(periods, |opt_s, opt_periods| {
                match (opt_s, opt_periods) {
                    (Some(s), Some(periods)) => Some(s.as_ref().shift(periods)),
                    _ => None,
                }
            }),
        };
        Ok(self.same_type(out))
    }

    fn lst_lengths(&self) -> IdxCa {
        let ca = self.as_list();

        let ca_validity = ca.rechunk_validity();

        if ca_validity.as_ref().is_some_and(|x| x.set_bits() == 0) {
            return IdxCa::full_null(ca.name().clone(), ca.len());
        }

        let mut lengths = Vec::with_capacity(ca.len());
        ca.downcast_iter().for_each(|arr| {
            let offsets = arr.offsets().as_slice();
            let mut last = offsets[0];
            for o in &offsets[1..] {
                lengths.push((*o - last) as IdxSize);
                last = *o;
            }
        });

        let arr = IdxArr::from_vec(lengths).with_validity(ca_validity);
        IdxCa::with_chunk(ca.name().clone(), arr)
    }

    /// Get the value by index in the sublists.
    /// So index `0` would return the first item of every sublist
    /// and index `-1` would return the last item of every sublist
    /// if an index is out of bounds, it will return a `None`.
    fn lst_get(&self, idx: i64, null_on_oob: bool) -> PolarsResult<Series> {
        let ca = self.as_list();
        if !null_on_oob && ca.downcast_iter().any(|arr| index_is_oob(arr, idx)) {
            polars_bail!(OutOfBounds: "get index is out of bounds");
        }

        let chunks = ca
            .downcast_iter()
            .map(|arr| sublist_get(arr, idx))
            .collect::<Vec<_>>();

        let s = Series::try_from((ca.name().clone(), chunks)).unwrap();
        // SAFETY: every element in list has dtype equal to its inner type
        unsafe { s.from_physical_unchecked(ca.inner_dtype()) }
    }

    #[cfg(feature = "list_gather")]
    fn lst_gather_every(&self, n: &IdxCa, offset: &IdxCa) -> PolarsResult<Series> {
        let list_ca = self.as_list();
        let out = match (n.len(), offset.len()) {
            (1, 1) => match (n.get(0), offset.get(0)) {
                (Some(n), Some(offset)) => unsafe {
                    // SAFETY: `gather_every` doesn't change the dtype
                    list_ca.try_apply_amortized_same_type(|s| {
                        s.as_ref().gather_every(n as usize, offset as usize)
                    })?
                },
                _ => ListChunked::full_null_with_dtype(
                    list_ca.name().clone(),
                    list_ca.len(),
                    list_ca.inner_dtype(),
                ),
            },
            (1, len_offset) if len_offset == list_ca.len() => {
                if let Some(n) = n.get(0) {
                    list_ca.try_zip_and_apply_amortized(offset, |opt_s, opt_offset| {
                        match (opt_s, opt_offset) {
                            (Some(s), Some(offset)) => {
                                Ok(Some(s.as_ref().gather_every(n as usize, offset as usize)?))
                            },
                            _ => Ok(None),
                        }
                    })?
                } else {
                    ListChunked::full_null_with_dtype(
                        list_ca.name().clone(),
                        list_ca.len(),
                        list_ca.inner_dtype(),
                    )
                }
            },
            (len_n, 1) if len_n == list_ca.len() => {
                if let Some(offset) = offset.get(0) {
                    list_ca.try_zip_and_apply_amortized(n, |opt_s, opt_n| match (opt_s, opt_n) {
                        (Some(s), Some(n)) => {
                            Ok(Some(s.as_ref().gather_every(n as usize, offset as usize)?))
                        },
                        _ => Ok(None),
                    })?
                } else {
                    ListChunked::full_null_with_dtype(
                        list_ca.name().clone(),
                        list_ca.len(),
                        list_ca.inner_dtype(),
                    )
                }
            },
            (len_n, len_offset) if len_n == len_offset && len_n == list_ca.len() => list_ca
                .try_binary_zip_and_apply_amortized(
                    n,
                    offset,
                    |opt_s, opt_n, opt_offset| match (opt_s, opt_n, opt_offset) {
                        (Some(s), Some(n), Some(offset)) => {
                            Ok(Some(s.as_ref().gather_every(n as usize, offset as usize)?))
                        },
                        _ => Ok(None),
                    },
                )?,
            _ => {
                polars_bail!(
                    ComputeError: "The lengths of `n` and `offset` should be 1 or equal to the length of list (got `n`: {}, `offset`: {}, list: {}).",
                    n.len(), offset.len(), list_ca.len()
                )
            },
        };
        Ok(out.into_series())
    }

    #[cfg(feature = "list_drop_nulls")]
    fn lst_drop_nulls(&self) -> ListChunked {
        let list_ca = self.as_list();

        if !has_inner_nulls(list_ca) {
            return list_ca.clone();
        }

        // SAFETY: `drop_nulls` doesn't change the dtype
        unsafe { list_ca.apply_amortized_same_type(|s| s.as_ref().drop_nulls()) }
    }

    #[cfg(feature = "list_sample")]
    fn lst_sample_n(
        &self,
        n: &Column,
        with_replacement: bool,
        shuffle: Option<bool>,
        seed: Option<u64>,
    ) -> PolarsResult<ListChunked> {
        let ca = self.as_list();

        // A scalar `n` stays one value for all `len` rows.
        let len = n.len();
        let n_s = n
            .as_materialized_series_maintain_scalar()
            .strict_cast(&IDX_DTYPE)?;
        let n = n_s.idx()?;

        polars_ensure!(
            ca.len() == len || ca.len() == 1 || len == 1,
            length_mismatch = "list.sample(n)",
            ca.len(),
            len
        );

        if ca.len() == 1 && len > 1 {
            return sample_broadcast_list(ca, n, len, |list, n| {
                list.sample_n(n as usize, with_replacement, shuffle, seed)
            });
        }

        let out = match n.len() {
            1 => {
                if let Some(n) = n.get(0) {
                    unsafe {
                        // SAFETY: `sample_n` doesn't change the dtype
                        ca.try_apply_amortized_same_type(|s| {
                            s.as_ref()
                                .sample_n(n as usize, with_replacement, shuffle, seed)
                        })
                    }
                } else {
                    Ok(ListChunked::full_null_with_dtype(
                        ca.name().clone(),
                        ca.len(),
                        ca.inner_dtype(),
                    ))
                }
            },
            _ => ca.try_zip_and_apply_amortized(n, |opt_s, opt_n| match (opt_s, opt_n) {
                (Some(s), Some(n)) => s
                    .as_ref()
                    .sample_n(n as usize, with_replacement, shuffle, seed)
                    .map(Some),
                _ => Ok(None),
            }),
        };
        out.map(|ok| self.same_type(ok))
    }

    #[cfg(feature = "list_sample")]
    fn lst_sample_fraction(
        &self,
        fraction: &Column,
        with_replacement: bool,
        shuffle: Option<bool>,
        seed: Option<u64>,
    ) -> PolarsResult<ListChunked> {
        let ca = self.as_list();

        // A scalar `fraction` stays one value for all `len` rows.
        let len = fraction.len();
        let fraction_s = fraction
            .as_materialized_series_maintain_scalar()
            .cast(&DataType::Float64)?;
        let fraction = fraction_s.f64()?;

        if !with_replacement {
            for frac in fraction.iter().flatten() {
                polars_ensure!(
                    (0.0..=1.0).contains(&frac),
                    ComputeError: "fraction must be between 0.0 and 1.0, got: {}", frac
                )
            }
        }

        polars_ensure!(
            ca.len() == len || ca.len() == 1 || len == 1,
            length_mismatch = "list.sample(fraction)",
            ca.len(),
            len
        );

        if ca.len() == 1 && len > 1 {
            return sample_broadcast_list(ca, fraction, len, |list, fraction| {
                list.sample_frac(fraction, with_replacement, shuffle, seed)
            });
        }

        let out = match fraction.len() {
            1 => {
                if let Some(fraction) = fraction.get(0) {
                    unsafe {
                        // SAFETY: `sample_n` doesn't change the dtype
                        ca.try_apply_amortized_same_type(|s| {
                            let n = (s.as_ref().len() as f64 * fraction) as usize;
                            s.as_ref().sample_n(n, with_replacement, shuffle, seed)
                        })
                    }
                } else {
                    Ok(ListChunked::full_null_with_dtype(
                        ca.name().clone(),
                        ca.len(),
                        ca.inner_dtype(),
                    ))
                }
            },
            _ => ca.try_zip_and_apply_amortized(fraction, |opt_s, opt_n| match (opt_s, opt_n) {
                (Some(s), Some(fraction)) => {
                    let n = (s.as_ref().len() as f64 * fraction) as usize;
                    s.as_ref()
                        .sample_n(n, with_replacement, shuffle, seed)
                        .map(Some)
                },
                _ => Ok(None),
            }),
        };
        out.map(|ok| self.same_type(ok))
    }

    fn lst_concat(&self, other: &[Column]) -> PolarsResult<ListChunked> {
        let ca = self.as_list();
        if other.is_empty() {
            return Ok(ca.clone());
        }

        let mut other = other.to_vec();
        let mut inner_super_type = ca.inner_dtype().clone();

        for s in &other {
            match s.dtype() {
                DataType::List(inner_type) => {
                    inner_super_type = try_get_supertype(&inner_super_type, inner_type)?;
                },
                dt => {
                    inner_super_type = try_get_supertype(&inner_super_type, dt)?;
                },
            }
        }

        // cast lhs and rhs
        let dtype = &DataType::List(Box::new(inner_super_type.clone()));
        let ca = ca.cast(dtype)?;
        cast_rhs(&mut other, &inner_super_type, dtype)?;

        other.insert(0, ca.into_column());
        let out = concat_list(&other, dtype)?;
        Ok(out.list()?.clone())
    }
}

impl ListNameSpaceImpl for ListChunked {}

/// Inner dtype of `list.diff`, matching the planner and the series `diff` returns.
#[cfg(feature = "diff")]
fn list_diff_inner_dtype(inner: &DataType) -> DataType {
    match inner {
        DataType::Datetime(tu, _) => DataType::Duration(*tu),
        DataType::Date => DataType::Duration(TimeUnit::Microseconds),
        DataType::Time => DataType::Duration(TimeUnit::Nanoseconds),
        DataType::UInt64 | DataType::UInt32 => DataType::Int64,
        DataType::UInt16 => DataType::Int32,
        DataType::UInt8 => DataType::Int16,
        #[cfg(feature = "dtype-decimal")]
        DataType::Decimal(_, scale) => {
            DataType::Decimal(polars_compute::decimal::DEC128_MAX_PREC, *scale)
        },
        inner => inner.clone(),
    }
}

#[cfg(all(test, feature = "diff"))]
mod tests {
    use super::*;

    fn list_of(name: &'static str, rows: Vec<Option<Series>>) -> ListChunked {
        let mut ca: ListChunked = rows.into_iter().collect();
        ca.rename(PlSmallStr::from_static(name));
        ca
    }

    #[test]
    fn test_lst_diff_all_null_keeps_inner_dtype() {
        let ca =
            ListChunked::full_null_with_dtype(PlSmallStr::from_static("b"), 2, &DataType::Int64);
        let out = ca.lst_diff(1, NullBehavior::Ignore).unwrap();
        assert_eq!(out.dtype(), &DataType::List(Box::new(DataType::Int64)));
        assert_eq!(out.len(), 2);
        assert_eq!(out.null_count(), 2);
        assert!(out.get_as_series(0).is_none());
        assert!(out.get_as_series(1).is_none());
    }

    #[test]
    fn test_lst_diff_null_only_chunks_keep_inner_dtype() {
        let mut ca =
            ListChunked::full_null_with_dtype(PlSmallStr::from_static("b"), 2, &DataType::Int64);
        ca.append(&ListChunked::full_null_with_dtype(
            PlSmallStr::from_static("b"),
            1,
            &DataType::Int64,
        ))
        .unwrap();
        assert!(ca.chunks().len() > 1);

        let out = ca.lst_diff(1, NullBehavior::Ignore).unwrap();
        assert_eq!(out.dtype(), &DataType::List(Box::new(DataType::Int64)));
        assert_eq!(out.len(), 3);
        assert_eq!(out.null_count(), 3);
    }

    #[test]
    fn test_lst_diff_values_and_trailing_nulls() {
        let ca = list_of(
            "b",
            vec![
                Some(Series::new(PlSmallStr::EMPTY, &[1i64, 2])),
                Some(Series::new(PlSmallStr::EMPTY, &[3i64])),
                None,
                None,
            ],
        );
        let out = ca.lst_diff(1, NullBehavior::Ignore).unwrap();
        assert_eq!(out.dtype(), &DataType::List(Box::new(DataType::Int64)));
        assert_eq!(
            out.get_as_series(0)
                .unwrap()
                .i64()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            vec![None, Some(1)]
        );
        assert_eq!(
            out.get_as_series(1)
                .unwrap()
                .i64()
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            vec![None]
        );
        assert!(out.get_as_series(2).is_none());
        assert!(out.get_as_series(3).is_none());
    }
}

pub fn slice_broadcast_list(
    single_list: Option<Series>,
    offsets: &Int64Chunked,
    lengths: &Int64Chunked,
    target_len: usize,
    name: PlSmallStr,
    inner_dtype: &DataType,
) -> ListChunked {
    debug_assert!(target_len == 0 || target_len == offsets.len().max(lengths.len()));

    let (Some(single_list), true) = (single_list, target_len > 0) else {
        return ListChunked::full_null_with_dtype(name, target_len, inner_dtype);
    };

    let iter = (0..target_len).map(|index| {
        let opt_offset = offsets.get(if offsets.len() == 1 { 0 } else { index });
        let opt_length = lengths.get(if lengths.len() == 1 { 0 } else { index });
        let offset = opt_offset?;
        Some(match Slice::new(offset, opt_length.map(|l| l as usize)) {
            Some(slice) => single_list.slice(slice),
            None => single_list.clone(),
        })
    });

    let mut out: ListChunked = iter.collect_trusted();
    // With only null rows, the inner dtype is not known from the rows.
    if out.inner_dtype() != inner_dtype {
        out = out
            .cast(&DataType::List(Box::new(inner_dtype.clone())))
            .unwrap()
            .list()
            .unwrap()
            .clone();
    }
    out.rename(name);
    out
}

fn shift_broadcast_list(
    single_list: Option<Series>,
    periods: &Int64Chunked,
    target_len: usize,
    name: PlSmallStr,
    inner_dtype: &DataType,
) -> ListChunked {
    debug_assert!(target_len == periods.len());

    let Some(single_list) = single_list else {
        return ListChunked::full_null_with_dtype(name, target_len, inner_dtype);
    };

    let iter = (0..target_len).map(|index| {
        let opt_period = periods.get(index);
        opt_period.map(|period| single_list.shift(period))
    });

    let mut out: ListChunked = iter.collect_trusted();
    out.rename(name);
    out
}

/// Samples the one list of `ca` for `len` rows, with one value of `args` for all rows or one
/// for each.
#[cfg(feature = "list_sample")]
fn sample_broadcast_list<'a, T: PolarsDataType>(
    ca: &ListChunked,
    args: &'a ChunkedArray<T>,
    len: usize,
    sample: impl Fn(&Series, T::Physical<'a>) -> PolarsResult<Series>,
) -> PolarsResult<ListChunked>
where
    T::Physical<'a>: Copy,
{
    debug_assert!(args.len() == 1 || args.len() == len);
    let Some(single_list) = ca.get_as_series(0) else {
        return Ok(ListChunked::full_null_with_dtype(
            ca.name().clone(),
            len,
            ca.inner_dtype(),
        ));
    };

    let mut builder = get_list_builder(single_list.dtype(), len, len, ca.name().clone());
    let constant = (args.len() == 1).then(|| args.get(0));
    let mut args = args.iter();
    for _ in 0..len {
        match constant.unwrap_or_else(|| args.next().unwrap()) {
            Some(arg) => builder.append_series(&sample(&single_list, arg)?)?,
            None => builder.append_null(),
        }
    }
    let mut out = builder.finish();
    // SAFETY: the samples have the physical dtype of the list's inner dtype.
    unsafe { out.to_logical(ca.inner_dtype().clone()) };
    Ok(out)
}
