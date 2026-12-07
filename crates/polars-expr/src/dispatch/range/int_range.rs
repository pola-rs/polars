use polars_core::prelude::*;
use polars_core::series::ops::int_range::new_int_range;
use polars_core::with_match_physical_integer_polars_type;

use super::utils::{ensure_items_contain_exactly_one_value, numeric_ranges_impl_broadcast};

const CAPACITY_FACTOR: usize = 5;

/// Return `int_range(start, end, step)` for single-value `start` and `end` columns.
pub fn int_range(s: &[Column], step: i64, dtype: DataType) -> PolarsResult<Column> {
    let start = &s[0];
    let end = &s[1];
    let name = start.name();

    // Done by type coercion
    assert!(dtype.is_integer());
    assert_eq!(start.dtype(), &dtype);
    assert_eq!(end.dtype(), &dtype);

    with_match_physical_integer_polars_type!(dtype, |$T| {
        let (start_v, end_v) = int_range_bounds::<$T>(start, end)?;
        new_int_range::<$T>(start_v, end_v, step, name.clone()).map(Column::from)
    })
}

/// Return the values of the `start` and `end` columns of `int_range`.
///
/// Fail if either does not contain exactly one non-null value.
pub fn int_range_bounds<T>(start: &Column, end: &Column) -> PolarsResult<(T::Native, T::Native)>
where
    T: PolarsIntegerType,
{
    ensure_items_contain_exactly_one_value(&[start, end], &["start", "end"])?;
    Ok((
        get_first_series_value::<T>(start)?,
        get_first_series_value::<T>(end)?,
    ))
}

fn get_first_series_value<T>(s: &Column) -> PolarsResult<T::Native>
where
    T: PolarsIntegerType,
{
    let ca: &ChunkedArray<T> = s.as_materialized_series().as_any().downcast_ref().unwrap();
    let value_opt = ca.get(0);
    let value =
        value_opt.ok_or_else(|| polars_err!(ComputeError: "invalid null input for `int_range`"))?;
    Ok(value)
}

pub(super) fn int_ranges(s: &[Column], dtype: DataType) -> PolarsResult<Column> {
    let start = &s[0];
    let end = &s[1];
    let step = &s[2];

    let start = start.i64()?;
    let end = end.i64()?;
    let step = step.i64()?;

    let len = std::cmp::max(start.len(), end.len());
    let mut builder = ListPrimitiveChunkedBuilder::<Int64Type>::new(
        // The name should follow our left hand rule.
        start.name().clone(),
        len,
        len * CAPACITY_FACTOR,
        DataType::Int64,
    );

    let range_impl =
        |start, end, step: i64, builder: &mut ListPrimitiveChunkedBuilder<Int64Type>| {
            match step {
                0 => polars_bail!(InvalidOperation: "step must not be zero"),
                1 => builder.append_values_iter(start..end),
                2.. => builder.append_values_iter((start..end).step_by(step as usize)),
                _ => builder.append_values_iter(
                    (end..start)
                        .step_by(step.unsigned_abs() as usize)
                        .map(|x| start - (x - end)),
                ),
            };
            Ok(())
        };

    let column = numeric_ranges_impl_broadcast(start, end, step, range_impl, &mut builder)?;

    if dtype != DataType::Int64 {
        column.strict_cast(&DataType::List(Box::new(dtype)))
    } else {
        Ok(column)
    }
}
