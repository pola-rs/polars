use polars_core::prelude::*;
use polars_core::utils::try_get_supertype;
use polars_defs::join::{JoinArgs, JoinCoalesce, JoinType};
use polars_error::polars_ensure;

use crate::frame::join::*;
use crate::prelude::*;

fn find_output_length(
    fnname: &str,
    items: impl IntoIterator<Item = (&'static str, usize)>,
) -> PolarsResult<usize> {
    let mut length = 1;
    for (argument_idx, (argument, l)) in items.into_iter().enumerate() {
        if l != 1 {
            if l != length && length != 1 {
                polars_bail!(
                    length_mismatch = fnname,
                    l,
                    length,
                    argument = argument,
                    argument_idx = argument_idx
                );
            }
            length = l;
        }
    }
    Ok(length)
}

/// Replace values by different values of the same data type.
pub fn replace(s: &Series, old: &ListChunked, new: &ListChunked) -> PolarsResult<Series> {
    find_output_length(
        "replace",
        [("self", s.len()), ("old", old.len()), ("new", new.len())],
    )?;

    polars_ensure!(
        old.len() == 1 && new.len() == 1,
        nyi = "`replace` with a replacement pattern per row"
    );

    let old = old.explode(ExplodeOptions {
        empty_as_null: false,
        keep_nulls: true,
    })?;
    let new = new.explode(ExplodeOptions {
        empty_as_null: false,
        keep_nulls: true,
    })?;

    if old.is_empty() {
        return Ok(s.clone());
    }
    validate_old(&old)?;

    let dtype = s.dtype();
    let (old_cast, inexact) = cast_old(&old, dtype)?;
    let new = new.strict_cast(dtype)?;
    let (old, new) = drop_inexact_old(&old, old_cast, inexact, new)?;

    if old.is_empty() {
        return Ok(s.clone());
    }

    if new.len() == 1 {
        replace_by_single(s, &old, &new, s)
    } else {
        replace_by_multiple(s, old, new, s)
    }
}

/// Replace all values by different values.
///
/// Unmatched values are replaced by a default value.
pub fn replace_or_default(
    s: &Series,
    old: &ListChunked,
    new: &ListChunked,
    default: &Series,
    return_dtype: Option<DataType>,
) -> PolarsResult<Series> {
    find_output_length(
        "replace_strict",
        [
            ("self", s.len()),
            ("old", old.len()),
            ("new", new.len()),
            ("default", default.len()),
        ],
    )?;

    polars_ensure!(
        old.len() == 1 && new.len() == 1,
        nyi = "`replace_strict` with a replacement pattern per row"
    );

    let old = old.explode(ExplodeOptions {
        empty_as_null: false,
        keep_nulls: true,
    })?;
    let new = new.explode(ExplodeOptions {
        empty_as_null: false,
        keep_nulls: true,
    })?;

    polars_ensure!(
        default.len() == s.len() || default.len() == 1,
        InvalidOperation: "`default` input for `replace_strict` must have the same length as the input or have length 1"
    );
    validate_old(&old)?;

    let return_dtype = match return_dtype {
        Some(dtype) => dtype,
        None => try_get_supertype(new.dtype(), default.dtype())?,
    };
    let default = default.cast(&return_dtype)?;

    if old.is_empty() {
        return default.broadcast_owned_to(s.len());
    }

    let (old_cast, inexact) = cast_old(&old, s.dtype())?;
    let new = new.cast(&return_dtype)?;
    let (old, new) = drop_inexact_old(&old, old_cast, inexact, new)?;

    if old.is_empty() {
        return default.broadcast_owned_to(s.len());
    }

    if new.len() == 1 {
        replace_by_single(s, &old, &new, &default)
    } else {
        replace_by_multiple(s, old, new, &default)
    }
}

/// Replace all values by different values.
///
/// Raises an error if not all values were replaced.
pub fn replace_strict(
    s: &Series,
    old: &ListChunked,
    new: &ListChunked,
    return_dtype: Option<DataType>,
) -> PolarsResult<Series> {
    find_output_length(
        "replace_strict",
        [("self", s.len()), ("old", old.len()), ("new", new.len())],
    )?;

    polars_ensure!(
        old.len() == 1 && new.len() == 1,
        nyi = "`replace_strict` with a replacement pattern per row"
    );

    let old = old.explode(ExplodeOptions {
        empty_as_null: false,
        keep_nulls: true,
    })?;
    let new = new.explode(ExplodeOptions {
        empty_as_null: false,
        keep_nulls: true,
    })?;

    if old.is_empty() {
        polars_ensure!(
            s.len() == s.null_count(),
            InvalidOperation: "must specify which values to replace"
        );
        return Ok(s.clone());
    }
    validate_old(&old)?;

    // Extra check because strict_cast is too permissive, e.g. allows string -> struct cast.
    if old.dtype().can_cast_to(s.dtype()) != Some(true) {
        polars_bail!(
            InvalidOperation: "cannot use values of type `{}` to replace values in a column of type `{}`",
            old.dtype(),
            s.dtype()
        )
    }

    let (old_cast, inexact) = cast_old(&old, s.dtype())?;

    let new = match return_dtype {
        Some(dtype) => new.strict_cast(&dtype)?,
        None => new,
    };
    let (old, new) = drop_inexact_old(&old, old_cast, inexact, new)?;

    if old.is_empty() {
        polars_ensure!(
            s.len() == s.null_count(),
            InvalidOperation: "incomplete mapping specified for `replace_strict`\n\nHint: Pass a `default` value to set unmapped values."
        );
        return Ok(Series::full_null(s.name().clone(), s.len(), new.dtype()));
    }

    if new.len() == 1 {
        replace_by_single_strict(s, &old, &new)
    } else {
        replace_by_multiple_strict(s, old, new)
    }
}

// Cast `old` to `target_dtype`. For mixed numeric casts (except float -> float,
// so Python float literals still match Float32/Float16), drop values that don't
// round-trip instead of truncating them. On the strict_cast path, re-check
// uniqueness after casting in case distinct keys collapse.
fn cast_old(
    old: &Series,
    target_dtype: &DataType,
) -> PolarsResult<(Series, Option<BooleanChunked>)> {
    if old.dtype() == target_dtype {
        return Ok((old.clone(), None));
    }
    if old.dtype().is_numeric()
        && target_dtype.is_numeric()
        && !(old.dtype().is_float() && target_dtype.is_float())
    {
        old._cast_reporting_inexact(target_dtype)
    } else {
        let casted = old.strict_cast(target_dtype)?;
        validate_old(&casted)?;
        Ok((casted, None))
    }
}

// Filter out inexact `old` entries and drop the matching `new` entries when not broadcast.
fn drop_inexact_old(
    old: &Series,
    old_cast: Series,
    inexact: Option<BooleanChunked>,
    new: Series,
) -> PolarsResult<(Series, Series)> {
    let Some(inexact) = inexact else {
        return Ok((old_cast, new));
    };
    let exact_mask = !inexact;
    let filtered_old = old_cast.filter(&exact_mask)?;
    let filtered_new = if new.len() == 1 {
        new
    } else {
        validate_new(&new, old)?;
        new.filter(&exact_mask)?
    };
    Ok((filtered_old, filtered_new))
}

/// Validate the `old` input.
fn validate_old(old: &Series) -> PolarsResult<()> {
    polars_ensure!(
        old.n_unique()? == old.len(),
        InvalidOperation: "`old` input for `replace` must not contain duplicates"
    );
    Ok(())
}

// Fast path for replacing by a single value
fn replace_by_single(
    s: &Series,
    old: &Series,
    new: &Series,
    default: &Series,
) -> PolarsResult<Series> {
    let mut mask = get_replacement_mask(s, old)?;
    if old.null_count() > 0 {
        mask = mask.fill_null_with_values(true)?;
    }
    new.zip_with(&mask, default)
}

/// Fast path for replacing by a single value in strict mode
fn replace_by_single_strict(s: &Series, old: &Series, new: &Series) -> PolarsResult<Series> {
    let mask = get_replacement_mask(s, old)?;
    ensure_all_replaced(&mask, s, old.null_count() > 0, true)?;

    let mut out = new.new_from_index(0, s.len());

    // Transfer validity from `mask` to `out`.
    if mask.null_count() > 0 {
        out = out.zip_with(&mask, &Series::new_null(PlSmallStr::EMPTY, s.len()))?
    }
    Ok(out)
}

/// Get a boolean mask of which values in the original Series will be replaced.
///
/// Null values are propagated to the mask.
fn get_replacement_mask(s: &Series, old: &Series) -> PolarsResult<BooleanChunked> {
    if old.null_count() == old.len() {
        // Fast path for when users are using `replace(None, ...)` instead of `fill_null`.
        Ok(s.is_null())
    } else if old.len() == 1 {
        Ok(s.equal(old)?)
    } else {
        let old = old.implode()?;
        is_in(s, &old.into_series(), false)
    }
}

/// General case for replacing by multiple values
fn replace_by_multiple(
    s: &Series,
    old: Series,
    new: Series,
    default: &Series,
) -> PolarsResult<Series> {
    validate_new(&new, &old)?;

    let df = s.clone().into_frame();
    let add_replacer_mask = new.null_count() > 0;
    let replacer = create_replacer(old, new, add_replacer_mask)?;

    let joined = df.join(
        &replacer,
        [s.name().as_str()],
        ["__POLARS_REPLACE_OLD"],
        JoinArgs {
            how: JoinType::Left,
            coalesce: JoinCoalesce::CoalesceColumns,
            nulls_equal: true,
            ..Default::default()
        },
        None,
    )?;

    let replaced = joined
        .column("__POLARS_REPLACE_NEW")
        .unwrap()
        .as_materialized_series();

    if replaced.null_count() == 0 {
        return Ok(replaced.clone());
    }

    match joined.column("__POLARS_REPLACE_MASK") {
        Ok(col) => {
            let mask = col.bool().unwrap();
            replaced.zip_with(mask, default)
        },
        Err(_) => {
            let mask = &replaced.is_not_null();
            replaced.zip_with(mask, default)
        },
    }
}

/// General case for replacing by multiple values in strict mode
fn replace_by_multiple_strict(s: &Series, old: Series, new: Series) -> PolarsResult<Series> {
    validate_new(&new, &old)?;

    let df = s.clone().into_frame();
    let old_has_null = old.null_count() > 0;
    let replacer = create_replacer(old, new, true)?;

    let joined = df.join(
        &replacer,
        [s.name().as_str()],
        ["__POLARS_REPLACE_OLD"],
        JoinArgs {
            how: JoinType::Left,
            coalesce: JoinCoalesce::CoalesceColumns,
            nulls_equal: true,
            ..Default::default()
        },
        None,
    )?;

    let replaced = joined.column("__POLARS_REPLACE_NEW").unwrap();

    let mask = joined
        .column("__POLARS_REPLACE_MASK")
        .unwrap()
        .bool()
        .unwrap();
    ensure_all_replaced(mask, s, old_has_null, false)?;

    Ok(replaced.as_materialized_series().clone())
}

// Build replacer dataframe.
fn create_replacer(mut old: Series, mut new: Series, add_mask: bool) -> PolarsResult<DataFrame> {
    old.rename(PlSmallStr::from_static("__POLARS_REPLACE_OLD"));
    new.rename(PlSmallStr::from_static("__POLARS_REPLACE_NEW"));

    let len = old.len();
    let cols = if add_mask {
        let mask = Column::new_scalar(
            PlSmallStr::from_static("__POLARS_REPLACE_MASK"),
            true.into(),
            new.len(),
        );
        vec![old.into(), new.into(), mask]
    } else {
        vec![old.into(), new.into()]
    };
    let out = unsafe { DataFrame::new_unchecked(len, cols) };
    Ok(out)
}

/// Validate the `new` input.
fn validate_new(new: &Series, old: &Series) -> PolarsResult<()> {
    polars_ensure!(
        new.len() == old.len(),
        InvalidOperation: "`new` input for `replace` must have the same length as `old` or have length 1"
    );
    Ok(())
}

/// Ensure that all values were replaced.
fn ensure_all_replaced(
    mask: &BooleanChunked,
    s: &Series,
    old_has_null: bool,
    check_all: bool,
) -> PolarsResult<()> {
    let nulls_check = if old_has_null {
        mask.null_count() == 0
    } else {
        mask.null_count() == s.null_count()
    };
    // Checking booleans is only relevant for the 'replace_by_single' path.
    let bools_check = !check_all || mask.all();

    let all_replaced = bools_check && nulls_check;
    polars_ensure!(
        all_replaced,
        InvalidOperation: "incomplete mapping specified for `replace_strict`\n\nHint: Pass a `default` value to set unmapped values."
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_list(s: Series) -> ListChunked {
        s.implode().unwrap()
    }

    fn assert_series_values_eq(actual: &Series, expected: &Series) {
        assert_eq!(actual.dtype(), expected.dtype());
        assert!(
            actual.equals_missing(expected),
            "expected {expected:?}, got {actual:?}"
        );
    }

    #[test]
    fn test_replace_float_old_does_not_truncate_for_int_column_31194() {
        let s = Series::new("a".into(), &[1i64, 2, 3]);

        let out = replace(
            &s,
            &to_list(Series::new("old".into(), &[2.5f64])),
            &to_list(Series::new("new".into(), &[100i64])),
        )
        .unwrap();
        assert_series_values_eq(&out, &Series::new("a".into(), &[1i64, 2, 3]));

        let s01 = Series::new("a".into(), &[0i64, 1]);
        let out = replace(
            &s01,
            &to_list(Series::new("old".into(), &[-0.5f64])),
            &to_list(Series::new("new".into(), &[9i64])),
        )
        .unwrap();
        assert_series_values_eq(&out, &Series::new("a".into(), &[0i64, 1]));

        let out = replace(
            &s,
            &to_list(Series::new("old".into(), &[2.0f64, 2.5])),
            &to_list(Series::new("new".into(), &[200i64, 250])),
        )
        .unwrap();
        assert_series_values_eq(&out, &Series::new("a".into(), &[1i64, 200, 3]));

        let s22 = Series::new("a".into(), &[2i64, 2]);
        let out = replace(
            &s22,
            &to_list(Series::new("old".into(), &[2.0f64, 2.5])),
            &to_list(Series::new("new".into(), &[200i64, 250])),
        )
        .unwrap();
        assert_series_values_eq(&out, &Series::new("a".into(), &[200i64, 200]));

        let out = replace(
            &s,
            &to_list(Series::new("old".into(), &[2.0f64, 2.5])),
            &to_list(Series::new("new".into(), &[99i64])),
        )
        .unwrap();
        assert_series_values_eq(&out, &Series::new("a".into(), &[1i64, 99, 3]));

        let s_null = Series::new("a".into(), &[Some(1i64), Some(2), None]);
        let out = replace(
            &s_null,
            &to_list(Series::new("old".into(), &[None, Some(2.5f64)])),
            &to_list(Series::new("new".into(), &[0i64, 100])),
        )
        .unwrap();
        assert_series_values_eq(&out, &Series::new("a".into(), &[1i64, 2, 0]));

        let s32 = Series::new("a".into(), &[1i32, 2, 3]);
        let out = replace(
            &s32,
            &to_list(Series::new("old".into(), &[2.0f32, 2.5f32])),
            &to_list(Series::new("new".into(), &[20i32, 25i32])),
        )
        .unwrap();
        assert_series_values_eq(&out, &Series::new("a".into(), &[1i32, 20, 3]));

        let err = replace(
            &s,
            &to_list(Series::new("old".into(), &[2.5f64])),
            &to_list(Series::new("new".into(), &[10i64, 20])),
        );
        assert!(err.is_err());

        let err = replace(
            &s,
            &to_list(Series::new("old".into(), &[2.5f64, 3.5])),
            &to_list(Series::new("new".into(), &["bad1", "bad2"])),
        );
        assert!(err.is_err());

        let out = replace(
            &s01,
            &to_list(Series::new("old".into(), &[-0.0f64])),
            &to_list(Series::new("new".into(), &[9i64])),
        )
        .unwrap();
        assert_series_values_eq(&out, &Series::new("a".into(), &[9i64, 1]));

        let out = replace(
            &s,
            &to_list(Series::new(
                "old".into(),
                &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e20, 2.0],
            )),
            &to_list(Series::new("new".into(), &[10i64, 20, 30, 40, 200])),
        )
        .unwrap();
        assert_series_values_eq(&out, &Series::new("a".into(), &[1i64, 200, 3]));

        #[cfg(feature = "dtype-u8")]
        {
            let su8 = Series::new("a".into(), &[0u8, 1, 255]);
            let out = replace(
                &su8,
                &to_list(Series::new(
                    "old".into(),
                    &[-1.5f64, -1.0, -0.5, 255.5, 256.0, 256.5],
                )),
                &to_list(Series::new("new".into(), &[9u8, 10, 11, 12, 13, 14])),
            )
            .unwrap();
            assert_series_values_eq(&out, &Series::new("a".into(), &[0u8, 1, 255]));

            let out = replace(
                &su8,
                &to_list(Series::new("old".into(), &[-1i64, 300])),
                &to_list(Series::new("new".into(), &[9u8, 10])),
            )
            .unwrap();
            assert_series_values_eq(&out, &Series::new("a".into(), &[0u8, 1, 255]));
        }

        // NaN should not match null.
        let s_null_nan = Series::new("a".into(), &[Some(1i64), Some(2), None]);
        let out = replace(
            &s_null_nan,
            &to_list(Series::new("old".into(), &[f64::NAN])),
            &to_list(Series::new("new".into(), &[99i64])),
        )
        .unwrap();
        assert_series_values_eq(&out, &s_null_nan);

        let out = replace(
            &s_null_nan,
            &to_list(Series::new("old".into(), &[Some(f64::NAN), None])),
            &to_list(Series::new("new".into(), &[99i64, 0])),
        )
        .unwrap();
        assert_series_values_eq(&out, &Series::new("a".into(), &[1i64, 2, 0]));

        // float -> float keeps Python literal behavior; collisions still error.
        let sf32_lit = Series::new("a".into(), &[1.1f32, 2.2]);
        let out = replace(
            &sf32_lit,
            &to_list(Series::new("old".into(), &[1.1f64])),
            &to_list(Series::new("new".into(), &[9.0f32])),
        )
        .unwrap();
        assert_series_values_eq(&out, &Series::new("a".into(), &[9.0f32, 2.2]));

        let sf32 = Series::new("a".into(), &[1.0f32, 1.0, 2.0]);
        let err = replace(
            &sf32,
            &to_list(Series::new("old".into(), &[1.0f64, 1.00000001f64])),
            &to_list(Series::new("new".into(), &[10.0f32, 20.0])),
        );
        assert!(err.is_err());

        let err = replace(
            &s,
            &to_list(Series::new("old".into(), &["1", "01"])),
            &to_list(Series::new("new".into(), &[10i64, 20])),
        );
        assert!(err.is_err());

        // int64 -> float64/float32 precision loss.
        let p53 = 1i64 << 53;
        let sf64 = Series::new("a".into(), &[p53 as f64, p53 as f64]);
        let out = replace(
            &sf64,
            &to_list(Series::new("old".into(), &[p53, p53 + 1])),
            &to_list(Series::new("new".into(), &[1.0f64, 2.0])),
        )
        .unwrap();
        assert_series_values_eq(&out, &Series::new("a".into(), &[1.0f64, 1.0]));

        let sf32_big = Series::new("a".into(), &[16_777_216.0f32]);
        let out = replace(
            &sf32_big,
            &to_list(Series::new("old".into(), &[16_777_217i64])),
            &to_list(Series::new("new".into(), &[0.0f32])),
        )
        .unwrap();
        assert_series_values_eq(&out, &Series::new("a".into(), &[16_777_216.0f32]));

        #[cfg(feature = "dtype-decimal")]
        {
            let dec = Series::new("old".into(), &[200i128, 250i128])
                .into_decimal(10, 2)
                .unwrap();
            let out = replace(
                &s,
                &to_list(dec),
                &to_list(Series::new("new".into(), &[200i64, 250])),
            )
            .unwrap();
            assert_series_values_eq(&out, &Series::new("a".into(), &[1i64, 200, 3]));
        }
    }

    #[test]
    fn test_replace_strict_float_old_does_not_truncate_for_int_column_31194() {
        let s = Series::new("a".into(), &[1i64, 2, 3]);

        let out = replace_or_default(
            &s,
            &to_list(Series::new("old".into(), &[2.5f64])),
            &to_list(Series::new("new".into(), &[100i64])),
            &Series::new("default".into(), &[0i64]),
            None,
        )
        .unwrap();
        assert_series_values_eq(&out, &Series::new("a".into(), &[0i64, 0, 0]));

        let out = replace_strict(
            &s,
            &to_list(Series::new("old".into(), &[1.0f64, 2.0, 3.0, 2.5])),
            &to_list(Series::new("new".into(), &[10i64, 20, 30, 99])),
            None,
        )
        .unwrap();
        assert_series_values_eq(&out, &Series::new("a".into(), &[10i64, 20, 30]));

        let err = replace_strict(
            &s,
            &to_list(Series::new("old".into(), &[2.5f64])),
            &to_list(Series::new("new".into(), &[100i64])),
            None,
        );
        assert!(err.is_err());

        let err = replace_strict(
            &s,
            &to_list(Series::new("old".into(), &[2.5f64, 3.5])),
            &to_list(Series::new("new".into(), &["bad1", "bad2"])),
            Some(DataType::Int64),
        );
        assert!(err.is_err());

        let s_all_null = Series::full_null("a".into(), 2, &DataType::Int64);
        let out = replace_strict(
            &s_all_null,
            &to_list(Series::new("old".into(), &[2.5f64])),
            &to_list(Series::new("new".into(), &["x"])),
            None,
        )
        .unwrap();
        assert_series_values_eq(&out, &Series::full_null("a".into(), 2, &DataType::String));
    }
}
