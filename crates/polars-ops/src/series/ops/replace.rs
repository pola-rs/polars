use polars_core::chunked_array::cast::CastOptions;
use polars_core::prelude::*;
use polars_core::utils::try_get_supertype;
use polars_defs::join::{JoinArgs, JoinCoalesce, JoinType};
use polars_error::polars_ensure;

use crate::frame::join::*;
use crate::prelude::*;

const REPLACE_EXPLODE_OPTIONS: ExplodeOptions = ExplodeOptions {
    empty_as_null: false,
    keep_nulls: true,
};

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

    let old = old.explode(REPLACE_EXPLODE_OPTIONS)?;
    let new = new.explode(REPLACE_EXPLODE_OPTIONS)?;

    validate_old(&old)?;
    let (old, new) = drop_unused_keys(s, old, new, Some(s.dtype()), CastOptions::Strict)?;
    if old.is_empty() {
        return Ok(s.clone());
    }

    let dtype = s.dtype();
    let old = old.strict_cast(dtype)?;
    let new = new.strict_cast(dtype)?;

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

    let old = old.explode(REPLACE_EXPLODE_OPTIONS)?;
    let new = new.explode(REPLACE_EXPLODE_OPTIONS)?;

    polars_ensure!(
        default.len() == s.len() || default.len() == 1,
        InvalidOperation: "`default` input for `replace_strict` must have the same length as the input or have length 1"
    );
    validate_old(&old)?;

    let return_dtype = match return_dtype {
        Some(dtype) => dtype,
        None => try_get_supertype(new.dtype(), default.dtype())?,
    };
    let default = &if cast_may_add_categories(default.dtype(), &return_dtype) {
        default.clone()
    } else {
        default.cast(&return_dtype)?
    };
    let (old, new) = drop_unused_keys(s, old, new, Some(&return_dtype), CastOptions::NonStrict)?;
    if old.is_empty() {
        return default.cast(&return_dtype)?.broadcast_owned_to(s.len());
    }

    let old = old.strict_cast(s.dtype())?;
    let new = new.cast(&return_dtype)?;

    if new.len() == 1 {
        replace_by_single(s, &old, &new, default)
    } else {
        replace_by_multiple(s, old, new, default)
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

    let old = old.explode(REPLACE_EXPLODE_OPTIONS)?;
    let new = new.explode(REPLACE_EXPLODE_OPTIONS)?;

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

    let (old, new) = drop_unused_keys(s, old, new, return_dtype.as_ref(), CastOptions::Strict)?;
    let old = old.strict_cast(s.dtype())?;

    let new = match return_dtype {
        Some(dtype) => new.strict_cast(&dtype)?,
        None => new,
    };

    if new.len() == 1 {
        replace_by_single_strict(s, &old, &new)
    } else {
        replace_by_multiple_strict(s, old, new)
    }
}

/// Validate the `old` input.
fn validate_old(old: &Series) -> PolarsResult<()> {
    polars_ensure!(
        old.n_unique()? == old.len(),
        InvalidOperation: "`old` input for `replace` must not contain duplicates"
    );
    Ok(())
}

/// Whether a cast can add categories. False for nested dtypes, which are cast in full to check them.
fn cast_may_add_categories(from: &DataType, to: &DataType) -> bool {
    to.is_categorical()
        && from != to
        && (from.is_string() || from.is_categorical() || from.is_enum())
}

/// Drops the keys that can't match a Categorical `s`, with their paired `new` values.
#[cfg_attr(not(feature = "dtype-categorical"), allow(unused_variables))]
fn drop_unused_keys(
    s: &Series,
    old: Series,
    new: Series,
    new_dtype: Option<&DataType>,
    options: CastOptions,
) -> PolarsResult<(Series, Series)> {
    #[cfg(feature = "dtype-categorical")]
    if s.dtype().is_categorical()
        && matches!(
            old.dtype(),
            DataType::Null | DataType::String | DataType::Categorical(..) | DataType::Enum(..)
        )
    {
        let known = to_known_categories(old.cast(&DataType::String)?.str()?, s.dtype())?;
        let mut kept = &known.is_not_null() | &old.is_null();
        // Keys absent from `s` are only dropped if casting `new` can add categories. Otherwise
        // `new` is cast before any of it is dropped, so that all of its values are checked.
        let may_add = new_dtype.is_some_and(|dt| cast_may_add_categories(new.dtype(), dt));
        if may_add {
            kept = &kept & &categories_present(s, &known)?;
        }
        if kept.all() {
            return Ok((known, new));
        }
        let new = match new_dtype {
            Some(dtype) if !may_add => new.cast_with_options(dtype, options)?,
            _ => new,
        };
        let new = if new.len() == 1 {
            // A single `new` value is only kept while a key is.
            new.slice(0..usize::from(kept.any()))
        } else {
            validate_new(&new, &old)?;
            new.filter(&kept)?
        };
        return Ok((known.filter(&kept)?, new));
    }
    Ok((old, new))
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
    zip_with_default(new, &mask, default)
}

/// Takes `new` where `mask` is true, else (false or null) `default`. If that cast could add
/// categories, only the `default` values used are cast to `new`'s dtype.
fn zip_with_default(new: &Series, mask: &BooleanChunked, default: &Series) -> PolarsResult<Series> {
    let mut default = default.clone();
    if cast_may_add_categories(default.dtype(), new.dtype()) {
        let unused = Series::full_null(default.name().clone(), 1, default.dtype());
        if default.len() > 1 {
            default = unused.zip_with(mask, &default)?;
        } else if mask.all_kleene() == Some(true) {
            default = unused;
        }
        default = default.cast(new.dtype())?;
    }
    new.zip_with(mask, &default)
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

    let add_mask = new.null_count() > 0;
    let joined = join_replacer(s, old, new, add_mask)?;

    let replaced = joined["__POLARS_REPLACE_NEW"].as_materialized_series();

    if replaced.null_count() == 0 {
        return Ok(replaced.clone());
    }

    let mask = if add_mask {
        joined["__POLARS_REPLACE_MASK"].bool()?.clone()
    } else {
        replaced.is_not_null()
    };
    zip_with_default(replaced, &mask, default)
}

/// General case for replacing by multiple values in strict mode
fn replace_by_multiple_strict(s: &Series, old: Series, new: Series) -> PolarsResult<Series> {
    validate_new(&new, &old)?;

    let old_has_null = old.null_count() > 0;
    let joined = join_replacer(s, old, new, true)?;

    let replaced = &joined["__POLARS_REPLACE_NEW"];
    let mask = joined["__POLARS_REPLACE_MASK"].bool()?;
    ensure_all_replaced(mask, s, old_has_null, false)?;

    Ok(replaced.as_materialized_series().clone())
}

fn join_replacer(s: &Series, old: Series, new: Series, mask: bool) -> PolarsResult<DataFrame> {
    let old = old.with_name(PlSmallStr::from_static("__POLARS_REPLACE_OLD"));
    let new = new.with_name(PlSmallStr::from_static("__POLARS_REPLACE_NEW"));

    let len = old.len();
    let mut cols = vec![old.into(), new.into()];
    if mask {
        cols.push(Column::new_scalar(
            PlSmallStr::from_static("__POLARS_REPLACE_MASK"),
            true.into(),
            len,
        ));
    }
    let replacer = DataFrame::new(len, cols)?;
    s.clone()
        .with_name(PlSmallStr::from_static("__POLARS_REPLACE_OLD"))
        .into_frame()
        .join(
            &replacer,
            ["__POLARS_REPLACE_OLD"],
            ["__POLARS_REPLACE_OLD"],
            JoinArgs {
                how: JoinType::Left,
                coalesce: JoinCoalesce::CoalesceColumns,
                nulls_equal: true,
                ..Default::default()
            },
            None,
        )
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
