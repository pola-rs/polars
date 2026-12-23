use polars_core::chunked_array::cast::CastOptions;
use polars_core::prelude::*;
use polars_core::utils::try_get_supertype;
use polars_defs::join::{JoinArgs, JoinType};
use polars_error::polars_ensure;

#[cfg(feature = "dtype-categorical")]
use super::categorical::{categories_present, to_known_categories};
use crate::frame::join::*;
use crate::prelude::*;

const KEY: PlSmallStr = PlSmallStr::from_static("__POLARS_REPLACE_OLD");
const VALUE: PlSmallStr = PlSmallStr::from_static("__POLARS_REPLACE_NEW");
const MATCHED: PlSmallStr = PlSmallStr::from_static("__POLARS_REPLACE_MASK");

fn prepare_replacements(
    fnname: &str,
    s: &Series,
    old: &ListChunked,
    new: &ListChunked,
    default: Option<&Series>,
) -> PolarsResult<(Series, Series)> {
    let mut length = s.len();
    let args = [
        ("old", old.len()),
        ("new", new.len()),
        ("default", default.map_or(1, |d| d.len())),
    ];
    for (i, (name, len)) in args.into_iter().enumerate() {
        if length == 1 {
            length = len;
        } else if len != 1 && len != length {
            polars_bail!(
                length_mismatch = fnname,
                len,
                length,
                argument = name,
                argument_idx = i + 1
            );
        }
    }
    polars_ensure!(
        old.len() == 1 && new.len() == 1,
        nyi = "`{fnname}` with a replacement pattern per row"
    );
    let options = ExplodeOptions {
        empty_as_null: false,
        keep_nulls: true,
    };
    let old = old.explode(options)?;
    let new = new.explode(options)?;
    // Check the original mapping before dropping any keys and their paired values.
    if !old.is_empty() {
        polars_ensure!(
            old.n_unique()? == old.len(),
            InvalidOperation: "`old` input for `replace` must not contain duplicates"
        );
        polars_ensure!(
            new.len() == 1 || new.len() == old.len(),
            InvalidOperation: "`new` input for `replace` must have the same length as `old` or have length 1"
        );
    }
    Ok((old, new))
}

/// Replace values by different values of the same data type.
pub fn replace(s: &Series, old: &ListChunked, new: &ListChunked) -> PolarsResult<Series> {
    let (old, new) = prepare_replacements("replace", s, old, new, None)?;
    let (old, new) = cast_replacements(s, old, new, Some(s.dtype()), CastOptions::Strict)?;
    if old.is_empty() {
        return Ok(s.clone());
    }

    replace_values(s, old, new, Some(s))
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
    let (old, new) = prepare_replacements("replace_strict", s, old, new, Some(default))?;
    let had_keys = !old.is_empty();
    let was_multi = new.len() > 1;

    polars_ensure!(
        default.len() == s.len() || default.len() == 1,
        InvalidOperation: "`default` input for `replace_strict` must have the same length as the input or have length 1"
    );

    let mut return_dtype = match return_dtype {
        Some(dtype) => dtype,
        None => try_get_supertype(new.dtype(), default.dtype())?,
    };
    let cast_default = !cast_may_add_categories(default.dtype(), &return_dtype);
    let default = if cast_default {
        &default.cast(&return_dtype)?
    } else {
        default
    };
    let (old, new) = cast_replacements(s, old, new, Some(&return_dtype), CastOptions::NonStrict)?;
    if s.is_empty() && had_keys && was_multi {
        return Ok(Series::new_empty(s.name().clone(), new.dtype()));
    }
    if old.is_empty() {
        if had_keys && cast_default {
            return_dtype = try_get_supertype(new.dtype(), default.dtype())?;
        }
        if s.is_empty() && !cast_default {
            return Ok(Series::new_empty(s.name().clone(), &return_dtype));
        }
        return default.cast(&return_dtype)?.broadcast_owned_to(s.len());
    }

    // A fully matched join would return the replacement without coercing it to the default.
    if was_multi
        && new.len() == 1
        && new.dtype() != default.dtype()
        && !new.has_nulls()
        && s.equal_missing(&old)?.all()
    {
        return new.broadcast_owned_to(s.len());
    }
    replace_values(s, old, new, Some(default))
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
    let (old, new) = prepare_replacements("replace_strict", s, old, new, None)?;

    if old.is_empty() {
        polars_ensure!(
            s.len() == s.null_count(),
            InvalidOperation: "must specify which values to replace"
        );
        return Ok(s.clone());
    }

    // Extra check because strict_cast is too permissive, e.g. allows string -> struct cast.
    if old.dtype().can_cast_to(s.dtype()) != Some(true) {
        polars_bail!(
            InvalidOperation: "cannot use values of type `{}` to replace values in a column of type `{}`",
            old.dtype(),
            s.dtype()
        )
    }

    let (old, new) = cast_replacements(s, old, new, return_dtype.as_ref(), CastOptions::Strict)?;
    replace_values(s, old, new, None)
}

/// Whether a cast can add categories. False for nested dtypes, which are cast in full to check them.
fn cast_may_add_categories(from: &DataType, to: &DataType) -> bool {
    to.is_categorical()
        && from != to
        && (from.is_string() || from.is_categorical() || from.is_enum())
}

/// Cast a mapping without adding unused categories or skipping validation of other values.
fn cast_replacements(
    s: &Series,
    old: Series,
    new: Series,
    new_dtype: Option<&DataType>,
    options: CastOptions,
) -> PolarsResult<(Series, Series)> {
    if old.is_empty() {
        return Ok((old, new));
    }
    let cast_new = |new: Series| match new_dtype {
        Some(dtype) => new.cast_with_options(dtype, options),
        None => Ok(new),
    };

    #[cfg(feature = "dtype-categorical")]
    if s.dtype().is_categorical()
        && matches!(
            old.dtype(),
            DataType::Null | DataType::String | DataType::Categorical(..) | DataType::Enum(..)
        )
    {
        let may_add = new_dtype.is_some_and(|dt| cast_may_add_categories(new.dtype(), dt));
        let known = if old.dtype() == s.dtype() {
            old.clone()
        } else {
            to_known_categories(old.cast(&DataType::String)?.str()?, s.dtype())?
        };
        // Unknown strings map to null, but an original null key can still match.
        let has_unknown = known.null_count() > old.null_count();
        let known_keys = || &known.is_not_null() | &old.is_null();
        let kept = match (has_unknown, may_add) {
            (false, false) => return Ok((known, cast_new(new)?)),
            (true, false) => known_keys(),
            (_, true) if !has_unknown || !s.has_nulls() => categories_present(s, &known)?,
            (_, true) => &known_keys() & &categories_present(s, &known)?,
        };
        if kept.all() {
            return Ok((known, cast_new(new)?));
        }
        let old = known.filter(&kept)?;
        let filter = |new: Series| match new.len() {
            1 if old.is_empty() => Ok(new.clear()),
            1 => Ok(new),
            _ => new.filter(&kept),
        };
        let new = if may_add {
            cast_new(filter(new)?)?
        } else {
            filter(cast_new(new)?)?
        };
        return Ok((old, new));
    }

    Ok((old.strict_cast(s.dtype())?, cast_new(new)?))
}

/// Dispatches between a single replacement and a join. An absent default means strict mode.
fn replace_values(
    s: &Series,
    old: Series,
    new: Series,
    default: Option<&Series>,
) -> PolarsResult<Series> {
    if new.len() == 1 {
        let mut mask = get_replacement_mask(s, &old)?;
        if let Some(default) = default {
            if old.has_nulls() {
                mask = mask.fill_null_with_values(true)?;
            }
            return zip_with_default(&new, &mask, default);
        }
        ensure_all_replaced(&mask, s, old.has_nulls())?;
        if !mask.has_nulls() {
            return Ok(new.new_from_index(0, s.len()));
        }
        // Broadcasting before masking would copy even large lists into null rows.
        let nulls = Series::full_null(new.name().clone(), s.len(), new.dtype());
        return new.zip_with(&mask, &nulls);
    }

    let old_has_null = old.has_nulls();
    let add_mask = new.has_nulls();
    let joined = join_replacer(s, old, new, add_mask)?;
    let replaced = joined[VALUE.as_str()].as_materialized_series();
    if !replaced.has_nulls() {
        return Ok(replaced.clone());
    }
    let mask = if add_mask {
        joined[MATCHED.as_str()].bool()?
    } else {
        &replaced.is_not_null()
    };
    if let Some(default) = default {
        zip_with_default(replaced, mask, default)
    } else {
        ensure_all_replaced(mask, s, old_has_null)?;
        Ok(replaced.clone())
    }
}

/// Takes `new` where `mask` is true, else (false or null) `default`. If that cast could add
/// categories, only the `default` values used are cast to `new`'s dtype.
fn zip_with_default(new: &Series, mask: &BooleanChunked, default: &Series) -> PolarsResult<Series> {
    if new.len() == 1 && new.dtype().is_list() && default.len() == 1 {
        if default.has_nulls() {
            return new.zip_with(mask, &default.new_from_index(0, mask.len()));
        }
        if new.has_nulls() {
            return new.new_from_index(0, mask.len()).zip_with(mask, default);
        }
    }
    if !cast_may_add_categories(default.dtype(), new.dtype()) {
        return new.zip_with(mask, default);
    }
    let used = if default.len() > 1 {
        &Series::full_null(default.name().clone(), 1, default.dtype()).zip_with(mask, default)?
    } else if mask.all_kleene() == Some(true) {
        return Ok(new.broadcast_to(mask.len())?.into_owned());
    } else {
        default
    };
    new.zip_with(mask, &used.cast(new.dtype())?)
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

fn join_replacer(s: &Series, old: Series, new: Series, mask: bool) -> PolarsResult<DataFrame> {
    let len = old.len();
    let mut cols = vec![old.with_name(KEY).into(), new.with_name(VALUE).into()];
    if mask {
        cols.push(Column::new_scalar(MATCHED, true.into(), len));
    }
    let replacer = DataFrame::new(len, cols)?;
    let input = s.clone().with_name(KEY).into_frame();
    let args = JoinArgs {
        how: JoinType::Left,
        nulls_equal: true,
        ..Default::default()
    };
    input.join(&replacer, [KEY], [KEY], args, None)
}

/// Ensure that all values were replaced.
fn ensure_all_replaced(mask: &BooleanChunked, s: &Series, old_has_null: bool) -> PolarsResult<()> {
    let expected_nulls = if old_has_null { 0 } else { s.null_count() };
    polars_ensure!(
        mask.num_trues() == s.len() - expected_nulls,
        InvalidOperation: "incomplete mapping specified for `replace_strict`\n\nHint: Pass a `default` value to set unmapped values."
    );
    Ok(())
}
