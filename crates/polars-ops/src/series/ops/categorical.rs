#[cfg(feature = "replace")]
use polars_arrow::array::Array;
use polars_core::prelude::*;
#[cfg(feature = "replace")]
use polars_core::with_match_categorical_physical_type;

/// Maps each string to its category in `mapping`, without adding any: a string with no category
/// maps to `absent`, or to null if `absent` is `None`.
pub(super) fn lookup_categories<T: PolarsCategoricalType>(
    ca: &StringChunked,
    mapping: &CategoricalMapping,
    absent: Option<T::Native>,
) -> ChunkedArray<T::PolarsPhysical> {
    ca.iter()
        .map(|opt_s| opt_s.and_then(|s| mapping.get_cat(s).map(T::Native::from_cat).or(absent)))
        .collect_ca(ca.name().clone())
}

/// Converts strings to the Categorical or Enum `dtype` without adding categories: a string with
/// no category becomes null.
#[cfg(feature = "replace")]
pub(super) fn to_known_categories(ca: &StringChunked, dtype: &DataType) -> PolarsResult<Series> {
    with_match_categorical_physical_type!(dtype.cat_physical()?, |$C| {
        let cats = lookup_categories::<$C>(ca, dtype.cat_mapping()?, None);
        Ok(CategoricalChunked::<$C>::from_cats_and_dtype(cats, dtype.clone()).into_series())
    })
}

/// Whether each of the `keys` occurs in `s`, both of one Categorical or Enum dtype. The scan of
/// `s` stops once every key is found.
#[cfg(feature = "replace")]
pub(super) fn categories_present(s: &Series, keys: &Series) -> PolarsResult<BooleanChunked> {
    with_match_categorical_physical_type!(s.dtype().cat_physical()?, |$C| {
        let keys = keys.cat::<$C>()?.physical();
        let (offset, size) = keys.min_max().map_or((0, 0), |(min, max)| {
            (min.as_cat() as usize, (max.as_cat() - min.as_cat()) as usize + 1)
        });
        let physical = s.cat::<$C>()?.physical();
        let has_nulls = s.has_nulls();
        // Shared category ids can be far apart even when only a few keys are present.
        if size > keys.len().saturating_mul(8) {
            let mut missing: PlHashSet<_> = keys.iter().flatten().map(|id| id.as_cat()).collect();
            for id in physical.downcast_iter().flat_map(|arr| arr.non_null_values_iter()) {
                if missing.remove(&id.as_cat()) && missing.is_empty() {
                    break;
                }
            }
            let found = keys.iter().map(|id| id.map_or(has_nulls, |id| !missing.contains(&id.as_cat())));
            return Ok(found.map(Some).collect_ca(keys.name().clone()));
        }
        // Per category id in the key range: 1 for a key, 2 once it's found.
        let mut state = vec![0u8; size];
        keys.iter().flatten().for_each(|id| state[id.as_cat() as usize - offset] = 1);
        let mut missing = keys.len() - keys.null_count();
        'scan: for arr in physical.downcast_iter() {
            for (i, id) in arr.values().iter().enumerate() {
                if missing == 0 {
                    break 'scan;
                }
                if let Some(st) = state.get_mut((id.as_cat() as usize).wrapping_sub(offset))
                    && *st == 1
                    && arr.is_valid(i)
                {
                    *st = 2;
                    missing -= 1;
                }
            }
        }
        let found = keys.iter().map(|id| id.map_or(has_nulls, |id| state[id.as_cat() as usize - offset] == 2));
        Ok(found.map(Some).collect_ca(keys.name().clone()))
    })
}
