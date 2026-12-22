use polars_arrow::array::Array;
use polars_core::prelude::*;
use polars_core::with_match_categorical_physical_type;

/// Maps each string to its category in `mapping`, without adding any: a string with no category
/// maps to `absent`, or to null if `absent` is `None`.
pub fn lookup_categories<T: PolarsCategoricalType>(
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
pub fn to_known_categories(ca: &StringChunked, dtype: &DataType) -> PolarsResult<Series> {
    with_match_categorical_physical_type!(dtype.cat_physical()?, |$C| {
        let cats = lookup_categories::<$C>(ca, dtype.cat_mapping()?, None);
        Ok(CategoricalChunked::<$C>::from_cats_and_dtype(cats, dtype.clone()).into_series())
    })
}

/// Whether each of the `keys` occurs in `s`, both of one Categorical or Enum dtype. The scan of
/// `s` stops once every key is found.
pub fn categories_present(s: &Series, keys: &Series) -> PolarsResult<BooleanChunked> {
    with_match_categorical_physical_type!(s.dtype().cat_physical()?, |$C| {
        let keys = keys.cat::<$C>()?.physical();
        let size = keys.max().map_or(0, |id| id.as_cat() as usize + 1);
        // Shared category ids can be large even when only a few keys are present.
        if size > keys.len().saturating_mul(8) {
            let mut missing: PlHashSet<_> = keys.iter().flatten().map(|id| id.as_cat()).collect();
            for id in s.cat::<$C>()?.physical().iter().flatten() {
                missing.remove(&id.as_cat());
                if missing.is_empty() {
                    break;
                }
            }
            let has_nulls = s.has_nulls();
            let found = keys.iter().map(|id| id.map_or(has_nulls, |id| !missing.contains(&id.as_cat())));
            return Ok(found.map(Some).collect_ca(keys.name().clone()));
        }
        // Per category id: 1 for a key, 2 once it's found.
        let mut state = vec![0u8; size];
        keys.iter().flatten().for_each(|id| state[id.as_cat() as usize] = 1);
        let mut missing = keys.len() - keys.null_count();
        'scan: for arr in s.cat::<$C>()?.physical().downcast_iter() {
            for (i, id) in arr.values().iter().enumerate() {
                if missing == 0 {
                    break 'scan;
                }
                // Validity is only checked for a key, as null slots hold arbitrary ids.
                if let Some(st) = state.get_mut(id.as_cat() as usize)
                    && *st == 1
                    && arr.is_valid(i)
                {
                    *st = 2;
                    missing -= 1;
                }
            }
        }
        let has_nulls = s.has_nulls();
        let found = keys.iter().map(|id| id.map_or(has_nulls, |id| state[id.as_cat() as usize] == 2));
        Ok(found.map(Some).collect_ca(keys.name().clone()))
    })
}
