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
    let (DataType::Categorical(_, mapping) | DataType::Enum(_, mapping)) = dtype else {
        polars_bail!(InvalidOperation: "expected a Categorical or Enum dtype, got {dtype}")
    };
    with_match_categorical_physical_type!(dtype.cat_physical()?, |$C| {
        let cats = lookup_categories::<$C>(ca, mapping, None);
        Ok(CategoricalChunked::<$C>::from_cats_and_dtype(cats, dtype.clone()).into_series())
    })
}

/// Whether each of the `keys` occurs in `s`, both of one Categorical or Enum dtype. The scan of
/// `s` stops once every key is found.
pub fn categories_present(s: &Series, keys: &Series) -> PolarsResult<BooleanChunked> {
    with_match_categorical_physical_type!(s.dtype().cat_physical()?, |$C| {
        let keys = keys.cat::<$C>()?.physical();
        // Per category id up to the largest key: 1 for a key, 2 once it's found.
        let mut state = vec![0u8; keys.max().map_or(0, |id| id.as_cat() as usize + 1)];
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
