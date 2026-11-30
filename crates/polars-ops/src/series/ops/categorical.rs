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
