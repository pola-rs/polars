use crate::prelude::*;
use crate::utils::dtypes_to_supertype;

/// Determine the supertype of a collection of [`AnyValue`].
///
/// [`AnyValue`]: crate::datatypes::AnyValue
pub fn any_values_to_supertype<'a, I>(values: I) -> PolarsResult<DataType>
where
    I: IntoIterator<Item = &'a AnyValue<'a>>,
{
    Ok(any_values_to_supertype_and_n_dtypes(values)?.0)
}

/// Determine the supertype and the number of unique data types of a collection of [`AnyValue`].
///
/// [`AnyValue`]: crate::datatypes::AnyValue
pub fn any_values_to_supertype_and_n_dtypes<'a, I>(values: I) -> PolarsResult<(DataType, usize)>
where
    I: IntoIterator<Item = &'a AnyValue<'a>>,
{
    let (dtypes, untyped_map) = any_values_to_dtype_set(values)?;
    let supertype = values_dtypes_to_supertype(&dtypes)?;
    if let Some(err) = untyped_map
        && !supertype.is_map()
    {
        return Err(err);
    }
    let n_dtypes = dtypes.len();
    Ok((supertype, n_dtypes))
}

/// Determine the supertype of the data types of a collection of values, using the
/// finest time unit(s) so that mixed-unit values can be represented without loss.
pub(crate) fn values_dtypes_to_supertype(dtypes: &PlIndexSet<DataType>) -> PolarsResult<DataType> {
    let mut supertype = dtypes_to_supertype(dtypes)?;
    supertype.merge_finest_time_units_from(dtypes);
    Ok(supertype)
}

/// Extract the ordered set of data types from a collection of AnyValues
///
/// Retaining the order is important if the set is used to determine a supertype,
/// as this can influence how Struct fields are constructed.
///
/// An empty `Map` row whose entries have no Map dtype takes its dtype from the other values:
/// it adds nothing to the set, and its error is returned next to it.
fn any_values_to_dtype_set<'a, I>(
    values: I,
) -> PolarsResult<(PlIndexSet<DataType>, Option<PolarsError>)>
where
    I: IntoIterator<Item = &'a AnyValue<'a>>,
{
    let mut dtypes = PlIndexSet::new();
    let mut untyped_map = None;
    for av in values {
        match av.try_dtype() {
            Ok(dtype) => {
                dtypes.insert(dtype);
            },
            Err(err) if av.is_nested_null() => untyped_map = Some(err),
            Err(err) => return Err(err),
        }
    }
    Ok((dtypes, untyped_map))
}
