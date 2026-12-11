use crate::prelude::*;
use crate::utils::{dtypes_to_supertype, try_get_supertype};

/// Determine the supertype of a collection of [`AnyValue`].
///
/// [`AnyValue`]: crate::datatypes::AnyValue
pub fn any_values_to_supertype<'a, I>(values: I) -> PolarsResult<DataType>
where
    I: IntoIterator<Item = &'a AnyValue<'a>>,
{
    Ok(any_values_to_supertype_and_n_dtypes(values)?.0)
}

/// The dtypes of a collection of [`AnyValue`]s, in first-seen order: the order can influence
/// how the Struct fields of their supertype are constructed.
#[derive(Clone, Default)]
pub(crate) struct AnyValueDtypes {
    dtypes: PlIndexSet<DataType>,
    /// Value dtypes of the empty `Map` rows whose entries have a `Null` key.
    untyped_map_values: PlIndexSet<DataType>,
}

impl AnyValueDtypes {
    pub(crate) fn insert(&mut self, av: &AnyValue) -> PolarsResult<()> {
        match av.untyped_map_value_dtype() {
            Some(value) => self.untyped_map_values.insert(value.clone()),
            None => self.dtypes.insert(av.try_dtype()?),
        };
        Ok(())
    }

    fn len(&self) -> usize {
        self.dtypes.len() + self.untyped_map_values.len()
    }

    /// The supertype, with the finest time unit(s) so that mixed-unit values can be
    /// represented without loss.
    pub(crate) fn supertype(&self) -> PolarsResult<DataType> {
        let mut supertype = dtypes_to_supertype(&self.dtypes)?;
        supertype.merge_finest_time_units_from(&self.dtypes);

        #[cfg(feature = "dtype-map")]
        if !self.untyped_map_values.is_empty() {
            let Some(map) = supertype.as_map() else {
                // No value supplies a key dtype.
                return DataType::try_new_map(DataType::Null, supertype);
            };
            let mut value = self
                .untyped_map_values
                .iter()
                .try_fold(map.value().clone(), |value, other| {
                    try_get_supertype(&value, other)
                })?;
            value.merge_finest_time_units_from(&self.untyped_map_values);
            return DataType::try_new_map(map.key().clone(), value);
        }
        Ok(supertype)
    }
}

/// Determine the supertype and the number of unique data types of a collection of [`AnyValue`].
///
/// [`AnyValue`]: crate::datatypes::AnyValue
pub fn any_values_to_supertype_and_n_dtypes<'a, I>(values: I) -> PolarsResult<(DataType, usize)>
where
    I: IntoIterator<Item = &'a AnyValue<'a>>,
{
    let mut dtypes = AnyValueDtypes::default();
    for av in values {
        dtypes.insert(av)?;
    }
    Ok((dtypes.supertype()?, dtypes.len()))
}
