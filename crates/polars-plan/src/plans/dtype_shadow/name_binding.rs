use polars_core::prelude::{DataType, InitHashMaps, PlIndexSet, PlSmallStr};

use crate::dsl::Selector;

pub(super) const MAX_OUTPUTS: usize = 32;
pub(super) const MAX_METADATA: usize = 16 * 1024;
const MAX_DTYPE_DEPTH: usize = 8;

pub(super) enum Selection<'a> {
    Wildcard,
    Names {
        names: &'a [PlSmallStr],
        source_order: bool,
    },
    Except(&'a PlSmallStr),
}

impl<'a> Selection<'a> {
    pub(super) fn simple(selector: &'a Selector, source_order: bool) -> Option<Self> {
        match selector {
            Selector::Wildcard => Some(Self::Wildcard),
            Selector::ByName {
                names,
                strict: true,
            } => Some(Self::Names {
                names,
                source_order,
            }),
            _ => None,
        }
    }

    pub(super) fn bind(
        self,
        source: impl ExactSizeIterator<Item = &'a PlSmallStr>,
        contains: impl Fn(&PlSmallStr) -> bool,
    ) -> Option<Vec<&'a PlSmallStr>> {
        match self {
            Self::Wildcard if source.len() <= MAX_OUTPUTS => Some(source.collect()),
            Self::Except(key) if source.len() <= MAX_OUTPUTS && contains(key) => {
                Some(source.filter(|name| *name != key).collect())
            },
            Self::Names {
                names,
                source_order,
            } if names.len() <= MAX_OUTPUTS => {
                let mut wanted = PlIndexSet::with_capacity(names.len());
                if !names.iter().all(|n| wanted.insert(n)) {
                    return None;
                }
                if source_order {
                    // This branch is only used for fields of a metadata-bounded Struct.
                    let hits: Vec<_> = source.filter(|n| wanted.contains(n)).collect();
                    (hits.len() == names.len()).then_some(hits)
                } else {
                    names.iter().all(contains).then(|| names.iter().collect())
                }
            },
            _ => None,
        }
    }
}

pub(super) fn bound_metadata(dtype: &DataType, depth: usize, budget: &mut usize) -> Option<()> {
    use DataType::*;
    if depth > MAX_DTYPE_DEPTH {
        return None;
    }
    *budget = budget.checked_sub(32)?;
    match dtype {
        Unknown(_) => return None,
        List(inner) => bound_metadata(inner, depth + 1, budget)?,
        #[cfg(feature = "dtype-array")]
        Array(inner, _) => bound_metadata(inner, depth + 1, budget)?,
        #[cfg(feature = "dtype-struct")]
        Struct(fields) => {
            for field in fields {
                *budget = budget.checked_sub(field.name().len())?;
                bound_metadata(field.dtype(), depth + 1, budget)?;
            }
        },
        #[cfg(feature = "dtype-map")]
        Map(key, value) => {
            bound_metadata(key, depth + 1, budget)?;
            bound_metadata(value, depth + 1, budget)?;
        },
        Datetime(_, Some(zone)) => *budget = budget.checked_sub(zone.as_str().len())?,
        Boolean
        | String
        | Binary
        | BinaryOffset
        | Null
        | Date
        | Time
        | Datetime(_, None)
        | Duration(_) => {},
        #[cfg(feature = "dtype-decimal")]
        Decimal(..) => {},
        dt if dt.is_primitive_numeric() => {},
        _ => return None,
    }
    Some(())
}
