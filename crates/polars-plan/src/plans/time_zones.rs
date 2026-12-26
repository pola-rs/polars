//! Time zones of the timestamps that meet in a SQL operation. SQL reads a timestamp without a
//! time zone as UTC, and a result that takes timestamps of different time zones is in UTC. A cast between time
//! zones, or to or from none, keeps the instant.
use polars_core::chunked_array::cast::CastOptions;
use polars_core::prelude::*;
use polars_utils::arena::{Arena, Node};

use crate::dsl::Expr;
use crate::plans::AExpr;
#[cfg(feature = "dtype-map")]
use crate::plans::{AExprBuilder, ExprIR, IRFunctionExpr, IRListFunction, IRMapFunction};

/// `dtypes`, the types of values that take one type, each with its timestamps in the time zone
/// they share, or in UTC where they differ. Timestamps in nested types align with those in the
/// same place of the other types. Time units stay as they are. `None` if nothing changes.
pub fn align_time_zones(dtypes: &[DataType]) -> Option<Vec<DataType>> {
    if dtypes.iter().all(|dtype| *dtype == dtypes[0]) {
        return None;
    }
    let mut aligned = dtypes.to_vec();
    align(&mut aligned);
    (aligned != dtypes).then_some(aligned)
}

/// The types of the operands of a comparison or a subtraction, one of them with the time zones
/// of the other. An operand that reads no columns takes those of the other, else a timestamp
/// without a time zone stays as it is, so that a filter on a column is not a filter on a cast of
/// it. `None` if nothing changes.
pub fn align_operand_time_zones(
    left: &DataType,
    right: &DataType,
    left_is_constant: bool,
    right_is_constant: bool,
) -> Option<(DataType, DataType)> {
    if left == right {
        return None;
    }
    let cast_left = if left_is_constant != right_is_constant {
        left_is_constant
    } else {
        has_time_zone(left) && !has_time_zone(right)
    };
    if cast_left {
        let aligned = with_time_zones_of(left, right);
        (aligned != *left).then(|| (aligned, right.clone()))
    } else {
        let aligned = with_time_zones_of(right, left);
        (aligned != *right).then(|| (left.clone(), aligned))
    }
}

/// `dtype` with the time zones that `other` has in the same places.
pub fn with_time_zones_of(dtype: &DataType, other: &DataType) -> DataType {
    match (dtype, other) {
        (DataType::Datetime(unit, _), DataType::Datetime(_, zone)) => {
            DataType::Datetime(*unit, zone.clone())
        },
        (DataType::List(inner), other) if let Some(other) = other.inner_dtype() => {
            DataType::List(Box::new(with_time_zones_of(inner, other)))
        },
        #[cfg(feature = "dtype-array")]
        (DataType::Array(inner, width), other) if let Some(other) = other.inner_dtype() => {
            DataType::Array(Box::new(with_time_zones_of(inner, other)), *width)
        },
        #[cfg(feature = "dtype-map")]
        (DataType::Map(key, value), DataType::Map(other_key, other_value)) => DataType::Map(
            Box::new(with_time_zones_of(key, other_key)),
            Box::new(with_time_zones_of(value, other_value)),
        ),
        #[cfg(feature = "dtype-struct")]
        (DataType::Struct(fields), DataType::Struct(other)) => {
            let fields = fields.iter().map(|(name, dtype)| {
                let dtype = match other.get(name) {
                    Some(other) => with_time_zones_of(dtype, other),
                    None => dtype.clone(),
                };
                Field::new(name.clone(), dtype)
            });
            DataType::Struct(Arc::new(Schema::from_iter(fields)))
        },
        _ => dtype.clone(),
    }
}

/// Whether values of `dtype` are or hold timestamps.
pub fn holds_timestamp(dtype: &DataType) -> bool {
    holds(dtype, &|dtype| dtype.is_datetime())
}

/// Whether values of `dtype` are or hold timestamps with a time zone.
fn has_time_zone(dtype: &DataType) -> bool {
    holds(dtype, &|dtype| {
        matches!(dtype, DataType::Datetime(_, Some(_)))
    })
}

fn holds(dtype: &DataType, predicate: &dyn Fn(&DataType) -> bool) -> bool {
    match dtype {
        #[cfg(feature = "dtype-struct")]
        DataType::Struct(fields) => fields.iter_values().any(|dtype| holds(dtype, predicate)),
        #[cfg(feature = "dtype-map")]
        DataType::Map(key, value) => holds(key, predicate) || holds(value, predicate),
        dtype => {
            predicate(dtype)
                || dtype
                    .inner_dtype()
                    .is_some_and(|dtype| holds(dtype, predicate))
        },
    }
}

/// `expr`, of type `from`, cast to `to`, its type as [`align_time_zones`] gives it.
pub fn cast_time_zone(expr: Expr, from: &DataType, to: &DataType) -> Expr {
    if from == to {
        return expr;
    }
    #[cfg(feature = "dtype-map")]
    if let Some(entries) = realigned_map_entries(from, to) {
        return expr.map_().entries().cast(entries).list().to_map();
    }
    expr.cast(to.clone())
}

/// [`cast_time_zone`] of a lowered expression.
pub fn cast_time_zone_node(
    expr: Node,
    from: &DataType,
    to: &DataType,
    arena: &mut Arena<AExpr>,
) -> Node {
    if from == to {
        return expr;
    }
    let cast = |expr: Node, dtype: DataType, arena: &mut Arena<AExpr>| {
        arena.add(AExpr::Cast {
            expr,
            dtype,
            options: CastOptions::NonStrict,
        })
    };
    #[cfg(feature = "dtype-map")]
    if let Some(entries_dtype) = realigned_map_entries(from, to) {
        let map = ExprIR::from_node(expr, arena);
        let entries = IRFunctionExpr::MapExpr(IRMapFunction::Entries);
        let entries = AExprBuilder::function(vec![map], entries, arena).node();
        let entries = ExprIR::from_node(cast(entries, entries_dtype, arena), arena);
        let to_map = IRFunctionExpr::ListExpr(IRListFunction::ToMap);
        return AExprBuilder::function(vec![entries], to_map, arena).node();
    }
    cast(expr, to.clone(), arena)
}

/// The type of the entries of the map `to`, if its keys differ from those of `from`: a map cast
/// does not cast keys, so the map is built from its cast entries.
#[cfg(feature = "dtype-map")]
fn realigned_map_entries(from: &DataType, to: &DataType) -> Option<DataType> {
    let ((from_key, _), (to_key, _)) = (from.as_map()?, to.as_map()?);
    (from_key != to_key).then(|| to.map_storage_dtype())?
}

fn align(dtypes: &mut [DataType]) {
    let mut zones = dtypes.iter().filter_map(|dtype| match dtype {
        DataType::Datetime(_, zone) => Some(zone),
        _ => None,
    });
    let differ = zones
        .next()
        .is_some_and(|first| zones.any(|zone| zone != first));
    if differ {
        for dtype in dtypes.iter_mut() {
            if let DataType::Datetime(_, zone) = dtype {
                *zone = Some(TimeZone::UTC);
            }
        }
    }

    align_inner(dtypes, DataType::inner_dtype, |dtype, inner| match dtype {
        #[cfg(feature = "dtype-array")]
        DataType::Array(_, width) => DataType::Array(Box::new(inner), *width),
        _ => DataType::List(Box::new(inner)),
    });
    #[cfg(feature = "dtype-map")]
    {
        align_inner(
            dtypes,
            |dtype| dtype.as_map().map(|(key, _)| key),
            |dtype, key| DataType::Map(Box::new(key), Box::new(dtype.as_map().unwrap().1.clone())),
        );
        align_inner(
            dtypes,
            |dtype| dtype.as_map().map(|(_, value)| value),
            |dtype, value| {
                DataType::Map(Box::new(dtype.as_map().unwrap().0.clone()), Box::new(value))
            },
        );
    }
    #[cfg(feature = "dtype-struct")]
    align_fields(dtypes);
}

/// Aligns the fields of the structs in `dtypes` by name.
#[cfg(feature = "dtype-struct")]
fn align_fields(dtypes: &mut [DataType]) {
    // For each field that holds timestamps, the index of each struct it is in and its type there.
    let mut fields: PlIndexMap<&PlSmallStr, (Vec<usize>, Vec<DataType>)> = PlIndexMap::default();
    for (i, dtype) in dtypes.iter().enumerate() {
        let DataType::Struct(schema) = dtype else {
            continue;
        };
        for (name, dtype) in schema.iter().filter(|(_, dtype)| holds_timestamp(dtype)) {
            let (indexes, field_dtypes) = fields.entry(name).or_default();
            indexes.push(i);
            field_dtypes.push(dtype.clone());
        }
    }
    let mut changes: Vec<Vec<(PlSmallStr, DataType)>> = vec![Vec::new(); dtypes.len()];
    for (name, (indexes, field_dtypes)) in fields {
        let Some(aligned) = align_time_zones(&field_dtypes) else {
            continue;
        };
        for ((i, from), to) in indexes.into_iter().zip(&field_dtypes).zip(aligned) {
            if *from != to {
                changes[i].push((name.clone(), to));
            }
        }
    }
    for (dtype, changes) in dtypes.iter_mut().zip(changes) {
        if let DataType::Struct(schema) = dtype {
            for (name, field_dtype) in changes {
                Arc::make_mut(schema).set_dtype(&name, field_dtype);
            }
        }
    }
}

/// Aligns the types that `inner` gives, each put back in its own type by `with_inner`.
fn align_inner(
    dtypes: &mut [DataType],
    inner: impl Fn(&DataType) -> Option<&DataType>,
    with_inner: impl Fn(&DataType, DataType) -> DataType,
) {
    let (indexes, mut aligned): (Vec<usize>, Vec<DataType>) = dtypes
        .iter()
        .enumerate()
        .filter_map(|(i, dtype)| Some((i, inner(dtype).filter(|d| holds_timestamp(d))?.clone())))
        .unzip();
    if aligned.len() < 2 {
        return;
    }
    align(&mut aligned);
    for (i, dtype) in indexes.into_iter().zip(aligned) {
        dtypes[i] = with_inner(&dtypes[i], dtype);
    }
}
