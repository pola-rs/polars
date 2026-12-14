use polars_core::prelude::{
    AnyValue, BooleanChunked, Column, DataType, IdxCa, Int64Chunked, IntoColumn, IntoSeries,
    NewChunkedArray, Series, UInt64Chunked,
};
use polars_core::series::IsSorted;
use polars_error::PolarsResult;
use polars_utils::IdxSize;
use polars_utils::pl_str::PlSmallStr;

pub static POLARS_IPC_METADATA_KEY: &str = "__POLARS_IPC_METADATA";

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PlIpcMetadata {
    /// Cumulative length including the current record batch.
    pub record_batch_cum_len: Vec<IdxSize>,
    /// The footer statistics: the minimum, maximum and null count per record batch, for the
    /// columns that have them.
    #[cfg_attr(
        feature = "serde",
        serde(
            default,
            skip_serializing_if = "Vec::is_empty",
            deserialize_with = "deserialize_column_statistics"
        )
    )]
    pub column_statistics: Vec<PlIpcColumnStatistics>,
}

/// The statistics of one column. Each list has one entry per record batch, so the three lists
/// have the same length.
///
/// A record batch whose statistics are unknown has a null in all three lists. A record batch
/// whose values are all null has a null minimum and maximum, and its length as null count.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(try_from = "RawColumnStatistics")
)]
pub struct PlIpcColumnStatistics {
    name: PlSmallStr,
    /// The smallest non-null value, as its physical value, e.g. days since the epoch for a Date.
    min: Vec<Option<PlIpcValue>>,
    /// The largest non-null value, as its physical value.
    max: Vec<Option<PlIpcValue>>,
    null_count: Vec<Option<IdxSize>>,
}

/// The statistics of one column as stored, before the lengths of the lists are checked.
#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct RawColumnStatistics {
    name: PlSmallStr,
    min: Vec<Option<PlIpcValue>>,
    max: Vec<Option<PlIpcValue>>,
    null_count: Vec<Option<IdxSize>>,
}

#[cfg(feature = "serde")]
impl TryFrom<RawColumnStatistics> for PlIpcColumnStatistics {
    type Error = &'static str;

    fn try_from(raw: RawColumnStatistics) -> Result<Self, Self::Error> {
        let RawColumnStatistics {
            name,
            min,
            max,
            null_count,
        } = raw;
        if min.len() != null_count.len() || max.len() != null_count.len() {
            return Err("the statistics lists of a column differ in length");
        }
        Ok(Self {
            name,
            min,
            max,
            null_count,
        })
    }
}

/// A physical value, written as a plain JSON boolean or integer. The dtype is the one of the
/// column in the file schema.
///
/// An integer that fits an `i64` is always `Int`, so that it reads back as written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(untagged)
)]
pub enum PlIpcValue {
    Bool(bool),
    Int(i64),
    UInt(u64),
}

/// The statistics of one column in one record batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PlIpcBatchStatistics {
    /// The smallest non-null value. `None` if all values are null.
    pub min: Option<PlIpcValue>,
    /// The largest non-null value. `None` if all values are null.
    pub max: Option<PlIpcValue>,
    pub null_count: IdxSize,
}

impl PlIpcBatchStatistics {
    /// Whether the writer stores statistics for columns of `dtype`: integers of up to 64 bits,
    /// the temporal dtypes and Boolean.
    ///
    /// The footer holds plain JSON integers, which 128-bit integers and decimals can exceed.
    /// Floats are left out, as their minimum and maximum skip NaN, which predicates do not.
    /// Strings and binary are left out to keep the footer small.
    pub fn supports_dtype(dtype: &DataType) -> bool {
        use DataType as D;
        matches!(
            dtype,
            D::Boolean
                | D::Int8
                | D::Int16
                | D::Int32
                | D::Int64
                | D::UInt8
                | D::UInt16
                | D::UInt32
                | D::UInt64
                | D::Date
                | D::Datetime(_, _)
                | D::Duration(_)
                | D::Time
        )
    }

    /// The minimum, maximum and null count of `column`.
    ///
    /// The minimum and maximum are computed from the values, also for a column with its sorted
    /// flag set. A wrong flag would otherwise store wrong statistics in the file, and readers
    /// that skip record batches by them would drop rows.
    pub fn from_column(column: &Column) -> PolarsResult<Self> {
        let mut column = column.clone();
        column.set_sorted_flag(IsSorted::Not);
        Ok(Self {
            min: PlIpcValue::from_any_value(column.min_reduce()?.value().clone()),
            max: PlIpcValue::from_any_value(column.max_reduce()?.value().clone()),
            null_count: column.null_count() as IdxSize,
        })
    }
}

impl PlIpcValue {
    /// The physical value of `value`. `None` for a null, or a dtype without statistics.
    fn from_any_value(value: AnyValue) -> Option<Self> {
        use AnyValue as A;
        Some(match value.to_physical() {
            A::Boolean(v) => Self::Bool(v),
            A::Int8(v) => Self::Int(v.into()),
            A::Int16(v) => Self::Int(v.into()),
            A::Int32(v) => Self::Int(v.into()),
            A::Int64(v) => Self::Int(v),
            A::UInt8(v) => Self::Int(v.into()),
            A::UInt16(v) => Self::Int(v.into()),
            A::UInt32(v) => Self::Int(v.into()),
            A::UInt64(v) => i64::try_from(v).map_or(Self::UInt(v), Self::Int),
            _ => return None,
        })
    }
}

impl PlIpcColumnStatistics {
    /// The statistics of column `name`, for no record batches yet.
    pub fn new(name: PlSmallStr) -> Self {
        Self {
            name,
            min: Vec::new(),
            max: Vec::new(),
            null_count: Vec::new(),
        }
    }

    pub fn name(&self) -> &PlSmallStr {
        &self.name
    }

    /// The smallest non-null value of each record batch.
    pub fn min(&self) -> &[Option<PlIpcValue>] {
        &self.min
    }

    /// The largest non-null value of each record batch.
    pub fn max(&self) -> &[Option<PlIpcValue>] {
        &self.max
    }

    /// The null count of each record batch.
    pub fn null_count(&self) -> &[Option<IdxSize>] {
        &self.null_count
    }

    /// Appends the statistics of the next record batch, `None` if they are unknown.
    pub fn push(&mut self, statistics: Option<PlIpcBatchStatistics>) {
        self.min.push(statistics.and_then(|s| s.min));
        self.max.push(statistics.and_then(|s| s.max));
        self.null_count.push(statistics.map(|s| s.null_count));
    }

    /// The number of record batches that have an entry.
    pub fn num_record_batches(&self) -> usize {
        self.null_count.len()
    }

    /// The minimum, maximum and null count, the first two as columns of `dtype`, the dtype of
    /// the column in the file.
    ///
    /// `None` if the writer does not store statistics for `dtype`, or a value does not fit
    /// `dtype`.
    pub fn to_columns(&self, dtype: &DataType) -> Option<[Column; 3]> {
        if !PlIpcBatchStatistics::supports_dtype(dtype) {
            return None;
        }
        let min = values_to_column(&self.min, dtype)?;
        let max = values_to_column(&self.max, dtype)?;
        let null_count =
            IdxCa::from_iter_options(PlSmallStr::EMPTY, self.null_count.iter().copied())
                .into_column();
        Some([min, max, null_count])
    }
}

/// `values` as a column of `dtype`. `None` if a value does not fit `dtype`.
fn values_to_column(values: &[Option<PlIpcValue>], dtype: &DataType) -> Option<Column> {
    use PlIpcValue as V;

    let as_bool = |v: &Option<V>| match v {
        None => Some(None),
        Some(V::Bool(b)) => Some(Some(*b)),
        Some(_) => None,
    };
    let as_i64 = |v: &Option<V>| match v {
        None => Some(None),
        Some(V::Int(i)) => Some(Some(*i)),
        Some(_) => None,
    };
    let as_u64 = |v: &Option<V>| match v {
        None => Some(None),
        Some(V::Int(i)) => u64::try_from(*i).ok().map(Some),
        Some(V::UInt(u)) => Some(Some(*u)),
        Some(V::Bool(_)) => None,
    };

    let physical: Series = if dtype.is_bool() {
        let values: Vec<Option<bool>> = values.iter().map(as_bool).collect::<Option<_>>()?;
        BooleanChunked::from_iter_options(PlSmallStr::EMPTY, values.into_iter()).into_series()
    } else if let Some(values) = values.iter().map(as_i64).collect::<Option<Vec<_>>>() {
        Int64Chunked::from_iter_options(PlSmallStr::EMPTY, values.into_iter()).into_series()
    } else {
        let values: Vec<Option<u64>> = values.iter().map(as_u64).collect::<Option<_>>()?;
        UInt64Chunked::from_iter_options(PlSmallStr::EMPTY, values.into_iter()).into_series()
    };
    // Checks the range of the physical dtype, e.g. Int32 for a Date, then reinterprets.
    let column = physical
        .strict_cast(&dtype.to_physical())
        .ok()?
        .cast(dtype)
        .ok()?;
    Some(column.into_column())
}

impl PlIpcMetadata {
    /// Reads the Polars metadata out of an already parsed IPC footer.
    ///
    /// `None` for a file that was not written by Polars, or whose Polars metadata
    /// cannot be parsed or is inconsistent with the file.
    pub fn from_ipc_footer(metadata: &polars_arrow::io::ipc::read::FileMetadata) -> Option<Self> {
        let raw = metadata
            .custom_metadata
            .as_ref()?
            .get(POLARS_IPC_METADATA_KEY)?;
        Self::from_json(raw, metadata.blocks.len())
    }

    /// Parses the Polars metadata of a file with `num_record_batches` record batches.
    ///
    /// The statistics of a column that do not parse or have the wrong number of record batches
    /// are dropped on their own, as the row counts are still usable.
    pub fn from_json(raw: &str, num_record_batches: usize) -> Option<Self> {
        #[cfg(feature = "serde")]
        {
            let mut md = serde_json::from_str::<Self>(raw)
                .ok()
                // Older writers also counted dictionary batches, ignore such metadata.
                .filter(|md| md.record_batch_cum_len.len() == num_record_batches)?;
            md.column_statistics
                .retain(|c| c.num_record_batches() == num_record_batches);
            Some(md)
        }
        #[cfg(not(feature = "serde"))]
        {
            let _ = (raw, num_record_batches);
            None
        }
    }

    /// Total number of rows over all record batches.
    pub fn num_rows(&self) -> Option<IdxSize> {
        self.record_batch_cum_len.last().copied()
    }
}

/// Deserializes each column's statistics on its own, dropping those that do not parse.
#[cfg(feature = "serde")]
fn deserialize_column_statistics<'de, D>(
    deserializer: D,
) -> Result<Vec<PlIpcColumnStatistics>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    use serde::Deserialize;

    // Any JSON value parses, so a bad value leaves the rest of the metadata readable.
    let serde_json::Value::Array(columns) = serde_json::Value::deserialize(deserializer)? else {
        return Ok(Vec::new());
    };
    Ok(columns
        .into_iter()
        .filter_map(|c| serde_json::from_value(c).ok())
        .collect())
}

#[cfg(all(test, feature = "serde"))]
mod tests {
    use super::*;

    fn known(min: i64, max: i64, null_count: IdxSize) -> Option<PlIpcBatchStatistics> {
        Some(PlIpcBatchStatistics {
            min: Some(PlIpcValue::Int(min)),
            max: Some(PlIpcValue::Int(max)),
            null_count,
        })
    }

    /// Statistics of `a` over three record batches: one with values, one unknown, and one of
    /// 5 rows that are all null.
    fn metadata() -> PlIpcMetadata {
        let mut a = PlIpcColumnStatistics::new("a".into());
        a.push(known(0, 9, 0));
        a.push(None);
        a.push(Some(PlIpcBatchStatistics {
            min: None,
            max: None,
            null_count: 5,
        }));
        PlIpcMetadata {
            record_batch_cum_len: vec![10, 20, 25],
            column_statistics: vec![a],
        }
    }

    #[test]
    fn pl_ipc_metadata_statistics_roundtrip() {
        let md = metadata();
        let raw = serde_json::to_string(&md).unwrap();
        assert_eq!(
            raw,
            r#"{"record_batch_cum_len":[10,20,25],"column_statistics":[{"name":"a","min":[0,null,null],"max":[9,null,null],"null_count":[0,null,5]}]}"#
        );
        assert_eq!(PlIpcMetadata::from_json(&raw, 3), Some(md));
    }

    #[test]
    fn pl_ipc_metadata_statistics_to_columns() {
        let [min, max, null_count] = metadata().column_statistics[0]
            .to_columns(&DataType::Int64)
            .unwrap();
        assert_eq!(min.dtype(), &DataType::Int64);
        let values = |c: &Column| c.i64().unwrap().iter().collect::<Vec<_>>();
        assert_eq!(values(&min), [Some(0), None, None]);
        assert_eq!(values(&max), [Some(9), None, None]);
        let null_count: Vec<_> = null_count.idx().unwrap().iter().collect();
        assert_eq!(null_count, [Some(0), None, Some(5)]);
    }

    #[test]
    fn pl_ipc_metadata_large_unsigned_roundtrip() {
        let mut c = PlIpcColumnStatistics::new("c".into());
        c.push(Some(PlIpcBatchStatistics {
            min: PlIpcValue::from_any_value(AnyValue::UInt64(7)),
            max: PlIpcValue::from_any_value(AnyValue::UInt64(u64::MAX)),
            null_count: 0,
        }));
        assert_eq!(c.min(), [Some(PlIpcValue::Int(7))]);
        let md = PlIpcMetadata {
            record_batch_cum_len: vec![2],
            column_statistics: vec![c],
        };
        let raw = serde_json::to_string(&md).unwrap();
        assert!(raw.contains(&format!("\"max\":[{}]", u64::MAX)), "{raw}");
        let md2 = PlIpcMetadata::from_json(&raw, 1).unwrap();
        assert_eq!(md2, md);
        let [min, max, _] = md2.column_statistics[0]
            .to_columns(&DataType::UInt64)
            .unwrap();
        assert_eq!(min.u64().unwrap().get(0), Some(7));
        assert_eq!(max.u64().unwrap().get(0), Some(u64::MAX));
    }

    #[test]
    fn pl_ipc_metadata_values_not_fitting_dtype_none() {
        let column = |min: PlIpcValue, max: PlIpcValue| PlIpcColumnStatistics {
            name: "a".into(),
            min: vec![Some(min)],
            max: vec![Some(max)],
            null_count: vec![Some(0)],
        };
        use PlIpcValue as V;
        // Out of range, negative for an unsigned dtype, a boolean for an integer dtype, and an
        // integer for a boolean dtype.
        assert!(
            column(V::Int(0), V::Int(1 << 40))
                .to_columns(&DataType::Int32)
                .is_none()
        );
        assert!(
            column(V::Int(-1), V::Int(3))
                .to_columns(&DataType::UInt32)
                .is_none()
        );
        assert!(
            column(V::Bool(false), V::Int(3))
                .to_columns(&DataType::Int32)
                .is_none()
        );
        assert!(
            column(V::Int(0), V::Int(1))
                .to_columns(&DataType::Boolean)
                .is_none()
        );
        // A dtype the writer stores no statistics for.
        assert!(
            column(V::Int(0), V::Int(1))
                .to_columns(&DataType::Float64)
                .is_none()
        );
        // Values that fit.
        let u32_max = V::Int(u32::MAX.into());
        assert!(
            column(V::Int(0), u32_max)
                .to_columns(&DataType::UInt32)
                .is_some()
        );
        assert!(
            column(V::Bool(false), V::Bool(true))
                .to_columns(&DataType::Boolean)
                .is_some()
        );
    }

    #[test]
    fn pl_ipc_metadata_no_statistics_omitted() {
        let md = PlIpcMetadata {
            record_batch_cum_len: vec![2, 4],
            column_statistics: vec![],
        };
        let raw = serde_json::to_string(&md).unwrap();
        assert_eq!(raw, r#"{"record_batch_cum_len":[2,4]}"#);
        assert_eq!(PlIpcMetadata::from_json(&raw, 2), Some(md));
    }

    #[test]
    fn pl_ipc_metadata_bad_statistics_dropped() {
        // `b` has one record batch too few, `c` a string value, `d` no lists, and `e` lists
        // that differ in length.
        let raw = r#"{"record_batch_cum_len":[2,4],"column_statistics":[
            {"name":"a","min":[0,2],"max":[1,3],"null_count":[0,0]},
            {"name":"b","min":[0],"max":[1],"null_count":[0]},
            {"name":"c","min":["x",2],"max":[1,3],"null_count":[0,0]},
            {"name":"d"},
            {"name":"e","min":[0],"max":[1,3],"null_count":[0,0]}
        ]}"#;
        let md = PlIpcMetadata::from_json(raw, 2).unwrap();
        assert_eq!(md.record_batch_cum_len, [2, 4]);
        let names: Vec<&str> = md
            .column_statistics
            .iter()
            .map(|c| c.name().as_str())
            .collect();
        assert_eq!(names, ["a"]);

        let raw = r#"{"record_batch_cum_len":[2,4],"column_statistics":"not a list"}"#;
        let md = PlIpcMetadata::from_json(raw, 2).unwrap();
        assert!(md.column_statistics.is_empty());
    }

    #[test]
    fn pl_ipc_metadata_wrong_batch_count_none() {
        let raw = r#"{"record_batch_cum_len":[2,4]}"#;
        assert_eq!(PlIpcMetadata::from_json(raw, 3), None);
    }
}
