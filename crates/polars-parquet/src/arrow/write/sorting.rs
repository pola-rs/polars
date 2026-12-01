//! Detection of the row order of a column and the `sorting_columns` of a row group.
//!
//! A row group may declare the lexicographic order its rows are in. Writers state it from facts
//! they already know ([`SortingKey`]) and from a scan of each flat column's values
//! ([`ColumnOrder::detect`]), which stops at the first row that breaks the order.

use std::cmp::Ordering;

use polars_arrow::array::{
    Array, BinaryArray, BinaryViewArray, BooleanArray, PrimitiveArray, Utf8Array, Utf8ViewArray,
};
use polars_arrow::datatypes::{PhysicalType, PrimitiveType};
use polars_parquet_format::SortingColumn;

use super::ParquetType;
use crate::parquet::metadata::KeyValue;

/// What is known about the order of one column's rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Order {
    /// The type is not scanned (nested, dictionary, ...).
    Unknown,
    /// Not sorted in any direction, or nulls are not all at one end, or a NaN is present.
    Unsorted,
    /// Sorted. `descending` is `None` when all non-null values are equal. `nulls_first` is `None`
    /// when there are no nulls or all values are null.
    Sorted {
        descending: Option<bool>,
        nulls_first: Option<bool>,
    },
}

/// A value of a column, comparable with the values of other row groups of the column.
#[derive(Debug, Clone, PartialEq)]
pub enum Boundary {
    Int(i128),
    UInt(u128),
    Float(f64),
    Bool(bool),
    /// Strings and binary, compared as bytes.
    Bytes(Vec<u8>),
}

impl Boundary {
    fn compare(&self, other: &Self) -> Option<Ordering> {
        match (self, other) {
            (Self::Int(a), Self::Int(b)) => Some(a.cmp(b)),
            (Self::UInt(a), Self::UInt(b)) => Some(a.cmp(b)),
            // Equal under Polars' total equality: all NaNs are equal, and `-0.0 == 0.0`.
            (Self::Float(a), Self::Float(b)) if a.is_nan() && b.is_nan() => Some(Ordering::Equal),
            (Self::Float(a), Self::Float(b)) => a.partial_cmp(b),
            (Self::Bool(a), Self::Bool(b)) => Some(a.cmp(b)),
            (Self::Bytes(a), Self::Bytes(b)) => Some(a.cmp(b)),
            _ => None,
        }
    }

    /// The value at `i`, which must not be null, of a column of a scanned type.
    fn at(array: &dyn Array, i: usize) -> Option<Self> {
        debug_assert!(array.is_valid(i));
        Some(match array.dtype().to_physical_type() {
            PhysicalType::Primitive(p) => {
                macro_rules! prim {
                    ($T:ty) => {
                        array
                            .as_any()
                            .downcast_ref::<PrimitiveArray<$T>>()
                            .unwrap()
                            .values()[i]
                            .boundary()
                    };
                }
                match p {
                    PrimitiveType::Int8 => prim!(i8),
                    PrimitiveType::Int16 => prim!(i16),
                    PrimitiveType::Int32 => prim!(i32),
                    PrimitiveType::Int64 => prim!(i64),
                    PrimitiveType::Int128 => prim!(i128),
                    PrimitiveType::UInt8 => prim!(u8),
                    PrimitiveType::UInt16 => prim!(u16),
                    PrimitiveType::UInt32 => prim!(u32),
                    PrimitiveType::UInt64 => prim!(u64),
                    PrimitiveType::Float32 => prim!(f32),
                    PrimitiveType::Float64 => prim!(f64),
                    _ => return None,
                }
            },
            PhysicalType::Boolean => Self::Bool(
                array
                    .as_any()
                    .downcast_ref::<BooleanArray>()
                    .unwrap()
                    .value(i),
            ),
            PhysicalType::Utf8View => Self::Bytes(
                array
                    .as_any()
                    .downcast_ref::<Utf8ViewArray>()
                    .unwrap()
                    .value(i)
                    .as_bytes()
                    .to_vec(),
            ),
            PhysicalType::BinaryView => Self::Bytes(
                array
                    .as_any()
                    .downcast_ref::<BinaryViewArray>()
                    .unwrap()
                    .value(i)
                    .to_vec(),
            ),
            PhysicalType::Utf8 => Self::Bytes(
                array
                    .as_any()
                    .downcast_ref::<Utf8Array<i32>>()
                    .unwrap()
                    .value(i)
                    .as_bytes()
                    .to_vec(),
            ),
            PhysicalType::LargeUtf8 => Self::Bytes(
                array
                    .as_any()
                    .downcast_ref::<Utf8Array<i64>>()
                    .unwrap()
                    .value(i)
                    .as_bytes()
                    .to_vec(),
            ),
            PhysicalType::Binary => Self::Bytes(
                array
                    .as_any()
                    .downcast_ref::<BinaryArray<i32>>()
                    .unwrap()
                    .value(i)
                    .to_vec(),
            ),
            PhysicalType::LargeBinary => Self::Bytes(
                array
                    .as_any()
                    .downcast_ref::<BinaryArray<i64>>()
                    .unwrap()
                    .value(i)
                    .to_vec(),
            ),
            _ => return None,
        })
    }
}

/// The order of one column in one row group.
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnOrder {
    pub null_count: usize,
    pub order: Order,
    /// The first and the last non-null value, for a sorted column that has some.
    pub first: Option<Boundary>,
    pub last: Option<Boundary>,
    /// Whether the column can be a [`SortingKey`]: a flat column of a scanned type, and no NaN if a
    /// float. Only set by [`ColumnOrder::for_key`].
    pub key_ok: bool,
}

impl ColumnOrder {
    /// Nothing is known about the column.
    pub fn unknown(null_count: usize) -> Self {
        Self {
            null_count,
            order: Order::Unknown,
            first: None,
            last: None,
            key_ok: false,
        }
    }

    /// The column, which has no nulls, is sorted as given (for example by a flag of the frame).
    pub fn sorted_without_nulls(array: &dyn Array, descending: bool) -> Self {
        let mut order = Self::sorted(0, descending, false);
        if array.null_count() == 0 && !array.is_empty() {
            order.first = Boundary::at(array, 0);
            order.last = Boundary::at(array, array.len() - 1);
        }
        order
    }

    /// The column is sorted as given.
    pub fn sorted(null_count: usize, descending: bool, nulls_first: bool) -> Self {
        Self {
            null_count,
            order: Order::Sorted {
                descending: Some(descending),
                nulls_first: (null_count > 0).then_some(nulls_first),
            },
            first: None,
            last: None,
            key_ok: false,
        }
    }

    /// Scans a flat column for its order. The scan stops at the first row breaking the order.
    pub fn detect(array: &dyn Array) -> Self {
        Self::scan_array(array, false)
    }

    /// For a column the plan states the order of: does not scan the order, only checks the column
    /// can state it ([`Self::key_ok`]).
    pub fn for_key(array: &dyn Array) -> Self {
        Self::scan_array(array, true)
    }

    fn scan_array(array: &dyn Array, key: bool) -> Self {
        let null_count = array.null_count();
        let len = array.len();
        let (start, end) = match null_range(array.validity(), len, null_count) {
            Some(range) => range,
            None => {
                return Self {
                    null_count,
                    order: Order::Unsorted,
                    first: None,
                    last: None,
                    key_ok: false,
                };
            },
        };
        let nulls_first = if null_count == 0 || null_count == len {
            None
        } else {
            Some(start > 0)
        };
        let mut key_ok = false;

        macro_rules! scan {
            ($it:expr) => {
                if key {
                    key_ok = true;
                    Order::Unknown
                } else {
                    match scan($it) {
                        Scan::Unsorted => Order::Unsorted,
                        Scan::Constant => Order::Sorted {
                            descending: None,
                            nulls_first,
                        },
                        Scan::Ascending => Order::Sorted {
                            descending: Some(false),
                            nulls_first,
                        },
                        Scan::Descending => Order::Sorted {
                            descending: Some(true),
                            nulls_first,
                        },
                    }
                }
            };
        }

        let order = match array.dtype().to_physical_type() {
            PhysicalType::Primitive(p) => {
                macro_rules! prim {
                    ($T:ty) => {{
                        let a = array.as_any().downcast_ref::<PrimitiveArray<$T>>().unwrap();
                        let values = &a.values()[start..end];
                        if key {
                            key_ok = !values.iter().any(|v| v.is_nan_value());
                            Order::Unknown
                        } else if !values.is_empty() && values.iter().all(|v| v.is_nan_value()) {
                            // Only NaNs: all equal under Polars' total equality (not a direction).
                            Order::Sorted {
                                descending: None,
                                nulls_first,
                            }
                        } else {
                            scan!(values.iter().copied())
                        }
                    }};
                }
                match p {
                    PrimitiveType::Int8 => prim!(i8),
                    PrimitiveType::Int16 => prim!(i16),
                    PrimitiveType::Int32 => prim!(i32),
                    PrimitiveType::Int64 => prim!(i64),
                    PrimitiveType::UInt8 => prim!(u8),
                    PrimitiveType::UInt16 => prim!(u16),
                    PrimitiveType::UInt32 => prim!(u32),
                    PrimitiveType::UInt64 => prim!(u64),
                    PrimitiveType::Float32 => prim!(f32),
                    PrimitiveType::Float64 => prim!(f64),
                    _ => Order::Unknown,
                }
            },
            PhysicalType::Boolean => {
                let a = array.as_any().downcast_ref::<BooleanArray>().unwrap();
                scan!((start..end).map(|i| a.value(i)))
            },
            PhysicalType::Utf8View => {
                let a = array.as_any().downcast_ref::<Utf8ViewArray>().unwrap();
                // SAFETY: `start..end` is within the array.
                scan!((start..end).map(|i| unsafe { a.value_unchecked(i) }.as_bytes()))
            },
            PhysicalType::BinaryView => {
                let a = array.as_any().downcast_ref::<BinaryViewArray>().unwrap();
                // SAFETY: `start..end` is within the array.
                scan!((start..end).map(|i| unsafe { a.value_unchecked(i) }))
            },
            PhysicalType::Utf8 => {
                let a = array.as_any().downcast_ref::<Utf8Array<i32>>().unwrap();
                // SAFETY: `start..end` is within the array.
                scan!((start..end).map(|i| unsafe { a.value_unchecked(i) }.as_bytes()))
            },
            PhysicalType::LargeUtf8 => {
                let a = array.as_any().downcast_ref::<Utf8Array<i64>>().unwrap();
                // SAFETY: `start..end` is within the array.
                scan!((start..end).map(|i| unsafe { a.value_unchecked(i) }.as_bytes()))
            },
            PhysicalType::Binary => {
                let a = array.as_any().downcast_ref::<BinaryArray<i32>>().unwrap();
                // SAFETY: `start..end` is within the array.
                scan!((start..end).map(|i| unsafe { a.value_unchecked(i) }))
            },
            PhysicalType::LargeBinary => {
                let a = array.as_any().downcast_ref::<BinaryArray<i64>>().unwrap();
                // SAFETY: `start..end` is within the array.
                scan!((start..end).map(|i| unsafe { a.value_unchecked(i) }))
            },
            _ => Order::Unknown,
        };
        let (mut first, mut last) = (None, None);
        if matches!(order, Order::Sorted { .. }) && end > start {
            first = Boundary::at(array, start);
            last = Boundary::at(array, end - 1);
        }
        Self {
            null_count,
            order,
            first,
            last,
            key_ok,
        }
    }
}

trait IsNanValue {
    fn is_nan_value(&self) -> bool;
    fn boundary(&self) -> Boundary;
}

macro_rules! no_nan {
    ($variant:ident, $wide:ty, $($t:ty),*) => {$(impl IsNanValue for $t {
        fn is_nan_value(&self) -> bool {
            false
        }

        fn boundary(&self) -> Boundary {
            Boundary::$variant(*self as $wide)
        }
    })*};
}
no_nan!(Int, i128, i8, i16, i32, i64, i128);
no_nan!(UInt, u128, u8, u16, u32, u64);

impl IsNanValue for f32 {
    fn is_nan_value(&self) -> bool {
        self.is_nan()
    }

    fn boundary(&self) -> Boundary {
        Boundary::Float(f64::from(*self))
    }
}

impl IsNanValue for f64 {
    fn is_nan_value(&self) -> bool {
        self.is_nan()
    }

    fn boundary(&self) -> Boundary {
        Boundary::Float(*self)
    }
}

/// The range of non-null rows if all nulls are at one end, else `None`.
fn null_range(
    validity: Option<&polars_arrow::bitmap::Bitmap>,
    len: usize,
    null_count: usize,
) -> Option<(usize, usize)> {
    let Some(validity) = validity.filter(|_| null_count > 0) else {
        return Some((0, len));
    };
    if null_count == len {
        return Some((0, 0));
    }
    if validity.clone().sliced(0, null_count).unset_bits() == null_count {
        Some((null_count, len))
    } else if validity
        .clone()
        .sliced(len - null_count, null_count)
        .unset_bits()
        == null_count
    {
        Some((0, len - null_count))
    } else {
        None
    }
}

enum Scan {
    Unsorted,
    Constant,
    Ascending,
    Descending,
}

/// The direction is the one of the first unequal pair; stops at the first violation. Incomparable
/// values (NaN) count as a violation.
// The negated comparisons and `prev == prev` are meant: they are false for a NaN.
#[allow(clippy::neg_cmp_op_on_partial_ord, clippy::eq_op)]
fn scan<T: PartialOrd + Copy>(mut it: impl Iterator<Item = T>) -> Scan {
    let Some(mut prev) = it.next() else {
        return Scan::Constant;
    };
    let mut direction = None;
    for v in it {
        match direction {
            None => {
                if v > prev {
                    direction = Some(false);
                } else if v < prev {
                    direction = Some(true);
                } else if v != prev {
                    return Scan::Unsorted;
                }
            },
            Some(false) => {
                if !(v >= prev) {
                    return Scan::Unsorted;
                }
            },
            Some(true) => {
                if !(v <= prev) {
                    return Scan::Unsorted;
                }
            },
        }
        prev = v;
    }
    match direction {
        None => {
            if prev == prev {
                Scan::Constant
            } else {
                Scan::Unsorted
            }
        },
        Some(false) => Scan::Ascending,
        Some(true) => Scan::Descending,
    }
}

/// A column that the plan states the rows are sorted by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SortingKey {
    /// The index of the top-level column.
    pub column: usize,
    pub descending: bool,
    /// `None` if unknown (or no nulls): it is then only stated for row groups without nulls.
    pub nulls_last: Option<bool>,
}

/// The number of leaf (Parquet) columns of each top-level field, as an offset of the first.
pub fn leaf_offsets(fields: &[ParquetType]) -> Vec<usize> {
    fn leaves(t: &ParquetType) -> usize {
        match t {
            ParquetType::PrimitiveType(_) => 1,
            ParquetType::GroupType { fields, .. } => fields.iter().map(leaves).sum(),
        }
    }
    let mut offset = 0;
    fields
        .iter()
        .map(|f| {
            let o = offset;
            offset += leaves(f);
            o
        })
        .collect()
}

/// How many of the leading `plan` keys a row group with these `orders` can state.
fn plan_prefix(orders: &[ColumnOrder], plan: &[SortingKey]) -> usize {
    for (n, key) in plan.iter().enumerate() {
        let Some(order) = orders.get(key.column) else {
            return n;
        };
        // Unknown null placement is only stated for a row group without nulls.
        if (order.null_count > 0 && key.nulls_last.is_none()) || !order.key_ok {
            return n;
        }
    }
    plan.len()
}

fn plan_nulls_first(key: &SortingKey) -> bool {
    !key.nulls_last.unwrap_or(false)
}

/// The `sorting_columns` of one row group.
///
/// Of the lexicographic order `plan` only the first key is stated: readers up to Polars 1.30 mark
/// every listed integer column as sorted on its own, which is wrong for the later keys. The whole
/// order is for `polars:sortedness`. It is followed by each other column that is sorted on its own
/// (valid for any reader). Columns whose values are all equal are not stated.
///
/// Only columns without a nested column before them are stated, as a leaf index is then also the
/// top-level index, which is what readers up to Polars 1.30 compare it with.
///
/// `orders` is one entry per top-level column and `leaf_offsets` the index of its first leaf.
/// Nested columns are not stated: their `Order` is `Unknown` and `key_ok` is not set.
pub fn sorting_columns(
    orders: &[ColumnOrder],
    leaf_offsets: &[usize],
    plan: &[SortingKey],
) -> Vec<SortingColumn> {
    let mut out = Vec::new();
    let mut listed = vec![false; orders.len()];
    let statable = |i: usize| leaf_offsets[i] == i;
    if let Some(key) = plan[..plan_prefix(orders, plan)].first() {
        if statable(key.column) {
            out.push(SortingColumn {
                column_idx: leaf_offsets[key.column] as i32,
                descending: key.descending,
                nulls_first: plan_nulls_first(key),
            });
            listed[key.column] = true;
        }
    }
    for (i, order) in orders.iter().enumerate() {
        if listed[i] || !statable(i) {
            continue;
        }
        if let Order::Sorted {
            descending: Some(descending),
            nulls_first,
        } = order.order
        {
            out.push(SortingColumn {
                column_idx: leaf_offsets[i] as i32,
                descending,
                nulls_first: nulls_first.unwrap_or(false),
            });
        }
    }
    out
}

/// The key of the Polars key-value metadata entry with the order of the file's rows.
pub const SORTEDNESS_KEY: &str = "polars:sortedness";

/// The version of the JSON in [`SORTEDNESS_KEY`].
const SORTEDNESS_VERSION: u64 = 1;

/// One column of the file's lexicographic order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SortedColumn {
    pub column: String,
    pub descending: bool,
    pub nulls_first: bool,
}

/// What the file says about its rows, by column name.
///
/// The entry is JSON: `{"version": 1, "rows": n, "sorted": [{"column", "descending",
/// "nulls_first"}, ..], "constant": [column, ..], "parted": [[column, ..], ..]}`.
/// - `rows`: the number of rows of the file. The writer always replaces the entry of the name, but
///   other tools copy the metadata of a file into another: a reader trusts the entry only for a
///   file written by Polars (`created_by`) with this many rows.
/// - `sorted`: the rows of the whole file (across row groups) are in this lexicographic order.
///   The columns after the first are only ordered within runs of equal leading columns.
/// - `constant`: every row has the same value in the column (null is a value), so its minimum
///   equals its maximum. Equal is Polars' total equality, not bit equality: all NaNs are equal
///   (any sign or payload) and `-0.0 == 0.0`. A consumer must never substitute one value for the
///   column's data: the values may differ in sign or payload.
/// - `parted`: for each set, rows with equal values in all of its columns are contiguous
///   (in no particular order). Only written from facts of the plan.
///
/// Readers ignore keys and versions they don't know.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FileSortedness {
    /// The number of rows of the file, for a reader to check the entry is of this file's data.
    pub rows: u64,
    pub sorted: Vec<SortedColumn>,
    pub constant: Vec<String>,
    pub parted: Vec<Vec<String>>,
}

impl FileSortedness {
    pub fn is_empty(&self) -> bool {
        self.sorted.is_empty() && self.constant.is_empty() && self.parted.is_empty()
    }

    /// The Parquet key-value metadata entry, `None` if there is nothing to say.
    pub fn to_key_value(&self) -> Option<KeyValue> {
        if self.is_empty() {
            return None;
        }
        let value = serde_json::json!({
            "version": SORTEDNESS_VERSION,
            "rows": self.rows,
            "sorted": self.sorted.iter().map(|s| serde_json::json!({
                "column": s.column,
                "descending": s.descending,
                "nulls_first": s.nulls_first,
            })).collect::<Vec<_>>(),
            "constant": self.constant,
            "parted": self.parted,
        });
        Some(KeyValue {
            key: SORTEDNESS_KEY.to_string(),
            value: Some(value.to_string()),
        })
    }

    /// Parses the value of the [`SORTEDNESS_KEY`] entry. `None` if it is not understood: an
    /// unknown version, or not what is described above.
    pub fn from_json(value: &str) -> Option<Self> {
        let value: serde_json::Value = serde_json::from_str(value).ok()?;
        if value.get("version")?.as_u64()? != SORTEDNESS_VERSION {
            return None;
        }
        let names = |v: &serde_json::Value| -> Option<Vec<String>> {
            v.as_array()?
                .iter()
                .map(|n| n.as_str().map(str::to_string))
                .collect()
        };
        let sorted = value
            .get("sorted")?
            .as_array()?
            .iter()
            .map(|s| {
                Some(SortedColumn {
                    column: s.get("column")?.as_str()?.to_string(),
                    descending: s.get("descending")?.as_bool()?,
                    nulls_first: s.get("nulls_first")?.as_bool()?,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let constant = names(value.get("constant")?)?;
        let parted = value
            .get("parted")?
            .as_array()?
            .iter()
            .map(names)
            .collect::<Option<Vec<_>>>()?;
        Some(Self {
            rows: value.get("rows")?.as_u64()?,
            sorted,
            constant,
            parted,
        })
    }
}

/// Where the nulls of a column are, over the row groups so far.
#[derive(Clone, Copy, PartialEq, Eq)]
enum NullsPhase {
    /// Nothing but nulls so far (or nothing).
    Head,
    Values,
    /// Values, then nulls.
    Tail,
}

#[derive(Clone, PartialEq)]
enum Constant {
    Init,
    Value(Boundary),
    AllNull,
    No,
}

/// The order of one column over the row groups so far: is the file sorted by it?
struct ColumnChain {
    sorted: bool,
    descending: Option<bool>,
    /// Whether nulls were seen before the values, and after them.
    head_nulls: bool,
    tail_nulls: bool,
    phase: NullsPhase,
    last: Option<Boundary>,
    constant: Constant,
}

impl ColumnChain {
    fn new() -> Self {
        Self {
            sorted: true,
            descending: None,
            head_nulls: false,
            tail_nulls: false,
            phase: NullsPhase::Head,
            last: None,
            constant: Constant::Init,
        }
    }

    fn push(&mut self, order: &ColumnOrder) {
        let Order::Sorted {
            descending,
            nulls_first,
        } = order.order
        else {
            self.sorted = false;
            self.constant = Constant::No;
            return;
        };
        if !self.sorted {
            return;
        }
        // Without boundaries nothing can be chained (not scanned for them, or of a type they
        // are not kept for): a column with no boundary and not all null is unknown.
        let has_values = order.first.is_some();
        let all_null = !has_values && order.null_count > 0;
        if (has_values && order.last.is_none()) || (!has_values && !all_null) {
            self.sorted = false;
            self.constant = Constant::No;
            return;
        }

        // Nulls: all at the start of the file or all at its end.
        let violated = if all_null {
            // After values they are at the end.
            if self.phase != NullsPhase::Head {
                self.tail_nulls = true;
                self.phase = NullsPhase::Tail;
            } else {
                self.head_nulls = true;
            }
            false
        } else {
            match (nulls_first, self.phase) {
                (_, NullsPhase::Tail) => true,
                (Some(true), NullsPhase::Values) => true,
                (Some(true), NullsPhase::Head) => {
                    self.head_nulls = true;
                    self.phase = NullsPhase::Values;
                    false
                },
                (Some(false), NullsPhase::Head) if self.head_nulls => true,
                (Some(false), _) => {
                    self.tail_nulls = true;
                    self.phase = NullsPhase::Tail;
                    false
                },
                (None, _) => {
                    self.phase = NullsPhase::Values;
                    false
                },
            }
        };
        if violated {
            self.sorted = false;
            self.constant = Constant::No;
            return;
        }

        // Constant: every group is all null, or has no nulls and the same single value.
        self.constant = match (&self.constant, all_null) {
            (Constant::Init | Constant::AllNull, true) => Constant::AllNull,
            (Constant::Init, false) if descending.is_none() && order.null_count == 0 => {
                Constant::Value(order.first.clone().unwrap())
            },
            (Constant::Value(v), false)
                if descending.is_none()
                    && order.null_count == 0
                    && order.first.as_ref().unwrap().compare(v) == Some(Ordering::Equal) =>
            {
                Constant::Value(v.clone())
            },
            _ => Constant::No,
        };

        if all_null {
            return;
        }
        // The direction, from this group and from the step from the previous group's last value.
        let mut directions = Vec::with_capacity(2);
        directions.extend(descending);
        if let Some(last) = &self.last {
            match last.compare(order.first.as_ref().unwrap()) {
                Some(Ordering::Less) => directions.push(false),
                Some(Ordering::Greater) => directions.push(true),
                Some(Ordering::Equal) => {},
                None => {
                    self.sorted = false;
                    return;
                },
            }
        }
        for d in directions {
            match self.descending {
                None => self.descending = Some(d),
                Some(known) if known == d => {},
                Some(_) => {
                    self.sorted = false;
                    return;
                },
            }
        }
        self.last = order.last.clone();
    }
}

/// Collects what the row groups of a file say of their order, and states the file's.
pub struct SortingState {
    names: Vec<String>,
    leaf_offsets: Vec<usize>,
    plan: Vec<SortingKey>,
    parted: Vec<Vec<String>>,
    chains: Vec<ColumnChain>,
    /// How many of the plan's keys all the row groups so far state.
    plan_prefix: usize,
    /// Set when a row group was written without its order.
    broken: bool,
}

impl SortingState {
    /// `fields` are the top-level columns of the file. `plan` is a lexicographic order of the
    /// rows known from the plan. `parted` are sets of columns whose equal values are contiguous
    /// known from the plan; sets with columns not in the file are dropped.
    pub fn new(fields: &[ParquetType], plan: Vec<SortingKey>, parted: Vec<Vec<String>>) -> Self {
        let names: Vec<String> = fields.iter().map(|f| f.name().to_string()).collect();
        let parted = parted
            .into_iter()
            .filter(|set| !set.is_empty() && set.iter().all(|c| names.contains(c)))
            .collect();
        Self {
            chains: fields.iter().map(|_| ColumnChain::new()).collect(),
            leaf_offsets: leaf_offsets(fields),
            plan_prefix: plan.len(),
            names,
            plan,
            parted,
            broken: false,
        }
    }

    /// Takes the order of the next row group's columns (one per top-level column), and returns the
    /// `sorting_columns` to write for the row group.
    pub fn row_group(&mut self, orders: &[ColumnOrder]) -> Vec<SortingColumn> {
        if orders.len() != self.chains.len() {
            self.broken = true;
            return Vec::new();
        }
        self.plan_prefix = self.plan_prefix.min(plan_prefix(orders, &self.plan));
        for (chain, order) in self.chains.iter_mut().zip(orders) {
            chain.push(order);
        }
        sorting_columns(orders, &self.leaf_offsets, &self.plan)
    }

    /// A row group is written without its order known: nothing can be said of the file's order.
    pub fn unknown_row_group(&mut self) {
        self.broken = true;
    }

    /// What the file says of its order, once all row groups were taken.
    pub fn file_sortedness(&self) -> FileSortedness {
        let mut out = FileSortedness {
            parted: self.parted.clone(),
            ..Default::default()
        };
        if self.broken {
            return FileSortedness {
                parted: out.parted,
                ..Default::default()
            };
        }
        let prefix = &self.plan[..self.plan_prefix];
        for key in prefix {
            out.sorted.push(SortedColumn {
                column: self.names[key.column].clone(),
                descending: key.descending,
                nulls_first: plan_nulls_first(key),
            });
        }
        for (i, chain) in self.chains.iter().enumerate() {
            if prefix.iter().any(|k| k.column == i) {
                continue;
            }
            match (&chain.constant, chain.sorted, chain.descending) {
                (Constant::Value(_) | Constant::AllNull, ..) => {
                    out.constant.push(self.names[i].clone())
                },
                (_, true, Some(descending)) => out.sorted.push(SortedColumn {
                    column: self.names[i].clone(),
                    descending,
                    nulls_first: chain.head_nulls,
                }),
                _ => {},
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use polars_arrow::array::{BooleanArray, PrimitiveArray, Utf8ViewArray};

    use super::*;

    fn sorted(descending: Option<bool>, nulls_first: Option<bool>) -> Order {
        Order::Sorted {
            descending,
            nulls_first,
        }
    }

    fn ints(values: &[Option<i32>]) -> Order {
        ColumnOrder::detect(&PrimitiveArray::<i32>::from(values.to_vec())).order
    }

    #[test]
    fn direction_comes_from_first_unequal_pair() {
        assert_eq!(
            ints(&[Some(1), Some(1), Some(2)]),
            sorted(Some(false), None)
        );
        assert_eq!(
            ints(&[Some(3), Some(3), Some(2), Some(2)]),
            sorted(Some(true), None)
        );
        assert_eq!(ints(&[Some(1), Some(2), Some(1)]), Order::Unsorted);
        assert_eq!(ints(&[Some(2), Some(1), Some(2)]), Order::Unsorted);
        assert_eq!(ints(&[Some(5), Some(5)]), sorted(None, None));
        assert_eq!(ints(&[]), sorted(None, None));
    }

    #[test]
    fn nulls_must_be_at_one_end() {
        assert_eq!(
            ints(&[None, Some(1), Some(2)]),
            sorted(Some(false), Some(true))
        );
        assert_eq!(
            ints(&[Some(2), Some(1), None, None]),
            sorted(Some(true), Some(false))
        );
        assert_eq!(ints(&[Some(1), None, Some(2)]), Order::Unsorted);
        assert_eq!(ints(&[None, None]), sorted(None, None));
    }

    #[test]
    fn nan_is_never_sorted() {
        let a = PrimitiveArray::<f64>::from_slice([1.0, f64::NAN, 3.0]);
        assert_eq!(ColumnOrder::detect(&a).order, Order::Unsorted);
        // Only NaNs: all equal, and no direction.
        let a = PrimitiveArray::<f64>::from_slice([f64::NAN, -f64::NAN]);
        assert_eq!(ColumnOrder::detect(&a).order, sorted(None, None));
        assert!(!ColumnOrder::for_key(&a).key_ok);
        let a = PrimitiveArray::<f64>::from_slice([-0.0, 0.0, 1.0]);
        assert_eq!(ColumnOrder::detect(&a).order, sorted(Some(false), None));
    }

    #[test]
    fn int128_is_not_stated() {
        // Parquet orders the bytes it is written as (no logical type) as unsigned.
        let a = PrimitiveArray::<i128>::from_slice([-2, -1, 1]);
        assert_eq!(ColumnOrder::detect(&a).order, Order::Unknown);
        assert!(!ColumnOrder::for_key(&a).key_ok);
    }

    #[test]
    fn strings_and_booleans() {
        let a = Utf8ViewArray::from_slice_values(["a", "b", "b", "a very long string"]);
        assert_eq!(ColumnOrder::detect(&a).order, Order::Unsorted);
        let a = Utf8ViewArray::from_slice_values(["m", "z", "a very long string, longer than 12"]);
        assert_eq!(ColumnOrder::detect(&a).order, Order::Unsorted);
        let a = Utf8ViewArray::from_slice_values(["a", "b", "b", "c"]);
        assert_eq!(ColumnOrder::detect(&a).order, sorted(Some(false), None));
        let a = BooleanArray::from_slice([true, true, false]);
        assert_eq!(ColumnOrder::detect(&a).order, sorted(Some(true), None));
    }

    #[test]
    fn sorting_columns_follow_plan_then_detected() {
        let key = |column| SortingKey {
            column,
            descending: false,
            nulls_last: None,
        };
        let mut plan_col = ColumnOrder::unknown(0);
        plan_col.key_ok = true;
        let detected = ColumnOrder::sorted(0, true, false);
        let orders = [
            ColumnOrder::unknown(0),
            plan_col.clone(),
            detected.clone(),
            ColumnOrder::sorted(2, false, true),
        ];
        let cols = |got: Vec<SortingColumn>| {
            got.iter()
                .map(|s| (s.column_idx, s.descending, s.nulls_first))
                .collect::<Vec<_>>()
        };
        // The second top-level column has 2 leaves, so the leaf index of later ones is not their
        // top-level index: they are not stated.
        let offsets = [0, 1, 3, 4];
        assert_eq!(
            cols(sorting_columns(&orders, &offsets, &[key(1)])),
            [(1, false, true)]
        );
        // Without a nested column, the plan's first key and the independently sorted columns.
        let offsets = [0, 1, 2, 3];
        assert_eq!(
            cols(sorting_columns(&orders, &offsets, &[key(1)])),
            [(1, false, true), (2, true, false), (3, false, true)]
        );
        // Only the first key of a lexicographic order is stated.
        let mut other_key = plan_col.clone();
        other_key.null_count = 0;
        let orders2 = [plan_col.clone(), other_key];
        assert_eq!(
            cols(sorting_columns(&orders2, &[0, 1], &[key(0), key(1)])),
            [(0, false, true)]
        );
        // A key after a nested column is not stated.
        assert!(sorting_columns(&orders2, &[0, 2], &[key(1)]).is_empty());

        // A plan key with unknown null placement is only stated without nulls; the list is cut.
        let mut with_nulls = plan_col.clone();
        with_nulls.null_count = 1;
        let orders = [with_nulls, detected.clone()];
        let got = sorting_columns(&orders, &[0, 1], &[key(0)]);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].column_idx, 1);
    }

    fn column(values: &[Option<i64>]) -> ColumnOrder {
        ColumnOrder::detect(&PrimitiveArray::<i64>::from(values.to_vec()))
    }

    fn field(name: &str) -> ParquetType {
        ParquetType::from_physical(
            name.into(),
            crate::parquet::schema::types::PhysicalType::Int64,
        )
    }

    /// The file-level order of one column over the row groups.
    fn file_order(groups: &[&[Option<i64>]]) -> FileSortedness {
        let mut state = SortingState::new(&[field("a")], vec![], vec![]);
        for g in groups {
            state.row_group(&[column(g)]);
        }
        state.file_sortedness()
    }

    fn sorted_column(descending: bool, nulls_first: bool) -> SortedColumn {
        SortedColumn {
            column: "a".to_string(),
            descending,
            nulls_first,
        }
    }

    #[test]
    fn chains_row_groups() {
        let g = |v: &[i64]| v.iter().map(|x| Some(*x)).collect::<Vec<_>>();
        let (a, b, c) = (g(&[1, 2, 3]), g(&[3, 3, 4]), g(&[5, 6]));
        let f = file_order(&[&a, &b, &c]);
        assert_eq!(f.sorted, [sorted_column(false, false)]);
        // A group that starts below where the last ended.
        assert_eq!(file_order(&[&a, &c, &b]), FileSortedness::default());
        // Directions differ between groups.
        assert_eq!(file_order(&[&a, &g(&[9, 8])]), FileSortedness::default());
        // Constant groups take the direction of the next step.
        let k = g(&[3, 3]);
        assert_eq!(file_order(&[&k, &c]).sorted, [sorted_column(false, false)]);
        assert_eq!(
            file_order(&[&g(&[9, 9]), &g(&[5, 5]), &g(&[1, 2])]),
            FileSortedness::default()
        );
        assert_eq!(
            file_order(&[&g(&[9, 9]), &g(&[5, 5]), &g(&[1, 1])]).sorted,
            [sorted_column(true, false)]
        );
    }

    #[test]
    fn chains_nulls() {
        let (head, tail, none) = (
            [None, Some(1), Some(2)],
            [Some(6), Some(7), None],
            [Some(3), Some(4), Some(5)],
        );
        assert_eq!(
            file_order(&[&head, &none]).sorted,
            [sorted_column(false, true)]
        );
        assert_eq!(
            file_order(&[&none, &tail]).sorted,
            [sorted_column(false, false)]
        );
        // Nulls in the middle of the file.
        assert_eq!(file_order(&[&none, &head]), FileSortedness::default());
        assert_eq!(file_order(&[&tail, &none]), FileSortedness::default());
        // All-null groups before values are nulls first, after values, nulls last.
        let nulls = [None, None];
        assert_eq!(
            file_order(&[&nulls, &none]).sorted,
            [sorted_column(false, true)]
        );
        assert_eq!(
            file_order(&[&none, &nulls]).sorted,
            [sorted_column(false, false)]
        );
        assert_eq!(file_order(&[&nulls, &tail]), FileSortedness::default());
    }

    #[test]
    fn constant_columns() {
        let (one, two) = ([Some(1), Some(1)], [Some(2), Some(2)]);
        assert_eq!(file_order(&[&one, &one]).constant, ["a"]);
        assert_eq!(file_order(&[&one, &one]).sorted, []);
        assert_eq!(file_order(&[&[None, None], &[None]]).constant, ["a"]);
        let f = file_order(&[&one, &two]);
        assert!(f.constant.is_empty());
        assert_eq!(f.sorted, [sorted_column(false, false)]);
        // Nulls and a single value is not constant.
        assert!(file_order(&[&[None, Some(1)]]).constant.is_empty());
    }

    #[test]
    fn floats_are_constant_under_total_equality() {
        let constant = |a: &[f64]| {
            let mut state = SortingState::new(&[field("a")], vec![], vec![]);
            let a = PrimitiveArray::<f64>::from_slice(a);
            state.row_group(&[ColumnOrder::detect(&a)]);
            state.row_group(&[ColumnOrder::detect(&a)]);
            state.file_sortedness()
        };
        // `0.0 == -0.0`, and all NaNs are equal.
        assert_eq!(constant(&[0.0, -0.0]).constant, ["a"]);
        assert_eq!(constant(&[f64::NAN, -f64::NAN]).constant, ["a"]);
        assert!(constant(&[1.0, f64::NAN]).constant.is_empty());
    }

    #[test]
    fn missing_boundaries_are_unknown() {
        // Sorted by a flag of the frame, for a type no boundary is kept for: it is not all null.
        let mut state = SortingState::new(&[field("a"), field("b")], vec![], vec![]);
        state.row_group(&[ColumnOrder::sorted(0, false, false), column(&[Some(1)])]);
        let f = state.file_sortedness();
        assert_eq!(f.constant, ["b"]);
        assert!(f.sorted.is_empty());
    }

    #[test]
    fn unknown_row_group_breaks_the_file() {
        let mut state = SortingState::new(&[field("a")], vec![], vec![vec!["a".to_string()]]);
        state.row_group(&[column(&[Some(1), Some(2)])]);
        state.unknown_row_group();
        let f = state.file_sortedness();
        assert!(f.sorted.is_empty() && f.constant.is_empty());
        // What the plan says of the groups stays.
        assert_eq!(f.parted, [["a"]]);
    }

    #[test]
    fn plan_keys_are_the_file_order() {
        let key = |column| SortingKey {
            column,
            descending: false,
            nulls_last: Some(true),
        };
        let mut state = SortingState::new(&[field("a"), field("b")], vec![key(0), key(1)], vec![]);
        let mut for_key = ColumnOrder::unknown(0);
        for_key.key_ok = true;
        state.row_group(&[for_key.clone(), for_key.clone()]);
        // The second group cannot state the second key: the file doesn't either.
        state.row_group(&[for_key, ColumnOrder::unknown(0)]);
        let f = state.file_sortedness();
        assert_eq!(f.sorted.len(), 1);
        assert_eq!(f.sorted[0].column, "a");
        assert!(!f.sorted[0].nulls_first);
    }

    #[test]
    fn metadata_json_round_trips() {
        let f = FileSortedness {
            rows: 12,
            sorted: vec![sorted_column(true, true)],
            constant: vec!["c".to_string()],
            parted: vec![vec!["a".to_string(), "b".to_string()]],
        };
        let kv = f.to_key_value().unwrap();
        assert_eq!(kv.key, SORTEDNESS_KEY);
        assert_eq!(
            FileSortedness::from_json(kv.value.as_deref().unwrap()),
            Some(f)
        );
        assert!(FileSortedness::default().to_key_value().is_none());
        // Unknown versions are not understood.
        let future = r#"{"version": 2, "sorted": [], "constant": [], "parted": []}"#;
        assert_eq!(FileSortedness::from_json(future), None);
    }
}
