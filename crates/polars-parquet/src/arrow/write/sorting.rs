//! Detection of the row order of a column and the `sorting_columns` of a row group.
//!
//! A row group may declare the lexicographic order its rows are in. Writers state it from facts
//! they already know ([`SortingKey`]) and from a scan of each flat column's values
//! ([`ColumnOrder::detect`]), which stops at the first row that breaks the order.

use polars_arrow::array::{
    Array, BinaryArray, BinaryViewArray, BooleanArray, PrimitiveArray, Utf8Array, Utf8ViewArray,
};
use polars_arrow::datatypes::{PhysicalType, PrimitiveType};
use polars_parquet_format::SortingColumn;

use super::ParquetType;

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

/// The order of one column in one row group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColumnOrder {
    pub null_count: usize,
    pub order: Order,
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
            key_ok: false,
        }
    }

    /// The column is sorted as given.
    pub fn sorted(null_count: usize, descending: bool, nulls_first: bool) -> Self {
        Self {
            null_count,
            order: Order::Sorted {
                descending: Some(descending),
                nulls_first: (null_count > 0).then_some(nulls_first),
            },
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
        Self {
            null_count,
            order,
            key_ok,
        }
    }
}

trait IsNanValue {
    fn is_nan_value(&self) -> bool;
}

macro_rules! no_nan {
    ($($t:ty),*) => {$(impl IsNanValue for $t {
        fn is_nan_value(&self) -> bool {
            false
        }
    })*};
}
no_nan!(i8, i16, i32, i64, i128, u8, u16, u32, u64);

impl IsNanValue for f32 {
    fn is_nan_value(&self) -> bool {
        self.is_nan()
    }
}

impl IsNanValue for f64 {
    fn is_nan_value(&self) -> bool {
        self.is_nan()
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
    if let Some(key) = plan.first() {
        if let Some(order) = orders.get(key.column) {
            let nulls_last = match (key.nulls_last, order.null_count) {
                (_, 0) => Some(false),
                (Some(nulls_last), _) => Some(nulls_last),
                (None, _) => None,
            };
            if let Some(nulls_last) = nulls_last {
                if order.key_ok && statable(key.column) {
                    out.push(SortingColumn {
                        column_idx: leaf_offsets[key.column] as i32,
                        descending: key.descending,
                        nulls_first: !nulls_last,
                    });
                    listed[key.column] = true;
                }
            }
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
        let a = PrimitiveArray::<f64>::from_slice([f64::NAN, f64::NAN]);
        assert_eq!(ColumnOrder::detect(&a).order, Order::Unsorted);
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
            plan_col,
            detected,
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
        let mut other_key = plan_col;
        other_key.null_count = 0;
        let orders2 = [plan_col, other_key];
        assert_eq!(
            cols(sorting_columns(&orders2, &[0, 1], &[key(0), key(1)])),
            [(0, false, true)]
        );
        // A key after a nested column is not stated.
        assert!(sorting_columns(&orders2, &[0, 2], &[key(1)]).is_empty());

        // A plan key with unknown null placement is only stated without nulls; the list is cut.
        let mut with_nulls = plan_col;
        with_nulls.null_count = 1;
        let orders = [with_nulls, detected];
        let got = sorting_columns(&orders, &[0, 1], &[key(0)]);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].column_idx, 1);
    }
}
