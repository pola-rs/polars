//! Encapsulated logic components.
pub mod apply_extra_ops;
pub mod bridge;
pub mod column_selector;
pub mod default_field_values;
#[cfg(feature = "parquet")]
pub mod equality_deletes;
pub mod equality_keys;
pub mod errors;
pub mod forbid_extra_columns;
pub mod physical_position;
pub mod physical_slice;
pub mod predicate;
pub mod projection;
pub mod reader_operation_pushdown;
pub mod row_deletions;
