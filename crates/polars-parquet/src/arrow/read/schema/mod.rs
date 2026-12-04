//! APIs to handle Parquet <-> Arrow schemas.
use std::sync::Arc;

use polars_arrow::datatypes::{ArrowSchema, TimeUnit};

mod convert;
mod metadata;

pub(crate) use convert::*;
pub use convert::{parquet_to_arrow_schema, parquet_to_arrow_schema_with_options};
pub use metadata::{read_custom_key_value_metadata, read_schema_from_metadata};
use polars_error::{PolarsResult, polars_ensure};
use polars_utils::aliases::{InitHashMaps, PlHashMap, PlHashSet};
use polars_utils::pl_str::PlSmallStr;

use self::metadata::parse_key_value_metadata;
use crate::arrow::geo::apply_geo_metadata;
pub use crate::parquet::metadata::{FileMetadata, KeyValue, SchemaDescriptor};
pub use crate::parquet::schema::types::ParquetType;

/// Field metadata marking the key of a map whose scan schema was given: an INT96 key decoded to a
/// unit coarser than nanoseconds must not silently drop precision (distinct keys would collapse).
pub(crate) const MAP_KEY_EXACT: &str = "_PL_MAP_KEY_EXACT";

/// Options when inferring schemas from Parquet.
///
/// The structure mirrors the schema's nesting: `nested` holds the options for named child
/// fields, and the conversion descends through it with [`enter_nested`][Self::enter_nested].
#[derive(Clone, Debug)]
pub struct SchemaInferenceOptions {
    /// The TimeUnit INT96 timestamps convert to (they store a Julian day plus nanoseconds-of-day
    /// and carry no unit of their own).
    ///
    /// This defaults to `TimeUnit::Nanosecond`, but INT96 timestamps outside of the range of years 1678-2262,
    /// will overflow when parsed as `Timestamp(TimeUnit::Nanosecond)`. Setting this to a lower resolution
    /// (e.g. TimeUnit::Millisecond) will result in loss of precision, but support a larger range of dates
    /// without overflowing when parsing the data.
    pub int96_coerce_to_timeunit: TimeUnit,

    /// Options for the named fields inside this one. Values are fully resolved at construction.
    pub nested: PlHashMap<PlSmallStr, Arc<SchemaInferenceOptions>>,

    /// Like `nested`, by the Parquet field ID of the child. Tried first, and only for fields
    /// that carry an ID: a mapped table (Iceberg, Delta column mapping) names its columns in
    /// files differently from the scan's schema.
    pub nested_by_id: PlHashMap<i32, Arc<SchemaInferenceOptions>>,

    /// The options of the key of a map: the first child of its entries group, by position.
    /// Used when `nested` and `nested_by_id` have no entry for it, as writers name it
    /// differently (`key`, `keys`, no field ID, ...) and `default` is the value's.
    pub map_key: Option<Arc<SchemaInferenceOptions>>,

    /// The root default options, applying to any field `nested` has no entry for (a field the
    /// scan's schema says nothing about). `None` means these options are the default themselves.
    pub default: Option<Arc<SchemaInferenceOptions>>,
}

impl SchemaInferenceOptions {
    /// The options for the field `name` with Parquet field ID `id` inside the current one.
    pub fn enter_nested(&self, name: &str, id: Option<i32>) -> &SchemaInferenceOptions {
        self.enter_nested_exact(name, id)
            .or(self.default.as_deref())
            .unwrap_or(self)
    }

    /// Like [`enter_nested`][Self::enter_nested], but only for a field the options name (by ID or
    /// name), without the default.
    pub fn enter_nested_exact(
        &self,
        name: &str,
        id: Option<i32>,
    ) -> Option<&SchemaInferenceOptions> {
        id.and_then(|id| self.nested_by_id.get(&id))
            .or_else(|| self.nested.get(name))
            .map(|options| &**options)
    }
}

impl Default for SchemaInferenceOptions {
    fn default() -> Self {
        SchemaInferenceOptions {
            int96_coerce_to_timeunit: TimeUnit::Nanosecond,
            nested: PlHashMap::default(),
            nested_by_id: PlHashMap::default(),
            map_key: None,
            default: None,
        }
    }
}

/// Infers a [`ArrowSchema`] from parquet's [`FileMetadata`].
///
/// This converts the Parquet types declared in the file's Parquet schema to Arrow's equivalent.
/// The Arrow schema stored under the metadata key `"ARROW:schema"`, if any, adds what the Parquet
/// types cannot express, such as time zones and categorical types.
///
/// # Error
/// - Errors if the key `"ARROW:schema"` exists but is not correctly encoded.
/// - Errors if the parquet schema contains duplicate top-level column names, since
///   the resulting [`ArrowSchema`] cannot represent them.
pub fn infer_schema(file_metadata: &FileMetadata) -> PolarsResult<ArrowSchema> {
    infer_schema_with_options(file_metadata, &SchemaInferenceOptions::default())
}

/// Like [`infer_schema`] but with configurable options which affects the behavior of inference
pub fn infer_schema_with_options(
    file_metadata: &FileMetadata,
    options: &SchemaInferenceOptions,
) -> PolarsResult<ArrowSchema> {
    let fields = file_metadata.schema().fields();
    let mut seen = PlHashSet::with_capacity(fields.len());
    for f in fields {
        polars_ensure!(seen.insert(f.name()), duplicate = f.name());
    }

    let mut metadata = parse_key_value_metadata(file_metadata.key_value_metadata());

    let arrow_hints = read_schema_from_metadata(&mut metadata)?;
    let mut schema = parquet_to_arrow_schema_with_options(fields, options, arrow_hints.as_ref())?;
    apply_geo_metadata(&metadata, &mut schema);
    Ok(schema)
}
