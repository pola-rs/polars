use std::io::Write;
use std::sync::Arc;

use polars_arrow::datatypes::ArrowSchema;
use polars_error::{PolarsError, PolarsResult};
use polars_parquet_format::SortingColumn;
use polars_utils::version::{
    get_polars_lib_build_commit, get_polars_lib_name, get_polars_lib_version,
};

use super::schema::schema_to_metadata_key;
use super::sorting::SORTEDNESS_KEY;
use super::{ThriftFileMetadata, WriteOptions, to_parquet_schema};
use crate::arrow::geo::{FileStatistics, GEO_KEY, geo_key_value};
use crate::parquet::encryption::encrypt::FileEncryptionProperties;
use crate::parquet::metadata::{KeyValue, SchemaDescriptor};
use crate::parquet::write::{RowGroupIterColumns, WriteOptions as FileWriteOptions};

/// An interface to write a parquet to a [`Write`]
pub struct FileWriter<W: Write> {
    writer: crate::parquet::write::FileWriter<W>,
    schema: ArrowSchema,
    options: WriteOptions,
    created_by: String,
}

// Accessors
impl<W: Write> FileWriter<W> {
    /// The options assigned to the file
    pub fn options(&self) -> WriteOptions {
        self.options
    }

    /// The `created_by` of the file.
    pub fn created_by(&self) -> &str {
        &self.created_by
    }

    /// The number of rows written so far.
    pub fn num_rows(&self) -> u64 {
        self.writer.num_rows()
    }

    /// The [`SchemaDescriptor`] assigned to this file
    pub fn parquet_schema(&self) -> &SchemaDescriptor {
        self.writer.schema()
    }

    /// The [`ArrowSchema`] assigned to this file
    pub fn schema(&self) -> &ArrowSchema {
        &self.schema
    }

    /// The metadata of the written file. None until the file has ended, and never set for encrypted files.
    pub fn metadata(&self) -> Option<&ThriftFileMetadata> {
        self.writer.metadata()
    }
}

impl<W: Write> FileWriter<W> {
    /// Returns a new [`FileWriter`].
    ///
    /// # Errors
    /// If encryption properties are set and are not valid for the file schema.
    pub fn try_new_with_parquet_schema(
        writer: W,
        schema: ArrowSchema,
        parquet_schema: SchemaDescriptor,
        options: WriteOptions,
        encryption_properties: Option<Arc<FileEncryptionProperties>>,
    ) -> PolarsResult<Self> {
        let created_by = format!(
            "{} version {} (build {})",
            get_polars_lib_name(),
            get_polars_lib_version(),
            get_polars_lib_build_commit()
        );

        Ok(Self {
            writer: crate::parquet::write::FileWriter::try_new(
                writer,
                parquet_schema,
                FileWriteOptions {
                    version: options.version,
                    write_statistics: options.has_statistics(),
                },
                Some(created_by.clone()),
                encryption_properties,
            )?,
            schema,
            options,
            created_by,
        })
    }

    /// Returns a new [`FileWriter`].
    ///
    /// # Error
    /// If it is unable to derive a parquet schema from [`ArrowSchema`], or the encryption
    /// properties are set and not valid for the file schema.
    pub fn try_new(
        writer: W,
        schema: ArrowSchema,
        options: WriteOptions,
        encryption_properties: Option<Arc<FileEncryptionProperties>>,
    ) -> PolarsResult<Self> {
        let parquet_schema = to_parquet_schema(&schema)?;
        Self::try_new_with_parquet_schema(
            writer,
            schema,
            parquet_schema,
            options,
            encryption_properties,
        )
    }

    /// Writes a row group to the file.
    pub fn write(
        &mut self,
        num_rows: u64,
        row_group: RowGroupIterColumns<'_, PolarsError>,
    ) -> PolarsResult<()> {
        Ok(self.writer.write(num_rows, row_group)?)
    }

    /// Writes a row group to the file, stating the order of its rows.
    pub fn write_with_sorting_columns(
        &mut self,
        num_rows: u64,
        row_group: RowGroupIterColumns<'_, PolarsError>,
        sorting_columns: Option<Vec<SortingColumn>>,
    ) -> PolarsResult<()> {
        Ok(self
            .writer
            .write_with_sorting_columns(num_rows, row_group, sorting_columns)?)
    }

    /// Writes the footer of the parquet file. Returns the total size of the file.
    /// If `key_value_metadata` is provided, the value is taken as-is. If it is not provided,
    /// the Arrow schema is added to the metadata. GeoParquet `geo` metadata is added if enabled
    /// and not already present.
    ///
    /// An entry of the [`SORTEDNESS_KEY`] in `key_value_metadata` is dropped: only the owner of
    /// the writer states the order of the rows, see [`Self::end_with_sortedness`].
    pub fn end(&mut self, key_value_metadata: Option<Vec<KeyValue>>) -> PolarsResult<u64> {
        self.end_with_sortedness(key_value_metadata, None)
    }

    /// As [`Self::end`], and writes `sortedness`, the entry the owner of the writer built from the
    /// rows it tracked, as the [`SORTEDNESS_KEY`] entry.
    pub fn end_with_sortedness(
        &mut self,
        key_value_metadata: Option<Vec<KeyValue>>,
        sortedness: Option<KeyValue>,
    ) -> PolarsResult<u64> {
        let mut key_value_metadata =
            key_value_metadata.unwrap_or_else(|| vec![schema_to_metadata_key(&self.schema)]);
        // Metadata is often copied from another file: its entry says nothing of these rows.
        key_value_metadata.retain(|kv| kv.key != SORTEDNESS_KEY);
        key_value_metadata.extend(sortedness);
        // GeoParquet's `bbox` needs both the minimum and the maximum.
        let statistics = (self.options.statistics.min_value && self.options.statistics.max_value)
            .then(|| FileStatistics {
                columns: self.writer.schema().columns(),
                row_groups: self.writer.row_groups(),
            });
        if !key_value_metadata.iter().any(|kv| kv.key == GEO_KEY)
            && let Some(geo) = geo_key_value(&self.schema, statistics.as_ref())?
        {
            key_value_metadata.push(geo);
        }
        Ok(self.writer.end(Some(key_value_metadata))?)
    }

    /// Consumes this writer and returns the inner writer
    pub fn into_inner(self) -> W {
        self.writer.into_inner()
    }

    /// Returns the underlying writer and [`ThriftFileMetadata`]
    /// # Panics
    /// This function panics if [`Self::end`] has not yet been called
    pub fn into_inner_and_metadata(self) -> (W, ThriftFileMetadata) {
        self.writer.into_inner_and_metadata()
    }
}
