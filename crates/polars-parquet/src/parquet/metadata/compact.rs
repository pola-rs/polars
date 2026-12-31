//! Compact replacements for the format-crate read-path types: `FileMetaData`,
//! `RowGroup`, `ColumnChunk`, `ColumnMetaData`, `Statistics`. Produced by the
//! hand-written Thrift decoder in [`crate::parquet::handwritten_thrift`] and
//! consumed by [`super::FileMetadata::from_compact`].
//!
//! Two wins over the format-crate types:
//!
//! 1. **Smaller resident footprint.** Fields with no in-tree consumer
//!    (`encodings`, `path_in_schema`, `key_value_metadata`, `type_`) are
//!    omitted entirely, `encoding_stats` is reduced to one flag, and
//!    `size_statistics` to one size.
//!    Saves ~110 bytes per `ColumnChunk` × 200k chunks on a wide file.
//!
//! 2. **Shared-buffer statistics.** `min_value` / `max_value` are stored as
//!    `(offset, len)` ranges into the footer [`Buffer<u8>`] rather than
//!    per-stat `Vec<u8>` allocations. On a 10k-col × 20-rg file with stats
//!    this drops ~400k heap allocs to zero. The buffer itself is held once
//!    on [`super::FileMetadata::footer_buf`].

use polars_buffer::Buffer;
use polars_parquet_format::{
    ColumnCryptoMetaData, EncryptionAlgorithm, KeyValue, SchemaElement, SortingColumn,
};

use super::column_order::ColumnOrderTag;
use crate::parquet::compression::Compression;

/// `(offset, len)` into a shared [`Buffer<u8>`] holding the footer bytes.
/// Used by [`CompactStatistics`] to reference `min_value` / `max_value`
/// payloads in the footer without per-value heap allocation.
///
/// Both fields are `u32`; footers larger than 4 GiB cannot be represented.
/// Parquet footer size is dominated by per-column metadata and in practice
/// sits well under this limit even for 100k-column tables. Construction
/// sites cast from `usize` with `as u32` (silent truncation). Audit these
/// if the 4 GiB invariant is ever in doubt.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ByteRange {
    pub offset: u32,
    pub len: u32,
}

impl ByteRange {
    /// Resolve this range against the shared `buf`. Caller must pass the
    /// same buffer the range was produced from (typically the parquet footer).
    #[inline]
    pub(crate) fn resolve<'a>(&self, buf: &'a [u8]) -> &'a [u8] {
        &buf[self.offset as usize..(self.offset as usize + self.len as usize)]
    }
}

/// Compact replacement for `polars_parquet_format::Statistics`.
///
/// Deprecated `max` / `min` fields skipped (polars reads `max_value` /
/// `min_value`). Modern values are stored as offsets into the file's
/// footer buffer, available via [`super::FileMetadata::footer_buf`].
#[derive(Debug, Clone)]
pub(crate) struct CompactStatistics {
    pub null_count: Option<i64>,
    pub nan_count: Option<i64>,
    pub distinct_count: Option<i64>,
    pub max_value: Option<ByteRange>,
    pub min_value: Option<ByteRange>,
    pub is_max_value_exact: Option<bool>,
    pub is_min_value_exact: Option<bool>,
}

/// Compact replacement for `polars_parquet_format::ColumnMetaData`.
///
/// Drops fields with no read-path consumer:
/// - `type_`: `ColumnDescriptor::primitive_type.physical_type` covers it
/// - `encodings`: no in-workspace caller
/// - `path_in_schema`: `ColumnDescriptor::path_in_schema` covers it
/// - `key_value_metadata`: only file-level KV is exposed
///
/// `encoding_stats` is reduced to `dictionary_fallback`, and `size_statistics`
/// to `unencoded_byte_array_data_bytes`.
#[derive(Debug, Clone)]
pub(crate) struct CompactColumnMetaData {
    pub codec: Compression,
    pub num_values: i64,
    pub total_uncompressed_size: i64,
    pub total_compressed_size: i64,
    pub data_page_offset: i64,
    pub index_page_offset: Option<i64>,
    pub dictionary_page_offset: Option<i64>,
    pub statistics: Option<CompactStatistics>,
    pub bloom_filter_offset: Option<i64>,
    pub bloom_filter_length: Option<i32>,
    /// Whether some data pages are not dictionary-encoded, from the page
    /// encoding stats. `None` when the writer doesn't record them.
    pub dictionary_fallback: Option<bool>,
    /// Combined length in bytes of all byte array values in the chunk, from the
    /// size statistics. Every occurrence counts, so a value repeated ten times
    /// counts ten times. Nulls and the 4-byte length prefixes don't count.
    /// `None` if the file doesn't have it.
    pub unencoded_byte_array_data_bytes: Option<i64>,
}

/// Compact replacement for `polars_parquet_format::ColumnChunk`.
///
/// Drops `file_path` and `file_offset`. Neither has read-path consumers in
/// this build (the write path constructs format-crate types).
///
/// `meta_data` is only `None` for encrypted columns whose metadata is stored
/// encrypted in `crypto.encrypted_column_metadata`.
#[derive(Debug, Clone)]
pub(crate) struct CompactColumnChunk {
    pub meta_data: Option<CompactColumnMetaData>,
    pub offset_index_offset: Option<i64>,
    pub offset_index_length: Option<i32>,
    pub column_index_offset: Option<i64>,
    pub column_index_length: Option<i32>,
    /// Set for encrypted columns. Boxed as it's rarely present.
    pub crypto: Option<Box<CompactColumnCrypto>>,
}

/// Encryption details of an encrypted column chunk.
#[derive(Debug, Clone)]
pub(crate) struct CompactColumnCrypto {
    pub crypto_metadata: ColumnCryptoMetaData,
    /// The encrypted column metadata as a range into the footer.
    pub encrypted_column_metadata: Option<ByteRange>,
}

/// Compact replacement for `polars_parquet_format::RowGroup`.
///
/// `file_offset`, `total_compressed_size`, `ordinal` are dropped (no
/// in-workspace consumers).
#[derive(Debug, Clone)]
pub(crate) struct CompactRowGroup {
    pub columns: Vec<CompactColumnChunk>,
    pub total_byte_size: i64,
    pub num_rows: i64,
    pub sorting_columns: Option<Vec<SortingColumn>>,
}

/// Compact replacement for `polars_parquet_format::FileMetaData`.
///
/// `schema` and `key_value_metadata` stay as lists of format-crate structs
/// because downstream consumers (`SchemaDescriptor::try_from_thrift`,
/// `FileMetadata::key_value_metadata`) expect that shape. `column_orders` uses
/// the local [`ColumnOrderTag`] (the format crate has no `IEEE754TotalOrder`
/// variant). `sorting_columns` lives on `CompactRowGroup` and stays format-crate.
#[derive(Debug, Clone)]
pub(crate) struct CompactFileMetaData {
    pub version: i32,
    pub schema: Vec<SchemaElement>,
    /// Ascending `schema` indices whose `logical_type` holds a variant
    /// this reader doesn't know (so it decoded as `None`).
    pub unrecognized: Vec<usize>,
    pub num_rows: i64,
    pub row_groups: Vec<CompactRowGroup>,
    pub key_value_metadata: Option<Vec<KeyValue>>,
    pub created_by: Option<String>,
    pub column_orders: Option<Vec<ColumnOrderTag>>,
    /// Only set for encrypted files with a plaintext footer.
    pub encryption_algorithm: Option<EncryptionAlgorithm>,
    /// Only set for encrypted files with a plaintext footer.
    pub footer_signing_key_metadata: Option<Vec<u8>>,
    /// The footer buffer the [`CompactStatistics`] `ByteRange`s point into.
    /// `from_compact` stores it on [`super::FileMetadata::footer_buf`] so
    /// stats payloads remain resolvable for the lifetime of the metadata.
    pub footer_buf: Buffer<u8>,
}
