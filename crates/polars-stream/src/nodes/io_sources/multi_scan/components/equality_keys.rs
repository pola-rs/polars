//! Iceberg equality delete keys: encoding, key maps, and the probe of data rows.
use std::fmt;
use std::sync::Arc;

use polars_arrow::bitmap::MutableBitmap;
use polars_async::executor::AbortOnDropHandle;
use polars_core::chunked_array::ops::row_encode::{
    encode_rows_unordered, encode_rows_with_layout, get_row_encoding_layout, rows_dtype,
};
use polars_core::prelude::{BinaryOffsetChunked, BooleanChunked, Column, DataType, PlHashMap};
use polars_core::schema::Schema;
use polars_core::schema::iceberg::IcebergSchema;
use polars_core::series::Series;
use polars_error::{PolarsResult, polars_bail};
use polars_row::{RowEncodingLayout, RowEncodingOptions, RowEncodingOutput};
use polars_utils::pl_str::PlSmallStr;
use polars_utils::relaxed_cell::RelaxedCell;

use crate::nodes::io_sources::multi_scan::components::projection::builder::ProjectionBuilder;

/// Fixed-width keys of at most 128 bits are packed into an integer, others are row-encoded bytes.
/// Both encode nulls, so null equals null.
#[derive(Clone)]
pub enum KeyLayout {
    Packed(RowEncodingLayout),
    Bytes,
}

impl KeyLayout {
    pub fn new(key_schema: &IcebergSchema) -> PolarsResult<Self> {
        let dtypes: Vec<DataType> = key_schema
            .values()
            .map(|c| c.type_.to_polars_dtype())
            .collect::<PolarsResult<_>>()?;
        let opts = vec![RowEncodingOptions::new_unsorted(); dtypes.len()];
        let layout = get_row_encoding_layout(&dtypes, &opts, RowEncodingOutput::Optimal);
        Ok(match rows_dtype(&layout) {
            DataType::UInt32 | DataType::UInt64 => Self::Packed(layout),
            #[cfg(feature = "dtype-u128")]
            DataType::UInt128 => Self::Packed(layout),
            _ => Self::Bytes,
        })
    }
}

pub enum EncodedKeys {
    Packed(Vec<u128>),
    Bytes(BinaryOffsetChunked),
}

impl EncodedKeys {
    pub fn len(&self) -> usize {
        match self {
            Self::Packed(keys) => keys.len(),
            Self::Bytes(keys) => keys.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Key -> greatest data sequence number of a delete file holding it.
pub enum KeyMap {
    Packed(PlHashMap<u128, i64>),
    Bytes(PlHashMap<Box<[u8]>, i64>),
}

impl KeyMap {
    pub fn new(layout: &KeyLayout) -> Self {
        match layout {
            KeyLayout::Packed(_) => Self::Packed(PlHashMap::default()),
            KeyLayout::Bytes => Self::Bytes(PlHashMap::default()),
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Packed(map) => map.len(),
            Self::Bytes(map) => map.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Keeps the greatest `seq` per key. Returns the bytes of the new keys.
    pub fn insert_max(&mut self, encoded: &EncodedKeys, seq: i64) -> usize {
        match (self, encoded) {
            (Self::Packed(map), EncodedKeys::Packed(keys)) => {
                map.reserve(keys.len());
                let before = map.len();
                for key in keys {
                    map.entry(*key)
                        .and_modify(|max| *max = (*max).max(seq))
                        .or_insert(seq);
                }
                (map.len() - before) * size_of::<u128>()
            },
            (Self::Bytes(map), EncodedKeys::Bytes(keys)) => {
                map.reserve(keys.len());
                let mut new_bytes = 0;
                for key in key_iter(keys) {
                    match map.get_mut(key) {
                        Some(max) => *max = (*max).max(seq),
                        None => {
                            new_bytes += key.len();
                            map.insert(key.into(), seq);
                        },
                    }
                }
                new_bytes
            },
            _ => unreachable!("keys are encoded with the layout of their map"),
        }
    }

    /// Clears the keep bits from `offset` of rows whose key has a greater sequence number.
    pub fn probe(
        &self,
        keep: &mut MutableBitmap,
        offset: usize,
        encoded: &EncodedKeys,
        data_sequence_number: i64,
    ) {
        match (self, encoded) {
            (Self::Packed(map), EncodedKeys::Packed(keys)) => {
                for (i, key) in keys.iter().enumerate() {
                    if map.get(key).is_some_and(|seq| *seq > data_sequence_number) {
                        keep.set(offset + i, false);
                    }
                }
            },
            (Self::Bytes(map), EncodedKeys::Bytes(keys)) => {
                for (i, key) in key_iter(keys).enumerate() {
                    if map.get(key).is_some_and(|seq| *seq > data_sequence_number) {
                        keep.set(offset + i, false);
                    }
                }
            },
            _ => unreachable!("keys are encoded with the layout of their map"),
        }
    }
}

pub fn probe_maps(
    keep: &mut MutableBitmap,
    offset: usize,
    maps: &[Arc<KeyMap>],
    encoded: &[EncodedKeys],
    data_sequence_number: i64,
) {
    for (map, encoded) in maps.iter().zip(encoded) {
        map.probe(keep, offset, encoded, data_sequence_number);
    }
}

pub fn encode_keys(columns: &[Column], layout: &KeyLayout) -> PolarsResult<EncodedKeys> {
    Ok(match layout {
        KeyLayout::Packed(layout) => EncodedKeys::Packed(packed_keys(&encode_rows_with_layout(
            columns, layout, false,
        )?)?),
        KeyLayout::Bytes => EncodedKeys::Bytes(encode_rows_unordered(columns)?),
    })
}

fn packed_keys(rows: &Series) -> PolarsResult<Vec<u128>> {
    Ok(match rows.dtype() {
        DataType::UInt32 => rows.u32()?.into_no_null_iter().map(u128::from).collect(),
        DataType::UInt64 => rows.u64()?.into_no_null_iter().map(u128::from).collect(),
        #[cfg(feature = "dtype-u128")]
        DataType::UInt128 => rows.u128()?.into_no_null_iter().collect(),
        dtype => polars_bail!(
            ComputeError: "iceberg equality deletes: packed keys of type {dtype}"
        ),
    })
}

fn key_iter(encoded: &BinaryOffsetChunked) -> impl Iterator<Item = &[u8]> {
    encoded.downcast_iter().flat_map(|arr| arr.values_iter())
}

/// The probe of a single-pass data file while its key maps are built.
pub struct EqualityProbeInit {
    /// The scan's projection plus the hidden key columns.
    pub projection_builder: ProjectionBuilder,
    /// The key columns read for the probe only.
    pub hidden_columns: Arc<Schema>,
    pub scan_source_idx: usize,
    pub data_sequence_number: i64,
    /// The names of the key columns in the morsels.
    pub key_names: Vec<PlSmallStr>,
    /// For each group, the indices of its key columns in `key_names`, and its key layout.
    pub groups: Vec<(Vec<usize>, KeyLayout)>,
    /// One key map per group.
    pub maps: AbortOnDropHandle<PolarsResult<Vec<Arc<KeyMap>>>>,
}

impl EqualityProbeInit {
    /// Waits for the key maps.
    pub async fn into_read(self) -> PolarsResult<EqualityProbeRead> {
        let maps = self.maps.await?;
        let groups = self
            .groups
            .into_iter()
            .zip(maps)
            .map(|((columns, layout), map)| ProbeGroup {
                columns,
                layout,
                map,
            })
            .collect();
        Ok(EqualityProbeRead {
            projection_builder: self.projection_builder,
            hidden_columns: self.hidden_columns,
            probe: EqualityProbe {
                scan_source_idx: self.scan_source_idx,
                data_sequence_number: self.data_sequence_number,
                key_names: self.key_names,
                groups,
                filter: None,
                rows_probed: RelaxedCell::new_u64(0),
                rows_deleted: RelaxedCell::new_u64(0),
            },
        })
    }
}

/// What the read of a data file with an equality probe needs.
pub struct EqualityProbeRead {
    pub projection_builder: ProjectionBuilder,
    pub hidden_columns: Arc<Schema>,
    pub probe: EqualityProbe,
}

/// The equality delete groups of a data file, probed per morsel.
pub struct EqualityProbe {
    scan_source_idx: usize,
    data_sequence_number: i64,
    key_names: Vec<PlSmallStr>,
    groups: Vec<ProbeGroup>,
    /// Where the scan's filter runs, if it has one.
    pub filter: Option<&'static str>,
    rows_probed: RelaxedCell<u64>,
    rows_deleted: RelaxedCell<u64>,
}

struct ProbeGroup {
    /// Indices into `EqualityProbe::key_names`.
    columns: Vec<usize>,
    layout: KeyLayout,
    map: Arc<KeyMap>,
}

/// The rows of a morsel that are not deleted.
pub enum ProbeKeep {
    All,
    None,
    Mask(BooleanChunked),
}

impl EqualityProbe {
    pub fn key_names(&self) -> &[PlSmallStr] {
        &self.key_names
    }

    /// `key_columns` holds the key columns of a morsel of `height` rows, in `key_names` order.
    pub fn keep(&self, key_columns: &[Column], height: usize) -> PolarsResult<ProbeKeep> {
        self.rows_probed.fetch_add(height as u64);
        if height == 0 {
            return Ok(ProbeKeep::All);
        }

        let mut keep: Option<MutableBitmap> = None;
        for group in &self.groups {
            let columns: Vec<Column> = group
                .columns
                .iter()
                .map(|i| key_columns[*i].clone())
                .collect();

            // Constant keys, such as the defaults of missing keys, are probed once.
            if columns.iter().all(|c| matches!(c, Column::Scalar(_))) {
                let first: Vec<Column> = columns.iter().map(|c| c.new_from_index(0, 1)).collect();
                let mut first_keep = MutableBitmap::from_len_set(1);
                group.map.probe(
                    &mut first_keep,
                    0,
                    &encode_keys(&first, &group.layout)?,
                    self.data_sequence_number,
                );
                if !first_keep.get(0) {
                    self.rows_deleted.fetch_add(height as u64);
                    return Ok(ProbeKeep::None);
                }
                continue;
            }

            let encoded = encode_keys(&columns, &group.layout)?;
            group.map.probe(
                keep.get_or_insert_with(|| MutableBitmap::from_len_set(height)),
                0,
                &encoded,
                self.data_sequence_number,
            );
        }

        let Some(keep) = keep else {
            return Ok(ProbeKeep::All);
        };
        Ok(match keep.unset_bits() {
            0 => ProbeKeep::All,
            n if n == height => {
                self.rows_deleted.fetch_add(height as u64);
                ProbeKeep::None
            },
            n => {
                self.rows_deleted.fetch_add(n as u64);
                ProbeKeep::Mask(BooleanChunked::from_bitmap(
                    PlSmallStr::EMPTY,
                    keep.freeze(),
                ))
            },
        })
    }

    pub fn log_counts(&self) {
        let filter = self
            .filter
            .map(|f| format!("filter: {f}, "))
            .unwrap_or_default();
        eprintln!(
            "[EqualityDeletes]: scan_source_idx: {}, single pass, {filter}rows probed: {}, \
            deleted: {}",
            self.scan_source_idx,
            self.rows_probed.load(),
            self.rows_deleted.load(),
        );
    }
}

impl fmt::Debug for EqualityProbe {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EqualityProbe")
            .field("scan_source_idx", &self.scan_source_idx)
            .field("data_sequence_number", &self.data_sequence_number)
            .field("key_names", &self.key_names)
            .field("groups", &self.groups.len())
            .finish()
    }
}
