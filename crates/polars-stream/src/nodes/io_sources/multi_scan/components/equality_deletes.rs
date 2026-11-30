//! Iceberg equality deletes, applied as a positional mask per data file.
//!
//! Per group (one set of equality field IDs in one scope), the group's delete files are read once
//! into a map from row-encoded key to the greatest data sequence number of a delete file holding
//! it. A data row is deleted if that number is greater than its data file's.
use std::sync::Arc;

use futures::StreamExt;
use futures::stream::FuturesUnordered;
use polars_arrow::bitmap::MutableBitmap;
use polars_async::executor::AbortOnDropHandle;
use polars_core::chunked_array::ops::row_encode::{
    encode_rows_unordered, encode_rows_with_layout, get_row_encoding_layout, rows_dtype,
};
use polars_core::frame::DataFrame;
use polars_core::prelude::{BinaryOffsetChunked, Column, DataType, PlHashMap};
use polars_core::schema::iceberg::{IcebergSchema, IcebergSchemaRef};
use polars_core::schema::{Schema, SchemaRef};
use polars_core::series::Series;
use polars_error::{PolarsResult, polars_bail, polars_ensure};
use polars_io::cloud::CloudOptions;
use polars_plan::dsl::default_values::IcebergDefaultFieldValues;
use polars_plan::dsl::deletion::{
    IcebergDeletionFiles, IcebergEqualityDeleteFile, IcebergEqualityRefs,
};
use polars_plan::dsl::{
    CastColumnsPolicy, ColumnMapping, ExtraColumnsPolicy, MissingColumnsPolicy, ScanSource,
};
use polars_row::{RowEncodingLayout, RowEncodingOptions, RowEncodingOutput};
use polars_utils::pl_path::PlRefPath;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::row_counter::RowCounter;

use crate::nodes::io_sources::multi_scan::components::apply_extra_ops::ApplyExtraOps;
use crate::nodes::io_sources::multi_scan::components::projection::builder::ProjectionBuilder;
use crate::nodes::io_sources::multi_scan::functions::calc_max_concurrent_scans;
use crate::nodes::io_sources::multi_scan::pipeline::models::ExtraOperations;
use crate::nodes::io_sources::multi_scan::reader_interface::builder::FileReaderBuilder;
use crate::nodes::io_sources::multi_scan::reader_interface::capabilities::ReaderCapabilities;
use crate::nodes::io_sources::multi_scan::reader_interface::{BeginReadArgs, FileReaderCallbacks};
use crate::nodes::io_sources::parquet::builder::ParquetReaderBuilder;

/// How a group's keys are stored. Keys of flat fixed-width columns that fit in 128 bits are packed
/// into an integer by the row encoder, other keys are row-encoded bytes. Both encode nulls, so null
/// equals null.
#[derive(Clone)]
enum KeyLayout {
    Packed(RowEncodingLayout),
    Bytes,
}

impl KeyLayout {
    fn new(key_schema: &IcebergSchema) -> Self {
        let dtypes: Vec<DataType> = key_schema
            .values()
            .map(|c| c.type_.to_polars_dtype())
            .collect();
        let opts = vec![RowEncodingOptions::new_unsorted(); dtypes.len()];
        let layout = get_row_encoding_layout(&dtypes, &opts, RowEncodingOutput::Optimal);
        match rows_dtype(&layout) {
            DataType::UInt32 | DataType::UInt64 => Self::Packed(layout),
            #[cfg(feature = "dtype-u128")]
            DataType::UInt128 => Self::Packed(layout),
            _ => Self::Bytes,
        }
    }
}

enum EncodedKeys {
    Packed(Vec<u128>),
    Bytes(BinaryOffsetChunked),
}

impl EncodedKeys {
    fn len(&self) -> usize {
        match self {
            Self::Packed(keys) => keys.len(),
            Self::Bytes(keys) => keys.len(),
        }
    }
}

/// Key -> greatest data sequence number of a delete file holding it.
enum KeyMap {
    Packed(PlHashMap<u128, i64>),
    Bytes(PlHashMap<Box<[u8]>, i64>),
}

impl KeyMap {
    fn new(layout: &KeyLayout) -> Self {
        match layout {
            KeyLayout::Packed(_) => Self::Packed(PlHashMap::default()),
            KeyLayout::Bytes => Self::Bytes(PlHashMap::default()),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Packed(map) => map.len(),
            Self::Bytes(map) => map.len(),
        }
    }

    /// Records `seq` for the keys of `encoded`, keeping the greatest per key. Returns the key bytes
    /// of the new keys.
    fn insert_max(&mut self, encoded: &EncodedKeys, seq: i64) -> usize {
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

    /// Clears the keep bits of the rows from `offset` on whose key has a delete newer than the data
    /// file.
    fn probe(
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

pub struct EqualityDeletes {
    deletes: Arc<IcebergDeletionFiles>,
    /// Reads key columns. Not the scan's builder, so key reads keep their own byte window.
    reader_builder: Box<ParquetReaderBuilder>,
    reader_capabilities: ReaderCapabilities,
    cast_columns_policy: CastColumnsPolicy,
    default_values: Option<Arc<IcebergDefaultFieldValues>>,
    table_has_name_mapping: bool,
    /// Per group, how its keys are stored.
    layouts: Vec<KeyLayout>,
    /// Per group, built on first use.
    maps: Vec<tokio::sync::OnceCell<Arc<KeyMap>>>,
    /// Per group, the greatest data sequence number of its delete files.
    max_sequence_numbers: Vec<i64>,
    verbose: bool,
}

impl EqualityDeletes {
    #[allow(clippy::too_many_arguments)]
    pub fn try_new(
        deletes: Arc<IcebergDeletionFiles>,
        reader_builder: Box<ParquetReaderBuilder>,
        reader_capabilities: ReaderCapabilities,
        cast_columns_policy: CastColumnsPolicy,
        default_values: Option<Arc<IcebergDefaultFieldValues>>,
        table_has_name_mapping: bool,
        verbose: bool,
    ) -> PolarsResult<Self> {
        let groups = &deletes.equality_groups;
        let maps = (0..groups.len())
            .map(|_| tokio::sync::OnceCell::new())
            .collect();
        let layouts = groups
            .iter()
            .map(|g| KeyLayout::new(&g.key_schema))
            .collect();
        let max_sequence_numbers = groups
            .iter()
            .map(|g| {
                g.files
                    .iter()
                    .map(|f| f.data_sequence_number)
                    .max()
                    .unwrap_or(i64::MIN)
            })
            .collect();

        for group in groups.iter() {
            for (id, column) in group.key_schema.iter() {
                let dtype = column.type_.to_polars_dtype();
                if let Some(defaults) = default_values.as_deref() {
                    let default_dtypes = defaults
                        .initial_defaults
                        .get(id)
                        .map(|s| s.dtype().clone())
                        .into_iter()
                        .chain(
                            defaults
                                .identity_transformed_partition_fields
                                .get(id)
                                .and_then(|c| c.as_ref().ok())
                                .map(|c| c.dtype().clone()),
                        );
                    for default_dtype in default_dtypes {
                        polars_ensure!(
                            default_dtype == dtype,
                            ComputeError:
                            "iceberg equality deletes: the default of key field {id} has type \
                            {default_dtype}, the key has type {dtype}"
                        );
                    }
                }
            }
        }

        Ok(Self {
            deletes,
            reader_builder,
            reader_capabilities,
            cast_columns_policy,
            default_values,
            table_has_name_mapping,
            layouts,
            maps,
            max_sequence_numbers,
            verbose,
        })
    }

    /// Whether a group of `refs` has a delete file newer than the data file.
    pub fn applies(&self, refs: &IcebergEqualityRefs) -> bool {
        refs.groups
            .iter()
            .any(|g| self.max_sequence_numbers[*g as usize] > refs.data_sequence_number)
    }

    /// The keep-mask of the data file over its physical rows. `None` if no group has a delete
    /// file newer than the data file.
    pub async fn keep_mask(
        &self,
        data_path: PlRefPath,
        scan_source_idx: usize,
        refs: &IcebergEqualityRefs,
        cloud_options: Option<Arc<CloudOptions>>,
        num_pipelines: usize,
    ) -> PolarsResult<Option<MutableBitmap>> {
        let data_sequence_number = refs.data_sequence_number;
        let groups: Vec<usize> = refs
            .groups
            .iter()
            .map(|g| *g as usize)
            .filter(|g| self.max_sequence_numbers[*g] > data_sequence_number)
            .collect();
        if groups.is_empty() {
            return Ok(None);
        }

        // The keys of all groups, read once.
        let key_schemas = &self.deletes.equality_groups;
        let keys = key_union(groups.iter().map(|g| &key_schemas[*g].key_schema))?;
        let group_columns: Vec<Vec<PlSmallStr>> = groups
            .iter()
            .map(|g| {
                key_schemas[*g]
                    .key_schema
                    .keys()
                    .map(|id| key_column_name(*id))
                    .collect()
            })
            .collect();


        // The data file's keys are read while the maps build. Morsels that arrive before every map
        // exists are encoded and held, then probed in file order once the maps are ready.
        let mut keep = MutableBitmap::new();
        let mut held: Vec<(usize, Vec<EncodedKeys>)> = Vec::new();
        let mut ready: Option<Vec<Arc<KeyMap>>> = None;
        let read = async {
            self.read_key_columns(
                &keys,
                self.default_values.clone(),
                MissingColumnsPolicy::Insert,
                ScanSource::Path(data_path.clone()),
                scan_source_idx,
                cloud_options.clone(),
                num_pipelines,
                true,
                |df| {
                    let offset = keep.len();
                    keep.extend_constant(df.height(), true);
                    let encoded = group_columns
                        .iter()
                        .zip(&groups)
                        .map(|(columns, g)| encode_keys(&df, columns, &self.layouts[*g]))
                        .collect::<PolarsResult<Vec<_>>>()?;
                    if ready.is_none() {
                        ready = groups
                            .iter()
                            .map(|g| self.maps[*g].get().cloned())
                            .collect::<Option<Vec<_>>>();
                    }
                    match &ready {
                        Some(maps) => {
                            for (offset, encoded) in held.drain(..) {
                                probe(&mut keep, offset, maps, &encoded, data_sequence_number);
                            }
                            probe(&mut keep, offset, maps, &encoded, data_sequence_number);
                        },
                        None => held.push((offset, encoded)),
                    }
                    Ok(())
                },
            )
            .await
            .map_err(|e| {
                e.wrap_msg(|msg| format!("iceberg equality delete keys of {data_path}: {msg}"))
            })
        };
        let (maps, ()) = futures::try_join!(
            self.group_maps(&groups, &cloud_options, num_pipelines),
            read
        )?;
        for (offset, encoded) in held.drain(..) {
            probe(&mut keep, offset, &maps, &encoded, data_sequence_number);
        }

        if self.verbose {
            eprintln!(
                "[EqualityDeletes]: scan_source_idx: {scan_source_idx}, rows: {}, \
                deleted: {}",
                keep.len(),
                keep.unset_bits()
            );
        }

        Ok(Some(keep))
    }

    /// The key maps of `groups`, built on first use.
    async fn group_maps(
        &self,
        groups: &[usize],
        cloud_options: &Option<Arc<CloudOptions>>,
        num_pipelines: usize,
    ) -> PolarsResult<Vec<Arc<KeyMap>>> {
        let mut maps = Vec::with_capacity(groups.len());
        for g in groups {
            let map = self.maps[*g]
                .get_or_try_init(|| self.build_map(*g, cloud_options.clone(), num_pipelines))
                .await?;
            maps.push(map.clone());
        }
        Ok(maps)
    }

    async fn build_map(
        &self,
        group_idx: usize,
        cloud_options: Option<Arc<CloudOptions>>,
        num_pipelines: usize,
    ) -> PolarsResult<Arc<KeyMap>> {
        let group = &self.deletes.equality_groups[group_idx];
        let keys = key_union(std::iter::once(&group.key_schema))?;
        let columns: Vec<PlSmallStr> = keys.keys().map(|id| key_column_name(*id)).collect();

        // The delete files are read concurrently and merged as they complete: the greatest sequence
        // number per key does not depend on the order.
        let n_concurrent = calc_max_concurrent_scans(num_pipelines, group.files.len(), None);
        if self.verbose {
            eprintln!(
                "[EqualityDeletes]: group {group_idx}: reading {} delete files, {n_concurrent} at a time",
                group.files.len()
            );
        }
        let mut files = group.files.iter();
        let mut reads = FuturesUnordered::new();
        for file in files.by_ref().take(n_concurrent) {
            reads.push(self.read_delete_keys(
                &keys,
                &columns,
                &self.layouts[group_idx],
                file,
                &cloud_options,
                num_pipelines,
            ));
        }

        let mut map = KeyMap::new(&self.layouts[group_idx]);
        let mut rows: usize = 0;
        let mut key_bytes: usize = 0;
        while let Some(read) = reads.next().await {
            if let Some(file) = files.next() {
                reads.push(self.read_delete_keys(
                    &keys,
                    &columns,
                    &self.layouts[group_idx],
                    file,
                    &cloud_options,
                    num_pipelines,
                ));
            }
            let (seq, encoded) = read?;
            for encoded in &encoded {
                rows += encoded.len();
                key_bytes += map.insert_max(encoded, seq);
            }
        }

        if self.verbose {
            eprintln!(
                "[EqualityDeletes]: group {group_idx}: {} delete files, {} key columns, \
                {rows} rows, {} distinct keys, {key_bytes} key bytes ({})",
                group.files.len(),
                columns.len(),
                map.len(),
                match map {
                    KeyMap::Packed(_) => "packed",
                    KeyMap::Bytes(_) => "row-encoded",
                },
            );
        }

        Ok(Arc::new(map))
    }

    /// The row-encoded keys of a delete file, and its data sequence number.
    async fn read_delete_keys(
        &self,
        keys: &IcebergSchemaRef,
        columns: &[PlSmallStr],
        layout: &KeyLayout,
        file: &IcebergEqualityDeleteFile,
        cloud_options: &Option<Arc<CloudOptions>>,
        num_pipelines: usize,
    ) -> PolarsResult<(i64, Vec<EncodedKeys>)> {
        let mut encoded = Vec::new();
        self.read_key_columns(
            keys,
            None,
            MissingColumnsPolicy::Raise,
            ScanSource::Path(file.path.clone()),
            0,
            cloud_options.clone(),
            num_pipelines,
            false,
            |df| {
                encoded.push(encode_keys(&df, columns, layout)?);
                Ok(())
            },
        )
        .await
        .map_err(|e| {
            e.wrap_msg(|msg| format!("iceberg equality delete file {}: {msg}", file.path))
        })?;
        Ok((file.data_sequence_number, encoded))
    }

    /// Reads the `keys` columns of a file, mapped by field ID with the scan's casts and the given
    /// defaults, and passes the morsels to `on_morsel`, in file order with `maintain_order`.
    #[allow(clippy::too_many_arguments)]
    async fn read_key_columns(
        &self,
        keys: &IcebergSchemaRef,
        default_values: Option<Arc<IcebergDefaultFieldValues>>,
        missing_columns_policy: MissingColumnsPolicy,
        source: ScanSource,
        scan_source_idx: usize,
        cloud_options: Option<Arc<CloudOptions>>,
        num_pipelines: usize,
        maintain_order: bool,
        mut on_morsel: impl FnMut(DataFrame) -> PolarsResult<()>,
    ) -> PolarsResult<()> {
        let output_schema: SchemaRef = Arc::new(Schema::from_iter(
            keys.values()
                .map(|c| (c.name.clone(), c.type_.to_polars_dtype())),
        ));
        let column_mapping = ColumnMapping::Iceberg {
            schema: keys.clone(),
            has_name_mapping: self.table_has_name_mapping,
        };
        let projection_builder = ProjectionBuilder::new(
            output_schema.clone(),
            Some(&column_mapping),
            default_values,
            None,
        );

        let mut reader = self.reader_builder.build_file_reader(
            source.clone(),
            cloud_options,
            scan_source_idx,
        )?;
        reader.initialize().await?;

        let file_iceberg_schema = reader
            .file_arrow_schema()
            .await?
            .map(|schema| {
                IcebergSchema::from_arrow_schema_with_name_mapping(
                    schema.as_ref(),
                    keys,
                    self.table_has_name_mapping,
                )
            })
            .transpose()?;

        let projection = projection_builder.build_projection(
            None,
            file_iceberg_schema.as_ref(),
            self.cast_columns_policy.clone(),
            scan_source_idx,
        )?;
        let (projection_to_reader, projection_to_post) = if self
            .reader_capabilities
            .contains(ReaderCapabilities::MAPPED_COLUMN_PROJECTION)
        {
            let mut post = projection.clone();
            post.clear_projection_transforms();
            (projection, post)
        } else {
            (projection.get_plain_pre_projection(), projection)
        };

        let (mut rx, reader_handle) = reader.begin_read(BeginReadArgs {
            projection: projection_to_reader,
            row_index: None,
            pre_slice: None,
            predicate: None,
            drop_columns_after_predicate: Default::default(),
            cast_columns_policy: self.cast_columns_policy.clone(),
            missing_columns_policy,
            extra_columns_policy: ExtraColumnsPolicy::Ignore,
            num_pipelines,
            disable_morsel_split: false,
            maintain_order,
            last_morsel_pipelines: 1,
            callbacks: FileReaderCallbacks {
                file_schema_tx: None,
                n_rows_in_file_tx: None,
                row_position_on_end_tx: None,
            },
        })?;
        let reader_handle = AbortOnDropHandle::new(reader_handle);

        let mut ops: Option<ApplyExtraOps> = None;
        while let Ok(morsel) = rx.recv().await {
            let mut df = morsel.into_df().await;
            let ops = match &mut ops {
                Some(ops) => ops,
                None => ops.insert(
                    ApplyExtraOps::Uninitialized {
                        final_output_schema: output_schema.clone(),
                        projection: projection_to_post.clone(),
                        cast_columns_policy: self.cast_columns_policy.clone(),
                        missing_columns_policy,
                        // No row index or file path column.
                        extra_ops: ExtraOperations {
                            row_index_col_idx: usize::MAX,
                            file_path_col_idx: usize::MAX,
                            ..Default::default()
                        },
                        scan_source: source.clone(),
                        scan_source_idx,
                        hive_parts: None,
                        external_filter_mask: None,
                        output_schema_after_predicate: None,
                    }
                    .initialize(df.schema())?,
                ),
            };
            ops.apply_to_df(&mut df, RowCounter::default())?;
            on_morsel(df)?;
        }
        reader_handle.await?;
        Ok(())
    }
}

/// Clears the keep bits of the rows from `offset` on whose key one of `maps` deletes.
fn probe(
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

/// Key columns are named by field ID. Columns are matched by field ID or name mapping, and a
/// dropped key may share its name with a newer column.
fn key_column_name(field_id: u32) -> PlSmallStr {
    PlSmallStr::from(field_id.to_string())
}

/// The union of the groups' keys by field ID, with columns named by field ID.
fn key_union<'a>(
    key_schemas: impl Iterator<Item = &'a IcebergSchemaRef>,
) -> PolarsResult<IcebergSchemaRef> {
    let mut out: Option<IcebergSchema> = None;
    for key_schema in key_schemas {
        let out = out.get_or_insert_with(|| {
            let mut empty = key_schema.as_ref().clone();
            empty.clear();
            empty
        });
        for (id, column) in key_schema.iter() {
            match out.get(id) {
                Some(existing) if existing.type_ != column.type_ => polars_bail!(
                    ComputeError:
                    "iceberg equality deletes: key field {id} has types {:?} and {:?}",
                    existing.type_, column.type_
                ),
                Some(_) => {},
                None => {
                    let mut column = column.clone();
                    column.name = key_column_name(*id);
                    out.insert(*id, column);
                },
            }
        }
    }
    let mut out = out.expect("at least one group");
    out.sort_keys();
    Ok(Arc::new(out))
}

/// The keys of `df` in `layout`. Nulls are equal to nulls.
fn encode_keys(
    df: &DataFrame,
    columns: &[PlSmallStr],
    layout: &KeyLayout,
) -> PolarsResult<EncodedKeys> {
    let columns: Vec<Column> = columns
        .iter()
        .map(|c| df.column(c).cloned())
        .collect::<PolarsResult<_>>()?;
    Ok(match layout {
        KeyLayout::Packed(layout) => EncodedKeys::Packed(packed_keys(&encode_rows_with_layout(
            &columns, layout, false,
        )?)?),
        KeyLayout::Bytes => EncodedKeys::Bytes(encode_rows_unordered(&columns)?),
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
