//! The `iceberg.v1` and `iceberg.v2` outputs (see `polars_io_ext_ffi::iceberg_v1` and
//! `iceberg_v2` for the layouts).
//!
//! Arrow data is built with `polars-arrow` and crosses only through the Arrow C Data Interface,
//! so it does not tie the plugin to the host's Polars version.
mod testing;

use polars_arrow::array::{Array, ListArray, PrimitiveArray, StructArray, Utf8ViewArray};
use polars_arrow::datatypes::{ArrowDataType, Field};
use polars_arrow::ffi;
use polars_arrow::offset::OffsetsBuffer;
use polars_error::{PolarsError, PolarsResult};
use polars_io_ext_ffi::common::{ArrowArrayStream, ArrowSchema, FfiError, FfiErrorKind};
use polars_io_ext_ffi::{iceberg_v1, iceberg_v2};

use crate::iceberg::arrow_types::key_field;
use crate::iceberg::host::PluginResult;
use crate::iceberg::spec::Type;

pub struct Resolved {
    /// Table schema of the selected snapshot, as struct fields.
    pub schema: Vec<Field>,
    pub files: FilesTable,
    /// `(physical, deleted)` row counts, if they can be used.
    pub row_count: Option<(u64, u64)>,
    /// Field IDs whose identity-partition constants could not be loaded, with the reason.
    pub constant_errors: Vec<(i32, String)>,
    /// `initial-default` values, as length-1 arrays.
    pub initial_defaults: Vec<(i32, Box<dyn Array>)>,
    /// Key fields of the equality groups, by ascending field ID.
    pub equality_keys: Vec<(i32, Type)>,
    pub equality_groups: Vec<OutputGroup>,
    pub testing: Option<OutputTesting>,
}

/// Testing only (`iceberg.v2`): send `files` and `equality_groups` in batches of one row, or
/// break the output as the case names.
pub enum OutputTesting {
    SplitBatches,
    Malformed(String),
}

pub struct OutputGroup {
    pub equality_ids: Vec<u32>,
    pub files: Vec<GroupFile>,
}

#[derive(Clone)]
pub struct GroupFile {
    pub path: String,
    pub data_sequence_number: i64,
    pub size: u64,
    pub record_count: Option<u64>,
}

#[derive(Default)]
pub struct FilesTable {
    pub paths: Vec<String>,
    pub sizes: Vec<u64>,
    /// `None` if unknown.
    pub record_counts: Vec<Option<u64>>,
    pub deletes: Vec<Vec<DeleteRef>>,
    pub constants: Vec<(i32, Box<dyn Array>)>,
    /// Per field in `constants`: whether each file's partition spec has the identity field
    /// (otherwise its constant is the `initial-default`, not partition data).
    pub constants_present: Vec<(i32, Box<dyn Array>)>,
    /// `None` if statistics were not requested.
    pub stats: Option<Vec<(String, Box<dyn Array>)>>,
    /// Data sequence numbers, `None` if unknown (`iceberg.v2` only).
    pub sequence_numbers: Vec<Option<i64>>,
    /// First row IDs after inheritance (`iceberg.v2` only).
    pub first_row_ids: Vec<Option<i64>>,
    /// Indices into [`Resolved::equality_groups`] (`iceberg.v2` only).
    pub equality_groups: Vec<Vec<u32>>,
}

#[derive(Clone)]
pub struct DeleteRef {
    pub kind: DeleteKind,
    pub path: String,
    /// Offset of the deletion vector blob in its Puffin file.
    pub content_offset: Option<i64>,
    /// Size of the whole file in bytes (`iceberg.v2` only).
    pub size: u64,
    /// Rows of a position delete file, or cardinality of a deletion vector (`iceberg.v2` only).
    pub record_count: Option<u64>,
    /// Stored length of the deletion vector blob (`iceberg.v2` only).
    pub content_size_in_bytes: Option<u64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DeleteKind {
    Position,
    /// A position delete file whose rows may be of other data files (`iceberg.v2` only).
    PositionShared,
    DeletionVector,
    /// Testing only.
    Unknown,
}

impl DeleteKind {
    fn as_str(self) -> &'static str {
        match self {
            DeleteKind::Position => "position",
            DeleteKind::DeletionVector => "deletion_vector",
            DeleteKind::PositionShared => "position_shared",
            DeleteKind::Unknown => "unknown",
        }
    }
}

impl Resolved {
    pub fn into_ffi_v1(self) -> PluginResult<iceberg_v1::Output> {
        let header = self.header();
        let files = self.files.into_struct(false).map_err(polars_err_to_ffi)?;
        Ok(iceberg_v1::Output {
            header: header.into_ffi(),
            schema: export_schema(self.schema),
            files: export_stream("files", files, false),
            table_values: table_values_stream(self.initial_defaults)?,
        })
    }

    pub fn into_ffi_v2(mut self) -> PluginResult<iceberg_v2::Output> {
        let malformed = match &self.testing {
            Some(OutputTesting::Malformed(case)) => Some(case.clone()),
            _ => None,
        };
        let split = matches!(self.testing, Some(OutputTesting::SplitBatches));
        if let Some(case) = &malformed {
            testing::malform(&mut self, case);
        }

        let header = self.header();
        let mut files = self.files.into_struct(true).map_err(polars_err_to_ffi)?;
        let mut groups = groups_struct(&self.equality_groups).map_err(polars_err_to_ffi)?;
        if let Some(case) = &malformed {
            (files, groups) = testing::malform_arrays(case, files, groups)?;
        }

        let mut keys: Vec<Field> = self
            .equality_keys
            .iter()
            .map(|(id, ty)| key_field(*id, ty))
            .collect();
        if let Some(case) = &malformed {
            testing::malform_keys(case, &mut keys);
        }
        Ok(iceberg_v2::Output {
            header: header.into_ffi(),
            schema: export_schema(self.schema),
            files: export_stream("files", files, split),
            table_values: table_values_stream(self.initial_defaults)?,
            equality_keys: export_schema(keys),
            equality_groups: export_stream("equality_groups", groups, split),
        })
    }

    fn header(&self) -> iceberg_v1::OutputHeader {
        iceberg_v1::OutputHeader {
            row_count: self.row_count,
            constant_errors: self
                .constant_errors
                .iter()
                .map(|(id, msg)| (*id as u32, msg.clone()))
                .collect(),
            statistics: self.files.stats.is_some(),
        }
    }
}

/// A stream of the rows of `array`: one batch, none if empty, or one batch per row.
fn export_stream(name: &str, array: StructArray, split: bool) -> ArrowArrayStream {
    let dtype = array.dtype().clone();
    let batches: Vec<PolarsResult<Box<dyn Array>>> = if split {
        (0..array.len())
            .map(|i| Ok(array.clone().sliced(i, 1).boxed()))
            .collect()
    } else if array.is_empty() {
        vec![]
    } else {
        vec![Ok(array.boxed())]
    };
    let stream = ffi::export_iterator(
        Box::new(batches.into_iter()),
        Field::new(name.into(), dtype, false),
    );
    unsafe { ArrowArrayStream::transmute_from(stream) }
}

fn table_values_stream(
    initial_defaults: Vec<(i32, Box<dyn Array>)>,
) -> PluginResult<ArrowArrayStream> {
    // One row; two for the testing case `table_values_two_rows`.
    let rows = initial_defaults.first().map_or(1, |(_, a)| a.len());
    let mut table_fields = vec![];
    let mut table_arrays = vec![];
    if !initial_defaults.is_empty() {
        let defaults = keyed_struct(initial_defaults, rows).map_err(polars_err_to_ffi)?;
        table_fields.push(Field::new(
            "initial_defaults".into(),
            defaults.dtype().clone(),
            false,
        ));
        table_arrays.push(defaults.boxed());
    }
    let table_values_stream = if table_fields.is_empty() {
        ffi::export_iterator(
            Box::new(std::iter::empty()),
            Field::new("table_values".into(), ArrowDataType::Struct(vec![]), false),
        )
    } else {
        let dtype = ArrowDataType::Struct(table_fields);
        let values = StructArray::try_new(dtype.clone(), rows, table_arrays, None)
            .map_err(polars_err_to_ffi)?;
        ffi::export_iterator(
            Box::new(std::iter::once(Ok(values.boxed()))),
            Field::new("table_values".into(), dtype, false),
        )
    };
    Ok(unsafe { ArrowArrayStream::transmute_from(table_values_stream) })
}

/// The `equality_groups` rows.
fn groups_struct(groups: &[OutputGroup]) -> PolarsResult<StructArray> {
    let file_dtype = ArrowDataType::Struct(vec![
        Field::new("path".into(), ArrowDataType::Utf8View, false),
        Field::new("data_sequence_number".into(), ArrowDataType::Int64, false),
        Field::new("size".into(), ArrowDataType::UInt64, false),
        Field::new("record_count".into(), ArrowDataType::UInt64, true),
    ]);
    let files = groups.iter().flat_map(|g| &g.files);
    let file_values = StructArray::try_new(
        file_dtype.clone(),
        files.clone().count(),
        vec![
            Utf8ViewArray::from_slice_values(
                files.clone().map(|f| f.path.as_str()).collect::<Vec<_>>(),
            )
            .boxed(),
            PrimitiveArray::<i64>::from_vec(
                files.clone().map(|f| f.data_sequence_number).collect(),
            )
            .boxed(),
            PrimitiveArray::<u64>::from_vec(files.clone().map(|f| f.size).collect()).boxed(),
            PrimitiveArray::<u64>::from(files.map(|f| f.record_count).collect::<Vec<_>>()).boxed(),
        ],
        None,
    )?;
    let ids = list_array(
        groups.iter().map(|g| g.equality_ids.len()),
        PrimitiveArray::<u32>::from_vec(
            groups
                .iter()
                .flat_map(|g| g.equality_ids.iter().copied())
                .collect(),
        )
        .boxed(),
    )?;
    let files = list_array(groups.iter().map(|g| g.files.len()), file_values.boxed())?;
    StructArray::try_new(
        ArrowDataType::Struct(vec![
            Field::new("equality_ids".into(), ids.dtype().clone(), false),
            Field::new("files".into(), files.dtype().clone(), false),
        ]),
        groups.len(),
        vec![ids.boxed(), files.boxed()],
        None,
    )
}

/// A list array of the given list lengths over `values`.
fn list_array(
    lengths: impl Iterator<Item = usize>,
    values: Box<dyn Array>,
) -> PolarsResult<ListArray<i64>> {
    let mut offsets = vec![0i64];
    for len in lengths {
        offsets.push(offsets.last().unwrap() + len as i64);
    }
    ListArray::<i64>::try_new(
        ListArray::<i64>::default_datatype(values.dtype().clone()),
        OffsetsBuffer::try_from(offsets)?,
        values,
        None,
    )
}

impl FilesTable {
    /// The `files` rows; with `v2`, the `iceberg.v2` columns.
    fn into_struct(self, v2: bool) -> PolarsResult<StructArray> {
        let n = self.paths.len();

        let mut delete_fields = vec![
            Field::new("kind".into(), ArrowDataType::Utf8View, false),
            Field::new("path".into(), ArrowDataType::Utf8View, false),
            Field::new("content_offset".into(), ArrowDataType::Int64, true),
        ];
        if v2 {
            delete_fields.extend([
                Field::new("size".into(), ArrowDataType::UInt64, false),
                Field::new("record_count".into(), ArrowDataType::UInt64, true),
                Field::new("content_size_in_bytes".into(), ArrowDataType::UInt64, true),
            ]);
        }
        let delete_dtype = ArrowDataType::Struct(delete_fields);

        let mut fields = vec![
            Field::new("path".into(), ArrowDataType::Utf8View, false),
            Field::new("size".into(), ArrowDataType::UInt64, false),
            Field::new("record_count".into(), ArrowDataType::UInt64, v2),
        ];
        let record_counts = if v2 {
            PrimitiveArray::<u64>::from(self.record_counts)
        } else {
            // An unknown count is `u64::MAX`, which the host's `len` statistic turns into null.
            PrimitiveArray::<u64>::from_vec(
                self.record_counts
                    .into_iter()
                    .map(|c| c.unwrap_or(u64::MAX))
                    .collect(),
            )
        };
        let mut arrays: Vec<Box<dyn Array>> = vec![
            Utf8ViewArray::from_slice_values(&self.paths).boxed(),
            PrimitiveArray::<u64>::from_vec(self.sizes).boxed(),
            record_counts.boxed(),
        ];

        let mut offsets = Vec::with_capacity(n + 1);
        offsets.push(0i64);
        for deletes in &self.deletes {
            offsets.push(offsets.last().unwrap() + deletes.len() as i64);
        }
        let deletes = || self.deletes.iter().flatten();
        let mut delete_values: Vec<Box<dyn Array>> = vec![
            Utf8ViewArray::from_slice_values(
                deletes().map(|d| d.kind.as_str()).collect::<Vec<_>>(),
            )
            .boxed(),
            Utf8ViewArray::from_slice_values(
                deletes().map(|d| d.path.as_str()).collect::<Vec<_>>(),
            )
            .boxed(),
            PrimitiveArray::<i64>::from(deletes().map(|d| d.content_offset).collect::<Vec<_>>())
                .boxed(),
        ];
        if v2 {
            delete_values.extend([
                PrimitiveArray::<u64>::from_vec(deletes().map(|d| d.size).collect()).boxed(),
                PrimitiveArray::<u64>::from(deletes().map(|d| d.record_count).collect::<Vec<_>>())
                    .boxed(),
                PrimitiveArray::<u64>::from(
                    deletes()
                        .map(|d| d.content_size_in_bytes)
                        .collect::<Vec<_>>(),
                )
                .boxed(),
            ]);
        }
        let delete_values = StructArray::try_new(
            delete_dtype.clone(),
            *offsets.last().unwrap() as usize,
            delete_values,
            None,
        )?;
        let deletes_dtype = ListArray::<i64>::default_datatype(delete_dtype);
        fields.push(Field::new("deletes".into(), deletes_dtype.clone(), false));
        arrays.push(
            ListArray::<i64>::try_new(
                deletes_dtype,
                OffsetsBuffer::try_from(offsets)?,
                delete_values.boxed(),
                None,
            )?
            .boxed(),
        );

        if v2 {
            fields.push(Field::new(
                "data_sequence_number".into(),
                ArrowDataType::Int64,
                true,
            ));
            arrays.push(PrimitiveArray::<i64>::from(self.sequence_numbers).boxed());
            fields.push(Field::new(
                "first_row_id".into(),
                ArrowDataType::Int64,
                true,
            ));
            arrays.push(PrimitiveArray::<i64>::from(self.first_row_ids).boxed());
            let refs = PrimitiveArray::<u32>::from_vec(
                self.equality_groups.iter().flatten().copied().collect(),
            );
            let groups = list_array(self.equality_groups.iter().map(Vec::len), refs.boxed())?;
            fields.push(Field::new(
                "equality_groups".into(),
                groups.dtype().clone(),
                false,
            ));
            arrays.push(groups.boxed());
        }

        if !self.constants.is_empty() {
            let constants = keyed_struct(self.constants, n)?;
            fields.push(Field::new(
                "constants".into(),
                constants.dtype().clone(),
                false,
            ));
            arrays.push(constants.boxed());
        }

        if !self.constants_present.is_empty() {
            let present = keyed_struct(self.constants_present, n)?;
            fields.push(Field::new(
                "constants_present".into(),
                present.dtype().clone(),
                false,
            ));
            arrays.push(present.boxed());
        }

        if let Some(stats) = self.stats
            && !stats.is_empty()
        {
            let stats_fields = stats
                .iter()
                .map(|(name, a)| Field::new(name.as_str().into(), a.dtype().clone(), true))
                .collect();
            let dtype = ArrowDataType::Struct(stats_fields);
            let stats = StructArray::try_new(
                dtype.clone(),
                n,
                stats.into_iter().map(|(_, a)| a).collect(),
                None,
            )?;
            fields.push(Field::new("stats".into(), dtype, false));
            arrays.push(stats.boxed());
        }

        StructArray::try_new(ArrowDataType::Struct(fields), n, arrays, None)
    }
}

/// A struct array with one child per field ID, named by the ID.
fn keyed_struct(values: Vec<(i32, Box<dyn Array>)>, len: usize) -> PolarsResult<StructArray> {
    let fields = values
        .iter()
        .map(|(id, a)| Field::new(id.to_string().into(), a.dtype().clone(), true))
        .collect();
    StructArray::try_new(
        ArrowDataType::Struct(fields),
        len,
        values.into_iter().map(|(_, a)| a).collect(),
        None,
    )
}

/// Export table schema fields as an Arrow struct schema.
fn export_schema(fields: Vec<Field>) -> ArrowSchema {
    let schema =
        ffi::export_field_to_c(&Field::new("".into(), ArrowDataType::Struct(fields), false));
    unsafe { ArrowSchema::transmute_from(schema) }
}

fn polars_err_to_ffi(e: PolarsError) -> FfiError {
    FfiError::new(FfiErrorKind::OTHER, e.to_string())
}
