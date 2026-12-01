mod binary;
mod primitive;
mod sidecar;

use std::io::{Cursor, Read, Seek};

use polars::io::SerReader;
use polars::io::parquet::read::ParquetReader;
use polars::io::parquet::write::ParquetWriter;
use polars_buffer::Buffer;
use polars_core::df;
use polars_core::prelude::*;
use polars_core::series::IsSorted;
use polars_parquet::parquet::compression::{BrotliLevel, CompressionOptions};
use polars_parquet::parquet::error::ParquetResult;
use polars_parquet::parquet::metadata::{Descriptor, SchemaDescriptor};
use polars_parquet::parquet::page::Page;
use polars_parquet::parquet::schema::types::{ParquetType, PhysicalType};
use polars_parquet::parquet::statistics::Statistics;
use polars_parquet::parquet::write::{
    Compressor, DynIter, DynStreamingIterator, FileWriter, Version, WriteOptions,
};
use polars_parquet::read::read_metadata;
use primitive::array_to_page_v1;

use super::{Array, alltypes_plain, alltypes_statistics};

pub fn array_to_page(
    array: &Array,
    options: &WriteOptions,
    descriptor: &Descriptor,
) -> ParquetResult<Page> {
    // using plain encoding format
    match array {
        Array::Int32(array) => primitive::array_to_page_v1(array, options, descriptor),
        Array::Int64(array) => primitive::array_to_page_v1(array, options, descriptor),
        Array::Int96(array) => primitive::array_to_page_v1(array, options, descriptor),
        Array::Float(array) => primitive::array_to_page_v1(array, options, descriptor),
        Array::Double(array) => primitive::array_to_page_v1(array, options, descriptor),
        Array::Binary(array) => binary::array_to_page_v1(array, options, descriptor),
        _ => todo!(),
    }
}

fn read_column<R: Read + Seek>(reader: &mut R) -> ParquetResult<(Array, Option<Statistics>)> {
    let mut v = Vec::new();
    reader.read_to_end(&mut v)?;
    let memreader = Cursor::new(Buffer::from_vec(v));
    let (a, statistics) = super::read::read_column(memreader, 0, "col")?;
    Ok((a, statistics))
}

fn test_column(column: &str, compression: CompressionOptions) -> ParquetResult<()> {
    let array = alltypes_plain(column);

    let options = WriteOptions {
        write_statistics: true,
        version: Version::V1,
    };

    // prepare schema
    let type_ = match array {
        Array::Int32(_) => PhysicalType::Int32,
        Array::Int64(_) => PhysicalType::Int64,
        Array::Int96(_) => PhysicalType::Int96,
        Array::Float(_) => PhysicalType::Float,
        Array::Double(_) => PhysicalType::Double,
        Array::Binary(_) => PhysicalType::ByteArray,
        _ => todo!(),
    };

    let schema = SchemaDescriptor::new(
        "schema".into(),
        vec![ParquetType::from_physical("col".into(), type_)],
    );

    let a = schema.columns();

    let pages = DynStreamingIterator::new(Compressor::new_from_vec(
        DynIter::new(std::iter::once(array_to_page(
            &array,
            &options,
            &a[0].descriptor,
        ))),
        compression,
        vec![],
    ));
    let columns = std::iter::once(Ok(pages));

    let writer = Cursor::new(vec![]);
    let mut writer = FileWriter::try_new(writer, schema, options, None, None)?;

    writer.write(u64::MAX, DynIter::new(columns))?;
    writer.end(None)?;

    let data = writer.into_inner().into_inner();

    let (result, statistics) = read_column(&mut Cursor::new(data))?;
    assert_eq!(array, result);
    let stats = alltypes_statistics(column);
    assert_eq!(statistics.as_ref(), Some(stats).as_ref(),);
    Ok(())
}

#[test]
fn int32() -> ParquetResult<()> {
    test_column("id", CompressionOptions::Uncompressed)
}

#[test]
fn int32_snappy() -> ParquetResult<()> {
    test_column("id", CompressionOptions::Snappy)
}

#[test]
fn int32_lz4() -> ParquetResult<()> {
    test_column("id", CompressionOptions::Lz4Raw)
}

#[test]
fn int32_lz4_short_i32_array() -> ParquetResult<()> {
    test_column("id-short-array", CompressionOptions::Lz4Raw)
}

#[test]
fn int32_brotli() -> ParquetResult<()> {
    test_column(
        "id",
        CompressionOptions::Brotli(Some(BrotliLevel::default())),
    )
}

#[test]
#[ignore = "Native boolean writer not yet implemented"]
fn bool() -> ParquetResult<()> {
    test_column("bool_col", CompressionOptions::Uncompressed)
}

#[test]
fn tinyint() -> ParquetResult<()> {
    test_column("tinyint_col", CompressionOptions::Uncompressed)
}

#[test]
fn smallint_col() -> ParquetResult<()> {
    test_column("smallint_col", CompressionOptions::Uncompressed)
}

#[test]
fn int_col() -> ParquetResult<()> {
    test_column("int_col", CompressionOptions::Uncompressed)
}

#[test]
fn bigint_col() -> ParquetResult<()> {
    test_column("bigint_col", CompressionOptions::Uncompressed)
}

#[test]
fn float_col() -> ParquetResult<()> {
    test_column("float_col", CompressionOptions::Uncompressed)
}

#[test]
fn double_col() -> ParquetResult<()> {
    test_column("double_col", CompressionOptions::Uncompressed)
}

#[test]
fn basic() -> ParquetResult<()> {
    let array = vec![
        Some(0),
        Some(1),
        Some(2),
        Some(3),
        Some(4),
        Some(5),
        Some(6),
    ];

    let options = WriteOptions {
        write_statistics: false,
        version: Version::V1,
    };

    let schema = SchemaDescriptor::new(
        "schema".into(),
        vec![ParquetType::from_physical(
            "col".into(),
            PhysicalType::Int32,
        )],
    );

    let pages = DynStreamingIterator::new(Compressor::new_from_vec(
        DynIter::new(std::iter::once(array_to_page_v1(
            &array,
            &options,
            &schema.columns()[0].descriptor,
        ))),
        CompressionOptions::Uncompressed,
        vec![],
    ));
    let columns = std::iter::once(Ok(pages));

    let writer = Cursor::new(vec![]);
    let mut writer = FileWriter::try_new(writer, schema, options, None, None)?;

    writer.write(u64::MAX, DynIter::new(columns))?;
    writer.end(None)?;

    let data = writer.into_inner().into_inner();
    let mut reader = Cursor::new(data);

    let metadata = read_metadata(&mut reader)?;

    // validated against an equivalent array produced by pyarrow.
    let expected = 51;
    assert_eq!(
        metadata.row_groups[0]
            .columns_under_root_iter("col")
            .unwrap()
            .next()
            .unwrap()
            .uncompressed_size()?,
        expected
    );

    Ok(())
}

#[test]
fn test_parquet() {
    // In CI: This test will be skipped because the file does not exist.
    if let Ok(r) = polars_utils::io::open_file("data/simple.parquet".as_ref()) {
        let reader = ParquetReader::new(r);
        let df = reader.finish().unwrap();
        assert_eq!(df.get_column_names(), ["a", "b"]);
        assert_eq!(df.shape(), (3, 2));
    }
}

#[test]
#[cfg(feature = "dtype-datetime")]
fn test_parquet_datetime_round_trip() -> PolarsResult<()> {
    use std::io::{Cursor, Seek, SeekFrom};

    let mut f = Cursor::new(vec![]);

    let mut df = df![
        "datetime" => [Some(191845729i64), Some(89107598), None, Some(3158971092)]
    ]?;

    df.try_apply("datetime", |s| {
        s.cast(&DataType::Datetime(TimeUnit::Nanoseconds, None))
    })?;

    ParquetWriter::new(&mut f).finish(&mut df)?;

    f.seek(SeekFrom::Start(0))?;

    let read = ParquetReader::new(f).finish()?;
    assert!(read.equals_missing(&df));
    Ok(())
}

#[test]
fn test_read_parquet_with_projection() {
    let mut buf: Cursor<Vec<u8>> = Cursor::new(Vec::new());
    let mut df = df!("a" => [1, 2, 3], "b" => [2, 3, 4], "c" => [3, 4, 5]).unwrap();

    ParquetWriter::new(&mut buf)
        .finish(&mut df)
        .expect("parquet writer");
    buf.set_position(0);

    let expected = df!("b" => [2, 3, 4], "c" => [3, 4, 5]).unwrap();
    let df_read = ParquetReader::new(buf)
        .with_projection(Some(vec![1, 2]))
        .finish()
        .unwrap();
    assert_eq!(df_read.shape(), (3, 2));
    df_read.equals(&expected);
}

#[test]
fn test_read_parquet_with_columns() {
    let mut buf: Cursor<Vec<u8>> = Cursor::new(Vec::new());
    let mut df = df!("a" => [1, 2, 3], "b" => [2, 3, 4], "c" => [3, 4, 5]).unwrap();

    ParquetWriter::new(&mut buf)
        .finish(&mut df)
        .expect("parquet writer");
    buf.set_position(0);

    let expected = df!("b" => [2, 3, 4], "c" => [3, 4, 5]).unwrap();
    let df_read = ParquetReader::new(buf)
        .with_columns(Some(vec!["c".to_string(), "b".to_string()]))
        .finish()
        .unwrap();
    assert_eq!(df_read.shape(), (3, 2));
    df_read.equals(&expected);
}

fn write_with_sorting(
    df: &mut DataFrame,
    row_group_size: usize,
    configure: impl FnOnce(
        polars::io::parquet::write::BatchedWriter<&mut Cursor<Vec<u8>>>,
    ) -> polars::io::parquet::write::BatchedWriter<&mut Cursor<Vec<u8>>>,
) -> PolarsResult<polars_parquet::parquet::metadata::FileMetadata> {
    use polars_core::frame::chunk_df_for_writing;

    let mut buf = Cursor::new(Vec::new());
    {
        let chunked = chunk_df_for_writing(df, row_group_size)?;
        let batched = ParquetWriter::new(&mut buf).batched(chunked.schema())?;
        let mut batched = configure(batched);
        batched.write_batch(&chunked)?;
        batched.finish()?;
    }
    buf.set_position(0);
    read_metadata(&mut buf)
}

#[test]
fn test_parquet_sorting_columns_and_sortedness_entry() -> PolarsResult<()> {
    use polars_parquet::write::FileSortedness;

    // `a` is sorted over the row groups, `b` is not sorted, `c` is sorted in each row group but
    // not over all of them, `d` has one value.
    let mut df = df!(
        "a" => [1, 2, 3, 4, 5, 6],
        "b" => [2, 1, 3, 4, 6, 5],
        "c" => [1, 2, 3, 1, 2, 3],
        "d" => [7, 7, 7, 7, 7, 7],
    )?;
    let md = write_with_sorting(&mut df, 3, |b| b)?;
    assert_eq!(md.row_groups.len(), 2);
    let sorting = |i: usize| {
        md.row_groups[i].sorting_columns().map(|s| {
            s.iter()
                .map(|s| (s.column_idx, s.descending))
                .collect::<Vec<_>>()
        })
    };
    // The constant column and the unsorted one are not listed.
    assert_eq!(sorting(0), Some(vec![(0, false), (2, false)]));
    assert_eq!(sorting(1), Some(vec![(0, false), (2, false)]));

    let entry = md
        .key_value_metadata()
        .as_ref()
        .unwrap()
        .iter()
        .find(|kv| kv.key == "polars:sortedness")
        .unwrap();
    let sortedness = FileSortedness::from_json(entry.value.as_deref().unwrap()).unwrap();
    assert_eq!(
        sortedness
            .sorted
            .iter()
            .map(|s| (s.column.as_str(), s.descending))
            .collect::<Vec<_>>(),
        [("a", false)]
    );
    assert_eq!(sortedness.constant, ["d"]);
    assert!(sortedness.parted.is_empty());
    // The Arrow schema is still written.
    assert!(
        md.key_value_metadata()
            .as_ref()
            .unwrap()
            .iter()
            .any(|kv| kv.key == "ARROW:schema")
    );
    Ok(())
}

#[test]
fn test_parquet_sortedness_entry_keeps_user_metadata() -> PolarsResult<()> {
    use polars::io::parquet::write::KeyValueMetadata;

    let mut df = df!("a" => [1, 2, 3])?;
    let mut buf = Cursor::new(Vec::new());
    ParquetWriter::new(&mut buf)
        .with_key_value_metadata(Some(KeyValueMetadata::from_static(vec![(
            "mine".to_string(),
            "yes".to_string(),
        )])))
        .finish(&mut df)?;
    buf.set_position(0);
    let md = read_metadata(&mut buf)?;
    let keys: Vec<_> = md
        .key_value_metadata()
        .as_ref()
        .unwrap()
        .iter()
        .map(|kv| kv.key.as_str())
        .collect();
    assert!(keys.contains(&"mine"));
    assert!(keys.contains(&"polars:sortedness"));
    assert!(keys.contains(&"ARROW:schema"));

    // The writer owns the key: a user's entry of the name (often copied from another file) is
    // replaced by the file's own.
    let mut buf = Cursor::new(Vec::new());
    ParquetWriter::new(&mut buf)
        .with_key_value_metadata(Some(KeyValueMetadata::from_static(vec![(
            "polars:sortedness".to_string(),
            "mine".to_string(),
        )])))
        .finish(&mut df)?;
    buf.set_position(0);
    let md = read_metadata(&mut buf)?;
    let values: Vec<_> = md
        .key_value_metadata()
        .as_ref()
        .unwrap()
        .iter()
        .filter(|kv| kv.key == "polars:sortedness")
        .map(|kv| kv.value.as_deref())
        .collect();
    assert_eq!(values.len(), 1);
    let own = polars_parquet::write::FileSortedness::from_json(values[0].unwrap()).unwrap();
    assert_eq!(own.rows, 3);
    Ok(())
}

#[test]
fn test_parquet_parted_columns_come_from_the_writer_hook() -> PolarsResult<()> {
    use polars_parquet::write::FileSortedness;

    let mut df = df!("a" => [2, 2, 1, 1, 3], "b" => [1, 2, 3, 4, 5])?;
    let md = write_with_sorting(&mut df, 10, |b| {
        let fields = b.parquet_schema_fields();
        b.with_sorting(
            &fields,
            true,
            vec![],
            // The second set names a column the file doesn't have.
            vec![vec!["a".to_string()], vec!["nope".to_string()]],
        )
    })?;
    let entry = md
        .key_value_metadata()
        .as_ref()
        .unwrap()
        .iter()
        .find(|kv| kv.key == "polars:sortedness")
        .unwrap();
    let sortedness = FileSortedness::from_json(entry.value.as_deref().unwrap()).unwrap();
    assert_eq!(sortedness.parted, [["a"]]);
    assert_eq!(sortedness.sorted.len(), 1);
    assert_eq!(sortedness.sorted[0].column, "b");
    Ok(())
}

/// `sorting_columns` hold leaf indices: the eager reader flags the column they refer to, not the
/// top-level column with the same position.
#[test]
fn test_eager_reader_maps_sorting_column_leaf_to_top_level() {
    use polars::prelude::get_encodings;
    use polars_arrow::array::{Int32Array, StructArray};
    use polars_arrow::datatypes::{ArrowDataType, ArrowSchema, Field};
    use polars_arrow::record_batch::RecordBatchT;
    use polars_parquet::write::{
        CompressionOptions as Compression, FileWriter as ArrowFileWriter, RowGroupIterator,
        SortingColumn, StatisticsOptions, Version as V, WriteOptions as WOptions,
    };

    let x = Int32Array::from_slice([9, 8, 7]);
    let y = Int32Array::from_slice([1, 2, 3]);
    let struct_dtype = ArrowDataType::Struct(vec![
        Field::new("x".into(), ArrowDataType::Int32, true),
        Field::new("y".into(), ArrowDataType::Int32, true),
    ]);
    let s = StructArray::new(struct_dtype.clone(), 3, vec![x.boxed(), y.boxed()], None);
    let a = Int32Array::from_slice([1, 2, 3]);
    let schema = ArrowSchema::from_iter([
        Field::new("s".into(), struct_dtype, true),
        Field::new("a".into(), ArrowDataType::Int32, true),
    ]);
    let chunk = RecordBatchT::new(
        3,
        std::sync::Arc::new(schema.clone()),
        vec![s.boxed(), a.boxed()],
    );

    let flagged = |leaf: i32| {
        let options = WOptions {
            statistics: StatisticsOptions::default(),
            compression: Compression::Uncompressed,
            version: V::V1,
            data_page_size: None,
        };
        let encodings = get_encodings(&schema);
        let groups =
            RowGroupIterator::try_new([Ok(chunk.clone())].into_iter(), &schema, options, encodings)
                .unwrap();
        let mut writer =
            ArrowFileWriter::try_new(Cursor::new(vec![]), schema.clone(), options, None).unwrap();
        for group in groups {
            writer
                .write_with_sorting_columns(
                    3,
                    group.unwrap(),
                    Some(vec![SortingColumn {
                        column_idx: leaf,
                        descending: false,
                        nulls_first: false,
                    }]),
                )
                .unwrap();
        }
        writer.end(None).unwrap();
        let mut buf = writer.into_inner();
        buf.set_position(0);
        let df = ParquetReader::new(buf).finish().unwrap();
        df.column("a").unwrap().is_sorted_flag()
    };
    // `a` is the third leaf, after the two of `s`.
    assert_eq!(flagged(2), IsSorted::Ascending);
    // The second leaf is `s.y`: `a` is not what it refers to.
    assert_eq!(flagged(1), IsSorted::Not);
}

/// Sorted flags of a frame are only written for types whose written order is the frame's.
#[cfg(all(feature = "dtype-i128", feature = "dtype-struct"))]
#[test]
fn test_frame_sorted_flags_only_for_ordered_types() {
    use polars::io::parquet::write::can_state_order;

    assert!(can_state_order(&DataType::Int32));
    assert!(can_state_order(&DataType::String));
    assert!(!can_state_order(&DataType::Int128));
    assert!(!can_state_order(&DataType::UInt128));
    assert!(!can_state_order(&DataType::Struct(vec![Field::new(
        "x".into(),
        DataType::Int32
    )])));

    let mut a = Column::new("a".into(), [1i32, 2, 3]);
    a.set_sorted_flag(IsSorted::Ascending);
    let mut wide = Column::new("wide".into(), [1i32, 2, 3])
        .cast(&DataType::Int128)
        .unwrap();
    wide.set_sorted_flag(IsSorted::Ascending);
    let mut df = DataFrame::new_infer_height(vec![a, wide]).unwrap();

    let mut buf = Cursor::new(Vec::new());
    ParquetWriter::new(&mut buf)
        .with_detect_sorting(false)
        .finish(&mut df)
        .unwrap();
    buf.set_position(0);
    let md = read_metadata(&mut buf).unwrap();
    let sorting: Vec<_> = md.row_groups[0]
        .sorting_columns()
        .unwrap_or_default()
        .iter()
        .map(|s| s.column_idx)
        .collect();
    // Only `a`: the 128-bit integers are written as bytes, which Parquet orders as unsigned.
    assert_eq!(sorting, [0]);
}

mod footer_sortedness {
    use polars::io::parquet::sortedness::footer_sortedness;
    use polars_parquet::write::SortingKey;

    use super::*;

    fn sorted_names(md: &polars_parquet::parquet::metadata::FileMetadata) -> Vec<String> {
        footer_sortedness(md)
            .map(|s| {
                s.sortedness
                    .sorted
                    .iter()
                    .map(|c| c.column.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    /// `a` is sorted over two row groups and `d` is constant.
    fn polars_file() -> PolarsResult<polars_parquet::parquet::metadata::FileMetadata> {
        let mut df = df!(
            "a" => [1, 2, 3, 4, 5, 6],
            "b" => [2, 1, 3, 4, 6, 5],
            "d" => [7, 7, 7, 7, 7, 7],
        )?;
        let md = write_with_sorting(&mut df, 3, |b| b)?;
        assert_eq!(md.row_groups.len(), 2);
        Ok(md)
    }

    #[test]
    fn test_polars_entry_gives_order_and_constants() -> PolarsResult<()> {
        let facts = footer_sortedness(&polars_file()?)
            .unwrap()
            .sortedness
            .clone();
        assert_eq!(facts.sorted.len(), 1);
        assert_eq!(facts.sorted[0].column, "a");
        assert_eq!(facts.constant, ["d"]);
        Ok(())
    }

    #[test]
    fn test_entry_of_a_file_not_written_by_polars_or_of_other_rows_is_ignored() -> PolarsResult<()>
    {
        // Another writer: only `sorting_columns` and the statistics are left, which give `a`
        // but not the constants of the entry.
        let mut md = polars_file()?;
        md.created_by = Some("parquet-cpp-arrow version 1".to_string());
        let facts = &footer_sortedness(&md).unwrap().sortedness;
        assert!(facts.constant.is_empty());
        assert_eq!(sorted_names(&md), ["a"]);

        // The entry is of another file: the row count differs.
        let mut md = polars_file()?;
        md.num_rows += 1;
        assert!(
            footer_sortedness(&md)
                .unwrap()
                .sortedness
                .constant
                .is_empty()
        );
        Ok(())
    }

    #[test]
    fn test_overlapping_row_groups_give_no_order() -> PolarsResult<()> {
        // The plan says `a` is sorted, the row groups overlap: `sorting_columns` are written for
        // each row group, the statistics contradict them. Without the entry nothing is left.
        let mut df = df!("a" => [1, 2, 3, 2, 3, 4])?;
        let mut md = write_with_sorting(&mut df, 3, |b| {
            let fields = b.parquet_schema_fields();
            b.with_sorting(
                &fields,
                false,
                vec![SortingKey {
                    column: 0,
                    descending: false,
                    nulls_last: Some(true),
                }],
                vec![],
            )
        })?;
        assert!(
            md.row_groups
                .iter()
                .all(|rg| rg.sorting_columns().is_some())
        );
        md.key_value_metadata = None;
        assert!(footer_sortedness(&md).is_none());

        // The same row groups in order are sorted.
        let mut df = df!("a" => [1, 2, 3, 3, 4, 5])?;
        let mut md = write_with_sorting(&mut df, 3, |b| {
            let fields = b.parquet_schema_fields();
            b.with_sorting(
                &fields,
                false,
                vec![SortingKey {
                    column: 0,
                    descending: false,
                    nulls_last: Some(true),
                }],
                vec![],
            )
        })?;
        md.key_value_metadata = None;
        assert_eq!(sorted_names(&md), ["a"]);
        Ok(())
    }

    #[test]
    fn test_pruned_footer_states_no_order() -> PolarsResult<()> {
        let md = polars_file()?;
        assert!(footer_sortedness(&md).is_some());

        let pruned = md.pruned(&["a".into(), "b".into()], &[])?;
        assert!(
            pruned
                .row_groups
                .iter()
                .all(|rg| rg.sorting_columns().is_none())
        );
        assert!(footer_sortedness(&pruned).is_none());
        Ok(())
    }
}
