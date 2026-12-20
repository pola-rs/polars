//! Malformed page headers must raise an error rather than panic or abort.

use std::io::Cursor;
use std::sync::Arc;

use polars_arrow::array::{ArrayRef, Int64Array};
use polars_arrow::datatypes::{ArrowSchema, Field};
use polars_arrow::record_batch::RecordBatchT;
use polars_buffer::Buffer;
use polars_error::PolarsResult;
use polars_parquet::arrow::write::{FileWriter, WriteOptions};
use polars_parquet::read as p_read;
use polars_parquet::write::{
    CompressionOptions, Encoding, RowGroupIterator, StatisticsOptions, Version,
};

use super::file::FileReader;

/// Writes a single optional int64 column as one uncompressed data page.
fn write_int64_page(values: &[i64], version: Version) -> PolarsResult<Vec<u8>> {
    let array: ArrayRef = Int64Array::from_vec(values.to_vec()).boxed();
    let field = Field::new("v".into(), array.dtype().clone(), true);
    let schema = ArrowSchema::from_iter([field]);

    let options = WriteOptions {
        statistics: StatisticsOptions::empty(),
        compression: CompressionOptions::Uncompressed,
        version,
        data_page_size: None,
    };

    let batch = RecordBatchT::try_new(array.len(), Arc::new(schema.clone()), vec![array])?;
    let row_groups = RowGroupIterator::try_new(
        std::iter::once(Ok(batch)),
        &schema,
        options,
        Buffer::from_iter([vec![Encoding::Plain]]),
    )?;

    let mut writer = FileWriter::try_new(Cursor::new(vec![]), schema, options, None)?;
    for group in row_groups {
        writer.write(u64::MAX, group?)?;
    }
    writer.end(None)?;
    Ok(writer.into_inner().into_inner())
}

fn read_column(data: &[u8]) -> PolarsResult<Box<dyn polars_arrow::array::Array>> {
    let metadata = p_read::read_metadata(&mut Cursor::new(data))?;
    let schema = p_read::infer_schema(&metadata)?;
    let mut reader = FileReader::new(Cursor::new(data), metadata.row_groups, schema, None);
    Ok(reader.next().unwrap()?.into_arrays().pop().unwrap())
}

/// Locates the `num_values` zigzag varint of the first data page header (V1 or V2).
///
/// Compact thrift layout of a `PageHeader`: fields 1–3 (`type`, sizes) are `0x15` +
/// zigzag, then either field 5 (`data_page_header`, `0x2c`) or field 8
/// (`data_page_header_v2`, `0x5c`), then field 1 `num_values` (`0x15`).
fn locate_num_values(data: &[u8], data_page_offset: usize) -> usize {
    let mut i = data_page_offset;
    for _ in 0..3 {
        assert_eq!(data[i], 0x15, "expected i32 field header at {i}");
        i += 1;
        while data[i] & 0x80 != 0 {
            i += 1;
        }
        i += 1;
    }
    assert!(
        data[i] == 0x2c || data[i] == 0x5c,
        "expected data page header struct at {i}, got {:#x}",
        data[i]
    );
    i += 1;
    assert_eq!(data[i], 0x15, "expected num_values field at {i}");
    i + 1
}

fn corrupt_num_values(mut data: Vec<u8>, xor: u8) -> Vec<u8> {
    let metadata = p_read::read_metadata(&mut Cursor::new(&data)).unwrap();
    let column = &metadata.row_groups[0].parquet_columns()[0];
    let data_page_offset = column.data_page_offset().unwrap() as usize;
    let idx = locate_num_values(&data, data_page_offset);
    data[idx] ^= xor;
    data
}

fn assert_oos_on_read(data: &[u8]) {
    let err = read_column(data).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("out of specification")
            || msg.contains("negative number of values")
            || msg.contains("fewer values than declared")
            || msg.contains("do not match num_values")
            || (msg.contains("holds") && msg.contains("values")),
        "expected a graceful Parquet/Compute error, got: {msg}"
    );
}

#[test]
fn oversized_num_values_v1_raises() -> PolarsResult<()> {
    // Issue #31706 `pm1`: num_values 1000 -> 1001 via zigzag bit flip.
    let data = write_int64_page(&(0..1000).collect::<Vec<_>>(), Version::V1)?;
    let corrupted = corrupt_num_values(data, 0x02);
    assert_oos_on_read(&corrupted);
    Ok(())
}

#[test]
fn oversized_num_values_v2_raises() -> PolarsResult<()> {
    let data = write_int64_page(&(0..1000).collect::<Vec<_>>(), Version::V2)?;
    let corrupted = corrupt_num_values(data, 0x02);
    assert_oos_on_read(&corrupted);
    Ok(())
}

#[test]
fn negative_num_values_v1_raises() -> PolarsResult<()> {
    // Issue #31706 `sign`: num_values 1000 -> -1001 via zigzag sign flip.
    let data = write_int64_page(&(0..1000).collect::<Vec<_>>(), Version::V1)?;
    let corrupted = corrupt_num_values(data, 0x01);
    assert_oos_on_read(&corrupted);
    Ok(())
}

#[test]
fn negative_num_values_v2_raises() -> PolarsResult<()> {
    let data = write_int64_page(&(0..1000).collect::<Vec<_>>(), Version::V2)?;
    let corrupted = corrupt_num_values(data, 0x01);
    assert_oos_on_read(&corrupted);
    Ok(())
}

#[test]
fn valid_page_still_reads() -> PolarsResult<()> {
    let values: Vec<i64> = (0..1000).collect();
    for version in [Version::V1, Version::V2] {
        let data = write_int64_page(&values, version)?;
        let array = read_column(&data)?;
        let array = array.as_any().downcast_ref::<Int64Array>().unwrap();
        assert_eq!(array.values().as_slice(), values.as_slice());
    }
    Ok(())
}
