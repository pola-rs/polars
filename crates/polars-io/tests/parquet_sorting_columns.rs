#![cfg(all(feature = "parquet", feature = "dtype-struct"))]

use std::io::Cursor;

use polars_core::prelude::PolarsResult;
use polars_core::series::IsSorted;
use polars_io::parquet::read::{ParallelStrategy, ParquetReader};
use polars_io::prelude::SerReader;

#[test]
fn sorting_columns_use_leaf_indices() -> PolarsResult<()> {
    // PyArrow file with one row group. The first column is a struct with two
    // integer fields, so the ascending key at top-level index 1 is leaf 2.
    let file = include_bytes!("fixtures/sorting_columns_after_struct.parquet");
    for parallel in [ParallelStrategy::Columns, ParallelStrategy::RowGroups] {
        let df = ParquetReader::new(Cursor::new(file.as_slice()))
            .read_parallel(parallel)
            .finish()?;
        assert_eq!(df.column("key")?.is_sorted_flag(), IsSorted::Ascending);
        assert_eq!(df.column("value")?.is_sorted_flag(), IsSorted::Not);
    }
    Ok(())
}
