use polars_arrow::array::BinaryArray;
use polars_arrow::offset::Offset;
use polars_error::PolarsResult;

use super::super::{WriteOptions, nested, utils};
use super::basic::{build_statistics, data_bytes, encode_plain};
use crate::arrow::write::Nested;
use crate::parquet::encoding::Encoding;
use crate::parquet::page::DataPage;
use crate::parquet::schema::types::PrimitiveType;
use crate::read::schema::is_nullable;
use crate::write::EncodeNullability;

pub fn array_to_page<O>(
    array: &BinaryArray<O>,
    options: WriteOptions,
    type_: PrimitiveType,
    nested: &[Nested],
) -> PolarsResult<DataPage>
where
    O: Offset,
{
    let is_optional = is_nullable(&type_.field_info);
    let encode_options = EncodeNullability::for_nested_leaf(is_optional, array);

    let mut buffer = vec![];
    let (repetition_levels_byte_length, definition_levels_byte_length, num_values) =
        nested::write_rep_and_def(options.version, nested, &mut buffer)?;

    encode_plain(array, encode_options, &mut buffer);

    let statistics = if options.has_statistics() {
        Some(build_statistics(array, type_.clone(), &options.statistics))
    } else {
        None
    };
    let mut page = utils::build_plain_page(
        buffer,
        num_values,
        nested[0].len(),
        nested::num_nulls(num_values, array),
        repetition_levels_byte_length,
        definition_levels_byte_length,
        statistics,
        type_,
        options,
        Encoding::Plain,
    )?;
    page.unencoded_byte_array_data_bytes = Some(data_bytes(array) as i64);
    Ok(page)
}
