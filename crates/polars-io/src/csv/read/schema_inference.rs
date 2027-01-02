use polars_buffer::Buffer;
#[cfg(any(
    feature = "dtype-date",
    feature = "dtype-datetime",
    feature = "dtype-time"
))]
use polars_core::chunked_array::temporal::string::infer as date_infer;
#[cfg(any(
    feature = "dtype-date",
    feature = "dtype-datetime",
    feature = "dtype-time"
))]
use polars_core::chunked_array::temporal::string::patterns::Pattern;
use polars_core::prelude::*;
use polars_error::polars_ensure;
use polars_utils::format_pl_smallstr;

use super::splitfields::SplitFields;
use super::streaming::ColumnNamesFn;
use super::{CsvParseOptions, CsvReadOptions, NullValues};
use crate::utils::{BOOLEAN_RE, FLOAT_RE, FLOAT_RE_DECIMAL, INTEGER_RE};

pub(super) fn check_dtype_overwrite_len(options: &CsvReadOptions, len: usize) -> PolarsResult<()> {
    if let Some(dtypes) = options.dtype_overwrite.as_deref() {
        polars_ensure!(
            dtypes.len() == len,
            SchemaMismatch:
            "The number of dtypes in schema override must be equal to the number \
            of fields in the file ({} != {}).",
            dtypes.len(), len,
        );
    }
    Ok(())
}

/// Low-level CSV schema inference function. Also returns the named null values
/// re-keyed to the `column_names_overwrite` names, if that changed any key.
///
/// Use `read_until_start_and_infer_schema` instead.
pub(super) fn infer_file_schema_impl(
    header_line: &Option<Buffer<u8>>,
    content_lines: &[Buffer<u8>],
    options: &CsvReadOptions,
    ignore_extra_columns: bool,
    insert_missing_columns: bool,
    column_names_fn: Option<ColumnNamesFn<'_>>,
) -> PolarsResult<(Schema, Option<NullValues>)> {
    let infer_all_as_str = options.schema.is_some() || options.infer_schema_length == Some(0);
    let parse_options = &options.parse_options;
    let column_names_overwrite = options.column_names_overwrite.as_deref();
    let schema_overwrite = options.schema_overwrite.as_deref();
    let mut headers = if let Some(header_line) = header_line {
        infer_headers(header_line, parse_options)?
    } else {
        Vec::with_capacity(8)
    };

    if column_names_fn.is_some() {
        check_dtype_overwrite_len(options, headers.len())?;
    }
    let callback_names = column_names_fn.map(|f| f(&headers)).transpose()?;
    let names_for_null = callback_names.as_deref().or(column_names_overwrite);

    let extend_header_with_unknown_column = header_line.is_none();

    let mut column_types = vec![PlIndexSet::<DataType>::with_capacity(4); headers.len()];

    // A named null value may refer to a column by either its file or its new name
    // (the new one wins); the reader only sees the new names, so keys are re-keyed to those
    let rekeyed_null_values = match (&parse_options.null_values, names_for_null) {
        (Some(null_values @ NullValues::Named(_)), Some(new_names)) => {
            if header_line.is_some() {
                null_values.rekeyed(&headers, new_names)
            } else {
                let file_names: Vec<_> = (0..new_names.len()).map(column_name).collect();
                null_values.rekeyed(&file_names, new_names)
            }
        },
        _ => None,
    };

    {
        // Matches `NullValues::compile`: the last entry for a repeated name wins.
        let named_null_values: PlHashMap<&str, &PlSmallStr> = match rekeyed_null_values
            .as_ref()
            .or(parse_options.null_values.as_ref())
        {
            Some(NullValues::Named(names)) if !infer_all_as_str => names
                .iter()
                .map(|(name, value)| (name.as_str(), value))
                .collect(),
            _ => PlHashMap::default(),
        };

        for content_line in content_lines {
            infer_types_from_line(
                content_line,
                infer_all_as_str,
                &mut headers,
                extend_header_with_unknown_column,
                names_for_null,
                parse_options,
                &named_null_values,
                &mut column_types,
            );
        }
    }

    if let Some(column_names_overwrite) = column_names_overwrite {
        let mut err_hint: String = String::new();

        if column_names_overwrite.len() < headers.len() && !ignore_extra_columns {
            let n = headers.len() - column_names_overwrite.len();
            err_hint = format!("pass `extra_columns='ignore'` to ignore ({n}) extra columns.")
        }

        if column_names_overwrite.len() > headers.len() && !insert_missing_columns {
            let n = column_names_overwrite.len() - headers.len();
            err_hint = format!(
                "pass `missing_columns='insert'` to add the ({n}) missing columns, which are NULL \
                where a row has fewer fields."
            );
        }

        if !err_hint.is_empty() {
            let counted_in = match (header_line, content_lines.len()) {
                (Some(_), _) => "its header".to_string(),
                (None, 1) => "its first row".to_string(),
                (None, n) => format!("its first {n} rows"),
            };
            polars_bail!(
                SchemaMismatch:
                "provided `new_columns` does not match number of columns in file ({} != {} in file, \
                counted in {counted_in}). Ensure the number of names match, or {err_hint}",
                column_names_overwrite.len(),
                headers.len(),
            )
        }

        headers.truncate(column_names_overwrite.len());
        column_types.truncate(column_names_overwrite.len());

        for (i, name) in column_names_overwrite.iter().cloned().enumerate() {
            if i < headers.len() {
                headers[i] = name
            } else {
                headers.push(name)
            }

            // Null, so another file's type wins in the merge; a remaining Null is read as String.
            if i >= column_types.len() {
                column_types.push(PlIndexSet::from_iter(Some(DataType::Null)))
            }
        }
    }

    Ok((
        build_schema(
            &headers,
            &column_types,
            schema_overwrite,
            callback_names.as_deref(),
        )?,
        rekeyed_null_values,
    ))
}

fn infer_headers(
    header_line: &[u8],
    parse_options: &CsvParseOptions,
) -> PolarsResult<Vec<PlSmallStr>> {
    let headers = split_fields(header_line, parse_options)
        .map(|(slice, needs_escaping)| {
            let slice_escaped = if needs_escaping && (slice.len() >= 2) {
                &slice[1..(slice.len() - 1)]
            } else {
                slice
            };
            String::from_utf8_lossy(slice_escaped)
        })
        .collect::<Vec<_>>();

    let mut deduplicated_headers = PlIndexSet::with_capacity(headers.len());
    let mut header_names = PlHashMap::with_capacity(headers.len());

    for name in &headers {
        let count = header_names.entry(name.as_ref()).or_insert(0usize);
        let duplicated = *count != 0;
        let deduplicated_name = if duplicated {
            format_pl_smallstr!("{}_duplicated_{}", name, *count - 1)
        } else {
            PlSmallStr::from_str(name)
        };

        if !deduplicated_headers.insert(deduplicated_name.clone()) {
            let (deduplicated_from, nth_duplicated) = if duplicated {
                (name.as_ref(), 1 + *count)
            } else {
                let i = deduplicated_name.rfind("_duplicated_").unwrap();
                (
                    &deduplicated_name[..i],
                    2 + deduplicated_name[i + 12..].parse::<usize>().unwrap(),
                )
            };

            polars_bail!(
                Duplicate:
                "de-duplication of occurrence #{nth_duplicated} of column name '{deduplicated_from}' \
                failed; the name '{deduplicated_name}' also exists in the file."
            )
        }

        *count += 1;
    }

    Ok(Vec::from_iter(deduplicated_headers))
}

#[allow(clippy::too_many_arguments)]
fn infer_types_from_line(
    line: &[u8],
    infer_all_as_str: bool,
    headers: &mut Vec<PlSmallStr>,
    extend_header_with_unknown_column: bool,
    column_names_overwrite: Option<&[PlSmallStr]>,
    parse_options: &CsvParseOptions,
    named_null_values: &PlHashMap<&str, &PlSmallStr>,
    column_types: &mut Vec<PlIndexSet<DataType>>,
) {
    for (i, (slice, needs_escaping)) in split_fields(line, parse_options).enumerate() {
        if i >= headers.len() {
            if extend_header_with_unknown_column {
                headers.push(column_name(i));
                column_types.push(Default::default());
            } else {
                break;
            }
        }

        if infer_all_as_str {
            column_types[i].insert(DataType::String);
            continue;
        }

        if slice.is_empty() {
            continue;
        }
        let slice_escaped = if needs_escaping && (slice.len() >= 2) {
            &slice[1..(slice.len() - 1)]
        } else {
            slice
        };
        let s = String::from_utf8_lossy(slice_escaped);
        let is_null = match &parse_options.null_values {
            None => false,
            Some(NullValues::AllColumns(names)) => names.iter().any(|nv| nv == s.as_ref()),
            Some(NullValues::AllColumnsSingle(name)) => name == s.as_ref(),
            Some(NullValues::Named(_)) => {
                let name = column_names_overwrite
                    .and_then(|names| names.get(i))
                    .unwrap_or(&headers[i]);
                named_null_values
                    .get(name.as_str())
                    .is_some_and(|nv| nv.as_bytes() == slice_escaped)
            },
        };
        if !is_null {
            column_types[i].insert(infer_field_schema(
                &s,
                parse_options.try_parse_dates,
                parse_options.decimal_comma,
            ));
        }
    }
}

fn build_schema(
    headers: &[PlSmallStr],
    column_types: &[PlIndexSet<DataType>],
    schema_overwrite: Option<&Schema>,
    callback_names: Option<&[PlSmallStr]>,
) -> PolarsResult<Schema> {
    assert!(headers.len() == column_types.len());

    // `new_columns` replaces the (deduplicated) file headers, so names can repeat.
    Schema::try_from_iter_check_duplicates(headers.iter().zip(column_types).enumerate().map(
        |(i, (field_name, type_possibilities))| {
            let name = callback_names
                .and_then(|names| names.get(i))
                .unwrap_or(field_name);
            let dtype = schema_overwrite
                .and_then(|schema| schema.get(field_name))
                .cloned()
                .unwrap_or_else(|| finish_infer_field_schema(type_possibilities));
            Ok(Field::new(name.clone(), dtype))
        },
    ))
}

pub fn finish_infer_field_schema(possibilities: &PlIndexSet<DataType>) -> DataType {
    // determine data type based on possible types
    // if there are incompatible types, use DataType::String
    match possibilities.len() {
        1 => possibilities.iter().next().unwrap().clone(),
        2 if possibilities.contains(&DataType::Int64)
            && possibilities.contains(&DataType::Float64) =>
        {
            // we have an integer and double, fall down to double
            DataType::Float64
        },
        #[cfg(feature = "dtype-i128")]
        2 if possibilities.contains(&DataType::Int64)
            && possibilities.contains(&DataType::Int128) =>
        {
            // all values fit within i128
            DataType::Int128
        },
        #[cfg(feature = "dtype-i128")]
        2 if possibilities.contains(&DataType::Int128)
            && possibilities.contains(&DataType::Float64) =>
        {
            // fall down to double for mixed int128 and float
            DataType::Float64
        },
        // default to String for conflicting datatypes (e.g bool and int)
        _ => DataType::String,
    }
}

/// Infer the data type of a record
pub fn infer_field_schema(string: &str, try_parse_dates: bool, decimal_comma: bool) -> DataType {
    // when quoting is enabled in the reader, these quotes aren't escaped, we default to
    // String for them
    let bytes = string.as_bytes();
    if bytes.len() >= 2 && *bytes.first().unwrap() == b'"' && *bytes.last().unwrap() == b'"' {
        if try_parse_dates {
            #[cfg(any(
                feature = "dtype-date",
                feature = "dtype-datetime",
                feature = "dtype-time"
            ))]
            {
                match date_infer::infer_pattern_single(&string[1..string.len() - 1]) {
                    Some(pattern_with_offset) => match pattern_with_offset {
                        Pattern::DatetimeYMD | Pattern::DatetimeDMY => {
                            DataType::Datetime(TimeUnit::Microseconds, None)
                        },
                        Pattern::DateYMD | Pattern::DateDMY => DataType::Date,
                        Pattern::DatetimeYMDZ => {
                            DataType::Datetime(TimeUnit::Microseconds, Some(TimeZone::UTC))
                        },
                        Pattern::Time => DataType::Time,
                    },
                    None => DataType::String,
                }
            }
            #[cfg(not(any(
                feature = "dtype-date",
                feature = "dtype-datetime",
                feature = "dtype-time"
            )))]
            {
                panic!("activate one of {{'dtype-date', 'dtype-datetime', dtype-time'}} features")
            }
        } else {
            DataType::String
        }
    }
    // match regex in a particular order
    else if BOOLEAN_RE.is_match(string) {
        DataType::Boolean
    } else if !decimal_comma && FLOAT_RE.is_match(string)
        || decimal_comma && FLOAT_RE_DECIMAL.is_match(string)
    {
        DataType::Float64
    } else if INTEGER_RE.is_match(string) {
        if string.parse::<i64>().is_ok() {
            DataType::Int64
        } else {
            #[cfg(feature = "dtype-i128")]
            {
                DataType::Int128
            }
            #[cfg(not(feature = "dtype-i128"))]
            {
                DataType::Int64
            }
        }
    } else if try_parse_dates {
        #[cfg(any(
            feature = "dtype-date",
            feature = "dtype-datetime",
            feature = "dtype-time"
        ))]
        {
            match date_infer::infer_pattern_single(string) {
                Some(pattern_with_offset) => match pattern_with_offset {
                    Pattern::DatetimeYMD | Pattern::DatetimeDMY => {
                        DataType::Datetime(TimeUnit::Microseconds, None)
                    },
                    Pattern::DateYMD | Pattern::DateDMY => DataType::Date,
                    Pattern::DatetimeYMDZ => {
                        DataType::Datetime(TimeUnit::Microseconds, Some(TimeZone::UTC))
                    },
                    Pattern::Time => DataType::Time,
                },
                None => DataType::String,
            }
        }
        #[cfg(not(any(
            feature = "dtype-date",
            feature = "dtype-datetime",
            feature = "dtype-time"
        )))]
        {
            panic!("activate one of {{'dtype-date', 'dtype-datetime', dtype-time'}} features")
        }
    } else {
        DataType::String
    }
}

fn split_fields<'a>(mut line: &'a [u8], parse_options: &CsvParseOptions) -> SplitFields<'a> {
    if line.last().copied() == Some(b'\r') {
        line = &line[..line.len() - 1];
    }
    SplitFields::new(
        line,
        parse_options.separator,
        parse_options.quote_char,
        parse_options.eol_char,
    )
}

fn column_name(i: usize) -> PlSmallStr {
    format_pl_smallstr!("column_{}", i)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_infer_field_schema_i64_overflow() {
        // Values within i64 range should infer as Int64.
        assert_eq!(
            infer_field_schema("9223372036854775807", false, false),
            DataType::Int64,
        );

        // Values exceeding i64::MAX should infer as Int128 when the feature is enabled,
        // otherwise as String.
        let large = "12345678901234567890";
        #[cfg(feature = "dtype-i128")]
        assert_eq!(infer_field_schema(large, false, false), DataType::Int128,);
        #[cfg(not(feature = "dtype-i128"))]
        assert_eq!(infer_field_schema(large, false, false), DataType::Int64,);
    }

    #[test]
    #[cfg(feature = "dtype-i128")]
    fn test_finish_infer_field_schema_i64_and_i128() {
        let mut possibilities = PlIndexSet::new();
        possibilities.insert(DataType::Int64);
        possibilities.insert(DataType::Int128);
        assert_eq!(finish_infer_field_schema(&possibilities), DataType::Int128);
    }
}
