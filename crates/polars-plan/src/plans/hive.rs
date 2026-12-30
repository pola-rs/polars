use std::borrow::Cow;
use std::path::{Component, Path};

use polars_core::prelude::*;
use polars_io::prelude::schema_inference::{finish_infer_field_schema, infer_field_schema};
use polars_utils::pl_path::PlRefPath;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::dsl::HivePartitions;

#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug, Clone)]
pub struct HivePartitionsDf(DataFrame);

impl HivePartitionsDf {
    pub fn try_new(partitions: &HivePartitions, num_sources: usize) -> PolarsResult<Self> {
        polars_ensure!(
            partitions.0.height() == num_sources,
            ShapeMismatch:
            "number of hive partition rows ({}) does not match number of scan sources ({})",
            partitions.0.height(),
            num_sources,
        );
        Ok(Self(partitions.0.as_ref().clone()))
    }

    /// Filter the columns to those contained in `projected_columns`.
    pub fn filter_columns(&self, projected_columns: &Schema) -> Self {
        let columns: Vec<_> = self
            .df()
            .columns()
            .iter()
            .filter(|c| projected_columns.contains(c.name()))
            .cloned()
            .collect();

        let height = self.df().height();
        unsafe { DataFrame::new_unchecked(height, columns) }.into()
    }

    pub fn df(&self) -> &DataFrame {
        &self.0
    }

    pub fn schema(&self) -> &Arc<Schema> {
        self.0.schema()
    }
}

impl From<DataFrame> for HivePartitionsDf {
    fn from(value: DataFrame) -> Self {
        Self(value)
    }
}

// generate an iterator for path segments
fn get_normal_components(path: &Path) -> Box<dyn Iterator<Item = &str> + '_> {
    Box::new(path.components().filter_map(|c| match c {
        Component::Normal(seg) => Some(seg.to_str().unwrap()),
        _ => None,
    }))
}

fn parse_hive_string_and_decode(part: &'_ str) -> Option<(&'_ str, std::borrow::Cow<'_, str>)> {
    let (k, v) = parse_hive_string(part)?;
    let v = percent_encoding::percent_decode(v.as_bytes())
        .decode_utf8()
        .ok()?;

    Some((k, v))
}

/// Where hive parsing of `path` starts, and whether its segments are URL-encoded.
///
/// A Hugging Face file URL encodes the repository's file path on top of the hive encoding, and its
/// revision is never a hive part. A bucket has no revision.
fn hive_path_start(path: &PlRefPath, hive_start_idx: usize) -> (usize, bool) {
    let path = path.as_str();
    let file_path_start = path
        .strip_prefix("https://huggingface.co/")
        .and_then(|rest| {
            let mut file_path = rest.find("/resolve/")? + "/resolve/".len();
            if !rest.starts_with("buckets/") {
                file_path += rest[file_path..].find('/')? + 1;
            }
            Some(path.len() - rest.len() + file_path)
        });
    match file_path_start {
        Some(start) => (start.max(hive_start_idx), true),
        None => (hive_start_idx, false),
    }
}

// generate (k,v) tuples from 'k=v' partition strings
pub fn get_hive_parts_iter(
    path: &PlRefPath,
    url_encoded: bool,
) -> impl Iterator<Item = (Cow<'_, str>, Cow<'_, str>)> {
    let path = path.as_std_path();
    let file_index = get_normal_components(path).count() - 1;
    let path_parts = get_normal_components(path);

    path_parts.enumerate().filter_map(move |(index, part)| {
        if index == file_index {
            return None;
        }

        if !url_encoded {
            let (k, v) = parse_hive_string_and_decode(part)?;
            return Some((Cow::Borrowed(k), v));
        }
        let part = percent_encoding::percent_decode_str(part)
            .decode_utf8()
            .ok()?;
        let (k, v) = parse_hive_string_and_decode(&part)?;
        Some((Cow::Owned(k.to_owned()), Cow::Owned(v.into_owned())))
    })
}

/// Note: Returned hive partitions are ordered by their position in the `reader_schema`
///
/// # Safety
/// `hive_start_idx <= [min path length]`
pub fn hive_partitions_from_paths(
    paths: &[PlRefPath],
    hive_start_idx: usize,
    schema: Option<Arc<Schema>>,
    reader_schema: &Schema,
    try_parse_dates: bool,
) -> PolarsResult<Option<HivePartitionsDf>> {
    let Some(path) = paths.first() else {
        return Ok(None);
    };
    let hive_schema = if let Some(ref schema) = schema {
        let (start, url_encoded) = hive_path_start(path, hive_start_idx);
        let path = path.sliced(start..path.as_str().len());
        let mut hive_schema = Schema::default();
        for (name, _) in get_hive_parts_iter(&path, url_encoded) {
            let Some(dtype) = schema.get(&name) else {
                polars_bail!(
                    SchemaFieldNotFound:
                    "path contains column not present in the given Hive schema: {:?}, path = {:?}",
                    name,
                    path
                )
            };

            let dtype = if !try_parse_dates && dtype.is_temporal() {
                DataType::String
            } else {
                dtype.clone()
            };

            hive_schema.with_column(PlSmallStr::from_str(&name), dtype);
        }
        Arc::new(hive_schema)
    } else {
        let (start, url_encoded) = hive_path_start(path, hive_start_idx);
        let path = path.sliced(start..path.as_str().len());

        let mut hive_schema = Schema::with_capacity(16);
        let mut schema_inference_map: PlIndexMap<PlSmallStr, PlIndexSet<DataType>> =
            PlIndexMap::with_capacity(16);

        for (name, _) in get_hive_parts_iter(&path, url_encoded) {
            let name = PlSmallStr::from_str(&name);
            // If the column is also in the file we can use the dtype stored there.
            if let Some(dtype) = reader_schema.get(&name) {
                let dtype = if !try_parse_dates && dtype.is_temporal() {
                    DataType::String
                } else {
                    dtype.clone()
                };

                hive_schema.insert_at_index(hive_schema.len(), name, dtype.clone())?;
                continue;
            }

            hive_schema.insert_at_index(hive_schema.len(), name.clone(), DataType::String)?;
            schema_inference_map.insert(name, PlIndexSet::with_capacity(4));
        }

        if hive_schema.is_empty() && schema_inference_map.is_empty() {
            return Ok(None);
        }

        if !schema_inference_map.is_empty() {
            for path in paths {
                let (start, url_encoded) = hive_path_start(path, hive_start_idx);
                let path = path.sliced(start..path.as_str().len());
                for (name, value) in get_hive_parts_iter(&path, url_encoded) {
                    let Some(entry) = schema_inference_map.get_mut(name.as_ref()) else {
                        continue;
                    };

                    if value.is_empty() || value == "__HIVE_DEFAULT_PARTITION__" {
                        continue;
                    }

                    entry.insert(infer_field_schema(value.as_ref(), try_parse_dates, false));
                }
            }

            for (name, ref possibilities) in schema_inference_map.drain(..) {
                let dtype = finish_infer_field_schema(possibilities);
                *hive_schema.try_get_mut(&name).unwrap() = dtype;
            }
        }
        Arc::new(hive_schema)
    };

    let parse_schema: Schema = hive_schema
        .iter()
        .map(|(name, dtype)| Field::new(name.clone(), parse_dtype(dtype)))
        .collect();

    let mut buffers = polars_io::csv::read::builder::init_builders(
        &(0..hive_schema.len()).collect::<Vec<_>>(),
        paths.len(),
        &parse_schema,
        None,
        polars_io::prelude::CsvEncoding::Utf8,
        false,
    )?;

    for path in paths {
        let (start, url_encoded) = hive_path_start(path, hive_start_idx);
        let path = path.sliced(start..path.as_str().len());
        for (name, value) in get_hive_parts_iter(&path, url_encoded) {
            let Some(index) = hive_schema.index_of(&name) else {
                polars_bail!(
                    SchemaFieldNotFound:
                    "path contains column not present in the given Hive schema: {:?}, path = {:?}",
                    name,
                    path
                )
            };

            let buf = buffers.get_mut(index).unwrap();

            if value != "__HIVE_DEFAULT_PARTITION__" {
                // An empty value is null, except for `String` columns.
                let missing_is_null = !hive_schema.get_at_index(index).unwrap().1.is_string();
                buf.add(value.as_bytes(), false, false, missing_is_null)?;
            } else {
                buf.add_null(false);
            }
        }
    }

    let mut buffers = buffers
        .into_iter()
        .zip(hive_schema.iter_values())
        .map(|(x, dtype)| finish_parsed_column(x.into_series()?, dtype))
        .collect::<PolarsResult<Vec<_>>>()?;
    buffers.sort_by_key(|s| reader_schema.index_of(s.name()).unwrap_or(usize::MAX));

    Ok(Some(HivePartitionsDf(DataFrame::new(
        paths.len(),
        buffers,
    )?)))
}

/// The dtype used to parse Hive values of `dtype`. The CSV builders cannot parse `Time`, so it is
/// parsed as `String` and converted in [`finish_parsed_column`], as the CSV reader does.
fn parse_dtype(dtype: &DataType) -> DataType {
    match dtype {
        #[cfg(feature = "dtype-time")]
        DataType::Time => DataType::String,
        dt => dt.clone(),
    }
}

fn finish_parsed_column(s: Series, dtype: &DataType) -> PolarsResult<Column> {
    match dtype {
        #[cfg(feature = "dtype-time")]
        DataType::Time => {
            use polars_core::chunked_array::temporal::string::StringMethods;

            let out = s.str()?.as_time(None, false)?.into_series();
            if out.null_count() != s.null_count() {
                polars_core::utils::handle_casting_failures(&s, &out)?;
            }
            Ok(out.into_column())
        },
        _ => Ok(s.into_column()),
    }
}

/// Parse a Hive partition string (e.g. "column=1.5") into a name and value part.
///
/// Returns `None` if the string is not a Hive partition string.
fn parse_hive_string(part: &'_ str) -> Option<(&'_ str, &'_ str)> {
    let mut it = part.split('=');
    let name = it.next()?;
    let value = it.next()?;

    // Having multiple '=' doesn't seem like a valid Hive partition.
    if it.next().is_some() {
        return None;
    }

    // Files are not Hive partitions, so globs are not valid.
    if value.contains('*') {
        return None;
    };

    Some((name, value))
}

#[cfg(test)]
mod tests {
    use polars_core::prelude::Schema;
    use polars_utils::pl_path::PlRefPath;

    use super::hive_partitions_from_paths;

    #[test]
    fn test_hive_parts_of_hf_url() {
        let hive = |paths: &[&str], column: &str| {
            let paths = paths.iter().map(|p| PlRefPath::new(*p)).collect::<Vec<_>>();
            let hive = hive_partitions_from_paths(&paths, 0, None, &Schema::default(), false)
                .unwrap()
                .unwrap();
            let values = hive.df().column(column).unwrap().str().unwrap().clone();
            values
                .iter()
                .map(|v| v.map(str::to_owned))
                .collect::<Vec<_>>()
        };
        let hf = "https://huggingface.co/datasets/ns/r/resolve";

        // The URL encodes the stored name `b=x%20y`, and the decoding is chosen per path.
        assert_eq!(
            hive(
                &[
                    &format!("{hf}/main/b%3Dx%2520y/f.parquet"),
                    "https://example.com/b=x%2520y/f.parquet",
                    "s3://bucket/b=x%20y/f.parquet",
                ],
                "b"
            ),
            ["x y", "x%20y", "x y"].map(|v| Some(v.to_owned()))
        );
        // The revision is not a hive part.
        let hive_names = |path: &str| {
            let paths = [PlRefPath::new(path)];
            hive_partitions_from_paths(&paths, 0, None, &Schema::default(), false)
                .unwrap()
                .map(|h| {
                    h.schema()
                        .iter_names()
                        .map(|n| n.to_string())
                        .collect::<Vec<_>>()
                })
        };
        assert_eq!(
            hive_names(&format!("{hf}/year%3D2025/b%3D1/f.parquet")),
            Some(vec!["b".to_owned()])
        );
        // A bucket URL has no revision.
        assert_eq!(
            hive_names("https://huggingface.co/buckets/ns/r/resolve/year%3D2025/f.parquet"),
            Some(vec!["year".to_owned()])
        );
    }
}
