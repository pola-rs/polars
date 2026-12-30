use std::num::NonZeroU32;
use std::sync::Arc;

use polars::prelude::default_values::DefaultFieldValues;
use polars::prelude::deletion::DeletionFilesList;
use polars::prelude::{
    CastColumnsPolicy, CloudScheme, ColumnMapping, ExtraColumnsPolicy, FileIds, FileLineage,
    HivePartitions, MissingColumnsPolicy, PlSmallStr, RowLineage, Schema, SourceMetadata,
    TableStatistics, UnifiedScanArgs,
};
use polars_buffer::Buffer;
use polars_error::polars_err;
use polars_io::{HiveOptions, RowIndex};
use polars_utils::IdxSize;
use polars_utils::slice_enum::Slice;
use pyo3::exceptions::PyValueError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;

use crate::PyDataFrame;
use crate::error::PyPolarsErr;
use crate::io::cloud_options::OptPyCloudOptions;
use crate::prelude::{DataFrame, StatisticsBounds, Wrap};

/// Interface to `class ScanOptions` on the Python side
pub struct PyScanOptions<'py>(Bound<'py, PyAny>);

impl<'a, 'py> FromPyObject<'a, 'py> for PyScanOptions<'py> {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        Ok(Self(ob.to_owned()))
    }
}

/// The frame of [`TableStatistics`], from a Python DataFrame.
struct StatisticsFrame(Arc<DataFrame>);

impl<'a, 'py> FromPyObject<'a, 'py> for StatisticsFrame {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let py = ob.py();
        let attr = ob.getattr(intern!(py, "_df"))?;
        Ok(Self(Arc::new(
            PyDataFrame::extract(attr.as_borrowed())?.df.into_inner(),
        )))
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for Wrap<HivePartitions> {
    type Error = PyErr;

    fn extract(ob: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let py = ob.py();
        let attr = ob.getattr(intern!(py, "_df"))?;
        Ok(Wrap(HivePartitions(Arc::new(
            PyDataFrame::extract(attr.as_borrowed())?.df.into_inner(),
        ))))
    }
}

impl PyScanOptions<'_> {
    pub fn extract_unified_scan_args(
        &self,
        cloud_scheme: Option<CloudScheme>,
    ) -> PyResult<UnifiedScanArgs> {
        #[derive(FromPyObject)]
        #[pyo3(from_item_all)]
        struct LineageArgs {
            row_id: Option<Wrap<PlSmallStr>>,
            last_updated_sequence_number: Option<Wrap<PlSmallStr>>,
            /// (First row ID, data sequence number) per source.
            sources: Vec<(Option<i64>, Option<i64>)>,
        }
        #[derive(FromPyObject)]
        struct Extract<'a> {
            row_index: Option<(Wrap<PlSmallStr>, IdxSize)>,
            pre_slice: Option<(i64, usize)>,
            cast_options: Wrap<CastColumnsPolicy>,
            extra_columns: Wrap<ExtraColumnsPolicy>,
            missing_columns: Wrap<MissingColumnsPolicy>,
            include_file_paths: Option<Wrap<PlSmallStr>>,
            file_row_position: Option<Wrap<PlSmallStr>>,
            file_ids: Option<(Wrap<PlSmallStr>, Vec<u32>)>,
            row_lineage: Option<LineageArgs>,
            glob: bool,
            expand_paths: bool,
            hidden_file_prefix: Option<Vec<PyBackedStr>>,
            column_mapping: Option<Wrap<ColumnMapping>>,
            default_values: Option<Wrap<DefaultFieldValues>>,
            hive_partitioning: Option<bool>,
            hive_schema: Option<Wrap<Schema>>,
            try_parse_hive_dates: bool,
            hive_partitions: Option<Wrap<HivePartitions>>,
            rechunk: bool,
            cache: bool,
            storage_options: OptPyCloudOptions<'a>,
            credential_provider: Option<Py<PyAny>>,
            deletion_files: Option<Wrap<DeletionFilesList>>,
            table_statistics: Option<StatisticsFrame>,
            table_statistics_tight: bool,
            row_count: Option<(u64, u64)>,
            source_sizes: Option<Vec<u64>>,
            resolve_heavy_sources: Option<u32>,
        }

        let Extract {
            row_index,
            pre_slice,
            cast_options,
            extra_columns,
            missing_columns,
            include_file_paths,
            file_row_position,
            file_ids,
            row_lineage,
            column_mapping,
            default_values,
            glob,
            expand_paths,
            hidden_file_prefix,
            hive_partitioning,
            hive_schema,
            try_parse_hive_dates,
            hive_partitions,
            rechunk,
            cache,
            storage_options,
            credential_provider,
            deletion_files,
            table_statistics,
            table_statistics_tight,
            row_count,
            source_sizes,
            resolve_heavy_sources,
        } = self.0.extract()?;

        let cloud_options =
            storage_options.extract_opt_cloud_options(cloud_scheme, credential_provider)?;

        let row_lineage = row_lineage
            .map(|lineage| {
                let row_id = lineage.row_id.map(|x| x.0);
                let last_updated_sequence_number =
                    lineage.last_updated_sequence_number.map(|x| x.0);
                if row_id.is_none() && last_updated_sequence_number.is_none() {
                    let err = polars_err!(InvalidOperation:
                        "row lineage requires at least one output column");
                    return Err(PyErr::from(PyPolarsErr::from(err)));
                }
                Ok(RowLineage {
                    row_id,
                    last_updated_sequence_number,
                    sources: (lineage.sources.into_iter())
                        .map(|(id, seq)| FileLineage::new(id, seq))
                        .collect(),
                })
            })
            .transpose()?;

        let hive_schema = hive_schema.map(|s| Arc::new(s.0));

        let row_index = row_index.map(|(name, offset)| RowIndex {
            name: name.0,
            offset,
        });

        let hive_options = HiveOptions {
            enabled: hive_partitioning,
            hive_start_idx: 0,
            schema: hive_schema,
            try_parse_dates: try_parse_hive_dates,
        };

        let deletion_files = DeletionFilesList::filter_empty(deletion_files.map(|x| x.0));

        let unified_scan_args = UnifiedScanArgs {
            // Schema is currently still stored inside the options per scan type, but we do eventually
            // want to put it here instead.
            schema: None,
            cloud_options,
            hive_options,
            rechunk,
            cache,
            glob,
            expand_paths,
            hidden_file_prefix: hidden_file_prefix
                .map(|x| x.into_iter().map(|x| (*x).into()).collect()),
            projection: None,
            field_selection: None,
            column_mapping: column_mapping.map(|x| x.0),
            default_values: default_values
                .map(|x| x.0)
                .filter(|DefaultFieldValues::Iceberg(v)| !v.is_empty()),
            row_index,
            pre_slice: pre_slice.map(Slice::from),
            cast_columns_policy: cast_options.0,
            missing_columns_policy: missing_columns.0,
            extra_columns_policy: extra_columns.0,
            include_file_paths: include_file_paths.map(|x| x.0),
            file_row_position: file_row_position.map(|x| x.0),
            source_metadata: SourceMetadata {
                file_ids: file_ids.map(|(name, ids)| FileIds {
                    name: name.0,
                    ids: ids.into(),
                }),
                row_lineage,
            },
            deletion_files,
            table_statistics: table_statistics.map(|x| {
                let bounds = if table_statistics_tight {
                    StatisticsBounds::Tight
                } else {
                    StatisticsBounds::Loose
                };
                TableStatistics(x.0, bounds)
            }),
            hive_partitions: hive_partitions.map(|x| x.0),
            row_count,
            source_sizes: source_sizes.map(Buffer::from),
            resolve_heavy_sources: resolve_heavy_sources
                .map(|n| {
                    NonZeroU32::new(n).ok_or_else(|| {
                        PyValueError::new_err("_resolve_heavy_sources must be at least 1")
                    })
                })
                .transpose()?,
        };

        Ok(unified_scan_args)
    }
}
