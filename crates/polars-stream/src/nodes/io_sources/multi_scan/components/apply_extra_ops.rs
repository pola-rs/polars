//! Implementation of applying the operations during execution.
use std::sync::Arc;

use polars_core::frame::DataFrame;
use polars_core::prelude::{AnyValue, ArrayRef, Column, DataType, IdxSize, PlSmallStr};
use polars_core::scalar::Scalar;
use polars_core::schema::Schema;
use polars_core::utils::polars_arrow::array::{Array, BinaryViewArrayGeneric, View, ViewType};
use polars_error::{PolarsResult, polars_err};
use polars_io::RowIndex;
use polars_io::predicates::ScanIOPredicate;
use polars_plan::dsl::{CastColumnsPolicy, MissingColumnsPolicy, ScanSource};
use polars_plan::plans::hive::HivePartitionsDf;
use polars_utils::row_counter::RowCounter;
use polars_utils::slice_enum::Slice;

use crate::nodes::io_sources::multi_scan::components::column_selector::ColumnSelector;
use crate::nodes::io_sources::multi_scan::components::column_selector::builder::ColumnSelectorBuilder;
use crate::nodes::io_sources::multi_scan::components::column_selector::transform::ColumnTransform;
use crate::nodes::io_sources::multi_scan::components::equality_keys::{EqualityProbe, ProbeKeep};
use crate::nodes::io_sources::multi_scan::components::errors::missing_column_err;
use crate::nodes::io_sources::multi_scan::components::physical_position::{
    DerivedColumns, OutputSelector, PhysicalPosition,
};
use crate::nodes::io_sources::multi_scan::components::projection::Projection;
use crate::nodes::io_sources::multi_scan::components::row_deletions::ExternalFilterMask;
use crate::nodes::io_sources::multi_scan::pipeline::models::ExtraOperations;

/// Sparse is below this fraction: kept rows of a filter, or used bytes of a buffer.
const SPARSE_FRACTION: f64 = 0.5;

/// Apply extra operations onto morsels originating from a reader. This should be initialized
/// per-reader (it contains e.g. file path).
#[derive(Debug)]
pub enum ApplyExtraOps {
    /// Intended to be initialized once, as we expect all morsels coming from a single reader to have
    /// the same schema. The initialized state can then be executed potentially in parallel by wrapping
    /// in Arc.
    Uninitialized {
        derived_columns: Option<DerivedColumns>,
        final_output_schema: Arc<Schema>,
        projection: Projection,
        cast_columns_policy: CastColumnsPolicy,
        missing_columns_policy: MissingColumnsPolicy,
        extra_ops: ExtraOperations,
        /// If set, the schema to narrow the output to after the predicate (if any) was evaluated. Must be a subset of `final_output_schema`.
        output_schema_after_predicate: Option<Arc<Schema>>,
        /// This here so that we can get the include file path name if needed.
        scan_source: ScanSource,
        scan_source_idx: usize,
        hive_parts: Option<Arc<HivePartitionsDf>>,
        /// E.g. Iceberg deletion files.
        external_filter_mask: Option<ExternalFilterMask>,
        /// Iceberg equality deletes. Its key columns must be in `final_output_schema`.
        equality_probe: Option<EqualityProbe>,
        /// See `FileReader::disjoint_view_ranges`.
        disjoint_view_ranges: bool,
    },

    /// Note: These fields are ordered according to the order in which they are applied.
    Initialized {
        /// Physical - i.e. applied before `external_filter_mask`. This is calculated in `initialize()` if needed.
        physical_pre_slice: Option<Slice>,
        /// Column name of a position attached here, before deletes remove rows.
        post_position: Option<PlSmallStr>,
        external_filter_mask: Option<ExternalFilterMask>,
        equality_probe: Option<EqualityProbeStep>,
        /// `(_, insertion_position)`
        row_index: Option<(RowIndex, usize)>,
        /// This will have include_file_paths, hive columns, missing columns.
        column_selectors: Option<Vec<OutputSelector>>,
        predicate: Option<ScanIOPredicate>,
        /// Indices of the columns to keep, applied after evaluating the predicate and before it
        /// filters the rows (so that columns only needed by the predicate are not gathered).
        output_projection_after_predicate: Option<Vec<usize>>,
        /// Copy out the strings a sparse predicate keeps.
        compact_sparse_filter: bool,
    },

    /// Only column picks, renames and constants. These cannot fail, so the bridge applies them.
    Columns(InlineColumns),

    /// No-op.
    Noop,
}

impl ApplyExtraOps {
    pub fn variant_name(&self) -> &'static str {
        match self {
            ApplyExtraOps::Uninitialized { .. } => "Uninitialized",
            ApplyExtraOps::Initialized { .. } => "Initialized",
            ApplyExtraOps::Columns(_) => "Columns",
            ApplyExtraOps::Noop => "Noop",
        }
    }

    pub fn initialize(
        self,
        // Schema of the incoming morsels.
        incoming_schema: &Arc<Schema>,
    ) -> PolarsResult<Self> {
        use ApplyExtraOps::*;
        match self {
            Initialized { .. } | Columns(_) => panic!("ApplyExtraOps already initialized"),
            Noop => Ok(Noop),

            Uninitialized {
                derived_columns,
                final_output_schema,
                projection,
                cast_columns_policy,
                missing_columns_policy,
                output_schema_after_predicate,
                extra_ops:
                    ExtraOperations {
                        row_index,
                        row_index_col_idx,
                        pre_slice,
                        include_file_paths,
                        file_path_col_idx,
                        predicate,
                    },
                scan_source,
                scan_source_idx,
                hive_parts,
                external_filter_mask,
                equality_probe,
                disjoint_view_ranges,
            } => {
                // Negative slice should have been resolved earlier.
                if let Some(Slice::Negative { .. }) = pre_slice {
                    panic!("impl error: negative pre_slice at post")
                }

                let mut column_selectors = Vec::with_capacity(final_output_schema.len());
                let selector_builder = ColumnSelectorBuilder {
                    cast_columns_policy,
                    missing_columns_policy,
                };
                // Tracks if the input already has all columns in the right order and type.
                let mut is_input_passthrough = incoming_schema.len() == final_output_schema.len();

                let position_index =
                    match derived_columns.as_ref().and_then(|c| c.position.as_ref()) {
                        Some(PhysicalPosition::Reader(name)) => {
                            Some(incoming_schema.index_of(name).ok_or_else(|| {
                                polars_err!(
                                    ComputeError:
                                    "file row position: reader did not emit '{name}'"
                                )
                            })?)
                        },
                        // Appended after the incoming columns.
                        Some(PhysicalPosition::Post(_)) => Some(incoming_schema.len()),
                        None => None,
                    };

                let base_selector = |output_index: usize,
                                     output_name: &PlSmallStr,
                                     output_dtype: &DataType|
                 -> PolarsResult<ColumnSelector> {
                    Ok(if output_index == file_path_col_idx {
                        ColumnSelector::Constant(Box::new((
                            include_file_paths.clone().unwrap(),
                            Scalar::new(
                                DataType::String,
                                AnyValue::StringOwned(
                                    scan_source
                                        .as_scan_source_ref()
                                        .to_include_path_name()
                                        .into(),
                                ),
                            ),
                        )))
                    } else if output_index == row_index_col_idx {
                        if let Some(ri) = &row_index {
                            // Row index is done by us (ApplyExtraOps). Insert a placeholder column.
                            ColumnSelector::Constant(Box::new((
                                ri.name.clone(),
                                Scalar::null(DataType::Null),
                            )))
                        } else {
                            debug_assert_eq!(
                                incoming_schema.get(output_name),
                                Some(&DataType::IDX_DTYPE)
                            );

                            ColumnSelector::Position(incoming_schema.index_of(output_name).unwrap())
                        }
                    } else if let Some(hive_parts) = &hive_parts
                        && let Ok(hive_column) = hive_parts.df().column(output_name)
                    {
                        ColumnSelector::Constant(Box::new((
                            output_name.clone(),
                            Scalar::new(
                                hive_column.dtype().clone(),
                                hive_column.get(scan_source_idx)?.into_static(),
                            ),
                        )))
                    } else if let Some((mapped_projection, incoming_idx, incoming_dtype)) = (|| {
                        let mapped_projection =
                            projection.get_mapped_projection_ref_by_output_name(output_name)?;

                        let (incoming_idx, _, incoming_dtype) =
                            incoming_schema.get_full(mapped_projection.source_name)?;

                        Some((mapped_projection, incoming_idx, incoming_dtype))
                    })(
                    ) {
                        debug_assert_eq!(mapped_projection.output_dtype, output_dtype);

                        if let Some(resolved_transform) = mapped_projection.resolved_transform {
                            debug_assert_eq!(resolved_transform.source_dtype, incoming_dtype);

                            resolved_transform
                                .attach_transforms(ColumnSelector::Position(incoming_idx))
                        } else {
                            selector_builder.build_column_selector(
                                incoming_schema,
                                output_name,
                                output_dtype,
                            )?
                        }
                    } else {
                        match &selector_builder.missing_columns_policy {
                            MissingColumnsPolicy::Insert => ColumnSelector::Constant(Box::new((
                                output_name.clone(),
                                projection
                                    .get_default_value_by_output_name(output_name)
                                    .cloned()
                                    .unwrap_or_else(|| Scalar::null(output_dtype.clone())),
                            ))),
                            MissingColumnsPolicy::Raise => {
                                return Err(missing_column_err(output_name));
                            },
                        }
                    })
                };

                for (output_index, (output_name, output_dtype)) in
                    final_output_schema.iter().enumerate()
                {
                    let derived = derived_columns
                        .as_ref()
                        .and_then(|c| c.columns.iter().find(|d| d.name == *output_name));
                    let selector = if let Some(derived) = derived {
                        let stored = derived
                            .kind
                            .reads_stored()
                            .then(|| base_selector(output_index, output_name, output_dtype))
                            .transpose()?;
                        derived.bind(stored, position_index)?
                    } else {
                        OutputSelector::Select(base_selector(
                            output_index,
                            output_name,
                            output_dtype,
                        )?)
                    };

                    is_input_passthrough &= match &selector {
                        OutputSelector::Select(ColumnSelector::Position(input_index)) => {
                            *input_index == output_index
                        },
                        _ => false,
                    };

                    column_selectors.push(selector);
                }

                let equality_probe = equality_probe
                    .map(|probe| {
                        let key_selectors = probe
                            .key_names()
                            .iter()
                            .map(|name| {
                                // Keys read the file's column, also under a derived name.
                                let (idx, _, dtype) =
                                    final_output_schema.get_full(name).ok_or_else(|| {
                                        polars_err!(
                                            ComputeError:
                                            "iceberg equality deletes: key column {name} is not read"
                                        )
                                    })?;
                                base_selector(idx, name, dtype)
                            })
                            .collect::<PolarsResult<_>>()?;
                        PolarsResult::Ok(EqualityProbeStep {
                            probe,
                            key_selectors,
                        })
                    })
                    .transpose()?;

                let column_selectors = if is_input_passthrough {
                    None
                } else {
                    Some(column_selectors)
                };

                let output_projection_after_predicate =
                    output_schema_after_predicate.map(|narrow| {
                        narrow
                            .iter_names()
                            .map(|name| final_output_schema.index_of(name).unwrap())
                            .collect::<Vec<_>>()
                    });

                let post_position = derived_columns
                    .and_then(|c| c.position)
                    .filter(|p| p.is_post())
                    .map(|p| p.name().clone());

                let out = Self::Initialized {
                    physical_pre_slice: pre_slice,
                    post_position,
                    external_filter_mask,
                    equality_probe,
                    row_index: row_index.map(|ri| (ri, row_index_col_idx)),
                    column_selectors,
                    predicate: predicate.map(|x| x.scan_io_predicate),
                    output_projection_after_predicate,
                    compact_sparse_filter: disjoint_view_ranges,
                };

                // Return a `Noop` if our initialized state does not have any operations. Downstream
                // can see the `Noop` and skip the post queue.
                let out = match out {
                    Initialized {
                        physical_pre_slice: None,
                        post_position: None,
                        external_filter_mask: None,
                        equality_probe: None,
                        row_index: None,
                        column_selectors: None,
                        predicate: None,
                        output_projection_after_predicate: None,
                        compact_sparse_filter: _,
                    } => Self::Noop,

                    Initialized {
                        physical_pre_slice: None,
                        post_position: None,
                        external_filter_mask: None,
                        equality_probe: None,
                        row_index: None,
                        predicate: None,
                        column_selectors: Some(ref column_selectors),
                        ref output_projection_after_predicate,
                        compact_sparse_filter: _,
                    } => match InlineColumns::new(
                        column_selectors,
                        output_projection_after_predicate.as_deref(),
                    ) {
                        Some(columns) if columns.is_identity(incoming_schema.len()) => Self::Noop,
                        Some(columns) => Self::Columns(columns),
                        None => out,
                    },

                    Initialized { .. } => out,

                    _ => unreachable!(),
                };

                Ok(out)
            },
        }
    }

    /// # Panics
    /// Panics if `self` is `Uninitialized`
    pub fn apply_to_df(
        &self,
        df: &mut DataFrame,
        // Row position of this morsel relative to the start of the current file.
        current_row_position: RowCounter,
    ) -> PolarsResult<()> {
        let Self::Initialized {
            physical_pre_slice,
            post_position,
            external_filter_mask,
            equality_probe,
            row_index,
            column_selectors,
            predicate,
            output_projection_after_predicate,
            compact_sparse_filter,
        } = ({
            use ApplyExtraOps::*;

            match self {
                Noop => return Ok(()),
                Columns(columns) => {
                    columns.apply(df);
                    return Ok(());
                },
                Uninitialized { .. } => panic!("ApplyExtraOps not initialized"),
                Initialized { .. } => self,
            }
        })
        else {
            unreachable!();
        };

        // Note, this counts physical rows
        let mut local_slice_offset: usize = 0;

        if let Some(slice) =
            physical_pre_slice.and_then(|s| s.offsetted(current_row_position.num_physical_rows()))
        {
            let slice = slice.restrict_to_bounds(df.height());

            local_slice_offset = slice.positive_offset();

            *df = df.slice(slice)
        }

        // Attached before deletes, from unfiltered morsels in order.
        if let Some(name) = post_position {
            let start = current_row_position
                .num_physical_rows()
                .saturating_add(local_slice_offset);
            let offset = IdxSize::try_from(start)
                .map_err(|_| polars_err!(ComputeError: "file row position overflows IdxSize"))?;
            let column = Column::new_row_index(name.clone(), offset, df.height())?;
            df.with_column(column)?;
        }

        if let Some(external_filter_mask) = external_filter_mask {
            let offset = current_row_position
                .num_physical_rows()
                .saturating_add(local_slice_offset);

            let range = Slice::from((offset, df.height())).resolve(external_filter_mask.len());

            let local_filter_mask = external_filter_mask.slice(range.start, range.len());
            local_filter_mask.filter_df(df)?;
        };

        if let Some(equality_probe) = equality_probe {
            equality_probe.filter_df(df)?;
        }

        if let Some(column_selectors) = column_selectors.as_deref() {
            let new_cols = column_selectors
                .iter()
                .map(|x| x.select_from_columns(df.columns(), df.height()))
                .collect::<PolarsResult<_>>()?;

            *df = unsafe { DataFrame::new_unchecked(df.height(), new_cols) }
        }

        // Note: This branch is hit if we have negative slice or predicate + row index and the reader
        // does not support them.
        if let Some((ri, col_idx)) = row_index {
            // Adjustment needed for `current_row_position`.
            let local_offset_adjustment = RowCounter::new(
                // Number of physical rows skipped in the current function
                local_slice_offset,
                // How many of those skipped rows were deleted
                external_filter_mask.as_ref().map_or(0, |mask| {
                    if local_slice_offset == 0 {
                        0
                    } else {
                        mask.slice(current_row_position.num_physical_rows(), local_slice_offset)
                            .num_deleted_rows(local_slice_offset)
                    }
                }),
            );

            let offset = ri.offset.saturating_add(
                current_row_position
                    .add(local_offset_adjustment)
                    .num_rows_idxsize_saturating()?,
            );

            let row_index_col = Column::new_row_index(ri.name.clone(), offset, df.height())?;

            debug_assert_eq!(df.columns()[*col_idx].name(), &ri.name);

            unsafe { *df.columns_mut().get_mut(*col_idx).unwrap() = row_index_col }
        }

        let mask = predicate
            .as_ref()
            .map(|predicate| predicate.predicate.evaluate_io(df))
            .transpose()?;

        // Narrow before filtering, so that columns only needed by the predicate are not gathered.
        if let Some(idxs) = output_projection_after_predicate {
            let columns = idxs.iter().map(|&i| df.columns()[i].clone()).collect();
            *df = unsafe { DataFrame::new_unchecked(df.height(), columns) };
        }

        if let Some(mask) = mask {
            let height_before = df.height();
            *df = df.filter_seq(mask.bool().expect("predicate not boolean"))?;

            // The values a sparse filter keeps should not keep the dropped ones alive.
            if *compact_sparse_filter
                && (df.height() as f64) < SPARSE_FRACTION * height_before as f64
            {
                compact_sparse_view_columns(df);
            }
        }

        Ok(())
    }
}

/// Copies out the String and Binary values of `df` that are sparse in their buffers.
fn compact_sparse_view_columns(df: &mut DataFrame) {
    // SAFETY: The columns keep their names, dtypes and lengths.
    for column in unsafe { df.columns_mut_retain_schema() } {
        let s = match column {
            Column::Series(s) => s,
            // A one-row scalar owns its value: drop the array it came from.
            Column::Scalar(s)
                if s.len() == 1 && matches!(s.dtype(), DataType::String | DataType::Binary) =>
            {
                s.map_scalar(|scalar| scalar);
                continue;
            },
            _ => continue,
        };
        let compacted: Vec<Option<ArrayRef>> = match s.dtype() {
            DataType::String => (s.str().unwrap().downcast_iter())
                .map(|arr| compact_sparse_values(arr).map(|arr| arr.boxed()))
                .collect(),
            DataType::Binary => (s.binary().unwrap().downcast_iter())
                .map(|arr| compact_sparse_values(arr).map(|arr| arr.boxed()))
                .collect(),
            _ => continue,
        };
        if compacted.iter().all(Option::is_none) {
            continue;
        }
        // SAFETY: The values, lengths and nulls are unchanged.
        let chunks = unsafe { s.chunks_mut() };
        for (chunk, compacted) in chunks.iter_mut().zip(compacted) {
            if let Some(compacted) = compacted {
                *chunk = compacted;
            }
        }
    }
}

/// Below this the copy is not worth it, as `gc` allocates at least one block.
const GC_MIN_BUFFER_LEN: usize = 32 * 1024;

/// Copies out the values of `arr` if they are sparse in its buffers, or returns `None`.
fn compact_sparse_values<T: ViewType + ?Sized>(
    arr: &BinaryViewArrayGeneric<T>,
) -> Option<BinaryViewArrayGeneric<T>> {
    if arr.total_buffer_len() < GC_MIN_BUFFER_LEN
        || arr.total_bytes_len() as f64 >= SPARSE_FRACTION * arr.total_buffer_len() as f64
    {
        return None;
    }
    // Null rows' views may hold a value; clear them so they are not copied.
    let views = match arr.validity() {
        Some(validity) => arr
            .views()
            .iter()
            .zip(validity.iter())
            .map(|(v, is_valid)| if is_valid { *v } else { View::default() })
            .collect::<Vec<_>>()
            .into(),
        None => arr.views().clone(),
    };
    // SAFETY: the views are the array's own or empty.
    let arr = unsafe {
        BinaryViewArrayGeneric::<T>::new_unchecked_unknown_md(
            arr.dtype().clone(),
            views,
            arr.data_buffers().clone(),
            arr.validity().cloned(),
            Some(arr.total_buffer_len()),
        )
    };
    Some(arr.gc())
}

/// Column-only post work: column picks, renames and constants.
#[derive(Debug)]
pub struct InlineColumns(Box<[InlineColumn]>);

#[derive(Debug, Clone)]
enum InlineColumn {
    /// The input column at `idx`, renamed to `name` if set.
    Input {
        idx: usize,
        name: Option<PlSmallStr>,
    },
    /// `(column_name, value)`
    Constant(Box<(PlSmallStr, Scalar)>),
}

impl InlineColumns {
    /// `None` if any selector, also one narrowed away, is not column-only.
    fn new(column_selectors: &[OutputSelector], projection: Option<&[usize]>) -> Option<Self> {
        let columns = column_selectors
            .iter()
            .map(|selector| match selector {
                OutputSelector::Select(selector) => InlineColumn::new(selector),
                OutputSelector::Derived(_) => None,
            })
            .collect::<Option<Vec<_>>>()?;

        Some(Self(match projection {
            Some(idxs) => idxs.iter().map(|&i| columns[i].clone()).collect(),
            None => columns.into(),
        }))
    }

    /// Whether the output equals the input.
    fn is_identity(&self, input_width: usize) -> bool {
        self.0.len() == input_width
            && self
                .0
                .iter()
                .enumerate()
                .all(|(i, c)| matches!(c, InlineColumn::Input { idx, name: None } if *idx == i))
    }

    pub fn apply(&self, df: &mut DataFrame) {
        let height = df.height();

        let columns = self
            .0
            .iter()
            .map(|c| match c {
                InlineColumn::Input { idx, name } => {
                    let column = df.columns()[*idx].clone();
                    match name {
                        Some(name) => column.with_name(name.clone()),
                        None => column,
                    }
                },
                InlineColumn::Constant(parts) => {
                    let (name, scalar) = parts.as_ref();
                    Column::new_scalar(name.clone(), scalar.clone(), height)
                },
            })
            .collect();

        // SAFETY: all columns have `height` rows and the output schema's names.
        *df = unsafe { DataFrame::new_unchecked(height, columns) };
    }
}

impl InlineColumn {
    /// `None` if the selector is not column-only.
    fn new(selector: &ColumnSelector) -> Option<Self> {
        Some(match selector {
            ColumnSelector::Position(idx) => Self::Input {
                idx: *idx,
                name: None,
            },
            ColumnSelector::Constant(parts) => Self::Constant(parts.clone()),
            ColumnSelector::Transformed(parts) => match parts.as_ref() {
                (ColumnSelector::Position(idx), ColumnTransform::Rename { name }) => Self::Input {
                    idx: *idx,
                    name: Some(name.clone()),
                },
                _ => return None,
            },
        })
    }
}

/// Removes the deleted rows of a morsel. It runs before the column selectors, so that their casts
/// only see live rows.
#[derive(Debug)]
pub struct EqualityProbeStep {
    pub probe: EqualityProbe,
    /// In the order of `probe.key_names()`.
    key_selectors: Vec<ColumnSelector>,
}

impl EqualityProbeStep {
    fn filter_df(&self, df: &mut DataFrame) -> PolarsResult<()> {
        let key_columns = self
            .key_selectors
            .iter()
            .map(|s| s.select_from_columns(df.columns(), df.height()))
            .collect::<PolarsResult<Vec<_>>>()?;
        match self.probe.keep(&key_columns, df.height())? {
            ProbeKeep::All => {},
            ProbeKeep::None => *df = df.clear(),
            ProbeKeep::Mask(mask) => *df = df.filter_seq(&mask)?,
        }
        Ok(())
    }
}
