use polars_core::prelude::*;

use super::column_selector::ColumnSelector;

/// Source of the physical position, the engine's term for the file row position.
#[derive(Debug, Clone)]
pub enum PhysicalPosition {
    /// The reader emits it as its row index.
    Reader(PlSmallStr),
    /// The post stage attaches it before deletes remove rows.
    Post(PlSmallStr),
}

impl PhysicalPosition {
    pub fn name(&self) -> &PlSmallStr {
        match self {
            Self::Reader(name) | Self::Post(name) => name,
        }
    }

    pub fn is_post(&self) -> bool {
        matches!(self, Self::Post(_))
    }
}

/// An output column computed after deletes from the position and the file's column.
#[derive(Debug, Clone)]
pub struct DerivedColumn {
    pub name: PlSmallStr,
    pub kind: DerivedKind,
}

#[derive(Debug, Clone)]
pub enum DerivedKind {
    /// The position itself.
    Position,
    /// The file's id, the same for every row.
    FileId(u32),
    /// Iceberg `_row_id`: the stored value, else the first row ID plus the position. All null
    /// without a first row ID. `reads_stored`: the file has a first row ID and holds the column.
    RowId {
        first_row_id: Option<i64>,
        reads_stored: bool,
    },
    /// Iceberg `_last_updated_sequence_number`: the stored value, else the inherited data
    /// sequence number. All null if `inherited` is `None`. `reads_stored` as for `RowId`.
    LastUpdatedSequenceNumber {
        inherited: Option<i64>,
        reads_stored: bool,
    },
}

impl DerivedKind {
    pub fn needs_position(&self) -> bool {
        match self {
            Self::Position => true,
            Self::FileId(_) | Self::LastUpdatedSequenceNumber { .. } => false,
            Self::RowId { first_row_id, .. } => first_row_id.is_some(),
        }
    }

    /// Whether it reads the file's column of the same name.
    pub fn reads_stored(&self) -> bool {
        match self {
            Self::Position | Self::FileId(_) => false,
            Self::RowId { reads_stored, .. }
            | Self::LastUpdatedSequenceNumber { reads_stored, .. } => *reads_stored,
        }
    }
}

/// Checks that the row IDs of a file with `n_rows` rows from `first_row_id` fit Int64.
pub fn validate_row_ids(first_row_id: i64, n_rows: IdxSize) -> PolarsResult<()> {
    let Some(last) = n_rows.checked_sub(1) else {
        return Ok(());
    };
    // IdxSize is u64 with bigidx.
    #[allow(clippy::useless_conversion)]
    let last = u64::from(last);
    polars_ensure!(
        i64::try_from(last).ok().and_then(|pos| first_row_id.checked_add(pos)).is_some(),
        ComputeError: "inherited row ID exceeds Int64"
    );
    Ok(())
}

impl DerivedColumn {
    /// Binds the column to the inputs of one file.
    pub fn bind(
        &self,
        stored: Option<ColumnSelector>,
        position_index: Option<usize>,
    ) -> PolarsResult<OutputSelector> {
        polars_ensure!(
            position_index.is_some() || !self.kind.needs_position(),
            ComputeError: "derived column '{}' has no position", self.name
        );
        polars_ensure!(
            stored.is_some() || !self.kind.reads_stored(),
            ComputeError: "derived column '{}' has no stored column", self.name
        );
        Ok(OutputSelector::Derived(Box::new(BoundDerived {
            name: self.name.clone(),
            kind: self.kind.clone(),
            stored,
            position_index,
        })))
    }
}

/// A file's derived output columns and the position they read.
#[derive(Debug, Clone)]
pub struct DerivedColumns {
    /// `None` when no column needs the position.
    pub position: Option<PhysicalPosition>,
    pub columns: Vec<DerivedColumn>,
}

/// Selects one output column of a morsel.
#[derive(Debug, Clone)]
pub enum OutputSelector {
    Select(ColumnSelector),
    Derived(Box<BoundDerived>),
}

#[derive(Debug, Clone)]
pub struct BoundDerived {
    name: PlSmallStr,
    kind: DerivedKind,
    stored: Option<ColumnSelector>,
    position_index: Option<usize>,
}

impl OutputSelector {
    pub fn select_from_columns(
        &self,
        columns: &[Column],
        output_height: usize,
    ) -> PolarsResult<Column> {
        match self {
            Self::Select(selector) => selector.select_from_columns(columns, output_height),
            Self::Derived(derived) => {
                let BoundDerived {
                    name,
                    kind,
                    stored,
                    position_index,
                } = derived.as_ref();
                let stored = stored
                    .as_ref()
                    .map(|s| s.select_from_columns(columns, output_height))
                    .transpose()?;
                let position = position_index.map(|i| &columns[i]);
                match kind {
                    DerivedKind::Position => Ok(position.unwrap().clone().with_name(name.clone())),
                    DerivedKind::FileId(id) => Ok(Column::new_scalar(
                        name.clone(),
                        Scalar::from(*id),
                        output_height,
                    )),
                    DerivedKind::RowId {
                        first_row_id: None, ..
                    }
                    | DerivedKind::LastUpdatedSequenceNumber {
                        inherited: None, ..
                    } => Ok(Column::full_null(
                        name.clone(),
                        output_height,
                        &DataType::Int64,
                    )),
                    DerivedKind::RowId {
                        first_row_id: Some(first),
                        ..
                    } => stored_or(stored, || {
                        let positions = position.unwrap().idx()?;
                        Ok(Int64Chunked::from_iter_values(
                            name.clone(),
                            positions.into_no_null_iter().map(|p| first + p as i64),
                        )
                        .into_column())
                    }),
                    DerivedKind::LastUpdatedSequenceNumber {
                        inherited: Some(sequence),
                        ..
                    } => stored_or(stored, || {
                        Ok(Column::new_scalar(
                            name.clone(),
                            Scalar::from(*sequence),
                            output_height,
                        ))
                    }),
                }
            },
        }
    }
}

/// `stored` where it is not null, else `default`.
fn stored_or(
    stored: Option<Column>,
    default: impl FnOnce() -> PolarsResult<Column>,
) -> PolarsResult<Column> {
    let Some(stored) = stored else {
        return default();
    };
    match stored.null_count() {
        0 => Ok(stored),
        n if n == stored.len() => default(),
        _ => stored.zip_with_same_type(&stored.is_not_null(), &default()?),
    }
}

/// A column name that none of `taken` holds, for the position while the scan carries it.
pub fn hidden_position_name(mut taken: impl FnMut(&str) -> bool) -> PlSmallStr {
    let mut name = "__POLARS_PHYSICAL_POSITION".to_string();
    while taken(&name) {
        name.push('_');
    }
    PlSmallStr::from_string(name)
}
