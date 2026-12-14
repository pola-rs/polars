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
}

impl DerivedKind {
    pub fn needs_position(&self) -> bool {
        match self {
            Self::Position => true,
            Self::FileId(_) => false,
        }
    }

    /// Whether it reads the file's column of the same name.
    pub fn reads_stored(&self) -> bool {
        match self {
            Self::Position | Self::FileId(_) => false,
        }
    }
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
                let _stored = stored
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
                }
            },
        }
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
