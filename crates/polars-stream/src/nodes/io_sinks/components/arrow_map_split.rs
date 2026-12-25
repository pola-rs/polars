use std::sync::Arc;

use polars_core::frame::{ArrowExportPieces, DataFrame};
use polars_core::prelude::ArrowDataType;
use polars_core::series::arrow_export::contains_i32_offsets;

/// How a sink cuts a morsel whose arrow MAP arrays would hold too many entries, so that each
/// piece is written as one record batch or row group under a permit of its own.
#[derive(Clone)]
pub struct ArrowMapSplit {
    /// The arrow dtype each column of the file schema is written as.
    arrow_dtypes: Arc<[ArrowDataType]>,
    max_map_entries: u64,
}

impl ArrowMapSplit {
    /// `None` if no column is written as an arrow MAP or dense Union.
    pub fn new(arrow_dtypes: Option<Arc<[ArrowDataType]>>, max_map_entries: u64) -> Option<Self> {
        let arrow_dtypes = arrow_dtypes.filter(|dtypes| dtypes.iter().any(contains_i32_offsets))?;
        Some(Self {
            arrow_dtypes,
            max_map_entries,
        })
    }

    /// The pieces of `df` to send, each sliced only when it is taken.
    pub fn pieces(split: Option<&Self>, df: DataFrame) -> ArrowExportPieces {
        match split {
            Some(split) => {
                df.split_for_arrow_export(split.arrow_dtypes.iter(), split.max_map_entries)
            },
            None => df.into(),
        }
    }
}
