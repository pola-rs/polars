use std::sync::Arc;

use polars_arrow::array::builder::ShareStrategy;
use polars_arrow::bitmap::MutableBitmap;
use polars_core::frame::builder::DataFrameBuilder;
use polars_core::prelude::*;
use polars_core::runtime::RAYON;
use polars_core::utils::accumulate_dataframes_vertical_unchecked;
use polars_expr::groups::{Grouper, new_hash_grouper};
use polars_expr::hash_keys::KeyEncoder;
use polars_utils::IdxSize;
use rayon::prelude::*;

use super::compute_node_prelude::*;
use super::in_memory_source::InMemorySourceNode;
use crate::morsel::get_ideal_morsel_size;

/// The number of superseded rows below which compacting is not worthwhile, in ideal morsels.
const MIN_COMPACT_MORSELS: usize = 64;

/// A node which keeps the last row of each key, in the order of those rows.
pub enum UniqueLastNode {
    Sink(Box<UniqueLastSink>),
    Source(InMemorySourceNode),
    Done,
}

pub struct UniqueLastSink {
    schema: Arc<Schema>,
    key_encoder: KeyEncoder,
    grouper: Box<dyn Grouper>,
    random_state: PlRandomState,
    subset: Vec<IdxSize>,
    /// The buffered rows in the order they arrived.
    frames: Vec<DataFrame>,
    /// The group of each buffered row.
    row_groups: Vec<IdxSize>,
    min_compact_rows: usize,
}

impl UniqueLastNode {
    pub fn new(schema: Arc<Schema>, keys: &[PlSmallStr]) -> PolarsResult<Self> {
        let key_encoder = KeyEncoder::new(Arc::new(schema.try_project(keys)?), true, &[]);
        let grouper = new_hash_grouper(&key_encoder);
        Ok(Self::Sink(Box::new(UniqueLastSink {
            schema,
            key_encoder,
            grouper,
            random_state: PlRandomState::default(),
            subset: Vec::new(),
            frames: Vec::new(),
            row_groups: Vec::new(),
            min_compact_rows: MIN_COMPACT_MORSELS * get_ideal_morsel_size(),
        })))
    }
}

impl UniqueLastSink {
    fn push(&mut self, mut df: DataFrame) {
        if df.height() == 0 {
            return;
        }

        let key_df = df.select(self.key_encoder.schema().iter_names()).unwrap();
        let hash_keys = self
            .key_encoder
            .hash_keys(&key_df, self.random_state.clone(), true);
        self.subset
            .extend(self.subset.len() as IdxSize..df.height() as IdxSize);
        // SAFETY: the subset is in bounds of the keys.
        unsafe {
            self.grouper.insert_keys_subset(
                &hash_keys,
                &self.subset[..df.height()],
                Some(&mut self.row_groups),
            );
        }
        // Compacting gathers from frames of single chunks.
        self.frames.extend(df.split_chunks());

        let live = self.grouper.num_groups() as usize;
        let superseded = self.row_groups.len() - live;
        // Copying the live rows is amortized by the superseded rows it frees.
        if superseded >= live.max(self.min_compact_rows) {
            self.compact();
        }
    }

    /// Drops the buffered rows that are not the last of their group.
    fn compact(&mut self) {
        let num_groups = self.grouper.num_groups() as usize;
        let mut seen = MutableBitmap::from_len_zeroed(num_groups);
        let mut end = self.row_groups.len();
        // Going backwards, the first row seen of a group is its last.
        let mut idxs_per_frame = self
            .frames
            .iter()
            .rev()
            .map(|frame| {
                let start = end - frame.height();
                let mut idxs = Vec::new();
                for row in (start..end).rev() {
                    let group = self.row_groups[row] as usize;
                    // SAFETY: groups are below `num_groups`.
                    unsafe {
                        if !seen.get_unchecked(group) {
                            seen.set_unchecked(group, true);
                            idxs.push((row - start) as IdxSize);
                        }
                    }
                }
                idxs.reverse();
                end = start;
                idxs
            })
            .collect::<Vec<_>>();
        idxs_per_frame.reverse();

        let mut row_groups = Vec::with_capacity(num_groups);
        let mut offset = 0;
        for (frame, idxs) in self.frames.iter().zip(&idxs_per_frame) {
            row_groups.extend(
                idxs.iter()
                    .map(|idx| self.row_groups[offset + *idx as usize]),
            );
            offset += frame.height();
        }
        self.row_groups = row_groups;

        let columns = RAYON.install(|| {
            (0..self.schema.len())
                .into_par_iter()
                .map(|i| {
                    let mut builder = DataFrameBuilder::new(Arc::new(
                        self.schema.try_project_indices(&[i]).unwrap(),
                    ));
                    builder.reserve(num_groups);
                    for (frame, idxs) in self.frames.iter().zip(&idxs_per_frame) {
                        let column = frame.columns()[i].clone();
                        // SAFETY: the column has the height of the frame and the indices are
                        // below that height.
                        unsafe {
                            let frame = DataFrame::new_unchecked(frame.height(), vec![column]);
                            builder.gather_extend(&frame, idxs, ShareStrategy::Never);
                        }
                    }
                    builder.freeze().into_columns().pop().unwrap()
                })
                .collect::<Vec<_>>()
        });
        // SAFETY: each group has one last row, so every column has `num_groups` rows.
        self.frames = vec![unsafe { DataFrame::new_unchecked(num_groups, columns) }];
    }

    fn finish(&mut self) -> DataFrame {
        if self.row_groups.len() > self.grouper.num_groups() as usize {
            self.compact();
        }
        if self.frames.is_empty() {
            DataFrame::empty_with_schema(&self.schema)
        } else {
            accumulate_dataframes_vertical_unchecked(std::mem::take(&mut self.frames))
        }
    }
}

impl ComputeNode for UniqueLastNode {
    fn name(&self) -> &str {
        "unique-last"
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(recv.len() == 1 && send.len() == 1);

        if send[0] == PortState::Done {
            *self = Self::Done;
        }

        if let Self::Sink(sink) = self
            && recv[0] == PortState::Done
        {
            let df = sink.finish();
            *self = Self::Source(InMemorySourceNode::new(Arc::new(df), MorselSeq::default()));
        }

        match self {
            Self::Sink(_) => {
                recv[0] = PortState::Ready;
                send[0] = PortState::Blocked;
            },
            Self::Source(source) => {
                recv[0] = PortState::Done;
                source.update_state(&mut [], send, state)?;
            },
            Self::Done => {
                recv[0] = PortState::Done;
                send[0] = PortState::Done;
            },
        }
        Ok(())
    }

    fn memory_usage(&self) -> NodeMemoryUsage {
        match self {
            Self::Sink(_) => NodeMemoryUsage::Accumulating,
            Self::Source(source) => source.memory_usage(),
            Self::Done => NodeMemoryUsage::Bounded,
        }
    }

    fn spawn<'env, 's>(
        &'env mut self,
        scope: &'s TaskScope<'s, 'env>,
        recv_ports: &mut [Option<RecvPort<'_>>],
        send_ports: &mut [Option<SendPort<'_>>],
        state: &'s StreamingExecutionState,
        join_handles: &mut Vec<JoinHandle<PolarsResult<()>>>,
    ) {
        match self {
            Self::Sink(sink) => {
                assert!(send_ports[0].is_none());
                let mut recv = recv_ports[0].take().unwrap().serial();
                join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                    while let Ok(morsel) = recv.recv().await {
                        sink.push(morsel.into_df().await);
                    }
                    Ok(())
                }));
            },
            Self::Source(source) => source.spawn(scope, &mut [], send_ports, state, join_handles),
            Self::Done => unreachable!(),
        }
    }
}
