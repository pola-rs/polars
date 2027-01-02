use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;
use polars_core::prelude::*;
use polars_expr::groups::{Grouper, new_hash_grouper};
use polars_expr::hash_keys::{HashKeys, KeyEncoder};
use polars_utils::IdxSize;

use super::compute_node_prelude::*;

/// Keys are encoded by at most this many rows at a time.
const KEY_SLICE_SIZE: usize = 4096;
/// Keys are collected by at most this many rows at a time.
const MAX_COLLECT_ROWS: usize = 1024;
const MIN_COLLECT_ROWS: usize = 64;
/// With too few keys in this many rows, every row is kept.
const GIVE_UP_AFTER_ROWS: usize = 1 << 18;
/// The number of rows after the collected ones to check how many rows would be dropped.
const MIN_SAMPLE_ROWS: usize = 1024;
/// Every row is kept if the collected keys have more than this fraction of the sampled rows.
const MAX_KEPT_FRACTION: f64 = 0.75;

/// A node which keeps all rows of at least `limit` keys, and may drop the rows of any other key.
pub struct KeyLimitNode {
    key_encoder: KeyEncoder,
    limit: IdxSize,
    random_state: PlRandomState,
    collecting: Mutex<Collecting>,
    /// The keys to keep, or `None` to keep every row. No row is dropped before this is set.
    kept_keys: OnceLock<Option<Box<dyn Grouper>>>,
}

struct Collecting {
    /// The keys of all rows so far.
    grouper: Box<dyn Grouper>,
    num_rows: usize,
    /// The rows with collected keys that came after the first `limit` keys.
    sampled_rows: usize,
}

impl KeyLimitNode {
    pub fn new(key_schema: Arc<Schema>, limit: IdxSize, random_state: PlRandomState) -> Self {
        let key_encoder = KeyEncoder::new(key_schema, true, &[]);
        let grouper = new_hash_grouper(&key_encoder);
        Self {
            key_encoder,
            limit,
            random_state,
            collecting: Mutex::new(Collecting {
                grouper,
                num_rows: 0,
                sampled_rows: 0,
            }),
            kept_keys: OnceLock::new(),
        }
    }

    /// Adds the keys of `rows` to the collected ones, or settles which keys to keep.
    fn collect(&self, keys: &HashKeys, rows: &[IdxSize]) {
        let mut collecting = self.collecting.lock();
        let Collecting {
            grouper,
            num_rows,
            sampled_rows,
        } = &mut *collecting;
        if self.kept_keys.get().is_some() {
            return;
        }

        let chunk_size = (self.limit as usize).clamp(MIN_COLLECT_ROWS, MAX_COLLECT_ROWS);
        for (i, chunk) in rows.chunks(chunk_size).enumerate() {
            if grouper.num_groups() >= self.limit {
                let rest = &rows[i * chunk_size..];
                let num_kept_before = *sampled_rows;
                *sampled_rows += rest.len();
                if *sampled_rows >= MIN_SAMPLE_ROWS {
                    let mut kept = Vec::with_capacity(rest.len());
                    unsafe { grouper.probe_subset(keys, rest, false, &mut kept) };
                    let num_kept = num_kept_before + kept.len();
                    let max_kept = MAX_KEPT_FRACTION * *sampled_rows as f64;
                    let drops_rows = num_kept as f64 <= max_kept;
                    let kept_keys = std::mem::replace(grouper, grouper.new_empty());
                    let _ = self.kept_keys.set(drops_rows.then_some(kept_keys));
                } else {
                    // These rows are kept, so all rows of their keys are.
                    unsafe { grouper.insert_keys_subset(keys, rest, None) };
                }
                return;
            }
            if *num_rows >= GIVE_UP_AFTER_ROWS {
                *grouper = grouper.new_empty();
                let _ = self.kept_keys.set(None);
                return;
            }
            unsafe { grouper.insert_keys_subset(keys, chunk, None) };
            *num_rows += chunk.len();
        }
    }

    fn filter(
        &self,
        df: DataFrame,
        rows: &mut Vec<IdxSize>,
        kept_rows: &mut Vec<IdxSize>,
    ) -> PolarsResult<DataFrame> {
        if matches!(self.kept_keys.get(), Some(None)) {
            return Ok(df);
        }

        let key_df = df.select(self.key_encoder.schema().iter_names())?;
        rows.extend(rows.len() as IdxSize..KEY_SLICE_SIZE as IdxSize);
        kept_rows.clear();
        for offset in (0..df.height()).step_by(KEY_SLICE_SIZE) {
            let key_slice = key_df.slice((offset, KEY_SLICE_SIZE));
            let keys = self
                .key_encoder
                .hash_keys(&key_slice, self.random_state.clone(), true);
            let rows = &rows[..key_slice.height()];
            if self.kept_keys.get().is_none() {
                self.collect(&keys, rows);
            }

            let offset = offset as IdxSize;
            match self.kept_keys.get() {
                Some(Some(kept_keys)) => {
                    let start = kept_rows.len();
                    unsafe { kept_keys.probe_subset(&keys, rows, false, kept_rows) };
                    kept_rows[start..].iter_mut().for_each(|row| *row += offset);
                },
                Some(None) => return Ok(df),
                None => kept_rows.extend(rows.iter().map(|row| row + offset)),
            }
        }

        if kept_rows.len() == df.height() {
            return Ok(df);
        }
        Ok(unsafe { df.take_slice_unchecked_impl(kept_rows, false) })
    }
}

impl ComputeNode for KeyLimitNode {
    fn name(&self) -> &str {
        "key-limit"
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        _state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(recv.len() == 1 && send.len() == 1);
        recv.swap_with_slice(send);
        if recv[0] == PortState::Done || send[0] == PortState::Done {
            self.kept_keys = OnceLock::new();
            let grouper = &mut self.collecting.get_mut().grouper;
            *grouper = grouper.new_empty();
        }
        Ok(())
    }

    fn spawn<'env, 's>(
        &'env mut self,
        scope: &'s TaskScope<'s, 'env>,
        recv_ports: &mut [Option<RecvPort<'_>>],
        send_ports: &mut [Option<SendPort<'_>>],
        _state: &'s StreamingExecutionState,
        join_handles: &mut Vec<JoinHandle<PolarsResult<()>>>,
    ) {
        assert!(recv_ports.len() == 1 && send_ports.len() == 1);
        let receivers = recv_ports[0].take().unwrap().parallel();
        let senders = send_ports[0].take().unwrap().parallel();

        let slf = &*self;
        for (mut recv, mut send) in receivers.into_iter().zip(senders) {
            join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                let mut rows = Vec::new();
                let mut kept_rows = Vec::new();
                while let Ok(morsel) = recv.recv().await {
                    let morsel = morsel
                        .try_map(|df| slf.filter(df, &mut rows, &mut kept_rows))
                        .await?;
                    if morsel.height() > 0 && send.send(morsel).await.is_err() {
                        break;
                    }
                }
                Ok(())
            }));
        }
    }
}
