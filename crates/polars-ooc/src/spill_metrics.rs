use std::sync::{Arc, Mutex};

use polars_utils::pl_str::PlSmallStr;
use polars_utils::relaxed_cell::RelaxedCell;

/// Collects the spill counters of all spill contexts created with it, one
/// entry per context name.
#[derive(Default)]
pub struct SpillMetricAggregator {
    contexts: Mutex<Vec<(PlSmallStr, Arc<SpillMetrics>)>>,
}

impl SpillMetricAggregator {
    pub(crate) fn context_metrics(&self, name: &PlSmallStr) -> Arc<SpillMetrics> {
        let mut contexts = self.contexts.lock().unwrap();
        if let Some((_, metrics)) = contexts.iter().find(|(n, _)| n == name) {
            return metrics.clone();
        }
        let metrics = Arc::<SpillMetrics>::default();
        contexts.push((name.clone(), metrics.clone()));
        metrics
    }

    pub fn snapshot(&self) -> Vec<SpillMetricsSnapshot> {
        let contexts = self.contexts.lock().unwrap();
        contexts
            .iter()
            .map(|(name, m)| SpillMetricsSnapshot {
                name: name.clone(),
                bytes_spilled: m.bytes_spilled.load(),
                bytes_unspilled: m.bytes_unspilled.load(),
                spill_time_ns: m.spill_time_ns.load(),
                unspill_time_ns: m.unspill_time_ns.load(),
            })
            .collect()
    }
}

#[derive(Default)]
pub(crate) struct SpillMetrics {
    pub bytes_spilled: RelaxedCell<u64>,
    pub bytes_unspilled: RelaxedCell<u64>,
    pub spill_time_ns: RelaxedCell<u64>,
    pub unspill_time_ns: RelaxedCell<u64>,
}

#[derive(Debug, Clone, Default)]
pub struct SpillMetricsSnapshot {
    pub name: PlSmallStr,
    /// The in-memory size of the spilled values.
    pub bytes_spilled: u64,
    /// The in-memory size of the values loaded back.
    pub bytes_unspilled: u64,
    pub spill_time_ns: u64,
    pub unspill_time_ns: u64,
}
