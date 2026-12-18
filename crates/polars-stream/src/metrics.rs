use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

use polars_async::executor::{TaskMetricAggregator, TaskMetricsSnapshot, clock_ns};
pub use polars_descriptions::MetricUnit;
use polars_io::metrics::QueryIOTimers;
pub use polars_io::metrics::{IOMetrics, OptIOMetrics};
use polars_ooc::{SpillMetricAggregator, SpillMetricsSnapshot};
use polars_utils::pl_str::PlSmallStr;
use polars_utils::relaxed_cell::RelaxedCell;
use slotmap::{SecondaryMap, SlotMap};

use crate::LogicalPipe;
use crate::graph::{GraphNodeKey, LogicalPipeKey};
use crate::pipe::PipeMetrics;

#[derive(Default, Clone)]
pub struct NodeMetrics {
    pub total_polls: u64,
    pub total_stolen_polls: u64,
    pub total_poll_time_ns: u64,
    pub max_poll_time_ns: u64,

    pub total_state_updates: u64,
    pub total_state_update_time_ns: u64,
    pub max_state_update_time_ns: u64,

    pub morsels_sent: u64,
    pub rows_sent: u64,
    pub largest_morsel_sent: u64,
    pub morsels_received: u64,
    pub rows_received: u64,
    pub largest_morsel_received: u64,

    pub io_total_active_ns: u64,
    pub io_total_bytes_requested: u64,
    pub io_total_bytes_received: u64,
    pub io_total_bytes_sent: u64,

    pub state_update_in_progress: bool,
    pub num_running_tasks: u32,
    pub done: bool,

    pub custom: Vec<CustomMetric>,

    /// One entry per spill context name.
    pub spill: Vec<SpillMetricsSnapshot>,

    /// The first poll start and the last poll end of the node's tasks, on the [`clock_ns`] clock.
    pub poll_span_ns: Option<(u64, u64)>,
}

impl NodeMetrics {
    fn set_task_metrics(&mut self, task_metrics: &TaskMetricsSnapshot) {
        self.total_polls = task_metrics.total_polls;
        self.total_stolen_polls = task_metrics.total_stolen_polls;
        self.total_poll_time_ns = task_metrics.total_poll_time_ns;
        self.max_poll_time_ns = task_metrics.max_poll_time_ns;
        self.num_running_tasks = task_metrics.num_running_tasks;
        self.poll_span_ns = task_metrics.poll_span_ns;
    }

    fn add_io(&mut self, io_metrics: &IOMetrics) {
        self.io_total_active_ns += io_metrics.io_timer.total_time_live_ns();
        self.io_total_bytes_requested += io_metrics.bytes_requested.load();
        self.io_total_bytes_received += io_metrics.bytes_received.load();
        self.io_total_bytes_sent += io_metrics.bytes_sent.load();
    }

    fn reset_io_metrics(&mut self) {
        self.io_total_active_ns = 0;
        self.io_total_bytes_requested = 0;
        self.io_total_bytes_received = 0;
        self.io_total_bytes_sent = 0;
    }

    fn start_state_update(&mut self) {
        self.state_update_in_progress = true;
    }

    fn stop_state_update(&mut self, time: Duration, is_done: bool) {
        let time_ns = time.as_nanos() as u64;
        self.total_state_updates += 1;
        self.total_state_update_time_ns += time_ns;
        self.max_state_update_time_ns = self.max_state_update_time_ns.max(time_ns);
        self.state_update_in_progress = false;
        self.done = is_done;
    }

    fn add_send_metrics(&mut self, pipe_metrics: &PipeMetrics) {
        self.morsels_sent += pipe_metrics.morsels_sent.load();
        self.rows_sent += pipe_metrics.rows_sent.load();
        self.largest_morsel_sent = self
            .largest_morsel_sent
            .max(pipe_metrics.largest_morsel_sent.load());
    }

    fn add_recv_metrics(&mut self, pipe_metrics: &PipeMetrics) {
        self.morsels_received += pipe_metrics.morsels_received.load();
        self.rows_received += pipe_metrics.rows_received.load();
        self.largest_morsel_received = self
            .largest_morsel_received
            .max(pipe_metrics.largest_morsel_received.load());
    }
}

#[derive(Default, Clone)]
pub struct QueryMetrics {
    pub io_total_active_ns: u64,
    pub io_rx_active_ns: u64,
    pub io_tx_active_ns: u64,
    pub num_threads: u64,
    /// When the graph started running, on the [`clock_ns`] clock.
    pub start_ns: Option<u64>,
    /// Time from the start until the graph finished, or until the last flush if it still runs.
    pub wall_time_ns: u64,
}

#[derive(Default, Clone)]
pub struct GraphMetrics {
    node_metrics: SecondaryMap<GraphNodeKey, NodeMetrics>,
    query_metrics: QueryMetrics,
    query_io_timers: QueryIOTimers,
    in_progress_io_metrics: SecondaryMap<GraphNodeKey, Arc<IOMetrics>>,
    in_progress_custom_metrics: SecondaryMap<GraphNodeKey, Arc<CustomMetrics>>,
    task_metrics: SecondaryMap<GraphNodeKey, Arc<TaskMetricAggregator>>,
    spill_metrics: SecondaryMap<GraphNodeKey, Arc<SpillMetricAggregator>>,
    in_progress_pipe_metrics: SecondaryMap<LogicalPipeKey, Vec<Arc<PipeMetrics>>>,
    end_ns: Option<u64>,
    task_metrics_frozen: bool,
}

impl GraphMetrics {
    pub fn new(num_threads: usize) -> Self {
        Self {
            query_metrics: QueryMetrics {
                num_threads: num_threads as u64,
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// The aggregator for the metrics of all tasks spawned by this node.
    pub fn node_task_metrics(&mut self, key: GraphNodeKey) -> Arc<TaskMetricAggregator> {
        self.task_metrics.entry(key).unwrap().or_default().clone()
    }

    /// The aggregator for the metrics of all spill contexts of this node.
    pub fn node_spill_metrics(&mut self, key: GraphNodeKey) -> Arc<SpillMetricAggregator> {
        self.spill_metrics.entry(key).unwrap().or_default().clone()
    }

    pub fn add_pipe(&mut self, key: LogicalPipeKey, pipe_metrics: Arc<PipeMetrics>) {
        self.in_progress_pipe_metrics
            .entry(key)
            .unwrap()
            .or_default()
            .push(pipe_metrics);
    }

    pub fn start_execution(&mut self) {
        self.query_metrics.start_ns = Some(clock_ns(Instant::now()));
        self.end_ns = None;
        self.task_metrics_frozen = false;
    }

    /// Stops the wall time and the task metrics: tasks that outlive the execution don't count.
    pub fn end_execution(&mut self) {
        if self.end_ns.is_none() {
            self.freeze_task_metrics();
            self.end_ns = Some(clock_ns(Instant::now()));
        }
    }

    /// A copy as of now: its task metrics and wall time don't change anymore. Flush it to read them.
    pub fn snapshot(&self) -> Self {
        let mut snapshot = self.clone();
        if snapshot.query_metrics.start_ns.is_some() {
            snapshot.end_execution();
        } else {
            snapshot.freeze_task_metrics();
        }
        snapshot
    }

    fn freeze_task_metrics(&mut self) {
        self.flush_task_metrics();
        self.task_metrics_frozen = true;
    }

    fn flush_task_metrics(&mut self) {
        if self.task_metrics_frozen {
            return;
        }
        for (key, task_metrics) in self.task_metrics.iter() {
            let this_node_metrics = self.node_metrics.entry(key).unwrap().or_default();
            this_node_metrics.set_task_metrics(&task_metrics.snapshot());
        }
    }

    pub fn start_state_update(&mut self, key: GraphNodeKey) {
        self.node_metrics
            .entry(key)
            .unwrap()
            .or_default()
            .start_state_update();
    }

    pub fn stop_state_update(&mut self, key: GraphNodeKey, time: Duration, is_done: bool) {
        self.node_metrics[key].stop_state_update(time, is_done);
    }

    pub fn flush(&mut self, pipes: &SlotMap<LogicalPipeKey, LogicalPipe>) {
        self.flush_task_metrics();

        for (key, spill_metrics) in self.spill_metrics.iter() {
            let this_node_metrics = self.node_metrics.entry(key).unwrap().or_default();
            this_node_metrics.spill = spill_metrics.snapshot();
        }

        for (key, io_metrics) in self.in_progress_io_metrics.iter_mut() {
            let this_node_metrics = self.node_metrics.entry(key).unwrap().or_default();
            this_node_metrics.reset_io_metrics();
            this_node_metrics.add_io(io_metrics);
        }

        if let Some(start_ns) = self.query_metrics.start_ns {
            let end_ns = self.end_ns.unwrap_or_else(|| clock_ns(Instant::now()));
            self.query_metrics.wall_time_ns = end_ns.saturating_sub(start_ns);
        }

        self.query_metrics.io_rx_active_ns = self.query_io_timers.rx.total_time_live_ns();
        self.query_metrics.io_tx_active_ns = self.query_io_timers.tx.total_time_live_ns();
        self.query_metrics.io_total_active_ns = self.query_io_timers.total.total_time_live_ns();

        for (key, custom_metrics) in self.in_progress_custom_metrics.iter() {
            let this_node_metrics = self.node_metrics.entry(key).unwrap().or_default();
            this_node_metrics.custom = custom_metrics.snapshot_and_compact();
        }

        for (key, in_progress_pipe_metrics) in self.in_progress_pipe_metrics.iter_mut() {
            for pipe_metrics in in_progress_pipe_metrics.drain(..) {
                let pipe = &pipes[key];
                self.node_metrics
                    .entry(pipe.receiver)
                    .unwrap()
                    .or_default()
                    .add_recv_metrics(&pipe_metrics);
                self.node_metrics
                    .entry(pipe.sender)
                    .unwrap()
                    .or_default()
                    .add_send_metrics(&pipe_metrics);
            }
        }
    }

    pub fn get(&self, key: GraphNodeKey) -> Option<&NodeMetrics> {
        self.node_metrics.get(key)
    }

    pub fn query(&self) -> &QueryMetrics {
        &self.query_metrics
    }

    pub fn iter(&self) -> slotmap::secondary::Iter<'_, GraphNodeKey, NodeMetrics> {
        self.node_metrics.iter()
    }
}

#[derive(Clone)]
pub struct NodeMetricsRegistry {
    pub graph_key: GraphNodeKey,
    pub graph_metrics: Option<Arc<parking_lot::Mutex<GraphMetrics>>>,
}

impl NodeMetricsRegistry {
    pub fn is_some(&self) -> bool {
        self.graph_metrics.is_some()
    }

    /// The aggregator for the metrics of tasks spawned by this node, if tracked.
    pub fn task_metrics(&self) -> Option<Arc<TaskMetricAggregator>> {
        self.graph_metrics
            .as_ref()
            .map(|m| m.lock().node_task_metrics(self.graph_key))
    }

    /// Creates a spill context with `new` that reports to this node's metrics, if tracked.
    pub fn spill_context<C>(
        &self,
        name: PlSmallStr,
        new: impl FnOnce(
            PlSmallStr,
            Option<Arc<TaskMetricAggregator>>,
            Option<&SpillMetricAggregator>,
        ) -> C,
    ) -> C {
        let Some(graph_metrics) = &self.graph_metrics else {
            return new(name, None, None);
        };
        let (task_metrics, spill_metrics) = {
            let mut graph_metrics = graph_metrics.lock();
            (
                graph_metrics.node_task_metrics(self.graph_key),
                graph_metrics.node_spill_metrics(self.graph_key),
            )
        };
        new(name, Some(task_metrics), Some(&spill_metrics))
    }

    /// Creates and registers this node's [`IOMetrics`], or returns `None` if metrics are not
    /// tracked.
    ///
    /// # Panics
    /// If this node already created its [`IOMetrics`].
    pub fn new_io_metrics(&self) -> Option<Arc<IOMetrics>> {
        let mut guard = self.graph_metrics.as_ref()?.lock();

        let io_metrics = Arc::new(IOMetrics {
            query_io_timers: Some(guard.query_io_timers.clone()),
            ..Default::default()
        });

        let prev = guard
            .in_progress_io_metrics
            .insert(self.graph_key, io_metrics.clone());
        assert!(prev.is_none(), "node created its IOMetrics twice");

        Some(io_metrics)
    }

    /// Registers a metric of the given [`MetricKind`].
    ///
    /// # Panics
    /// If `key` was already registered with a different unit or aggregation.
    pub fn register_custom_metric<K: MetricKind>(
        &self,
        key: &'static str,
        unit: MetricUnit,
    ) -> Metric<K> {
        let Some(registry) = &self.graph_metrics else {
            return Metric::default();
        };

        let metrics = registry
            .lock()
            .in_progress_custom_metrics
            .entry(self.graph_key)
            .unwrap()
            .or_default()
            .clone();

        let metric_idx = metrics.register(Spec::new(PlSmallStr::from_static(key), unit, K::AGG));

        Metric::new(MetricRef {
            metrics: Some(metrics),
            metric_idx,
        })
    }

    /// Registers a UpDownCounter that combines by summing
    pub fn new_counter(&self, key: &'static str, unit: MetricUnit) -> Metric<kind::Sum> {
        self.register_custom_metric(key, unit)
    }

    /// Registers a counter that combines by taking the highest share
    pub fn new_max(&self, key: &'static str, unit: MetricUnit) -> Metric<kind::Max> {
        self.register_custom_metric(key, unit)
    }

    /// Registers a gauge that combines values by taking the latest reading
    pub fn new_gauge(&self, key: &'static str, unit: MetricUnit) -> Metric<kind::Gauge> {
        self.register_custom_metric(key, unit)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AggMode {
    Sum,
    Max,
    Latest,
}

impl AggMode {
    #[inline]
    pub const fn identity(self) -> i64 {
        match self {
            Self::Sum => 0,
            Self::Max => i64::MIN,
            Self::Latest => 0,
        }
    }

    #[inline]
    fn fold(self, compacted: Compacted, cell: &Cell) -> Compacted {
        let (value, timestamp) = (cell.value.load(), cell.timestamp.load());

        match self {
            Self::Sum => Compacted {
                value: compacted.value.wrapping_add(value),
                timestamp: compacted.timestamp.max(timestamp),
            },
            Self::Max => Compacted {
                value: compacted.value.max(value),
                timestamp: compacted.timestamp.max(timestamp),
            },
            Self::Latest => {
                if compacted.timestamp > timestamp {
                    compacted
                } else {
                    Compacted { value, timestamp }
                }
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Spec {
    key: PlSmallStr,
    unit: MetricUnit,
    agg: AggMode,
}

impl Spec {
    const fn new(key: PlSmallStr, unit: MetricUnit, agg: AggMode) -> Self {
        Self { key, unit, agg }
    }
}

#[derive(Debug, Clone)]
pub struct CustomMetric {
    pub key: PlSmallStr,
    pub unit: MetricUnit,
    pub agg: AggMode,
    /// `None` when the counter never received a reading
    pub value: Option<i64>,
}

static EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);

#[repr(align(64))]
struct Cell {
    value: RelaxedCell<i64>,
    /// `0` until the first write.
    timestamp: RelaxedCell<u64>,
}

impl Cell {
    pub fn new(value: i64) -> Self {
        Self {
            value: RelaxedCell::from(value),
            timestamp: RelaxedCell::from(0),
        }
    }

    /// Nanoseconds since [`EPOCH`], offset by 1 so that `0` means never written.
    #[inline]
    fn stamp_now(&self) {
        self.timestamp.store(EPOCH.elapsed().as_nanos() as u64 + 1);
    }
}

#[derive(Clone, Copy)]
struct Compacted {
    value: i64,
    timestamp: u64,
}

impl Compacted {
    pub fn new(value: i64) -> Self {
        Self {
            value,
            timestamp: 0,
        }
    }

    pub fn value(&self) -> Option<i64> {
        (self.timestamp != 0).then_some(self.value)
    }
}

struct MetricState {
    spec: Spec,
    compacted: Compacted,
    live: Vec<Arc<Cell>>,
}

#[derive(Default)]
pub(crate) struct CustomMetrics {
    state: parking_lot::Mutex<Vec<MetricState>>,
}

impl CustomMetrics {
    /// Registers a metric, returning its index.
    ///
    /// # Panics
    /// If the same key is registered with a different unit or aggregation method.
    fn register(&self, spec: Spec) -> usize {
        let mut state = self.state.lock();

        if let Some(metric_idx) = state.iter().position(|m| m.spec.key == spec.key) {
            assert_eq!(
                state[metric_idx].spec, spec,
                "metric `{}` was already registered differently",
                spec.key,
            );
            return metric_idx;
        }

        state.push(MetricState {
            compacted: Compacted::new(spec.agg.identity()),
            spec,
            live: Vec::new(),
        });

        state.len() - 1
    }

    /// Takes a cell of this metric for one task.
    fn new_cell(&self, metric_idx: usize) -> Arc<Cell> {
        let mut state = self.state.lock();
        let state = &mut state[metric_idx];

        let cell = Arc::new(Cell::new(state.spec.agg.identity()));
        state.live.push(cell.clone());

        cell
    }

    /// Reads every metric in registration order, and compacts the cells
    /// whose task has dropped.
    pub fn snapshot_and_compact(&self) -> Vec<CustomMetric> {
        let mut state = self.state.lock();

        state
            .iter_mut()
            .map(
                |MetricState {
                     spec,
                     compacted,
                     live,
                 }| {
                    live.retain_mut(|cell| {
                        if Arc::get_mut(cell).is_none() {
                            return true;
                        }

                        *compacted = spec.agg.fold(*compacted, cell);
                        false
                    });

                    let folded = live
                        .iter()
                        .fold(*compacted, |acc, cell| spec.agg.fold(acc, cell));

                    CustomMetric {
                        key: spec.key.clone(),
                        unit: spec.unit,
                        agg: spec.agg,
                        value: folded.value(),
                    }
                },
            )
            .collect()
    }
}

#[derive(Default, Clone)]
struct MetricRef {
    metrics: Option<Arc<CustomMetrics>>,
    metric_idx: usize,
}

impl MetricRef {
    fn take_cell(&self) -> Option<Arc<Cell>> {
        self.metrics
            .as_ref()
            .map(|metrics| metrics.new_cell(self.metric_idx))
    }
}

pub trait MetricKind: Default + Clone {
    const AGG: AggMode;
}

pub mod kind {
    use super::{AggMode, MetricKind};

    /// Combines by summing
    #[derive(Default, Clone, Copy)]
    pub struct Sum;

    /// Combines by taking the highest value
    #[derive(Default, Clone, Copy)]
    pub struct Max;

    /// Combines by taking latest value
    #[derive(Default, Clone, Copy)]
    pub struct Gauge;

    impl MetricKind for Sum {
        const AGG: AggMode = AggMode::Sum;
    }

    impl MetricKind for Max {
        const AGG: AggMode = AggMode::Max;
    }

    impl MetricKind for Gauge {
        const AGG: AggMode = AggMode::Latest;
    }
}

#[derive(Default, Clone)]
pub struct Metric<K: MetricKind>(MetricRef, K);

impl<K: MetricKind> Metric<K> {
    fn new(metric: MetricRef) -> Self {
        Self(metric, K::default())
    }

    pub fn reporter(&self) -> MetricReporter<K> {
        MetricReporter(self.0.take_cell(), K::default())
    }
}

#[must_use]
#[derive(Default, Clone)]
pub struct MetricReporter<K: MetricKind>(Option<Arc<Cell>>, K);

/// Represents an UpDownCounter
impl MetricReporter<kind::Sum> {
    #[inline]
    pub fn add(&self, delta: i64) {
        if let Some(cell) = &self.0 {
            cell.value.fetch_add(delta);
            cell.stamp_now();
        }
    }

    #[inline]
    pub fn sub(&self, delta: i64) {
        if let Some(cell) = &self.0 {
            cell.value.fetch_sub(delta);
            cell.stamp_now();
        }
    }
}

/// Represents kinda a counter (since it can only go up)
impl MetricReporter<kind::Max> {
    #[inline]
    pub fn record(&self, value: i64) {
        if let Some(cell) = &self.0 {
            cell.value.fetch_max(value);
            cell.stamp_now();
        }
    }
}

impl MetricReporter<kind::Gauge> {
    #[inline]
    pub fn set(&self, value: i64) {
        if let Some(cell) = &self.0 {
            cell.value.store(value);
            cell.stamp_now();
        }
    }
}

#[cfg(test)]
mod tests {
    use slotmap::SlotMap;

    use super::*;
    use crate::graph::GraphNodeKey;
    use crate::metrics::GraphMetrics;

    const ROWS: &str = "test.rows";
    const PEAK: &str = "test.peak";
    const HELD: &str = "test.held";

    // Registration order, for reaching into the state directly.
    const ROWS_IDX: usize = 0;
    const PEAK_IDX: usize = 1;
    const HELD_IDX: usize = 2;

    struct Metrics {
        rows: Metric<kind::Sum>,
        peak: Metric<kind::Max>,
        held: Metric<kind::Gauge>,
    }

    fn registry() -> NodeMetricsRegistry {
        let mut nodes: SlotMap<GraphNodeKey, ()> = SlotMap::with_key();

        NodeMetricsRegistry {
            graph_key: nodes.insert(()),
            graph_metrics: Some(Arc::new(parking_lot::Mutex::new(GraphMetrics::default()))),
        }
    }

    fn register(registry: &NodeMetricsRegistry) -> Metrics {
        Metrics {
            rows: registry.new_counter(ROWS, MetricUnit::Unit),
            peak: registry.new_max(PEAK, MetricUnit::Bytes),
            held: registry.new_gauge(HELD, MetricUnit::Bytes),
        }
    }

    /// A registry with the three metrics above already registered.
    fn node() -> (NodeMetricsRegistry, Metrics) {
        let registry = registry();
        let metrics = register(&registry);
        (registry, metrics)
    }

    impl NodeMetricsRegistry {
        fn counters(&self) -> Arc<CustomMetrics> {
            self.graph_metrics
                .as_ref()
                .unwrap()
                .lock()
                .in_progress_custom_metrics[self.graph_key]
                .clone()
        }

        /// `None` only for a metric that never recorded.
        fn reading(&self, key: &str) -> Option<i64> {
            self.counters()
                .snapshot_and_compact()
                .into_iter()
                .find(|metric| metric.key == key)
                .unwrap()
                .value
        }

        fn value(&self, key: &str) -> i64 {
            self.reading(key).unwrap()
        }

        fn live_cells(&self, metric_idx: usize) -> usize {
            self.counters().state.lock()[metric_idx].live.len()
        }

        fn result(&self, metric_idx: usize) -> i64 {
            self.counters().state.lock()[metric_idx].compacted.value
        }
    }

    #[test]
    fn snapshot_reports_metrics_in_registration_order() {
        let (registry, _metrics) = node();

        let keys: Vec<_> = registry
            .counters()
            .snapshot_and_compact()
            .into_iter()
            .map(|metric| metric.key)
            .collect();

        assert_eq!(keys, [ROWS, PEAK, HELD]);
    }

    #[test]
    fn reporters_net_out_across_tasks() {
        let (registry, metrics) = node();

        let opener = metrics.rows.reporter();
        let closer = metrics.rows.reporter();

        opener.add(3);
        // One task's own cell goes negative; the total is still the net.
        closer.sub(2);
        assert_eq!(registry.value(ROWS), 1);

        // And it survives the negative cell being compacted.
        drop(closer);
        assert_eq!(registry.value(ROWS), 1);
        assert_eq!(registry.result(ROWS_IDX), -2);
    }

    #[test]
    fn a_gauge_reports_the_latest_set_across_tasks() {
        let (registry, metrics) = node();

        let first = metrics.held.reporter();
        let second = metrics.held.reporter();

        first.set(2);
        second.set(3);
        assert_eq!(registry.value(HELD), 3);

        // Registration order does not matter, only which write came last.
        first.set(10);
        assert_eq!(registry.value(HELD), 10);

        // A lower value still replaces a higher one.
        second.set(1);
        assert_eq!(registry.value(HELD), 1);
    }

    #[test]
    fn a_gauge_keeps_the_latest_set_through_compaction() {
        let (registry, metrics) = node();

        let stale = metrics.held.reporter();
        let fresh = metrics.held.reporter();

        stale.set(7);
        fresh.set(4);

        // Compacting the older cell must not let it override the live one.
        drop(stale);
        assert_eq!(registry.value(HELD), 4);

        // And a finished task's last value is what remains once all are gone.
        drop(fresh);
        assert_eq!(registry.value(HELD), 4);
        assert_eq!(registry.live_cells(HELD_IDX), 0);

        // A task that never sets does not reset the gauge.
        let idle = metrics.held.reporter();
        assert_eq!(registry.value(HELD), 4);

        // A later set wins over the compacted value.
        idle.set(9);
        assert_eq!(registry.value(HELD), 9);
    }

    #[test]
    fn max_reports_the_highest_share_not_their_sum() {
        let (registry, metrics) = node();

        let reporters: Vec<_> = (0..3).map(|_| metrics.peak.reporter()).collect();
        for (reporter, peak) in reporters.iter().zip([-5, -9, -7]) {
            reporter.record(peak);
        }

        // Every reading is negative, so a mark seeded at `0` would be wrong.
        assert_eq!(registry.value(PEAK), -5);

        // A lower reading does not pull the mark back down, and a task that
        // never records must not drag it up to `0`.
        reporters[0].record(-11);
        let idle = metrics.peak.reporter();
        assert_eq!(registry.value(PEAK), -5);

        // Nor does compacting the cell that set it, or one recorded after.
        drop(idle);
        drop(reporters);
        assert_eq!(registry.value(PEAK), -5);
        metrics.peak.reporter().record(-8);
        assert_eq!(registry.value(PEAK), -5);
    }

    #[test]
    fn a_max_that_records_its_identity_still_reports_it() {
        let (registry, metrics) = node();

        // Absence is tracked by timestamp, not by the `i64::MIN` seed.
        metrics.peak.reporter().record(i64::MIN);
        assert_eq!(registry.reading(PEAK), Some(i64::MIN));
    }

    #[test]
    fn a_metric_with_no_readings_reports_nothing() {
        let (registry, metrics) = node();

        assert_eq!(registry.reading(ROWS), None);
        assert_eq!(registry.reading(PEAK), None);
        assert_eq!(registry.reading(HELD), None);

        // Taking a reporter is not a reading.
        let _idle = metrics.rows.reporter();
        assert_eq!(registry.reading(ROWS), None);

        // But a write that nets to zero is.
        metrics.rows.reporter().add(0);
        assert_eq!(registry.reading(ROWS), Some(0));
    }

    #[test]
    fn registering_the_same_key_twice_shares_one_counter() {
        let registry = registry();

        register(&registry).rows.reporter().add(4);
        let registered = registry.counters().state.lock().len();

        register(&registry).rows.reporter().add(6);

        // The second registration found every key and added nothing.
        assert_eq!(registry.counters().state.lock().len(), registered);
        assert_eq!(registry.value(ROWS), 10);
    }

    #[test]
    #[should_panic(expected = "already registered differently")]
    fn reregistering_a_metric_with_a_different_aggregation_is_rejected() {
        let registry = registry();

        registry.new_counter(ROWS, MetricUnit::Unit);
        registry.new_max(ROWS, MetricUnit::Unit);
    }

    #[test]
    fn compacting_a_cell_moves_its_value_rather_than_losing_it() {
        let (registry, metrics) = node();

        let live = metrics.rows.reporter();
        let finished = metrics.rows.reporter();
        live.add(7);
        finished.add(11);

        // Counted while both tasks are still running.
        assert_eq!(registry.value(ROWS), 18);
        assert_eq!(registry.live_cells(ROWS_IDX), 2);

        drop(finished);
        assert_eq!(registry.value(ROWS), 18);
        assert_eq!(registry.live_cells(ROWS_IDX), 1);
        assert_eq!(registry.result(ROWS_IDX), 11);

        // A still-running task keeps accruing after its sibling was compacted.
        live.add(1);
        assert_eq!(registry.value(ROWS), 19);

        drop(live);
        assert_eq!(registry.value(ROWS), 19);
        assert_eq!(registry.live_cells(ROWS_IDX), 0);
    }

    #[test]
    fn a_clone_keeps_the_cell_it_shares_alive() {
        let (registry, metrics) = node();

        let reporter = metrics.rows.reporter();
        let clone = reporter.clone();
        reporter.add(3);

        drop(reporter);
        assert_eq!(registry.value(ROWS), 3);
        assert_eq!(registry.live_cells(ROWS_IDX), 1);

        // The clone is still a writer, so the cell must not have been compacted.
        clone.add(4);
        assert_eq!(registry.value(ROWS), 7);

        drop(clone);
        assert_eq!(registry.value(ROWS), 7);
        assert_eq!(registry.live_cells(ROWS_IDX), 0);
    }

    #[test]
    fn a_task_only_takes_reporters_for_the_metrics_it_writes() {
        let (registry, metrics) = node();

        // One serial task counting rows, alongside parallel tasks tracking the
        // high-water mark. Neither allocates for the other's metric.
        let serial = metrics.rows.reporter();
        let parallel: Vec<_> = (0..3).map(|_| metrics.peak.reporter()).collect();

        serial.add(5);
        for (reporter, peak) in parallel.iter().zip([2, 8, 4]) {
            reporter.record(peak);
        }

        assert_eq!(registry.live_cells(ROWS_IDX), 1);
        assert_eq!(registry.live_cells(PEAK_IDX), 3);
        assert_eq!(registry.value(ROWS), 5);
        assert_eq!(registry.value(PEAK), 8);
    }

    #[test]
    fn a_reading_taken_while_tasks_run_and_retire_never_goes_backwards() {
        use std::sync::atomic::{AtomicBool, Ordering};

        const TASKS: i64 = 8;
        const PER_TASK: i64 = 20_000;

        let (registry, metrics) = node();
        let shared = &registry;
        let done = AtomicBool::new(false);

        std::thread::scope(|scope| {
            // Compaction happens under the observer's own call, so a reading
            // that dropped or double-counted a retiring cell would have to
            // move the total the wrong way to do it.
            let observer = scope.spawn(|| {
                let mut previous = None;
                while !done.load(Ordering::Relaxed) {
                    let seen = shared.reading(ROWS);
                    assert!(seen >= previous, "{seen:?} follows {previous:?}");
                    assert!(seen <= Some(TASKS * PER_TASK), "{seen:?} exceeds the total");
                    previous = seen;
                }
            });

            let metrics = &metrics;
            let tasks: Vec<_> = (0..TASKS)
                .map(|task| {
                    scope.spawn(move || {
                        let rows = metrics.rows.reporter();
                        let peak = metrics.peak.reporter();
                        for _ in 0..PER_TASK {
                            rows.add(1);
                            peak.record(task);
                        }
                    })
                })
                .collect();

            for task in tasks {
                task.join().unwrap();
            }
            done.store(true, Ordering::Relaxed);
            observer.join().unwrap();
        });

        assert_eq!(registry.value(ROWS), TASKS * PER_TASK);
        assert_eq!(registry.value(PEAK), TASKS - 1);
        assert_eq!(registry.live_cells(ROWS_IDX), 0);
    }

    const IO_TIME: Duration = Duration::from_millis(50);

    /// Registries for two nodes of the same graph.
    fn two_nodes() -> (
        Arc<parking_lot::Mutex<GraphMetrics>>,
        NodeMetricsRegistry,
        NodeMetricsRegistry,
    ) {
        let mut nodes: SlotMap<GraphNodeKey, ()> = SlotMap::with_key();
        let graph_metrics = Arc::new(parking_lot::Mutex::new(GraphMetrics::default()));
        let mut registry = || NodeMetricsRegistry {
            graph_key: nodes.insert(()),
            graph_metrics: Some(graph_metrics.clone()),
        };
        let (a, b) = (registry(), registry());
        (graph_metrics, a, b)
    }

    fn io(registry: &NodeMetricsRegistry) -> OptIOMetrics {
        OptIOMetrics(registry.new_io_metrics())
    }

    fn flushed(graph_metrics: &parking_lot::Mutex<GraphMetrics>) -> GraphMetrics {
        let mut metrics = graph_metrics.lock().clone();
        metrics.flush(&SlotMap::with_key());
        metrics
    }

    fn node_io_ns(metrics: &GraphMetrics, registry: &NodeMetricsRegistry) -> u64 {
        metrics.get(registry.graph_key).unwrap().io_total_active_ns
    }

    #[test]
    fn query_rx_time_counts_overlapping_reads_once() {
        let (graph_metrics, a, b) = two_nodes();
        let (io_a, io_b) = (io(&a), io(&b));

        let read_a = io_a.start_rx_session();
        let read_b = io_b.start_rx_session();
        std::thread::sleep(IO_TIME);
        drop(read_b);
        drop(read_a);

        let metrics = flushed(&graph_metrics);
        let (node_a, node_b) = (node_io_ns(&metrics, &a), node_io_ns(&metrics, &b));
        let query = metrics.query();
        assert!(query.io_rx_active_ns >= node_a.max(node_b));
        assert!(query.io_rx_active_ns < node_a + node_b);
        assert_eq!(query.io_tx_active_ns, 0);
        assert!(query.io_total_active_ns >= query.io_rx_active_ns);
    }

    #[test]
    fn query_rx_time_adds_up_disjoint_reads() {
        let (graph_metrics, a, b) = two_nodes();
        let (io_a, io_b) = (io(&a), io(&b));

        let read_a = io_a.start_rx_session();
        std::thread::sleep(IO_TIME);
        drop(read_a);
        let read_b = io_b.start_rx_session();
        std::thread::sleep(IO_TIME);
        drop(read_b);

        let metrics = flushed(&graph_metrics);
        let (node_a, node_b) = (node_io_ns(&metrics, &a), node_io_ns(&metrics, &b));
        assert!(metrics.query().io_rx_active_ns >= node_a + node_b);
    }

    #[test]
    fn query_total_time_counts_overlapping_reads_and_sends_once() {
        let (graph_metrics, a, b) = two_nodes();
        let (io_a, io_b) = (io(&a), io(&b));

        let read = io_a.start_rx_session();
        let send = io_b.start_tx_session();
        std::thread::sleep(IO_TIME);
        drop(send);
        drop(read);

        let query = flushed(&graph_metrics).query().clone();
        assert!(query.io_total_active_ns >= query.io_rx_active_ns.max(query.io_tx_active_ns));
        assert!(query.io_total_active_ns < query.io_rx_active_ns + query.io_tx_active_ns);
    }

    #[test]
    fn a_flush_during_a_read_still_bounds_the_node_time() {
        let (graph_metrics, a, _) = two_nodes();
        let io_a = io(&a);

        let read = io_a.start_rx_session();
        std::thread::sleep(IO_TIME);
        let metrics = flushed(&graph_metrics);
        drop(read);

        let node_a = node_io_ns(&metrics, &a);
        let query = metrics.query();
        assert!(node_a > 0);
        assert!(query.io_rx_active_ns >= node_a);
        assert!(query.io_total_active_ns >= query.io_rx_active_ns);
    }

    #[test]
    fn the_wall_time_ends_when_the_execution_ends() {
        let graph_metrics = parking_lot::Mutex::new(GraphMetrics::new(1));

        let start = Instant::now();
        graph_metrics.lock().start_execution();
        std::thread::sleep(IO_TIME);
        let mut snapshot = graph_metrics.lock().snapshot();
        let snapshot_taken = start.elapsed();
        std::thread::sleep(IO_TIME);
        snapshot.flush(&SlotMap::with_key());
        let running = snapshot.query().wall_time_ns;
        graph_metrics.lock().end_execution();
        let ended = flushed(&graph_metrics).query().wall_time_ns;
        std::thread::sleep(IO_TIME);

        assert!(running >= IO_TIME.as_nanos() as u64);
        assert!(running <= snapshot_taken.as_nanos() as u64);
        assert!(ended >= 2 * IO_TIME.as_nanos() as u64);
        assert_eq!(flushed(&graph_metrics).query().wall_time_ns, ended);
    }

    #[test]
    fn a_snapshot_misses_polls_after_it_was_taken() {
        use polars_async::executor::{TaskPriority, task_scope};

        let (graph_metrics, a, _) = two_nodes();
        let aggregator = graph_metrics.lock().node_task_metrics(a.graph_key);
        let mut snapshot = graph_metrics.lock().snapshot();

        let (done_send, done_recv) = std::sync::mpsc::channel();
        task_scope(None, |scope| {
            scope.set_task_metrics(Some(&aggregator));
            let task = scope.spawn_task(TaskPriority::High, async {});
            scope.set_task_metrics(None);
            scope.spawn_task(TaskPriority::High, async move {
                task.await;
                done_send.send(()).unwrap();
            });
            done_recv.recv().unwrap();
        });

        snapshot.flush(&SlotMap::with_key());
        let polls = |m: &GraphMetrics| m.get(a.graph_key).map_or(0, |n| n.total_polls);
        assert_eq!(polls(&snapshot), 0);
        assert_eq!(polls(&flushed(&graph_metrics)), 1);
    }

    #[test]
    fn num_threads_survives_a_flush() {
        let graph_metrics = parking_lot::Mutex::new(GraphMetrics::new(7));

        assert_eq!(flushed(&graph_metrics).query().num_threads, 7);
    }

    #[test]
    fn untracked_nodes_get_no_io_metrics() {
        let mut nodes: SlotMap<GraphNodeKey, ()> = SlotMap::with_key();
        let registry = NodeMetricsRegistry {
            graph_key: nodes.insert(()),
            graph_metrics: None,
        };

        assert!(registry.new_io_metrics().is_none());
    }

    #[test]
    #[should_panic(expected = "created its IOMetrics twice")]
    fn a_node_creates_its_io_metrics_once() {
        let (_graph_metrics, a, _) = two_nodes();

        a.new_io_metrics();
        a.new_io_metrics();
    }
}
