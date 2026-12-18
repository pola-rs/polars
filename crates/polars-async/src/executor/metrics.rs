use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::Instant;

use parking_lot::Mutex;
use polars_utils::relaxed_cell::RelaxedCell;

static CLOCK_START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Nanoseconds from a fixed point in this process to `instant`.
///
/// The times that task metrics report are on this clock.
pub fn clock_ns(instant: Instant) -> u64 {
    instant.saturating_duration_since(*CLOCK_START).as_nanos() as u64
}

#[repr(align(128))]
pub(super) struct TaskMetrics {
    total_polls: RelaxedCell<u64>,
    total_stolen_polls: RelaxedCell<u64>,
    total_poll_time_ns: RelaxedCell<u64>,
    max_poll_time_ns: RelaxedCell<u64>,
    /// `u64::MAX` until the first poll.
    first_poll_start_ns: RelaxedCell<u64>,
    last_poll_end_ns: RelaxedCell<u64>,
    done: AtomicBool,
}

impl Default for TaskMetrics {
    fn default() -> Self {
        LazyLock::force(&CLOCK_START);
        Self {
            total_polls: RelaxedCell::default(),
            total_stolen_polls: RelaxedCell::default(),
            total_poll_time_ns: RelaxedCell::default(),
            max_poll_time_ns: RelaxedCell::default(),
            first_poll_start_ns: RelaxedCell::new_u64(u64::MAX),
            last_poll_end_ns: RelaxedCell::default(),
            done: AtomicBool::default(),
        }
    }
}

impl TaskMetrics {
    /// Called after each poll, before the task can be polled again. `done` is published last.
    pub(super) fn record_poll(&self, start: Instant, end: Instant, stolen: bool, done: bool) {
        let elapsed_ns = end.saturating_duration_since(start).as_nanos() as u64;
        self.total_polls.fetch_add(1);
        if stolen {
            self.total_stolen_polls.fetch_add(1);
        }
        self.total_poll_time_ns.fetch_add(elapsed_ns);
        self.max_poll_time_ns.fetch_max(elapsed_ns);
        // Polls of a task are recorded while it holds its lock, so no read-modify-write is needed.
        if self.first_poll_start_ns.load() == u64::MAX {
            self.first_poll_start_ns.store(clock_ns(start));
        }
        self.last_poll_end_ns.store(clock_ns(end));
        if done {
            self.mark_done();
        }
    }

    pub(super) fn mark_done(&self) {
        self.done.store(true, Ordering::Release);
    }
}

#[derive(Default, Clone, Copy, Debug)]
pub struct TaskMetricsSnapshot {
    pub total_polls: u64,
    pub total_stolen_polls: u64,
    pub total_poll_time_ns: u64,
    pub max_poll_time_ns: u64,
    pub num_running_tasks: u32,
    /// The first poll start and the last poll end of all tasks, on the [`clock_ns`] clock. `None`
    /// before the first poll ended.
    pub poll_span_ns: Option<(u64, u64)>,
}

impl TaskMetricsSnapshot {
    fn add_task(&mut self, m: &TaskMetrics) {
        self.total_polls += m.total_polls.load();
        self.total_stolen_polls += m.total_stolen_polls.load();
        self.total_poll_time_ns += m.total_poll_time_ns.load();
        self.max_poll_time_ns = self.max_poll_time_ns.max(m.max_poll_time_ns.load());

        let first = m.first_poll_start_ns.load();
        let last = m.last_poll_end_ns.load();
        // `last < first` while the first poll is still being recorded.
        if first != u64::MAX && last >= first {
            self.poll_span_ns = Some(match self.poll_span_ns {
                Some((s, e)) => (s.min(first), e.max(last)),
                None => (first, last),
            });
        }
    }
}

/// Aggregates the metrics of all tasks spawned with it.
#[derive(Default)]
pub struct TaskMetricAggregator {
    state: Mutex<AggregatorState>,
}

#[derive(Default)]
struct AggregatorState {
    finished: TaskMetricsSnapshot,
    live: Vec<Arc<TaskMetrics>>,
    retain_amort: usize,
}

impl AggregatorState {
    fn compact(&mut self) {
        self.retain_amort = 0;
        let finished = &mut self.finished;
        self.live.retain_mut(|m| {
            // A task freed without finishing a poll (e.g. pending with all
            // its wakers dropped) leaves us as the only owner.
            let is_finished = m.done.load(Ordering::Acquire) || Arc::get_mut(m).is_some();
            if is_finished {
                finished.add_task(m);
            }
            !is_finished
        });
    }
}

impl TaskMetricAggregator {
    pub(super) fn new_task_metrics(&self) -> Arc<TaskMetrics> {
        let metrics = Arc::<TaskMetrics>::default();
        let mut state = self.state.lock();
        state.retain_amort += 2; // Grows twice as fast as push.
        if state.retain_amort >= state.live.len() {
            state.compact();
        }
        state.live.push(metrics.clone());
        metrics
    }

    /// Cumulative over all tasks ever spawned with this aggregator.
    pub fn snapshot(&self) -> TaskMetricsSnapshot {
        let mut state = self.state.lock();
        state.compact();
        let mut out = state.finished;
        for m in &state.live {
            out.add_task(m);
        }
        out.num_running_tasks = state.live.len() as u32;
        out
    }
}
