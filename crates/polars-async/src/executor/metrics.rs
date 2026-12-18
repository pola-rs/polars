use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::Instant;

use parking_lot::Mutex;

static CLOCK_START: LazyLock<Instant> = LazyLock::new(Instant::now);

/// Nanoseconds from a fixed point in this process to `instant`.
///
/// The times that task metrics report are on this clock.
pub fn clock_ns(instant: Instant) -> u64 {
    instant.saturating_duration_since(*CLOCK_START).as_nanos() as u64
}

#[repr(align(128))]
#[derive(Default)]
pub(super) struct TaskMetrics {
    /// Locked so a snapshot never sees half of a poll.
    polls: Mutex<PollStats>,
    done: AtomicBool,
}

#[derive(Clone, Copy)]
struct PollStats {
    total_polls: u64,
    total_stolen_polls: u64,
    total_poll_time_ns: u64,
    max_poll_time_ns: u64,
    /// `u64::MAX` until the first poll.
    first_poll_start_ns: u64,
    last_poll_end_ns: u64,
}

impl Default for PollStats {
    fn default() -> Self {
        LazyLock::force(&CLOCK_START);
        Self {
            total_polls: 0,
            total_stolen_polls: 0,
            total_poll_time_ns: 0,
            max_poll_time_ns: 0,
            first_poll_start_ns: u64::MAX,
            last_poll_end_ns: 0,
        }
    }
}

impl TaskMetrics {
    /// Called after each poll, before the task can be polled again. `done` is published last.
    pub(super) fn record_poll(&self, start: Instant, end: Instant, stolen: bool, done: bool) {
        let elapsed_ns = end.saturating_duration_since(start).as_nanos() as u64;
        {
            let mut polls = self.polls.lock();
            polls.total_polls += 1;
            polls.total_stolen_polls += stolen as u64;
            polls.total_poll_time_ns += elapsed_ns;
            polls.max_poll_time_ns = polls.max_poll_time_ns.max(elapsed_ns);
            polls.first_poll_start_ns = polls.first_poll_start_ns.min(clock_ns(start));
            polls.last_poll_end_ns = polls.last_poll_end_ns.max(clock_ns(end));
        }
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
        let polls = *m.polls.lock();
        self.total_polls += polls.total_polls;
        self.total_stolen_polls += polls.total_stolen_polls;
        self.total_poll_time_ns += polls.total_poll_time_ns;
        self.max_poll_time_ns = self.max_poll_time_ns.max(polls.max_poll_time_ns);
        if polls.total_polls > 0 {
            let (first, last) = (polls.first_poll_start_ns, polls.last_poll_end_ns);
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
