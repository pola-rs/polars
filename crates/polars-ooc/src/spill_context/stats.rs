use std::sync::{Arc, LazyLock, Mutex};
use std::time::{Duration, Instant};

use polars_utils::pl_str::PlSmallStr;
use polars_utils::relaxed_cell::RelaxedCell;
use rand::{Rng, RngExt};
use rand_distr::Distribution;

use crate::spill_metrics::{SpillMetricAggregator, SpillMetrics};

static EPOCH: LazyLock<Instant> = LazyLock::new(Instant::now);

// Used to normalize divisor to avoid absurdly high scores. Set to 1us.
const BASE_IO_TIME: f64 = 1e-6;
pub(crate) const UNEXPLORED_SCORE: f64 = 1e30_f64;
const EXPLORED_WEIGHT_THRESHOLD: f64 = 1.1; // Just over 1 so sample variance correction is stable.
const BANDIT_EVENT_HALF_LIFE_SEC: f64 = 1.0;
const NANOSECONDS_IN_SECOND: u64 = 1_000_000_000;

pub struct SpillContextStatistics {
    recent_spilled_drain_events: RelaxedCell<u64>,
    last_recent_sync_ts: RelaxedCell<u64>,

    prefetch_without_spill_streak: RelaxedCell<u64>,

    spill_score_cache: RelaxedCell<u64>,
    prefetch_score_cache: RelaxedCell<u64>,
    stats: Mutex<Statistics>,
    io: IoCounters,
}

/// Spill file and prefetch counters, printed with the metrics.
#[derive(Default)]
struct IoCounters {
    file_bytes_written: RelaxedCell<u64>,
    file_bytes_read: RelaxedCell<u64>,
    demand_unspills: RelaxedCell<u64>,
    demand_unspill_bytes: RelaxedCell<u64>,
    prefetches: RelaxedCell<u64>,
    prefetch_bytes: RelaxedCell<u64>,
    // Prefetched values used by a consumer before being spilled again.
    prefetch_hits: RelaxedCell<u64>,
    // Prefetched values spilled again or dropped without being used.
    prefetch_wasted: RelaxedCell<u64>,
}

impl IoCounters {
    fn reset(&self) {
        for c in [
            &self.file_bytes_written,
            &self.file_bytes_read,
            &self.demand_unspills,
            &self.demand_unspill_bytes,
            &self.prefetches,
            &self.prefetch_bytes,
            &self.prefetch_hits,
            &self.prefetch_wasted,
        ] {
            c.store(0);
        }
    }

    fn print(&self, name: &str) {
        const MB: f64 = 1024.0 * 1024.0;
        let (peak_prefetch, peak_reserved) = crate::memory_manager::peak_prefetch_and_reserved();
        eprintln!(
            "prefetch_stats({name}): \
            file_mb(written={:.1}, read={:.1}), \
            unspill(demand={}/{:.1}mb, prefetch={}/{:.1}mb), \
            prefetch(hit={}, wasted={}), \
            process_peak_mb(prefetch_in_flight={:.1}, reserved={:.1})",
            self.file_bytes_written.load() as f64 / MB,
            self.file_bytes_read.load() as f64 / MB,
            self.demand_unspills.load(),
            self.demand_unspill_bytes.load() as f64 / MB,
            self.prefetches.load(),
            self.prefetch_bytes.load() as f64 / MB,
            self.prefetch_hits.load(),
            self.prefetch_wasted.load(),
            peak_prefetch as f64 / MB,
            peak_reserved as f64 / MB,
        )
    }
}

impl SpillContextStatistics {
    pub(crate) fn new(name: PlSmallStr, spill_metrics: Option<&SpillMetricAggregator>) -> Self {
        Self {
            last_recent_sync_ts: RelaxedCell::new_u64(EPOCH.elapsed().as_nanos() as u64),
            recent_spilled_drain_events: RelaxedCell::new_u64(0),

            prefetch_without_spill_streak: RelaxedCell::new_u64(0),

            // TODO: starting score based on context.
            spill_score_cache: RelaxedCell::new_u64(UNEXPLORED_SCORE.to_bits()),
            prefetch_score_cache: RelaxedCell::new_u64(UNEXPLORED_SCORE.to_bits()),

            stats: Mutex::new(Statistics {
                metrics: spill_metrics.map(|m| m.context_metrics(&name)),
                name,
                ..Default::default()
            }),
            io: IoCounters::default(),
        }
    }

    pub(crate) fn on_drop(&self) {
        if polars_config::config().ooc_log_metrics() {
            let stats = self.stats.lock().unwrap();
            stats.print_metrics();
            self.io.print(&stats.name);
        }
    }

    pub(crate) fn add_spill_file_write(&self, bytes: u64) {
        self.io.file_bytes_written.fetch_add(bytes);
    }

    pub(crate) fn add_spill_file_read(&self, bytes: u64) {
        self.io.file_bytes_read.fetch_add(bytes);
    }

    pub(crate) fn add_prefetch_hit(&self) {
        self.io.prefetch_hits.fetch_add(1);
    }

    pub(crate) fn add_prefetch_waste(&self) {
        self.io.prefetch_wasted.fetch_add(1);
    }

    #[cfg(test)]
    pub(crate) fn prefetch_hits_and_waste(&self) -> (u64, u64) {
        (self.io.prefetch_hits.load(), self.io.prefetch_wasted.load())
    }

    pub(crate) fn reset(&self, name: PlSmallStr, spill_metrics: Option<&SpillMetricAggregator>) {
        let mut stats = self.stats.lock().unwrap();
        self.recent_spilled_drain_events.store(0);
        self.prefetch_without_spill_streak.store(0);
        self.spill_score_cache.store(UNEXPLORED_SCORE.to_bits());
        self.prefetch_score_cache.store(UNEXPLORED_SCORE.to_bits());
        self.io.reset();
        *stats = Statistics {
            metrics: spill_metrics.map(|m| m.context_metrics(&name)),
            name,
            ..Default::default()
        };
    }
}

struct Statistics {
    name: PlSmallStr,
    metrics: Option<Arc<SpillMetrics>>,

    // Total stats.
    spilled_byte_seconds: f64,
    spill_time: f64,
    unspill_time: f64,
    successful_spills: u64,
    failed_spills: u64,
    total_spill_explorations: u64,
    successful_spill_explorations: u64,
    total_prefetch_explorations: u64,
    successful_prefetch_explorations: u64,

    // Historical stats for the multi-armed bandit algorithm. These are
    // discounted statistics (meaning they decay over time), where weight is the
    // (decaying) number of observations.
    //
    // Each observation consists of r (relief in byte-seconds) and t (io time).
    // After sampling from this bivariate distribution the score is r / t.
    //
    // The multi-armed bandit algorithm in use is adapted from
    // "Discounted Thompson Sampling for Non-Stationary Bandit Problems" https://arxiv.org/pdf/2305.10718
    // Adaptations made: use direct sample mean/variance, discount based on time
    // rather than arm pulls.
    bandit_weight: f64,
    bandit_r_sum: f64,
    bandit_rr_sum: f64,
    bandit_t_sum: f64,
    bandit_tt_sum: f64,
    bandit_rt_sum: f64,

    // Context exploration attempts.
    bandit_spill_explore_weight: f64,
    bandit_spill_explore_success: f64,
    bandit_prefetch_explore_weight: f64,
    bandit_prefetch_explore_success: f64,

    // Number of unspills that weren't due to prefetching.
    bandit_non_prefetch_unspill_weight: f64,

    // Number of times a spilled token was unregistered (drained) from its context.
    bandit_spilled_drain_weight: f64,

    // Stats of currently active spills. We prefer integers here for accuracy,
    // but have to use floats for the bigger accumulators. Those are only used
    // for variance, so some drift is acceptable.
    active_spills: u64,
    active_spills_bytes: u64,      // sum(bytes)
    active_spills_bytes_ns: u128,  // sum(bytes * ns)
    active_spills_io_time_ns: u64, // sum(io_time)

    // These two are Welford-style accumulators (co-moments) for variance.
    // dp = product of deviations, see moment.rs in polars-compute.
    // r_i = b_i * s_i (relief in byte-seconds).
    active_spills_dp_rr: f64, // sum((r_i - mean(r))^2)
    active_spills_dp_bb: f64, // sum((b_i - mean(b))^2)
    active_spills_dp_rb: f64, // sum((r_i - mean(r)) * (b_i - mean(b)))

    last_update: Instant,
}

impl SpillContextStatistics {
    pub fn name(&self) -> PlSmallStr {
        self.stats.lock().unwrap().name.clone()
    }

    // Returns a sample of the expected spill performance of this context,
    // discounting older data. The score is the number of spilled byte-seconds
    // divided by the IO time in seconds. The discount is a time-based
    // exponential decay which assigns lower weight to older spill events (with
    // a half-life of UNSPILL_EVENT_HALF_LIFE_SEC), and full weight to current
    // spills.
    pub fn sample_spill_score<R: Rng>(&self, rng: &mut R) -> f64 {
        // Try to re-compute, if lock is taken just take cached value.
        if let Ok(mut stats) = self.stats.try_lock() {
            stats.step_time(Instant::now());

            let score = stats.sample_spill_score(rng);
            self.spill_score_cache.store(score.to_bits());
            score
        } else {
            f64::from_bits(self.spill_score_cache.load())
        }
    }

    pub fn sample_prefetch_score<R: Rng>(&self, rng: &mut R) -> f64 {
        // Try to re-compute, if lock is taken just take cached value.
        if let Ok(mut stats) = self.stats.try_lock() {
            let now = Instant::now();
            stats.step_time(now);
            stats.bandit_spilled_drain_weight += self.recent_spilled_drain_events.swap(0) as f64;

            let score = stats.sample_prefetch_score(rng);
            self.prefetch_score_cache.store(score.to_bits());
            score
        } else {
            f64::from_bits(self.prefetch_score_cache.load())
        }
    }

    pub fn start_spill_exploration_event(&self) {
        // We don't bother stepping time here as it's already done in score sampling.
        let mut stats = self.stats.lock().unwrap();
        stats.total_spill_explorations += 1;
        stats.bandit_spill_explore_weight += 1.0;
    }

    pub fn finish_spill_exploration_event(&self, success: bool) {
        // We don't bother stepping time here as it's already done in score sampling.
        let mut stats = self.stats.lock().unwrap();
        stats.successful_spill_explorations += success as u64;
        stats.bandit_spill_explore_success += success as u64 as f64;
    }

    pub fn start_prefetch_exploration_event(&self) {
        // We don't bother stepping time here as it's already done in score sampling.
        let mut stats = self.stats.lock().unwrap();
        stats.total_prefetch_explorations += 1;
        stats.bandit_prefetch_explore_weight += 1.0;
    }

    pub fn finish_prefetch_exploration_event(&self, success: bool) {
        // We don't bother stepping time here as it's already done in score sampling.
        let mut stats = self.stats.lock().unwrap();
        stats.successful_prefetch_explorations += success as u64;
        stats.bandit_prefetch_explore_success += success as u64 as f64;
    }

    pub fn add_spill_start(&self) {
        self.prefetch_without_spill_streak.store(0);
    }

    pub fn suggested_prefetch_amount(&self) -> u64 {
        1 + self.prefetch_without_spill_streak.load()
    }

    pub fn add_prefetch_start(&self) {
        self.prefetch_without_spill_streak.fetch_add(1);
    }

    pub fn add_spilled_drain_event(&self) {
        // Since this can get called quite often we do a simple atomic operation
        // and only grab a lock every millisecond.
        self.recent_spilled_drain_events.fetch_add(1);

        let now = Instant::now();
        let ts = (now - *EPOCH).as_nanos() as u64;
        if ts.saturating_sub(self.last_recent_sync_ts.load()) >= NANOSECONDS_IN_SECOND / 1000 {
            let mut stats = self.stats.lock().unwrap();
            stats.step_time(now);
            stats.bandit_spilled_drain_weight += self.recent_spilled_drain_events.swap(0) as f64;
            self.last_recent_sync_ts.store(ts);
        }
    }

    pub fn add_failed_spill(&self, spill_start: Instant) {
        let mut stats = self.stats.lock().unwrap();
        let now = Instant::now();
        stats.step_time(now); // Important: step time before mutating.

        let spill_time = now - spill_start;
        if let Some(m) = &stats.metrics {
            m.spill_time_ns.fetch_add(spill_time.as_nanos() as u64);
        }
        let spill_time_sec = spill_time.as_secs_f64();
        stats.spill_time += spill_time_sec;
        stats.failed_spills += 1;
        stats.add_bandit_spill_event(0, spill_time_sec, 0.0, 0.0);
    }

    /// Returns the number of nanoseconds the spilling took, as well as the
    /// Instant from which we consider this value to be spilled. Both must be
    /// given back as arguments to `add_unspill`, to prevent accidental
    /// statistics drift and keep the accumulators precise.
    pub fn add_successful_spill(&self, n_bytes: usize, spill_start: Instant) -> (u64, Instant) {
        self.add_spill(n_bytes, spill_start, true)
    }

    /// [`Self::add_successful_spill`] for a copy of an already spilled value,
    /// which is not reported as spilled data.
    pub fn add_cloned_spill(&self, n_bytes: usize, spill_start: Instant) -> (u64, Instant) {
        self.add_spill(n_bytes, spill_start, false)
    }

    fn add_spill(&self, n_bytes: usize, spill_start: Instant, report: bool) -> (u64, Instant) {
        let mut stats = self.stats.lock().unwrap();
        let now = Instant::now();
        let spill_time = now - spill_start;
        let spill_time_ns = spill_time.as_nanos() as u64;

        stats.step_time(now); // Important: step time before mutating.

        let mean_b_before = stats.active_spills_bytes as f64 / stats.active_spills.max(1) as f64;
        let mean_r_before = stats.active_spills_bytes_ns as f64
            / (stats.active_spills.max(1) as f64 * NANOSECONDS_IN_SECOND as f64);

        if report && let Some(m) = &stats.metrics {
            m.bytes_spilled.fetch_add(n_bytes as u64);
            m.spill_time_ns.fetch_add(spill_time_ns);
        }
        stats.spill_time += spill_time.as_secs_f64();
        stats.successful_spills += 1;
        stats.active_spills += 1;
        stats.active_spills_bytes += n_bytes as u64;
        stats.active_spills_io_time_ns += spill_time_ns;

        let mean_b_after = stats.active_spills_bytes as f64 / stats.active_spills as f64;
        let mean_r_after = stats.active_spills_bytes_ns as f64
            / (stats.active_spills as f64 * NANOSECONDS_IN_SECOND as f64);

        let delta_r = -0.0;
        let delta_b = n_bytes as f64;
        stats.active_spills_dp_rr += (delta_r - mean_r_before) * (delta_r - mean_r_after);
        stats.active_spills_dp_rb += (delta_r - mean_r_before) * (delta_b - mean_b_after);
        stats.active_spills_dp_bb += (delta_b - mean_b_before) * (delta_b - mean_b_after);
        (spill_time_ns, now)
    }

    pub fn add_unspill(
        &self,
        n_bytes: usize,
        spill_time_ns: u64,
        spilled_start: Instant,
        unspill_start: Instant,
        prefetch: bool,
    ) {
        let mut stats = self.stats.lock().unwrap();
        let now = Instant::now();
        stats.step_time(now); // Important: step time before mutating.

        if prefetch {
            self.io.prefetches.fetch_add(1);
            self.io.prefetch_bytes.fetch_add(n_bytes as u64);
        } else {
            stats.bandit_non_prefetch_unspill_weight += 1.0;
            self.io.demand_unspills.fetch_add(1);
            self.io.demand_unspill_bytes.fetch_add(n_bytes as u64);
        }

        let mean_b_before = stats.active_spills_bytes as f64 / stats.active_spills as f64;
        let mean_r_before = stats.active_spills_bytes_ns as f64
            / (stats.active_spills as f64 * NANOSECONDS_IN_SECOND as f64);

        let spilled_time = unspill_start - spilled_start;
        let unspill_time = now - unspill_start;
        if let Some(m) = &stats.metrics {
            m.bytes_unspilled.fetch_add(n_bytes as u64);
            m.unspill_time_ns.fetch_add(unspill_time.as_nanos() as u64);
        }
        stats.unspill_time += unspill_time.as_secs_f64();
        stats.active_spills -= 1;
        stats.active_spills_bytes -= n_bytes as u64;
        stats.active_spills_io_time_ns -= spill_time_ns;

        // The unspill time was also included in active_spilled_byte_nanoseconds
        // due to our consistent stepping of time, so to cancel everything out
        // we have to count from spilled_start until now. Otherwise
        // active_spilled_byte_nanoseconds would slowly drift upward over time.
        let elapsed = now - spilled_start;
        let elapsed_s = elapsed.as_secs_f64();

        stats.active_spills_bytes_ns -= n_bytes as u128 * elapsed.as_nanos();

        if stats.active_spills == 0 {
            stats.active_spills_dp_rr = 0.0;
            stats.active_spills_dp_bb = 0.0;
            stats.active_spills_dp_rb = 0.0;
        } else {
            let delta_b = n_bytes as f64;
            let delta_r = delta_b * elapsed_s;
            let mean_b_after = stats.active_spills_bytes as f64 / stats.active_spills as f64;
            let mean_r_after = stats.active_spills_bytes_ns as f64
                / (stats.active_spills as f64 * NANOSECONDS_IN_SECOND as f64);
            stats.active_spills_dp_rr -= (delta_r - mean_r_before) * (delta_r - mean_r_after);
            stats.active_spills_dp_rb -= (delta_r - mean_r_before) * (delta_b - mean_b_after);
            stats.active_spills_dp_bb -= (delta_b - mean_b_before) * (delta_b - mean_b_after);
        }

        stats.add_bandit_spill_event(
            n_bytes as u64,
            spill_time_ns as f64 / NANOSECONDS_IN_SECOND as f64,
            spilled_time.as_secs_f64(),
            unspill_time.as_secs_f64(),
        );
    }
}

impl Statistics {
    fn step_time(&mut self, now: Instant) {
        let dt = now - self.last_update;
        let dt_s = dt.as_secs_f64();
        let dt_ns = dt.as_nanos();
        self.active_spills_bytes_ns += self.active_spills_bytes as u128 * dt_ns;
        self.spilled_byte_seconds += self.active_spills_bytes as f64 * dt_s;

        /*
            This part is rather tricky. Remember that r_i = b_i * s_i.

            We have these two deviations:
                dv_r_i = r_i - mean(r)
                dv_b_i = b_i - mean(b)

            Note that in this update step:
                b_i is unchanged
                r_i increases by b_i * dt
                mean(r) increases by mean(b) * dt
                dv_r_i increases by dv_b_i * dt

            Thus:
                dp_rr_new = sum((dv_r_i + dv_b_i * dt)^2)
                dp_rr_new = sum(dv_r_i^2) + 2 * sum(dv_r_i * dv_b_i) * dt + sum((dv_b_i)^2) * dt^2
                dp_rr_new = dp_rr_old + 2 * dp_rb_old * dt + dp_bb * dt * dt
        */

        self.active_spills_dp_rr +=
            2.0 * self.active_spills_dp_rb * dt_s + self.active_spills_dp_bb * dt_s * dt_s;
        self.active_spills_dp_rb += self.active_spills_dp_bb * dt_s;

        // Exponentially decay old bandit events.
        let mult = -f64::ln(2.0) / BANDIT_EVENT_HALF_LIFE_SEC;
        let decay_factor = f64::exp(mult * dt_s);
        self.bandit_weight *= decay_factor;
        self.bandit_r_sum *= decay_factor;
        self.bandit_rr_sum *= decay_factor;
        self.bandit_t_sum *= decay_factor;
        self.bandit_tt_sum *= decay_factor;
        self.bandit_rt_sum *= decay_factor;

        self.bandit_spill_explore_success *= decay_factor;
        self.bandit_spill_explore_weight *= decay_factor;
        self.bandit_prefetch_explore_success *= decay_factor;
        self.bandit_prefetch_explore_weight *= decay_factor;

        self.bandit_non_prefetch_unspill_weight *= decay_factor;
        self.bandit_spilled_drain_weight *= decay_factor;

        self.last_update = now;
    }

    // A spill event to update the multi-armed bandit algorithm.
    fn add_bandit_spill_event(
        &mut self,
        n_bytes: u64,
        spill_time: f64,
        spilled_time: f64,
        unspill_time: f64,
    ) {
        let r = n_bytes as f64 * spilled_time;
        let t = spill_time + unspill_time;

        self.bandit_weight += 1.0;
        self.bandit_r_sum += r;
        self.bandit_rr_sum += r * r;
        self.bandit_t_sum += t;
        self.bandit_tt_sum += t * t;
        self.bandit_rt_sum += r * t;
    }

    fn sample_spill_score<R: Rng>(&mut self, rng: &mut R) -> f64 {
        // Take into account how often we've tried to inspect this context and
        // didn't find anything to spill.
        if self.bandit_spill_explore_weight >= EXPLORED_WEIGHT_THRESHOLD {
            // Bernoulli-Thompson sampling of a probability.
            let alpha = 1.0 + self.bandit_spill_explore_success.max(0.0);
            let beta = 1.0
                + (self.bandit_spill_explore_weight - self.bandit_spill_explore_success).max(0.0);
            let p = rand_distr::Beta::new(alpha, beta).unwrap().sample(rng);
            if !rng.random_bool(p) {
                return 0.0;
            }
        }

        let mut weight = self.bandit_weight;
        let mut r_sum = self.bandit_r_sum;
        let mut rr_sum = self.bandit_rr_sum;
        let mut t_sum = self.bandit_t_sum;
        let mut tt_sum = self.bandit_tt_sum;
        let mut rt_sum = self.bandit_rt_sum;

        if self.active_spills > 0 {
            // We have active spills but there are three problems:
            //
            //  1. We don't know how long these spills will go on.
            //  2. We don't know the correlation between spill time and relief.
            //  3. We have no idea how long unspilling will take, as that hasn't happened yet.
            //
            // We will assume that these spills get unspilled right now, and make the assumption
            // that IO time is 1:1 correlated with size, using the total spill time so far as
            // multiplier.

            let w = self.active_spills as f64;
            let b = self.active_spills_bytes as f64;
            let r = self.active_spills_bytes_ns as f64 / NANOSECONDS_IN_SECOND as f64;
            let t = self.active_spills_io_time_ns as f64 / NANOSECONDS_IN_SECOND as f64;
            let io_sec_per_byte = t / b;

            let rr = self.active_spills_dp_rr + r * (r / w);
            let bb = self.active_spills_dp_bb + b * (b / w);
            let rb = self.active_spills_dp_rb + r * (b / w);

            weight += w;
            r_sum += r;
            rr_sum += rr;
            t_sum += t;
            tt_sum += io_sec_per_byte * io_sec_per_byte * bb;
            rt_sum += io_sec_per_byte * rb;
        }

        if weight < EXPLORED_WEIGHT_THRESHOLD {
            return UNEXPLORED_SCORE;
        }

        // Calculate means and covariance matrix.
        let inv_weight = 1.0 / weight;
        let bessel = weight / (weight - 1.0);
        let mean_r = r_sum * inv_weight;
        let mean_t = t_sum * inv_weight;
        let var_r = bessel * (rr_sum * inv_weight - mean_r * mean_r).max(0.0);
        let var_t = bessel * (tt_sum * inv_weight - mean_t * mean_t).max(0.0);
        let cov_rt = bessel * (rt_sum * inv_weight - mean_r * mean_t);
        let std_r = var_r.sqrt();
        let std_t = var_t.sqrt();

        loop {
            let z1: f64 = rand_distr::StandardNormal.sample(rng);
            let z2: f64 = rand_distr::StandardNormal.sample(rng);

            let (r, t);
            if std_r > 0.0 && std_t > 0.0 {
                // Sample from bivariate distribution.
                let rho = (cov_rt / (std_r * std_t)).clamp(-1.0, 1.0);
                r = mean_r + std_r * z1;
                t = mean_t + std_t * (rho * z1 + (1.0 - rho * rho).sqrt() * z2);
            } else {
                // At least one variance is zero, just independent sampling.
                r = mean_r + std_r * z1;
                t = mean_t + std_t * z2;
            }

            if r >= 0.0 && t >= 0.0 {
                return r / (BASE_IO_TIME + t);
            }
        }
    }

    fn sample_prefetch_score<R: Rng>(&mut self, rng: &mut R) -> f64 {
        // Take into account how often we've tried to inspect this context and
        // didn't find anything to prefetch.
        if self.bandit_prefetch_explore_weight >= EXPLORED_WEIGHT_THRESHOLD {
            // Bernoulli-Thompson sampling of a probability.
            let alpha = 1.0 + self.bandit_prefetch_explore_success.max(0.0);
            let beta = 1.0
                + (self.bandit_prefetch_explore_weight - self.bandit_prefetch_explore_success)
                    .max(0.0);
            let p = rand_distr::Beta::new(alpha, beta).unwrap().sample(rng);
            if !rng.random_bool(p) {
                return 0.0;
            }
        }

        let weight =
            self.bandit_non_prefetch_unspill_weight + 0.2 * self.bandit_spilled_drain_weight;

        // Efraimidis-Spirakis weighted random sampling.
        rng.random::<f64>().powf(1.0 / (1.0 + weight))
    }

    fn print_metrics(&self) {
        let name = &self.name;
        let relief = self.spilled_byte_seconds / (1000.0 * 1000.0);
        let spill_io = Duration::from_secs_f64(self.spill_time);
        let unspill_io = Duration::from_secs_f64(self.unspill_time);
        let spills_tot = self.successful_spills + self.failed_spills;
        let spills_succ = 100.0 * self.successful_spills as f64 / spills_tot as f64;
        let spill_explore_tot = self.total_spill_explorations;
        let spill_explore_succ =
            100.0 * self.successful_spill_explorations as f64 / spill_explore_tot as f64;
        let prefetch_explore_tot = self.total_prefetch_explorations;
        let prefetch_explore_succ =
            100.0 * self.successful_prefetch_explorations as f64 / prefetch_explore_tot as f64;

        eprintln!(
            "spill_stats({name}): \
            relief_mb_s({relief:.2}), \
            io(spill={spill_io:.2?}, unspill={unspill_io:.2?}), \
            spill(succ={spills_succ:.1}%, n={spills_tot}), \
            spill_explore(succ={spill_explore_succ:.1}%, n={spill_explore_tot}), \
            prefetch_explore(succ={prefetch_explore_succ:.1}%, n={prefetch_explore_tot})"
        )
    }
}

impl Default for Statistics {
    fn default() -> Self {
        Self {
            name: PlSmallStr::EMPTY,
            metrics: None,

            spilled_byte_seconds: 0.0,
            spill_time: 0.0,
            unspill_time: 0.0,
            successful_spills: 0,
            failed_spills: 0,
            successful_spill_explorations: 0,
            total_spill_explorations: 0,
            successful_prefetch_explorations: 0,
            total_prefetch_explorations: 0,

            bandit_weight: 0.0,
            bandit_r_sum: 0.0,
            bandit_rr_sum: 0.0,
            bandit_t_sum: 0.0,
            bandit_tt_sum: 0.0,
            bandit_rt_sum: 0.0,

            bandit_spill_explore_weight: 0.0,
            bandit_spill_explore_success: 0.0,
            bandit_prefetch_explore_weight: 0.0,
            bandit_prefetch_explore_success: 0.0,

            bandit_non_prefetch_unspill_weight: 0.0,
            bandit_spilled_drain_weight: 0.0,

            active_spills: 0,
            active_spills_io_time_ns: 0,
            active_spills_bytes_ns: 0,
            active_spills_bytes: 0,

            active_spills_dp_rr: 0.0,
            active_spills_dp_bb: 0.0,
            active_spills_dp_rb: 0.0,

            last_update: Instant::now(),
        }
    }
}
