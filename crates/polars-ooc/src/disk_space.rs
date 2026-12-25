use std::cell::Cell;
use std::path::Path;
use std::sync::LazyLock;
use std::time::{Duration, Instant};

use crate::spill_file::SPILL_DIR;

/// The fraction of the space available in the spill directory that is used as
/// the disk budget when `POLARS_OOC_DISK_BUDGET_MB` is not set.
const DEFAULT_DISK_BUDGET_FRACTION: f64 = 0.8;

/// The disk budget when `POLARS_OOC_DISK_BUDGET_MB` is not set and the space
/// available in the spill directory is unknown.
const FALLBACK_DISK_BUDGET_BYTES: u64 = 64 * 1000 * 1000 * 1000;

const AVAILABLE_SPACE_REFRESH_INTERVAL: Duration = Duration::from_millis(100);

/// The space available to this process on the disk holding `path`, or `None`
/// if it can't be determined.
#[cfg(not(target_family = "wasm"))]
fn available_space(path: &Path) -> Option<u64> {
    fs4::available_space(path).ok()
}

#[cfg(target_family = "wasm")]
fn available_space(_path: &Path) -> Option<u64> {
    None
}

/// The most bytes this process may have spilled at once.
pub(crate) fn disk_budget_bytes() -> u64 {
    static DEFAULT_DISK_BUDGET: LazyLock<u64> = LazyLock::new(|| {
        let budget = available_space(&SPILL_DIR).map_or(FALLBACK_DISK_BUDGET_BYTES, |available| {
            (available as f64 * DEFAULT_DISK_BUDGET_FRACTION) as u64
        });
        if polars_config::config().verbose() {
            eprintln!("[ooc] disk budget: {budget} bytes");
        }
        budget
    });
    polars_config::config()
        .ooc_disk_budget_bytes()
        .unwrap_or_else(|| *DEFAULT_DISK_BUDGET)
}

thread_local! {
    /// When the available space in the spill directory was measured, and that
    /// space less what this thread has spilled since.
    static CACHED_AVAILABLE_SPACE: Cell<Option<(Instant, Option<u64>)>> = const { Cell::new(None) };
}

/// Whether writing `size` bytes to the spill directory leaves at least
/// `POLARS_OOC_MIN_FREE_DISK_MB` available.
pub(crate) fn has_free_space_for(size: u64) -> bool {
    let min_free = polars_config::config().ooc_min_free_disk_bytes();
    let fits =
        |available: Option<u64>| available.is_none_or(|a| a.saturating_sub(size) >= min_free);

    let mut cached = CACHED_AVAILABLE_SPACE
        .get()
        .filter(|(measured_at, _)| measured_at.elapsed() < AVAILABLE_SPACE_REFRESH_INTERVAL);
    // Measure again if the cached value is stale or says there is no room.
    if !cached.is_some_and(|(_, available)| fits(available)) {
        cached = Some((Instant::now(), available_space(&SPILL_DIR)));
    }
    let (measured_at, available) = cached.unwrap();
    if !fits(available) {
        return false;
    }

    CACHED_AVAILABLE_SPACE.set(Some((
        measured_at,
        available.map(|a| a.saturating_sub(size)),
    )));
    true
}
