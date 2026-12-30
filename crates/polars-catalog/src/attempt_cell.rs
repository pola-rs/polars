use std::sync::{Arc, Mutex, OnceLock};

use polars_error::PolarsResult;

/// A value made on first use. Calls that wait for an attempt share its error, and the next call
/// tries again. A successful attempt is kept.
pub struct AttemptCell<T> {
    /// The last attempt, which the calls that wait for it hold too.
    attempt: Mutex<Arc<OnceLock<PolarsResult<T>>>>,
}

impl<T> Default for AttemptCell<T> {
    fn default() -> Self {
        Self {
            attempt: Mutex::default(),
        }
    }
}

impl<T: Clone> AttemptCell<T> {
    /// The value, if an attempt made it.
    pub fn get(&self) -> Option<T> {
        self.attempt.lock().unwrap().get()?.clone().ok()
    }

    /// The value, made with `make` unless an attempt made it. Blocking while another call makes
    /// it.
    pub fn get_or_try_init(&self, make: impl FnOnce() -> PolarsResult<T>) -> PolarsResult<T> {
        self.attempt().get_or_init(make).clone()
    }

    /// The last attempt, or a new one if it failed.
    fn attempt(&self) -> Arc<OnceLock<PolarsResult<T>>> {
        let mut attempt = self.attempt.lock().unwrap();
        if matches!(attempt.get(), Some(Err(_))) {
            *attempt = Arc::default();
        }
        attempt.clone()
    }
}

#[cfg(test)]
mod tests {
    use polars_error::polars_bail;

    use super::*;

    #[test]
    fn a_waiting_call_shares_the_error_and_a_later_call_retries() {
        let cell = AttemptCell::<u8>::default();
        let fail = || -> PolarsResult<u8> { polars_bail!(ComputeError: "no access") };
        // A call that came before the first attempt finished.
        let waiting = cell.attempt();
        assert!(cell.get_or_try_init(fail).is_err());
        assert!(cell.get().is_none());
        // A call that came after it tries again, and its value is kept.
        assert_eq!(cell.get_or_try_init(|| Ok(1)).unwrap(), 1);
        assert_eq!(cell.get_or_try_init(fail).unwrap(), 1);
        assert!(waiting.get_or_init(|| Ok(2)).is_err());
    }
}
