pub mod cov;
pub mod mean;
mod merge;
pub mod options;
pub mod sum;
pub use cov::{EwmCovState, EwmStdState, EwmVarState, ewm_std, ewm_var};
pub use mean::{EwmMeanState, ewm_mean};
pub use options::EWMOptions;
use polars_arrow::array::Array;
pub use sum::{EwmSumState, ewm_sum};
#[cfg(test)]
mod test_util;

pub trait EwmStateUpdate {
    fn ewm_state_update(&mut self, values: &dyn Array) -> Box<dyn Array>;
}

/// An ewm state whose partitions can be summarised separately and combined in order.
pub trait EwmMergeable: EwmStateUpdate + Clone {
    /// The same state without the bookkeeping for `combine`, to produce output from.
    type Plain: EwmStateUpdate;

    fn from_options(options: &EWMOptions) -> Self;

    /// Turns `self` into the state after its rows and then `other`'s, up to rounding, where `other`
    /// was run from empty with the same options.
    fn combine(&mut self, other: &Self);

    /// Advances the state over `values` without producing output.
    fn advance(&mut self, values: &dyn Array);

    fn into_plain(self) -> Self::Plain;
}

#[cfg(test)]
macro_rules! assert_allclose {
    ($xs:expr, $ys:expr, $tol:expr) => {
        assert!($xs.iter().zip($ys.iter()).all(|(x, z)| {
            match (x, z) {
                (Some(a), Some(b)) => (a - b).abs() < $tol,
                (None, None) => true,
                _ => false,
            }
        }));
    };
}

#[cfg(test)]
use assert_allclose;
