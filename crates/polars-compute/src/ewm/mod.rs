pub mod cov;
pub mod mean;
pub mod options;
pub mod partition;
pub mod sum;
pub use cov::{EwmCovState, EwmStdState, EwmVarState, ewm_std, ewm_var};
pub use mean::{EwmMeanState, ewm_mean};
use num_traits::{AsPrimitive, Float};
pub use options::EWMOptions;
use polars_arrow::array::{Array, PrimitiveArray};
use polars_arrow::datatypes::ArrowDataType;
use polars_arrow::types::NativeType;
pub use sum::{EwmSumState, ewm_sum};

/// Keep the recurrence in f64 and round only the emitted values, never the running state.
trait EwmKernel {
    fn update_iter(
        &mut self,
        values: impl Iterator<Item = Option<f64>>,
    ) -> impl Iterator<Item = Option<f64>>;

    fn apply<T>(&mut self, values: impl IntoIterator<Item = Option<T>>) -> PrimitiveArray<T>
    where
        T: NativeType + Float + Into<f64>,
        f64: AsPrimitive<T>,
    {
        self.update_iter(values.into_iter().map(|v| v.map(Into::into)))
            .map(|v| v.map(AsPrimitive::as_))
            .collect()
    }
}

pub trait EwmStateUpdate {
    fn ewm_state_update(&mut self, values: &dyn Array) -> Box<dyn Array>;
}

impl<K: EwmKernel> EwmStateUpdate for K {
    fn ewm_state_update(&mut self, values: &dyn Array) -> Box<dyn Array> {
        fn update<T>(state: &mut impl EwmKernel, values: &dyn Array) -> Box<dyn Array>
        where
            T: NativeType + Float + Into<f64>,
            f64: AsPrimitive<T>,
        {
            let values = values.as_any().downcast_ref::<PrimitiveArray<T>>().unwrap();
            state.apply(values.iter().map(|v| v.copied())).boxed()
        }

        match values.dtype() {
            #[cfg(feature = "dtype-f16")]
            ArrowDataType::Float16 => update::<polars_utils::float16::pf16>(self, values),
            ArrowDataType::Float32 => update::<f32>(self, values),
            ArrowDataType::Float64 => update::<f64>(self, values),
            dt => panic!("expected floating-point EWM input, got {dt:?}"),
        }
    }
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
