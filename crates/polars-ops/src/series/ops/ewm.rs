use std::borrow::Cow;

pub use polars_compute::ewm::EWMOptions;
use polars_core::prelude::*;

fn check_alpha(alpha: f64) -> PolarsResult<()> {
    polars_ensure!((0.0..=1.0).contains(&alpha), ComputeError: "alpha must be in [0; 1], got {}", alpha);
    Ok(())
}

macro_rules! dispatch_ewm_kernel {
    ($s:expr, $kernel:ident, $options:expr) => {{
        use polars_compute::ewm::$kernel as kernel;
        let result = match $s.dtype() {
            #[cfg(feature = "dtype-f16")]
            DataType::Float16 => kernel($s.f16()?.iter(), $options).boxed(),
            DataType::Float32 => kernel($s.f32()?.iter(), $options).boxed(),
            DataType::Float64 => kernel($s.f64()?.iter(), $options).boxed(),
            dt => polars_bail!(opq = $kernel, dt),
        };
        Series::try_from(($s.name().clone(), result))
    }};
}

pub fn ewm_mean(s: &Series, options: EWMOptions) -> PolarsResult<Series> {
    check_alpha(options.alpha)?;
    dispatch_ewm_kernel!(s, ewm_mean, options)
}

pub fn ewm_sum(s: &Series, options: EWMOptions) -> PolarsResult<Series> {
    check_alpha(options.alpha)?;
    dispatch_ewm_kernel!(s, ewm_sum, options)
}

fn variance_input(s: &Series) -> PolarsResult<Cow<'_, Series>> {
    match s.dtype() {
        #[cfg(feature = "dtype-f16")]
        DataType::Float16 => Ok(Cow::Borrowed(s)),
        DataType::Float32 | DataType::Float64 => Ok(Cow::Borrowed(s)),
        _ => Ok(Cow::Owned(s.cast(&DataType::Float64)?)),
    }
}

pub fn ewm_std(s: &Series, options: EWMOptions) -> PolarsResult<Series> {
    check_alpha(options.alpha)?;
    let s = variance_input(s)?;
    dispatch_ewm_kernel!(s, ewm_std, options)
}

pub fn ewm_var(s: &Series, options: EWMOptions) -> PolarsResult<Series> {
    check_alpha(options.alpha)?;
    let s = variance_input(s)?;
    dispatch_ewm_kernel!(s, ewm_var, options)
}
