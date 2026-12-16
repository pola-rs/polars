use std::borrow::Cow;

pub use polars_compute::ewm::EWMOptions;
use polars_core::prelude::*;

fn check_alpha(alpha: f64) -> PolarsResult<()> {
    polars_ensure!((0.0..=1.0).contains(&alpha), ComputeError: "alpha must be in [0; 1], got {}", alpha);
    Ok(())
}

macro_rules! dispatch_ewm_kernel {
    ($s:expr, $kernel:ident, $($arg:expr),+ $(,)?) => {{
        use polars_compute::ewm::$kernel as kernel;
        let result = match $s.dtype() {
            #[cfg(feature = "dtype-f16")]
            DataType::Float16 => kernel($s.f16()?.iter(), $($arg),+).boxed(),
            DataType::Float32 => kernel($s.f32()?.iter(), $($arg),+).boxed(),
            DataType::Float64 => kernel($s.f64()?.iter(), $($arg),+).boxed(),
            dt => polars_bail!(opq = $kernel, dt),
        };
        Series::try_from(($s.name().clone(), result))
    }};
}

pub fn ewm_mean(s: &Series, options: EWMOptions) -> PolarsResult<Series> {
    check_alpha(options.alpha)?;
    dispatch_ewm_kernel!(
        s,
        ewm_mean,
        options.alpha,
        options.adjust,
        options.min_samples,
        options.ignore_nulls,
    )
}

pub fn ewm_sum(s: &Series, options: EWMOptions) -> PolarsResult<Series> {
    check_alpha(options.alpha)?;
    dispatch_ewm_kernel!(
        s,
        ewm_sum,
        options.alpha,
        options.min_samples,
        options.ignore_nulls,
    )
}

fn variance_input(s: &Series) -> PolarsResult<Cow<'_, Series>> {
    if s.dtype().is_float() {
        Ok(Cow::Borrowed(s))
    } else {
        Ok(Cow::Owned(s.cast(&DataType::Float64)?))
    }
}

pub fn ewm_std(s: &Series, options: EWMOptions) -> PolarsResult<Series> {
    check_alpha(options.alpha)?;
    let s = variance_input(s)?;
    dispatch_ewm_kernel!(
        s,
        ewm_std,
        options.alpha,
        options.adjust,
        options.bias,
        options.min_samples,
        options.ignore_nulls,
    )
}

pub fn ewm_var(s: &Series, options: EWMOptions) -> PolarsResult<Series> {
    check_alpha(options.alpha)?;
    let s = variance_input(s)?;
    dispatch_ewm_kernel!(
        s,
        ewm_var,
        options.alpha,
        options.adjust,
        options.bias,
        options.min_samples,
        options.ignore_nulls,
    )
}
