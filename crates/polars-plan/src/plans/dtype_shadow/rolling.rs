use polars_compute::rolling::{RollingFnParams, RollingRankMethod};
#[cfg(feature = "rolling_window")]
use polars_core::prelude::RollingOptionsFixedWindow;
use polars_core::prelude::{DataType, IDX_DTYPE, TimeUnit};
#[cfg(feature = "rolling_window_by")]
use polars_defs::time::group_by::ClosedWindow;
#[cfg(feature = "rolling_window_by")]
use polars_defs::time::rolling::RollingOptionsDynamicWindow;
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed, unsupported};
use serde_json::{Value, json};

#[cfg(feature = "rolling_window")]
use crate::prelude::RollingFunction;
#[cfg(feature = "rolling_window_by")]
use crate::prelude::RollingFunctionBy;

#[cfg(feature = "rolling_window")]
pub(super) fn infer(
    f: &RollingFunction,
    options: &RollingOptionsFixedWindow,
    inputs: &[Operand],
) -> Result<DataType, Diagnostic> {
    use RollingFunction::*;

    #[cfg(feature = "cov")]
    if let CorrCov {
        corr_cov_options,
        is_corr,
    } = f
    {
        let [x, y] = inputs else {
            return Err(malformed(
                "expected two rolling correlation/covariance operands",
            ));
        };
        check_fixed_window(options)?;
        if *is_corr && corr_cov_options.ddof.is_some() {
            return Err(invalid("rolling_corr does not take ddof").at("ddof"));
        }
        let (x, y) = (typed(x, 0)?, typed(y, 1)?);
        use DataType::*;
        return match (x, y) {
            (Float16, Float16) => Ok(Float16),
            (Float16 | Float32, Float16 | Float32) => Ok(Float32),
            (Float16 | Float32 | Float64, Float16 | Float32 | Float64) => Ok(Float64),
            (x, y) if x.is_integer() && y.is_integer() => Ok(Float64),
            _ => Err(unsupported(
                "rolling correlation/covariance coercion outside covered pairs",
            )),
        };
    }

    let [input] = inputs else {
        return Err(malformed("expected one fixed rolling operand"));
    };
    check_fixed_window(options)?;
    let dt = typed(input, 0)?;
    match f {
        Min | Max => extrema(dt),
        Sum => sum(dt),
        Mean => moment(dt, true),
        Quantile => {
            check_quantile(options.fn_params)?;
            moment(dt, true)
        },
        Var | Std => moment(dt, false),
        Rank => rank(dt, options.fn_params),
        #[cfg(feature = "moment")]
        Skew | Kurtosis if dt.is_primitive_numeric() => moment(dt, false),
        #[cfg(feature = "moment")]
        Skew | Kurtosis => {
            Err(invalid("rolling skew/kurtosis require primitive numeric input").operand(0))
        },
        Map(_) => Err(unsupported("rolling callback is outside the dtype oracle")),
        #[cfg(feature = "cov")]
        CorrCov { .. } => unreachable!(),
    }
}

#[cfg(feature = "rolling_window_by")]
pub(super) fn infer_by(
    f: &RollingFunctionBy,
    options: &RollingOptionsDynamicWindow,
    inputs: &[Operand],
) -> Result<DataType, Diagnostic> {
    use DataType::*;
    use RollingFunctionBy::*;

    let [input, by] = inputs else {
        return Err(malformed("expected a value and an index for rolling-by"));
    };
    let (dt, by) = (typed(input, 0)?, typed(by, 1)?);
    let index_duration = match by {
        Int32 | Int64 | UInt32 | UInt64 => true,
        Date | Datetime(..) => false,
        _ => return Err(invalid("unsupported rolling-by index dtype").operand(1)),
    };
    let window = options.window_size;
    if window.is_zero() || window.negative {
        return Err(invalid("rolling-by window must be strictly positive").at("window_size"));
    }
    if window.parsed_int != index_duration {
        return Err(
            invalid("rolling-by duration units must match the index dtype").at("window_size"),
        );
    }

    match f {
        MinBy | MaxBy => extrema(dt),
        SumBy => sum(dt),
        MeanBy => moment(dt, true),
        QuantileBy => {
            check_quantile(options.fn_params)?;
            moment(dt, true)
        },
        VarBy | StdBy => moment(dt, false),
        RankBy => {
            if !matches!(
                options.closed_window,
                ClosedWindow::Right | ClosedWindow::Both
            ) {
                return Err(invalid("rolling rank requires a right-closed window").at("closed"));
            }
            rank(dt, options.fn_params)
        },
    }
}

fn typed(arg: &Operand, index: usize) -> Result<&DataType, Diagnostic> {
    let Operand::Typed(dt) = arg else {
        return Err(unsupported("rolling needs an independently typed operand").operand(index));
    };
    Ok(dt)
}

#[cfg(feature = "rolling_window")]
fn check_fixed_window(options: &RollingOptionsFixedWindow) -> Result<(), Diagnostic> {
    if options.window_size == 0 {
        return Err(
            unsupported("zero-width fixed rolling windows are not covered").at("window_size"),
        );
    }
    if options.min_samples > options.window_size {
        return Err(invalid("min_samples exceeds rolling window size").at("min_samples"));
    }
    // Weighted kernels cannot be selected safely from dtype alone for nullable input.
    if options.weights.is_some() {
        return Err(unsupported("weighted rolling depends on the input's nulls").at("weights"));
    }
    Ok(())
}

fn extrema(dt: &DataType) -> Result<DataType, Diagnostic> {
    if dt.is_primitive_numeric() || dt.is_bool() || dt.is_temporal() {
        Ok(dt.clone())
    } else {
        Err(
            invalid("rolling extrema require primitive numeric, boolean or temporal input")
                .operand(0),
        )
    }
}

fn sum(dt: &DataType) -> Result<DataType, Diagnostic> {
    use DataType::*;

    match dt {
        Boolean => Ok(IDX_DTYPE),
        Int8 | Int16 | UInt8 | UInt16 => Ok(Int64),
        _ if dt.is_primitive_numeric() => Ok(dt.clone()),
        _ => Err(
            invalid("unweighted rolling sum requires primitive numeric or boolean input")
                .operand(0),
        ),
    }
}

fn moment(dt: &DataType, temporal: bool) -> Result<DataType, Diagnostic> {
    use DataType::*;

    match dt {
        Float16 | Float32 | Float64 => Ok(dt.clone()),
        Date if temporal => Ok(Datetime(TimeUnit::Microseconds, None)),
        Datetime(..) | Duration(_) | Time if temporal => Ok(dt.clone()),
        _ if dt.is_numeric() || dt.is_bool() || dt.is_null() => Ok(Float64),
        _ => Err(invalid("input dtype outside the rolling moment domain").operand(0)),
    }
}

fn rank(dt: &DataType, params: Option<RollingFnParams>) -> Result<DataType, Diagnostic> {
    let Some(RollingFnParams::Rank { method, .. }) = params else {
        return Err(malformed("expected rolling rank parameters").at("fn_params"));
    };
    extrema(dt)?;
    Ok(if method == RollingRankMethod::Average {
        DataType::Float64
    } else {
        IDX_DTYPE
    })
}

fn check_quantile(params: Option<RollingFnParams>) -> Result<(), Diagnostic> {
    let Some(RollingFnParams::Quantile(params)) = params else {
        return Err(malformed("expected rolling quantile parameters").at("fn_params"));
    };
    if !(0.0..=1.0).contains(&params.prob) {
        return Err(invalid("rolling quantile must be between zero and one").at("quantile"));
    }
    Ok(())
}

#[cfg(feature = "rolling_window")]
pub(super) fn parameters(f: &RollingFunction, options: &RollingOptionsFixedWindow) -> Value {
    let params = json!({
        "window_size": options.window_size,
        "min_samples": options.min_samples,
        "center": options.center,
        "weights": options.weights,
        "fn_params": fn_parameters(options.fn_params),
    });
    #[cfg(feature = "cov")]
    if let RollingFunction::CorrCov {
        corr_cov_options,
        is_corr,
    } = f
    {
        let mut params = params;
        params["ddof"] = json!(corr_cov_options.ddof);
        params["is_corr"] = json!(is_corr);
        return params;
    }
    #[cfg(not(feature = "cov"))]
    let _ = f;
    params
}

#[cfg(feature = "rolling_window_by")]
pub(super) fn parameters_by(options: &RollingOptionsDynamicWindow) -> Value {
    let window = options.window_size;
    json!({
        "window_size": {
            "months": window.months(),
            "weeks": window.weeks(),
            "days": window.days(),
            "nanoseconds": window.nanoseconds(),
            "parsed_int": window.parsed_int,
            "negative": window.negative,
        },
        "min_samples": options.min_samples,
        "closed": <&'static str>::from(options.closed_window),
        "fn_params": fn_parameters(options.fn_params),
    })
}

fn fn_parameters(params: Option<RollingFnParams>) -> Value {
    match params {
        Some(RollingFnParams::Quantile(params)) => json!({
            "quantile": params.prob,
            "interpolation": <&'static str>::from(params.method),
        }),
        Some(RollingFnParams::Var(params)) => json!({"ddof": params.ddof}),
        Some(RollingFnParams::Rank { method, seed }) => {
            json!({"method": <&'static str>::from(method), "seed": seed})
        },
        Some(RollingFnParams::Skew { bias }) => json!({"bias": bias}),
        Some(RollingFnParams::Kurtosis { fisher, bias }) => json!({"fisher": fisher, "bias": bias}),
        None => Value::Null,
    }
}
