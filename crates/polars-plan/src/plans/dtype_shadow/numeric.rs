#[cfg(feature = "dtype-decimal")]
use polars_compute::decimal::DEC128_MAX_PREC;
use polars_core::prelude::DataType;
use polars_core::utils::materialize_dyn_int;
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed, unsupported};
use serde_json::{Value, json};

use crate::dsl::FunctionExpr as F;
#[cfg(feature = "dtype-decimal")]
use crate::dsl::TruncArithOp;

pub(super) fn name(f: &F) -> Option<&'static str> {
    Some(match f {
        #[cfg(feature = "abs")]
        F::Abs => "abs",
        F::Negate => "negate",
        #[cfg(feature = "sign")]
        F::Sign => "sign",
        #[cfg(feature = "dtype-decimal")]
        F::DecimalArith { op, .. } => op.name(),
        F::TruncArith(op) => op.name(),
        #[cfg(feature = "round_series")]
        F::Round { .. } => "round",
        #[cfg(feature = "round_series")]
        F::RoundSF { .. } => "round_sig_figs",
        #[cfg(feature = "round_series")]
        F::Truncate { .. } => "truncate",
        #[cfg(feature = "round_series")]
        F::Floor => "floor",
        #[cfg(feature = "round_series")]
        F::Ceil => "ceil",
        #[cfg(feature = "round_series")]
        F::Clip { has_min, has_max } => match (has_min, has_max) {
            (true, false) => "clip_min",
            (false, true) => "clip_max",
            _ => "clip",
        },
        #[cfg(feature = "log")]
        F::Entropy { .. } => "entropy",
        #[cfg(feature = "log")]
        F::XLogY { .. } => "x_log_y",
        #[cfg(feature = "log")]
        F::Log => "log",
        #[cfg(feature = "log")]
        F::Log1p => "log1p",
        #[cfg(feature = "log")]
        F::Exp => "exp",
        #[cfg(feature = "log")]
        F::Erf => "erf",
        #[cfg(feature = "log")]
        F::Erfc => "erfc",
        F::UpperBound => "upper_bound",
        F::LowerBound => "lower_bound",
        _ => return None,
    })
}

pub(super) fn parameters(f: &F) -> Value {
    match f {
        #[cfg(feature = "dtype-decimal")]
        F::DecimalArith { scale, .. } => json!({"scale": scale}),
        #[cfg(feature = "round_series")]
        F::Round { decimals, mode } => {
            json!({"decimals": decimals, "mode": <&'static str>::from(mode)})
        },
        #[cfg(feature = "round_series")]
        F::RoundSF { digits } => json!({"digits": digits}),
        #[cfg(feature = "round_series")]
        F::Truncate { decimals } => json!({"decimals": decimals}),
        #[cfg(feature = "round_series")]
        F::Clip { has_min, has_max } => json!({"has_min": has_min, "has_max": has_max}),
        #[cfg(feature = "log")]
        F::Entropy { base, normalize } => json!({"base": log_base(*base), "normalize": normalize}),
        #[cfg(feature = "log")]
        F::XLogY { base } => json!({"base": log_base(*base)}),
        _ => json!({}),
    }
}

pub(super) fn infer(f: &F, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use DataType::*;
    match f {
        #[cfg(feature = "abs")]
        F::Abs => {
            let dt = unary(inputs)?;
            if dt.is_numeric() || dt.is_duration() {
                Ok(dt)
            } else {
                Err(invalid("expected a numeric or Duration operand").operand(0))
            }
        },
        F::Negate => {
            let dt = unary(inputs)?;
            match dt {
                Int8 | Int16 | Int32 | Int64 | Float16 | Float32 | Float64 | Duration(_) => Ok(dt),
                #[cfg(feature = "dtype-decimal")]
                Decimal(..) => Ok(dt),
                _ => Err(invalid("negation is not implemented for this dtype").operand(0)),
            }
        },
        #[cfg(feature = "sign")]
        F::Sign => match numeric(unary(inputs)?, 0)? {
            #[cfg(feature = "dtype-decimal")]
            Decimal(p, s) => Ok(Decimal(p.max(s + 1).min(DEC128_MAX_PREC), s)),
            dt => Ok(dt),
        },
        #[cfg(feature = "dtype-decimal")]
        F::DecimalArith { scale, .. } => {
            let (l, r) = binary(inputs)?;
            if *scale > DEC128_MAX_PREC {
                return Err(invalid("decimal result scale exceeds maximum precision").at("scale"));
            }
            decimal_inputs(&l, &r)?;
            Ok(Decimal(DEC128_MAX_PREC, *scale))
        },
        F::TruncArith(_op) => {
            let (l, r) = binary(inputs)?;
            #[cfg(feature = "dtype-decimal")]
            if l.is_decimal() || r.is_decimal() {
                decimal_inputs(&l, &r)?;
                let scale = match _op {
                    TruncArithOp::Rem => decimal_scale(&l).max(decimal_scale(&r)),
                    TruncArithOp::IntDiv => 0,
                };
                return Ok(Decimal(DEC128_MAX_PREC, scale));
            }
            if l == r && l.is_primitive_numeric() {
                Ok(l)
            } else {
                Err(invalid(
                    "truncating arithmetic requires operands of one primitive numeric dtype",
                ))
            }
        },
        #[cfg(feature = "round_series")]
        F::Round {
            decimals: _decimals,
            mode: _mode,
        } => {
            let dt = numeric(unary(inputs)?, 0)?;
            #[cfg(feature = "dtype-decimal")]
            if let Decimal(p, s) = dt
                && s > *_decimals as usize
                && *_mode != polars_defs::expr::RoundMode::ToZero
            {
                return Ok(Decimal((p + 1).min(DEC128_MAX_PREC), s));
            }
            Ok(dt)
        },
        #[cfg(feature = "round_series")]
        F::RoundSF { digits } => {
            let dt = numeric(unary(inputs)?, 0)?;
            if *digits < 1 {
                return Err(invalid("significant digits must be positive").at("digits"));
            }
            match dt {
                #[cfg(feature = "dtype-decimal")]
                Decimal(p, s) => Ok(Decimal((p + 1).min(DEC128_MAX_PREC), s)),
                dt => Ok(dt),
            }
        },
        #[cfg(feature = "round_series")]
        F::Floor | F::Ceil => match numeric(unary(inputs)?, 0)? {
            #[cfg(feature = "dtype-decimal")]
            Decimal(p, s) if s > 0 => Ok(Decimal((p + 1).min(DEC128_MAX_PREC), s)),
            dt => Ok(dt),
        },
        #[cfg(feature = "round_series")]
        F::Truncate { .. } => numeric(unary(inputs)?, 0),
        #[cfg(feature = "round_series")]
        F::Clip { has_min, has_max } => clip(inputs, *has_min, *has_max),
        #[cfg(feature = "log")]
        F::Entropy { .. } | F::Log1p | F::Exp | F::Erf | F::Erfc => {
            let dt = numeric_or_bool(unary(inputs)?, 0)?;
            if matches!(f, F::Erf | F::Erfc) && !cfg!(feature = "nightly") {
                return Err(unsupported("error functions require the nightly kernel"));
            }
            Ok(if dt.is_float() { dt } else { Float64 })
        },
        #[cfg(feature = "log")]
        F::Log => {
            let (l, r) = binary(inputs)?;
            let l = numeric_or_bool(l, 0)?;
            let r = numeric_or_bool(r, 1)?;
            Ok(if l.is_float() {
                l
            } else if r.is_float() {
                r
            } else {
                Float64
            })
        },
        #[cfg(feature = "log")]
        F::XLogY { .. } => {
            let (l, r) = binary(inputs)?;
            let l = numeric_or_bool(l, 0)?;
            let r = numeric_or_bool(r, 1)?;
            match (l, r) {
                (Float16, Float16) => Ok(Float16),
                (Float16, Float32) | (Float32, Float16 | Float32) => Ok(Float32),
                (Float64, Float16 | Float32 | Float64) | (Float16 | Float32, Float64) => {
                    Ok(Float64)
                },
                (l, r) if l == r => Ok(Float64),
                _ => Err(unsupported("mixed x_log_y coercion is not modeled")),
            }
        },
        F::UpperBound | F::LowerBound => {
            let dt = unary(inputs)?;
            if dt.is_numeric() || dt.is_temporal() {
                Ok(dt.to_physical())
            } else {
                Err(unsupported("physical bound dtype is not modeled").operand(0))
            }
        },
        _ => Err(unsupported("not a standalone numeric function")),
    }
}

fn input_dtype(input: &Operand, index: usize) -> Result<DataType, Diagnostic> {
    let dt = match input {
        Operand::Typed(dt) => dt.clone(),
        Operand::IntLiteral(v) => {
            let dt = materialize_dyn_int(*v).dtype();
            if dt.is_null() {
                return Err(unsupported("integer literal width is not enabled").operand(index));
            }
            dt
        },
    };
    if dt == DataType::Float16 && !cfg!(feature = "dtype-f16") {
        return Err(unsupported("Float16 kernels are not enabled").operand(index));
    }
    Ok(dt)
}

fn unary(inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    let [input] = inputs else {
        return Err(malformed("expected one numeric operand"));
    };
    input_dtype(input, 0)
}

fn binary(inputs: &[Operand]) -> Result<(DataType, DataType), Diagnostic> {
    let [l, r] = inputs else {
        return Err(malformed("expected two numeric operands"));
    };
    Ok((input_dtype(l, 0)?, input_dtype(r, 1)?))
}

#[cfg(any(feature = "sign", feature = "round_series", feature = "log"))]
fn numeric(dt: DataType, index: usize) -> Result<DataType, Diagnostic> {
    if dt.is_numeric() {
        Ok(dt)
    } else {
        Err(invalid("expected a numeric operand").operand(index))
    }
}

#[cfg(feature = "log")]
fn numeric_or_bool(dt: DataType, index: usize) -> Result<DataType, Diagnostic> {
    if dt.is_bool() {
        Ok(dt)
    } else {
        numeric(dt, index)
    }
}

#[cfg(feature = "log")]
fn log_base(base: f64) -> Value {
    if base.is_finite() {
        json!(base)
    } else {
        json!(base.to_string())
    }
}

#[cfg(feature = "dtype-decimal")]
fn decimal_inputs(l: &DataType, r: &DataType) -> Result<(), Diagnostic> {
    for (i, dt) in [l, r].into_iter().enumerate() {
        if !(dt.is_decimal() || dt.is_integer()) {
            return Err(invalid("expected an integer or Decimal operand").operand(i));
        }
    }
    if !(l.is_decimal() || r.is_decimal()) {
        return Err(invalid("expected at least one Decimal operand"));
    }
    Ok(())
}

#[cfg(feature = "dtype-decimal")]
fn decimal_scale(dt: &DataType) -> usize {
    match dt {
        DataType::Decimal(_, s) => *s,
        _ => 0,
    }
}

#[cfg(feature = "round_series")]
fn clip(inputs: &[Operand], has_min: bool, has_max: bool) -> Result<DataType, Diagnostic> {
    let n = usize::from(has_min) + usize::from(has_max);
    if n == 0 || inputs.len() != n + 1 {
        return Err(malformed("clip bounds do not match operands"));
    }
    let input = input_dtype(&inputs[0], 0)?;
    if !(input.is_numeric() || input.is_temporal()) {
        return Err(unsupported("clip receiver domain is not modeled").operand(0));
    }
    for (i, bound) in inputs.iter().enumerate().skip(1) {
        let bound = input_dtype(bound, i)?;
        if !(bound == input
            || bound.is_null()
            || (bound.is_primitive_numeric() && input.is_primitive_numeric()))
        {
            return Err(unsupported("clip bound cast is not modeled").operand(i));
        }
    }
    Ok(input)
}
