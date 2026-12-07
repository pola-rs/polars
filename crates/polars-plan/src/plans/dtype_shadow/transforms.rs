#[cfg(feature = "diff")]
use polars_core::prelude::TimeUnit;
use polars_core::prelude::{AnyValue, DataType};
#[cfg(feature = "cum_agg")]
use polars_core::prelude::{IDX_DTYPE, sum_output_dtype};
#[cfg(feature = "diff")]
use polars_core::series::ops::NullBehavior;
use polars_core::utils::{get_numeric_upcast_supertype_lossless, materialize_dyn_int};
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed, unsupported};
use serde_json::{Value, json};

use crate::dsl::FunctionExpr;
#[cfg(feature = "random")]
use crate::dsl::RandomMethod;

pub(super) fn describe(f: &FunctionExpr) -> Option<(&'static str, Value)> {
    use FunctionExpr as F;
    Some(match f {
        F::Shift => ("shift", json!({})),
        F::ShiftAndFill => ("shift_and_fill", json!({})),
        F::Append { upcast } => ("append", json!({"upcast": upcast})),
        F::DropNans => ("drop_nans", json!({})),
        F::DropNulls => ("drop_nulls", json!({})),
        F::Reverse => ("reverse", json!({})),
        F::Repeat => ("repeat", json!({})),
        #[cfg(feature = "repeat_by")]
        F::RepeatBy => ("repeat_by", json!({})),
        F::GatherEvery { n, offset } => ("gather_every", json!({"n": n, "offset": offset})),
        F::ExtendConstant => ("extend_constant", json!({})),
        F::SetSortedFlag(sorted) => (
            "set_sorted",
            json!({"descending": sorted.descending, "nulls_last": sorted.nulls_last}),
        ),
        #[cfg(feature = "dtype-array")]
        F::Reshape(dims) => (
            "reshape",
            json!({"dimensions": dims.iter().map(|dim| dim.get()).collect::<Vec<_>>()}),
        ),
        #[cfg(feature = "random")]
        F::Random { method, seed } => match method {
            RandomMethod::Shuffle => ("shuffle", json!({"seed": seed})),
            RandomMethod::Sample {
                is_fraction,
                with_replacement,
                shuffle,
            } => (
                "sample",
                json!({
                    "seed": seed, "is_fraction": is_fraction,
                    "with_replacement": with_replacement, "shuffle": shuffle,
                }),
            ),
        },
        #[cfg(feature = "diff")]
        F::Diff(behavior) => (
            "diff",
            json!({"null_behavior": match behavior {
                NullBehavior::Ignore => "ignore",
                NullBehavior::Drop => "drop",
            }}),
        ),
        #[cfg(feature = "pct_change")]
        F::PctChange => ("pct_change", json!({})),
        #[cfg(feature = "cum_agg")]
        F::CumCount { reverse } => ("cum_count", json!({"reverse": reverse})),
        #[cfg(feature = "cum_agg")]
        F::CumSum { reverse } => ("cum_sum", json!({"reverse": reverse})),
        #[cfg(feature = "cum_agg")]
        F::CumProd { reverse } => ("cum_prod", json!({"reverse": reverse})),
        #[cfg(feature = "cum_agg")]
        F::CumMin { reverse } => ("cum_min", json!({"reverse": reverse})),
        #[cfg(feature = "cum_agg")]
        F::CumMax { reverse } => ("cum_max", json!({"reverse": reverse})),
        _ => return None,
    })
}

pub(super) fn infer(f: &FunctionExpr, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use DataType::*;
    use FunctionExpr as F;
    let [first, rest @ ..] = inputs else {
        return Err(malformed("missing transform input"));
    };
    let dtype = original_dtype(first, 0)?;
    let arity = |n| {
        if rest.len() == n {
            Ok(())
        } else {
            Err(malformed("wrong number of operands"))
        }
    };

    match f {
        F::DropNans | F::DropNulls | F::Reverse | F::GatherEvery { .. } | F::SetSortedFlag(_) => {
            arity(0)?;
            Ok(dtype)
        },
        F::Shift | F::Repeat => {
            arity(1)?;
            require_integral(&rest[0], 1, matches!(f, F::Repeat))?;
            Ok(dtype)
        },
        #[cfg(feature = "repeat_by")]
        F::RepeatBy => {
            arity(1)?;
            if !matches!(&rest[0], Operand::Typed(dt) if dt.is_null()) {
                require_integral(&rest[0], 1, false)?;
            }
            if dtype == BinaryOffset {
                return Err(unsupported("repeat_by has no BinaryOffset kernel").operand(0));
            }
            Ok(List(Box::new(dtype)))
        },
        F::Append { upcast } => {
            arity(1)?;
            if inputs
                .iter()
                .any(|arg| matches!(arg, Operand::IntLiteral(_)))
            {
                return Err(unsupported(
                    "append of original dynamic literals is not covered",
                ));
            }
            let other = original_dtype(&rest[0], 1)?;
            if dtype == other {
                Ok(dtype)
            } else if *upcast {
                common_dtype(dtype, other)
            } else {
                Err(invalid("append without upcast requires equal dtypes").operand(1))
            }
        },
        F::ShiftAndFill => {
            arity(2)?;
            require_integral(&rest[0], 1, false)?;
            let fill = &rest[1];
            let out = if let Operand::IntLiteral(value) = fill {
                if dtype.is_integer() && dtype.value_within_range(AnyValue::Int128(*value)) {
                    dtype
                } else {
                    return Err(
                        unsupported("shift fill outside the covered literal fit").operand(2)
                    );
                }
            } else {
                common_dtype(dtype, original_dtype(fill, 2)?)?
            };
            if out.is_nested()
                || out.is_bool()
                || out.is_string()
                || out.is_numeric()
                || out.is_temporal()
                || out.is_categorical()
                || out.is_enum()
            {
                Ok(out)
            } else {
                Err(unsupported("no shift fill kernel for this result dtype"))
            }
        },
        F::ExtendConstant => {
            arity(2)?;
            require_integral(&rest[1], 2, false)?;
            let value = original_dtype(&rest[0], 1)?;
            if value == dtype
                || value.is_null()
                || matches!(&rest[0], Operand::IntLiteral(_)) && dtype.is_integer()
            {
                Ok(dtype)
            } else {
                Err(
                    unsupported("extend_constant mixed-dtype scalar casts are not covered")
                        .operand(1),
                )
            }
        },
        #[cfg(feature = "dtype-array")]
        F::Reshape(dims) => {
            arity(0)?;
            let [_, inner @ ..] = dims.as_slice() else {
                return Err(invalid("reshape requires at least one dimension"));
            };
            if dims
                .iter()
                .filter(|dim| dim.get().is_none())
                .nth(1)
                .is_some()
            {
                return Err(invalid("reshape allows at most one inferred dimension"));
            }
            let mut out = dtype.leaf_dtype().clone();
            for dim in inner.iter().rev() {
                let width = dim
                    .get()
                    .ok_or_else(|| unsupported("reshape inner width needs row shape"))?;
                let width =
                    usize::try_from(width).map_err(|_| invalid("reshape width overflows usize"))?;
                out = Array(Box::new(out), width);
            }
            Ok(out)
        },
        #[cfg(feature = "random")]
        F::Random { method, .. } => {
            match method {
                RandomMethod::Shuffle => arity(0)?,
                RandomMethod::Sample { is_fraction, .. } => {
                    arity(1)?;
                    if *is_fraction {
                        let fraction = original_dtype(&rest[0], 1)?;
                        if !fraction.is_numeric() && !fraction.is_null() {
                            return Err(unsupported(
                                "sample fraction cast outside the numeric domain",
                            )
                            .operand(1));
                        }
                    } else if !matches!(&rest[0], Operand::Typed(dt) if dt.is_null()) {
                        require_integral(&rest[0], 1, false)?;
                    }
                },
            }
            Ok(dtype)
        },
        #[cfg(feature = "diff")]
        F::Diff(_) => {
            arity(1)?;
            require_integral(&rest[0], 1, false)?;
            diff_dtype(dtype)
        },
        #[cfg(feature = "pct_change")]
        F::PctChange => {
            arity(1)?;
            if !matches!(&rest[0], Operand::Typed(dt) if dt.is_null()) {
                require_integral(&rest[0], 1, false)?;
            }
            if dtype.is_float() {
                Ok(dtype)
            } else if dtype.is_numeric() || dtype.is_bool() || dtype.is_null() {
                Ok(Float64)
            } else {
                Err(unsupported("pct_change input cast outside the numeric domain").operand(0))
            }
        },
        #[cfg(feature = "cum_agg")]
        F::CumCount { .. } => {
            arity(0)?;
            Ok(IDX_DTYPE)
        },
        #[cfg(feature = "cum_agg")]
        F::CumSum { .. } => {
            arity(0)?;
            match dtype {
                Boolean => Ok(UInt32),
                dt if dt.is_numeric() || dt.is_duration() => Ok(sum_output_dtype(&dt)),
                _ => {
                    Err(invalid("cum_sum requires numeric, Boolean, or Duration input").operand(0))
                },
            }
        },
        #[cfg(feature = "cum_agg")]
        F::CumProd { .. } => {
            arity(0)?;
            match dtype {
                Boolean | Int8 | Int16 | Int32 | UInt8 | UInt16 | UInt32 => Ok(Int64),
                dt if dt.is_primitive_numeric() => Ok(dt),
                _ => {
                    Err(invalid("cum_prod requires primitive numeric or Boolean input").operand(0))
                },
            }
        },
        #[cfg(feature = "cum_agg")]
        F::CumMin { .. } | F::CumMax { .. } => {
            arity(0)?;
            if dtype.is_numeric()
                || dtype.is_temporal()
                || matches!(dtype, Boolean | String | Binary)
            {
                Ok(dtype)
            } else {
                Err(unsupported("no cumulative extrema rule for this dtype").operand(0))
            }
        },
        _ => Err(unsupported("not a covered row transform")),
    }
}

fn original_dtype(arg: &Operand, index: usize) -> Result<DataType, Diagnostic> {
    match arg {
        Operand::Typed(dt) => Ok(dt.clone()),
        Operand::IntLiteral(v) => {
            let dtype = materialize_dyn_int(*v).dtype();
            if dtype.is_null() {
                Err(unsupported("integer literal needs a wider integer dtype").operand(index))
            } else {
                Ok(dtype)
            }
        },
    }
}

fn require_integral(arg: &Operand, index: usize, reject: bool) -> Result<(), Diagnostic> {
    match arg {
        Operand::IntLiteral(_) => Ok(()),
        Operand::Typed(dt) if dt.is_integer() => Ok(()),
        _ if reject => Err(invalid("repeat count must be integral").operand(index)),
        _ => Err(unsupported("nonintegral count or period cast").operand(index)),
    }
}

fn common_dtype(a: DataType, b: DataType) -> Result<DataType, Diagnostic> {
    if a == b || b.is_null() {
        Ok(a)
    } else if a.is_null() {
        Ok(b)
    } else if (a.is_integer() && b.is_integer()) || (a.is_float() && b.is_float()) {
        get_numeric_upcast_supertype_lossless(&a, &b)
            .filter(|dtype| cfg!(feature = "dtype-i128") || dtype != &DataType::Int128)
            .ok_or_else(|| unsupported("no covered lossless transform supertype"))
    } else {
        Err(unsupported(
            "mixed transform payload outside the covered supertype domains",
        ))
    }
}

#[cfg(feature = "diff")]
fn diff_dtype(dtype: DataType) -> Result<DataType, Diagnostic> {
    use DataType::*;
    match dtype {
        UInt8 => Ok(Int16),
        UInt16 => Ok(Int32),
        UInt32 | UInt64 => Ok(Int64),
        Date => Ok(Duration(TimeUnit::Microseconds)),
        Time => Ok(Duration(TimeUnit::Nanoseconds)),
        Datetime(unit, _) => Ok(Duration(unit)),
        #[cfg(feature = "dtype-decimal")]
        Decimal(_, scale) => Ok(Decimal(polars_compute::decimal::DEC128_MAX_PREC, scale)),
        UInt128 => Err(unsupported(
            "unsigned 128-bit difference has no covered signed result",
        )),
        dt if dt.is_primitive_numeric() || dt.is_duration() => Ok(dt),
        dt if dt.is_nested() => Err(unsupported("nested subtraction dtype is not covered")),
        _ => Err(invalid("diff requires a subtractable numeric or temporal payload").operand(0)),
    }
}
