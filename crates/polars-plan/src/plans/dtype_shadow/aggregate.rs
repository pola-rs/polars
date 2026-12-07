use polars_compute::decimal::DEC128_MAX_PREC;
use polars_core::prelude::{DataType, IDX_DTYPE, TimeUnit};
use polars_core::utils::materialize_dyn_int;
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed, resolve_builtin, unsupported};
use serde_json::{Value, json};

use super::{Node, observe};
use crate::prelude::{AggExpr, Expr};

pub(super) fn call(f: &AggExpr, argument: impl FnOnce(&Expr) -> Node) -> Node {
    let (name, parameters, input) = describe(f);
    observe(
        name,
        "aggregate",
        parameters,
        None,
        std::iter::once(argument(input)),
        |args| resolve_builtin(args, |args| infer(f, args)),
    )
}

pub(super) fn infer(f: &AggExpr, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use AggExpr as A;
    use DataType::*;

    let [input] = inputs else {
        return Err(malformed("expected one aggregate operand"));
    };
    // No other operand can contextualize the width of a dynamic integer.
    let literal_dtype;
    let dt = match input {
        Operand::Typed(dt) => dt,
        Operand::IntLiteral(v) => {
            literal_dtype = materialize_dyn_int(*v).dtype();
            &literal_dtype
        },
    };
    let out = match f {
        A::First(_) | A::FirstNonNull(_) | A::Last(_) | A::LastNonNull(_) | A::Item { .. } => {
            dt.clone()
        },
        A::Count { .. } | A::NUnique(_) => IDX_DTYPE,
        A::Implode { .. } => List(Box::new(dt.clone())),
        A::Min { .. } | A::Max { .. } => match dt {
            BinaryOffset => {
                return Err(unsupported("no shared binary-offset min/max contract").operand(0));
            },
            _ => dt.clone(),
        },
        A::Sum(_) => sum_dtype(dt)?,
        A::Mean(_) | A::Median(_) | A::Std(..) | A::Var(..) => match dt {
            Null | Float16 | Float32 | Float64 => dt.clone(),
            Boolean | Decimal(..) => Float64,
            _ if dt.is_integer() => Float64,
            Date if matches!(f, A::Mean(_) | A::Median(_)) => {
                Datetime(TimeUnit::Microseconds, None)
            },
            Datetime(..) | Duration(_) | Time if matches!(f, A::Mean(_) | A::Median(_)) => {
                dt.clone()
            },
            _ => {
                return Err(invalid("input dtype outside the reduction's moment domain").operand(0));
            },
        },
    };
    Ok(out)
}

pub(super) fn sum_dtype(dt: &DataType) -> Result<DataType, Diagnostic> {
    use DataType::*;
    match dt {
        Boolean => Ok(IDX_DTYPE),
        Int8 | Int16 | UInt8 | UInt16 => Ok(Int64),
        Decimal(_, scale) => Ok(Decimal(DEC128_MAX_PREC, *scale)),
        Null | Duration(_) => Ok(dt.clone()),
        _ if dt.is_primitive_numeric() => Ok(dt.clone()),
        _ => Err(invalid("sum requires numeric, boolean, duration, or null input").operand(0)),
    }
}

pub(super) fn describe(f: &AggExpr) -> (&'static str, Value, &Expr) {
    use AggExpr::*;

    match f {
        Min {
            input,
            propagate_nans,
        } => ("agg.min", json!({"propagate_nans": propagate_nans}), input),
        Max {
            input,
            propagate_nans,
        } => ("agg.max", json!({"propagate_nans": propagate_nans}), input),
        Median(input) => ("agg.median", json!({}), input),
        NUnique(input) => ("agg.n_unique", json!({}), input),
        First(input) => ("agg.first", json!({}), input),
        FirstNonNull(input) => ("agg.first_non_null", json!({}), input),
        Last(input) => ("agg.last", json!({}), input),
        LastNonNull(input) => ("agg.last_non_null", json!({}), input),
        Item { input, allow_empty } => ("agg.item", json!({"allow_empty": allow_empty}), input),
        Mean(input) => ("agg.mean", json!({}), input),
        Implode {
            input,
            maintain_order,
        } => (
            "agg.implode",
            json!({"maintain_order": maintain_order}),
            input,
        ),
        Count {
            input,
            include_nulls,
        } => ("agg.count", json!({"include_nulls": include_nulls}), input),
        Sum(input) => ("agg.sum", json!({}), input),
        Std(input, ddof) => ("agg.std", json!({"ddof": ddof}), input),
        Var(input, ddof) => ("agg.var", json!({"ddof": ddof}), input),
    }
}
