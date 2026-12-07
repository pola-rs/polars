use polars_core::prelude::{DataType, Schema};
#[cfg(feature = "dynamic_group_by")]
use polars_defs::time::duration::{Duration, ensure_duration_matches_dtype};
use polars_dtype_spec::{Diagnostic, Operand, resolve_builtin, unsupported};
use serde_json::json;

use super::evaluation::Binding;
use super::{Node, aggregate, child, observe};
use crate::dsl::{AggExpr, Expr, FunctionExpr, WindowMapping};

#[derive(Clone, Copy)]
enum PayloadShape {
    Scalar,
    Rows,
}

impl PayloadShape {
    fn label(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Rows => "rows",
        }
    }
}

pub(super) fn call(expr: &Expr, binding: Binding<'_>, depth: usize) -> Option<Node> {
    if depth != 0 || !matches!(binding, Binding::Frame(_)) {
        return None;
    }
    match expr {
        Expr::Over { .. } => over(expr, binding, depth, false),
        #[cfg(feature = "dynamic_group_by")]
        Expr::Rolling {
            function,
            index_column,
            period,
            offset,
            closed_window,
        } => {
            let argument = |e: &Expr| child(e, binding, depth + 1);
            let shape = payload_shape(function);
            let parameters = json!({
                "payload_shape": shape.map(PayloadShape::label),
                "period": duration_parameter(period),
                "offset": duration_parameter(offset),
                "closed": <&'static str>::from(closed_window),
            });
            Some(observe(
                "rolling",
                "window",
                parameters,
                None,
                [argument(function), argument(index_column)].into_iter(),
                |inputs| {
                    resolve_builtin(inputs, |inputs| {
                        if !is_column(index_column) {
                            return Err(unsupported("rolling needs a row index column").operand(1));
                        }
                        validate_index(inputs.get(1), *period, *offset)?;
                        let (dt, shape) = payload(inputs, shape)?;
                        Ok(match shape {
                            PayloadShape::Scalar => dt.clone(),
                            PayloadShape::Rows => pack(dt),
                        })
                    })
                },
            ))
        },
        _ => None,
    }
}

pub(super) fn select_root(expr: &Expr, schema: &Schema) -> Option<Node> {
    let Expr::Agg(agg @ (AggExpr::First(input) | AggExpr::Last(input))) = expr else {
        return None;
    };
    let window = over(input, Binding::Frame(schema), 1, true)?;
    Some(aggregate::call(agg, |_| window))
}

fn over(expr: &Expr, binding: Binding<'_>, depth: usize, direct_only: bool) -> Option<Node> {
    let Expr::Over {
        function,
        partition_by,
        order_by,
        mapping,
        may_reorder,
    } = expr
    else {
        return None;
    };
    let shape = over_shape(function);
    let key = if direct_only {
        is_column
    } else {
        partition_key
    };
    let valid_keys = !*may_reorder
        && !partition_by.is_empty()
        && partition_by.iter().all(key)
        && order_by.as_ref().is_none_or(|(e, _)| is_column(e));
    // The Select exception only traverses windows with a proven payload shape and direct keys.
    if direct_only && (!valid_keys || shape.is_none()) {
        return None;
    }

    let argument = |e: &Expr| child(e, binding, depth + 1);
    let mut args = Vec::with_capacity(1 + partition_by.len() + usize::from(order_by.is_some()));
    args.push(argument(function));
    args.extend(partition_by.iter().map(argument));
    if let Some((e, _)) = order_by {
        args.push(argument(e));
    }
    let parameters = json!({
        "mapping": <&'static str>::from(mapping),
        "payload_shape": shape.map(PayloadShape::label),
        "partition_count": partition_by.len(),
        "order_by": order_by.as_ref().map(|(_, options)| json!({
            "descending": options.descending,
            "nulls_last": options.nulls_last,
            "maintain_order": options.maintain_order,
        })),
        "may_reorder": may_reorder,
    });
    Some(observe(
        "over",
        "window",
        parameters,
        None,
        args.into_iter(),
        |inputs| {
            resolve_builtin(inputs, |inputs| {
                if !valid_keys {
                    return Err(unsupported(
                        "window partition or ordering outside the root contract",
                    ));
                }
                let (dt, shape) = payload(inputs, shape)?;
                match (mapping, shape) {
                    (WindowMapping::Join, PayloadShape::Rows) => Ok(pack(dt)),
                    (WindowMapping::Join, PayloadShape::Scalar)
                    | (WindowMapping::GroupsToRows | WindowMapping::Explode, _) => Ok(dt.clone()),
                }
            })
        },
    ))
}

fn unalias(mut expr: &Expr) -> Option<&Expr> {
    for _ in 0..=8 {
        match expr {
            Expr::Alias(input, _) => expr = input,
            _ => return Some(expr),
        }
    }
    None
}

fn is_column(expr: &Expr) -> bool {
    matches!(unalias(expr), Some(Expr::Column(_)))
}

fn partition_key(expr: &Expr) -> bool {
    match unalias(expr) {
        Some(Expr::Column(_)) => true,
        Some(Expr::Literal(lit)) => lit.is_scalar(),
        _ => false,
    }
}

fn payload_shape(expr: &Expr) -> Option<PayloadShape> {
    match unalias(expr)? {
        Expr::Column(_) => Some(PayloadShape::Rows),
        Expr::Agg(agg) if is_column(aggregate::describe(agg).2) => Some(PayloadShape::Scalar),
        _ => None,
    }
}

fn over_shape(expr: &Expr) -> Option<PayloadShape> {
    use crate::dsl::AggExpr::{First, Last};

    let expr = unalias(expr)?;
    match expr {
        Expr::Agg(First(input) | Last(input)) => {
            let sequence = match unalias(input)? {
                Expr::Sort { expr, .. } => is_column(expr) || is_filtered_column(expr),
                Expr::SortBy { expr, by, .. } => {
                    is_column(expr) && !by.is_empty() && by.iter().all(is_column)
                },
                input => is_column(input) || is_filtered_column(input),
            };
            sequence.then_some(PayloadShape::Scalar)
        },
        Expr::Function {
            function: FunctionExpr::FillNull,
            input,
        } => {
            let [receiver, fill] = input.as_slice() else {
                return None;
            };
            // The fill value broadcasts within the group; the receiver supplies its row count.
            (is_column(receiver) && matches!(payload_shape(fill), Some(PayloadShape::Scalar)))
                .then_some(PayloadShape::Rows)
        },
        _ if super::group_output::row_transform_input(expr).is_some_and(is_column) => {
            Some(PayloadShape::Rows)
        },
        _ => payload_shape(expr),
    }
}

fn is_filtered_column(expr: &Expr) -> bool {
    let Some(Expr::Filter { input, by }) = unalias(expr) else {
        return false;
    };
    is_column(input)
        && match unalias(by) {
            Some(Expr::Column(_)) => true,
            Some(Expr::BinaryExpr { left, op, right }) if op.is_comparison() => {
                let scalar = |e| matches!(unalias(e), Some(Expr::Literal(lit)) if lit.is_scalar());
                (is_column(left) && scalar(right)) || (scalar(left) && is_column(right))
            },
            _ => false,
        }
}

fn payload(
    inputs: &[Operand],
    shape: Option<PayloadShape>,
) -> Result<(&DataType, PayloadShape), Diagnostic> {
    let shape =
        shape.ok_or_else(|| unsupported("window payload shape is not independently known"))?;
    let Some(Operand::Typed(dt)) = inputs.first() else {
        return Err(unsupported("window needs a concrete payload dtype").operand(0));
    };
    Ok((dt, shape))
}

fn pack(dt: &DataType) -> DataType {
    DataType::List(Box::new(dt.clone()))
}

#[cfg(feature = "dynamic_group_by")]
fn duration_parameter(d: &Duration) -> serde_json::Value {
    json!({
        "months": d.months(), "weeks": d.weeks(), "days": d.days(),
        "nanoseconds": d.nanoseconds(), "negative": d.negative(), "parsed_int": d.parsed_int,
    })
}

#[cfg(feature = "dynamic_group_by")]
fn validate_index(
    index: Option<&Operand>,
    period: Duration,
    offset: Duration,
) -> Result<(), Diagnostic> {
    use DataType::*;
    let Some(Operand::Typed(index @ (Int32 | Int64 | UInt32 | UInt64 | Date | Datetime(..)))) =
        index
    else {
        return Err(unsupported("rolling index dtype outside the root contract").operand(1));
    };
    if period.negative() || period.is_zero() {
        return Err(unsupported("rolling needs a positive period").at("period"));
    }
    for (name, value) in [("period", period), ("offset", offset)] {
        ensure_duration_matches_dtype(value, index, name)
            .map_err(|_| unsupported("rolling duration units do not match index dtype").at(name))?;
    }
    Ok(())
}
