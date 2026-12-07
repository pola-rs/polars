use polars_core::prelude::{DataType, IDX_DTYPE};
use polars_core::utils::materialize_dyn_int;
use polars_dtype_spec::{Diagnostic, Operand, invalid, resolve_builtin, unsupported};
use serde_json::json;

use super::{Binding, Node, child, observe};
use crate::constants::get_len_name;
use crate::dsl::Expr;

pub(super) fn call(expr: &Expr, scope: Binding<'_>, depth: usize) -> Option<Node> {
    let node = |arg: &Expr| child(arg, scope, depth + 1);
    let family = "selection";
    Some(match expr {
        Expr::Sort { expr, options } => observe(
            "sort",
            family,
            json!({
                "descending": options.descending,
                "nulls_last": options.nulls_last,
                "multithreaded": options.multithreaded,
                "maintain_order": options.maintain_order,
                "limit": options.limit,
            }),
            None,
            std::iter::once(node(expr)),
            |inputs| resolve_builtin(inputs, |inputs| payload_dtype(&inputs[0])),
        ),
        Expr::SortBy {
            expr,
            by,
            sort_options,
        } => observe(
            "sort_by",
            family,
            json!({
                "descending": sort_options.descending,
                "nulls_last": sort_options.nulls_last,
                "multithreaded": sort_options.multithreaded,
                "maintain_order": sort_options.maintain_order,
                "limit": sort_options.limit,
            }),
            None,
            (0..1 + by.len()).map(|i| node(if i == 0 { expr } else { &by[i - 1] })),
            |inputs| resolve_builtin(inputs, |inputs| payload_dtype(&inputs[0])),
        ),
        Expr::Gather {
            expr,
            idx,
            returns_scalar,
            null_on_oob,
        } => observe(
            "gather",
            family,
            json!({"returns_scalar": returns_scalar, "null_on_oob": null_on_oob}),
            None,
            [expr, idx].into_iter().map(|arg| node(arg)),
            |inputs| {
                resolve_builtin(inputs, |inputs| {
                    if !is_integral(&inputs[1]) {
                        return Err(invalid("gather index must be integral").operand(1));
                    }
                    payload_dtype(&inputs[0])
                })
            },
        ),
        Expr::Filter { input, by } => observe(
            "filter",
            family,
            json!({}),
            None,
            [input, by].into_iter().map(|arg| node(arg)),
            |inputs| {
                resolve_builtin(inputs, |inputs| {
                    if !matches!(&inputs[1], Operand::Typed(DataType::Boolean)) {
                        return Err(invalid("filter predicate must be Boolean").operand(1));
                    }
                    payload_dtype(&inputs[0])
                })
            },
        ),
        Expr::Slice {
            input,
            offset,
            length,
        } => observe(
            "slice",
            family,
            json!({}),
            None,
            [input, offset, length].into_iter().map(|arg| node(arg)),
            |inputs| {
                resolve_builtin(inputs, |inputs| {
                    if !is_integral(&inputs[1]) {
                        return Err(invalid("slice offset must be integral").operand(1));
                    }
                    let length = &inputs[2];
                    if !is_integral(length) && !matches!(length, Operand::Typed(DataType::Null)) {
                        return Err(invalid("slice length must be integral or Null").operand(2));
                    }
                    payload_dtype(&inputs[0])
                })
            },
        ),
        Expr::Explode { input, options } => observe(
            "explode",
            family,
            json!({"empty_as_null": options.empty_as_null, "keep_nulls": options.keep_nulls}),
            None,
            std::iter::once(node(input)),
            |inputs| {
                resolve_builtin(inputs, |inputs| {
                    Ok(match payload_dtype(&inputs[0])? {
                        DataType::List(inner) => *inner,
                        #[cfg(feature = "dtype-array")]
                        DataType::Array(inner, _) => *inner,
                        dtype => dtype,
                    })
                })
            },
        ),
        Expr::Len => observe(
            "len",
            family,
            json!({}),
            Some(get_len_name()),
            std::iter::empty(),
            |inputs| resolve_builtin(inputs, |_| Ok(IDX_DTYPE)),
        ),
        _ => return None,
    })
}

fn payload_dtype(input: &Operand) -> Result<DataType, Diagnostic> {
    match input {
        Operand::Typed(dt) => Ok(dt.clone()),
        Operand::IntLiteral(v) => {
            let dtype = materialize_dyn_int(*v).dtype();
            if dtype.is_null() {
                Err(unsupported("integer payload needs a wider integer dtype").operand(0))
            } else {
                Ok(dtype)
            }
        },
    }
}

fn is_integral(input: &Operand) -> bool {
    match input {
        Operand::IntLiteral(_) => true,
        Operand::Typed(dt) => dt.is_integer(),
    }
}
