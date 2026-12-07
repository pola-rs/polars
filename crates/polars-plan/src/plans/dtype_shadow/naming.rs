use polars_core::prelude::PlSmallStr;
use polars_utils::unitvec;

use crate::dsl::{Expr, RenameAliasFn};

const MAX_RECEIVER_NODES: usize = 64;

pub(super) fn inner(wrapper: &Expr) -> Option<&Expr> {
    match wrapper {
        Expr::Alias(expr, _) | Expr::KeepName(expr) => Some(expr),
        Expr::RenameAlias { expr, function } if is_builtin(function) => Some(expr),
        _ => None,
    }
}

pub(super) fn output_name(wrapper: &Expr, input_name: Option<PlSmallStr>) -> Option<PlSmallStr> {
    match wrapper {
        Expr::Alias(_, name) => Some(name.clone()),
        Expr::KeepName(expr) => unique_receiver(expr),
        Expr::RenameAlias { function, .. } if is_builtin(function) => {
            function.call(&input_name?).ok()
        },
        _ => None,
    }
}

fn is_builtin(function: &RenameAliasFn) -> bool {
    matches!(
        function,
        RenameAliasFn::Prefix(_)
            | RenameAliasFn::Suffix(_)
            | RenameAliasFn::ToLowercase
            | RenameAliasFn::ToUppercase
    )
}

fn unique_receiver(expr: &Expr) -> Option<PlSmallStr> {
    let mut receiver = None;
    let mut remaining = MAX_RECEIVER_NODES;
    let mut stack = unitvec![];
    stack.push(expr);
    while let Some(expr) = stack.pop() {
        remaining = remaining.checked_sub(1)?;
        match expr {
            Expr::Column(name) => {
                if receiver.is_some_and(|earlier| earlier != name) {
                    return None;
                }
                receiver = Some(name);
                continue;
            },
            Expr::Literal(_) | Expr::Len => continue,
            Expr::Function { input, .. } if input.len() <= remaining => {},
            Expr::SortBy { by, .. } if by.len() < remaining => {},
            Expr::Alias(..)
            | Expr::KeepName(_)
            | Expr::BinaryExpr { .. }
            | Expr::Agg(_)
            | Expr::Sort { .. }
            | Expr::Gather { .. }
            | Expr::Cast { .. }
            | Expr::Ternary { .. }
            | Expr::Explode { .. }
            | Expr::Filter { .. }
            | Expr::Slice { .. } => {},
            Expr::RenameAlias { function, .. } if is_builtin(function) => {},
            _ => return None,
        }
        expr.nodes(&mut stack);
        if stack.len() > remaining {
            return None;
        }
    }
    receiver.cloned()
}
