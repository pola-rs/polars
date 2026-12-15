#![allow(unused)]
use polars_core::error::{PolarsResult, polars_bail, polars_err};
use polars_core::prelude::PlIndexMap;
use polars_core::schema::*;
use polars_defs::join::{JoinBuildSide, JoinValidation};
use polars_utils::arena::{Arena, Node};
use polars_utils::pl_str::PlSmallStr;

use super::{AExpr, aexpr_to_leaf_names_iter};
use crate::plans::schema::{join_left_output_names, join_right_output_names};
use crate::plans::visitor::{AexprNode, RewriteRecursion, RewritingVisitor, TreeWalker};
use crate::plans::{ExprIR, JoinOptionsIR, JoinTypeOptionsIR, OutputName};
use crate::prelude::{JoinArgs, JoinType, MaintainOrderJoin};

pub(super) fn join_left_output_to_input(
    schema_left: &Schema,
    schema_right: &Schema,
    options: &JoinOptionsIR,
) -> PolarsResult<PlIndexMap<PlSmallStr, PlSmallStr>> {
    let output_names = join_left_output_names(schema_left, schema_right, options)?;
    Ok(schema_left
        .iter_names()
        .zip(output_names)
        .filter_map(|(input, output)| Some((output?, input.clone())))
        .collect())
}

pub(super) fn join_right_output_to_input(
    schema_left: &Schema,
    schema_right: &Schema,
    options: &JoinOptionsIR,
) -> PolarsResult<PlIndexMap<PlSmallStr, PlSmallStr>> {
    if options.args.how.is_semi_anti() {
        return Ok(PlIndexMap::default());
    }
    let output_names = join_right_output_names(schema_left, schema_right, options)?;
    Ok(schema_right
        .iter_names()
        .zip(output_names)
        .filter_map(|(input, output)| Some((output?, input.clone())))
        .collect())
}

/// Nothing about the join pins it to its inputs as written: no slice, no order to
/// keep, no side named for validation, no forced build side.
pub(super) fn unconstrained(args: &JoinArgs) -> bool {
    args.slice.is_none()
        && matches!(args.maintain_order, MaintainOrderJoin::None)
        && matches!(args.validation, JoinValidation::ManyToMany)
        && matches!(
            args.build_side,
            None | Some(JoinBuildSide::PreferLeft | JoinBuildSide::PreferRight)
        )
}

/// An inner join on keys alone, free to be placed elsewhere in a chain of joins.
pub(super) fn plain_inner_equi_join(options: &JoinOptionsIR) -> bool {
    matches!(options.args.how, JoinType::Inner)
        && unconstrained(&options.args)
        && matches!(&options.options, JoinTypeOptionsIR::Equi { on, fused_predicate: None } if !on.is_empty())
}

/// Join origin of an expression
#[derive(Debug, Clone, PartialEq, Copy)]
#[repr(u8)]
pub(crate) enum ExprOrigin {
    // Note: BitOr is implemented on this struct that relies on this exact u8
    // repr layout (i.e. treated as a bitfield).
    //
    /// Utilizes no columns
    None = 0b00,
    /// Utilizes columns from the left side of the join
    Left = 0b10,
    /// Utilizes columns from the right side of the join
    Right = 0b01,
    /// Utilizes columns from both sides of the join
    #[expect(unused)]
    Both = 0b11,
}

impl ExprOrigin {
    /// Errors with ColumnNotFound if a column cannot be found on either side.
    ///
    /// Note, for right-joins an `is_coalesced_to_right` function must be passed
    /// to properly identify coalesced key columns as originating from the `ExprOrigin::Right`.
    /// Otherwise they will be identified as `ExprOrigin::Left`.
    pub(crate) fn get_expr_origin(
        root: Node,
        expr_arena: &Arena<AExpr>,
        left_schema: &Schema,
        right_schema: &Schema,
        lsuffix: Option<&str>,
        rsuffix: Option<&str>,
        // On a coalescing right-join this needs to be passed to properly identify
        // the origin of right table columns.
        is_coalesced_to_right: Option<&dyn Fn(&str) -> bool>,
    ) -> PolarsResult<ExprOrigin> {
        aexpr_to_leaf_names_iter(root, expr_arena).try_fold(
            ExprOrigin::None,
            |acc_origin, column_name| {
                Ok(acc_origin
                    | Self::get_column_origin(
                        column_name,
                        left_schema,
                        right_schema,
                        lsuffix,
                        rsuffix,
                        is_coalesced_to_right,
                    )?)
            },
        )
    }

    /// Errors with ColumnNotFound if a column cannot be found on either side.
    ///
    /// Note, for right-joins an `is_coalesced_to_right` function must be passed
    /// to properly identify coalesced key columns as originating from the `ExprOrigin::Right`.
    /// Otherwise they will be identified as `ExprOrigin::Left`.
    pub(crate) fn get_column_origin(
        column_name: &str,
        left_schema: &Schema,
        right_schema: &Schema,
        lsuffix: Option<&str>,
        rsuffix: Option<&str>,
        is_coalesced_to_right: Option<&dyn Fn(&str) -> bool>,
    ) -> PolarsResult<ExprOrigin> {
        Ok(
            if (left_schema.contains(column_name)
                && !is_coalesced_to_right.is_some_and(|f| f(column_name)))
                || lsuffix.is_some_and(|ls| {
                    column_name.strip_suffix(ls).is_some_and(|x| {
                        left_schema.contains(x) && !is_coalesced_to_right.is_some_and(|f| f(x))
                    })
                })
            {
                ExprOrigin::Left
            } else if right_schema.contains(column_name)
                || rsuffix.is_some_and(|rs| {
                    column_name
                        .strip_suffix(rs)
                        .is_some_and(|x| right_schema.contains(x))
                })
            {
                ExprOrigin::Right
            } else {
                let suggestion = polars_utils::levenshtein::did_you_mean(
                    column_name,
                    left_schema
                        .iter_names()
                        .chain(right_schema.iter_names())
                        .map(|s| s.as_str()),
                );
                let available: Vec<_> = left_schema
                    .iter_names()
                    .chain(right_schema.iter_names())
                    .collect();
                return Err(if let Some(s) = suggestion {
                    polars_err!(ColumnNotFound: "unable to find column {:?}; valid columns: {:?}\n\nDid you mean {:?}?", column_name, available, s)
                } else {
                    polars_err!(ColumnNotFound: "unable to find column {:?}; valid columns: {:?}", column_name, available)
                });
            },
        )
    }
}

impl std::ops::BitOr for ExprOrigin {
    type Output = ExprOrigin;

    fn bitor(self, rhs: Self) -> Self::Output {
        unsafe { std::mem::transmute::<u8, ExprOrigin>(self as u8 | rhs as u8) }
    }
}

impl std::ops::BitOrAssign for ExprOrigin {
    fn bitor_assign(&mut self, rhs: Self) {
        *self = *self | rhs;
    }
}

pub(super) fn remove_suffix<'a>(
    expr: &mut ExprIR,
    expr_arena: &mut Arena<AExpr>,
    schema_rhs: &'a Schema,
    suffix: Option<&'a str>,
) {
    let Some(suffix) = suffix else {
        return;
    };
    let schema = schema_rhs;
    // Using AexprNode::rewrite() ensures we do not mutate any nodes in-place. The nodes may be
    // used in other locations and mutating them will cause really confusing bugs, such as
    // https://github.com/pola-rs/polars/issues/20831.
    let node = AexprNode::new(expr.node())
        .rewrite(&mut RemoveSuffix { schema, suffix }, expr_arena)
        .unwrap()
        .node();

    expr.set_node(node);

    if let OutputName::ColumnLhs(colname) = expr.output_name_inner() {
        if colname.ends_with(suffix) && !schema.contains(colname.as_str()) {
            let name = PlSmallStr::from(&colname[..colname.len() - suffix.len()]);
            expr.set_columnlhs(name);
        }
    }

    struct RemoveSuffix<'a> {
        schema: &'a Schema,
        suffix: &'a str,
    }

    impl RewritingVisitor for RemoveSuffix<'_> {
        type Node = AexprNode;
        type Arena = Arena<AExpr>;

        fn pre_visit(
            &mut self,
            node: &Self::Node,
            arena: &mut Self::Arena,
        ) -> polars_core::prelude::PolarsResult<crate::prelude::visitor::RewriteRecursion> {
            let AExpr::Column(colname) = arena.get(node.node()) else {
                return Ok(RewriteRecursion::NoMutateAndContinue);
            };

            if !colname.ends_with(self.suffix) || self.schema.contains(colname.as_str()) {
                return Ok(RewriteRecursion::NoMutateAndContinue);
            }

            Ok(RewriteRecursion::MutateAndContinue)
        }

        fn mutate(
            &mut self,
            node: Self::Node,
            arena: &mut Self::Arena,
        ) -> polars_core::prelude::PolarsResult<Self::Node> {
            let AExpr::Column(colname) = arena.get(node.node()) else {
                unreachable!();
            };

            // Safety: Checked in pre_visit()
            Ok(AexprNode::new(arena.add(AExpr::Column(PlSmallStr::from(
                &colname[..colname.len() - self.suffix.len()],
            )))))
        }
    }
}
