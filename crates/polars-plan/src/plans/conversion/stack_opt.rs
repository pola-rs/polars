use std::borrow::Borrow;

use self::type_check::TypeCheckRule;
use super::*;
use crate::constants::get_pl_structfields_name;

/// Applies expression simplification and type coercion during conversion to IR.
pub struct ConversionOptimizer {
    /// (expression, top-level expression, schema index, is filter predicate if in a filter)
    scratch: Vec<(Node, Node, usize, bool)>,
    schemas: Vec<Schema>,
    /// The top-level expressions in the scratch space.
    roots: Vec<Node>,

    simplify: Option<SimplifyExprRule>,
    coerce: Option<TypeCoercionRule>,
    check: Option<TypeCheckRule>,
    // IR's can be cached in the DSL.
    // But if they are used multiple times in DSL (e.g. concat/join)
    // then it can occur that we take a slot multiple times.
    // So we keep track of the arena versions used and allow only
    // one unique IR cache to be reused.
    pub(super) used_arenas: PlIndexSet<u32>,
}

struct ExtendVec<'a> {
    out: &'a mut Vec<(Node, Node, usize, bool)>,
    root: Node,
    schema_idx: usize,
    is_filter_predicate: bool,
}
impl Extend<Node> for ExtendVec<'_> {
    fn extend<T: IntoIterator<Item = Node>>(&mut self, iter: T) {
        self.out.extend(
            iter.into_iter()
                .map(|n| (n, self.root, self.schema_idx, self.is_filter_predicate)),
        )
    }
}

/// Names the expression that failed and the top-level expression it is part of.
fn add_expr_context(
    err: PolarsError,
    node: Node,
    root: Node,
    expr_arena: &Arena<AExpr>,
) -> PolarsError {
    let display = |n| {
        ExprIRDisplay::display_node(n, expr_arena)
            .to_string()
            .into()
    };
    err.with_expr_context(display(node))
        .with_expr_context(display(root))
}

impl ConversionOptimizer {
    pub fn new(simplify: bool, type_coercion: bool, type_check: bool) -> Self {
        let simplify = if simplify {
            Some(SimplifyExprRule {})
        } else {
            None
        };

        let coerce = if type_coercion {
            Some(TypeCoercionRule {})
        } else {
            None
        };

        let check = if type_check {
            Some(TypeCheckRule)
        } else {
            None
        };

        ConversionOptimizer {
            scratch: Vec::with_capacity(8),
            schemas: Vec::new(),
            roots: Vec::new(),
            simplify,
            coerce,
            check,
            used_arenas: Default::default(),
        }
    }

    pub fn push_scratch(&mut self, expr: Node, expr_arena: &Arena<AExpr>) {
        let root = expr;
        self.scratch.push((root, root, 0, true));
        // traverse all subexpressions and add to the stack
        let expr = unsafe { expr_arena.get_unchecked(expr) };

        expr.inputs_rev_strict(&mut ExtendVec {
            out: &mut self.scratch,
            root,
            schema_idx: 0,
            is_filter_predicate: passes_on_filter_predicate(expr),
        });
    }

    pub fn fill_scratch<I, N>(&mut self, exprs: I, expr_arena: &Arena<AExpr>)
    where
        I: IntoIterator<Item = N>,
        N: Borrow<Node>,
    {
        for e in exprs {
            let node = *e.borrow();
            self.push_scratch(node, expr_arena);
        }
    }

    /// Optimizes the expressions in the scratch space. This should be called after filling the
    /// scratch space with the expressions that you want to optimize.
    pub fn optimize_exprs(
        &mut self,
        expr_arena: &mut Arena<AExpr>,
        ir_arena: &mut Arena<IR>,
        current_ir_node: Node,
        // Use the schema of `current_ir_node` instead of its input when resolving expr fields.
        use_current_node_schema: bool,
    ) -> PolarsResult<()> {
        // Different from the stack-opt in the optimizer phase, this does a single pass until fixed point per expression.

        if let Some(rule) = &mut self.check {
            while let Some(x) = rule.optimize_plan(ir_arena, expr_arena, current_ir_node)? {
                ir_arena.replace(current_ir_node, x);
            }
        }

        // process the expressions on the stack and apply optimizations.
        let schema = if use_current_node_schema {
            ir_arena.get(current_ir_node).schema(ir_arena)
        } else {
            get_input_schema(ir_arena, current_ir_node)
        };
        let plan = ir_arena.get(current_ir_node);
        #[cfg(feature = "dtype-trace")]
        let trace = (!use_current_node_schema)
            .then(|| super::dtype_trace::capture(plan, expr_arena, &schema))
            .flatten();
        let is_filter = matches!(plan, IR::Filter { .. });
        let mut ctx = OptimizeExprContext {
            has_inputs: !get_input(ir_arena, current_ir_node).is_empty(),
            ..Default::default()
        };
        #[cfg(feature = "python")]
        {
            use crate::dsl::python_dsl::PythonScanSource;
            ctx.in_pyarrow_scan = matches!(plan, IR::PythonScan { options } if options.python_source == PythonScanSource::Pyarrow);
            ctx.in_io_plugin = matches!(plan, IR::PythonScan { options } if options.python_source == PythonScanSource::IOPlugin);
        };

        self.schemas.clear();
        self.roots.clear();
        self.roots.extend(
            self.scratch
                .iter()
                .filter(|(node, root, schema_idx, _)| node == root && *schema_idx == 0)
                .map(|(_, root, _, _)| *root),
        );
        while let Some((current_expr_node, root, schema_idx, is_filter_predicate)) =
            self.scratch.pop()
        {
            let add_context = |e, expr_arena: &Arena<AExpr>| {
                add_expr_context(e, current_expr_node, root, expr_arena)
            };
            ctx.is_filter_predicate = is_filter && is_filter_predicate;
            let expr = unsafe { expr_arena.get_unchecked(current_expr_node) };

            if expr.is_leaf() {
                continue;
            }

            // Evaluation expressions still need to do rules on the evaluation expression but the
            // schema is not the same and it is not concluded in the inputs.
            if let AExpr::Eval {
                expr,
                evaluation,
                variant,
                columns,
            } = expr
            {
                let schema = if schema_idx == 0 {
                    &schema
                } else {
                    &self.schemas[schema_idx - 1]
                };
                let expr_dtype = expr_arena
                    .get(*expr)
                    .to_dtype(&ToFieldContext::new(expr_arena, schema))
                    .map_err(|e| add_context(e, expr_arena))?;
                let element_dtype = variant
                    .element_dtype(&expr_dtype)
                    .map_err(|e| add_context(e, expr_arena))?;
                let schema = eval_schema(columns, element_dtype, schema, expr_arena)
                    .map_err(|e| add_context(e, expr_arena))?;
                self.schemas.push(schema);
                self.scratch
                    .push((*evaluation, root, self.schemas.len(), false));
            }

            // Similar for StructEval
            // Effectively, we are mimicking in-order processing traversal logic (left > parent > right).
            #[cfg(feature = "dtype-struct")]
            if let AExpr::StructEval {
                expr, evaluation, ..
            } = expr
            {
                let schema = if schema_idx == 0 {
                    &schema
                } else {
                    &self.schemas[schema_idx - 1]
                };
                let struct_dtype = expr_arena
                    .get(*expr)
                    .to_dtype(&ToFieldContext::new(expr_arena, schema))
                    .map_err(|e| add_context(e, expr_arena))?;

                let mut schema = schema.clone();
                schema.with_column(get_pl_structfields_name(), struct_dtype);
                self.schemas.push(schema);
                for e in evaluation {
                    self.scratch
                        .push((e.node(), root, self.schemas.len(), false))
                }
            }

            // The arms and default of a `union.match` read its inputs, and the arms also their
            // variant as `pl.element()`.
            #[cfg(feature = "dtype-union")]
            if let AExpr::UnionMatch {
                expr,
                names,
                arms,
                default,
                inputs,
            } = expr
            {
                let schema: Schema = if schema_idx == 0 {
                    schema.as_ref().as_ref().clone()
                } else {
                    self.schemas[schema_idx - 1].clone()
                };
                let dtype = expr_arena
                    .get(*expr)
                    .to_dtype(&ToFieldContext::new(expr_arena, &schema))
                    .map_err(|e| add_context(e, expr_arena))?;
                let DataType::Union(fields) = &dtype else {
                    unreachable!("checked when lowering `union.match`")
                };
                let match_schema = crate::plans::union_match_schema(inputs, &schema, expr_arena)
                    .map_err(|e| add_context(e, expr_arena))?;
                for (name, arm) in names.iter().zip(arms) {
                    self.schemas
                        .push(crate::plans::union_arm_schema(&match_schema, fields, name)?);
                    self.scratch.push((*arm, root, self.schemas.len(), false));
                }
                if let Some(default) = default {
                    self.schemas.push(match_schema);
                    self.scratch
                        .push((*default, root, self.schemas.len(), false));
                }
            }

            let schema = if schema_idx == 0 {
                &schema
            } else {
                &self.schemas[schema_idx - 1]
            };

            if let Some(rule) = &mut self.simplify {
                while let Some(x) = rule
                    .optimize_expr(expr_arena, current_expr_node, schema, ctx)
                    .map_err(|e| add_context(e, expr_arena))?
                {
                    expr_arena.replace(current_expr_node, x);
                }
            }
            if let Some(rule) = &mut self.coerce {
                while let Some(x) = rule
                    .optimize_expr(expr_arena, current_expr_node, schema, ctx)
                    .map_err(|e| add_context(e, expr_arena))?
                {
                    expr_arena.replace(current_expr_node, x);
                }
            }

            let expr = unsafe { expr_arena.get_unchecked(current_expr_node) };
            // traverse subexpressions and add to the stack
            expr.inputs_rev_strict(&mut ExtendVec {
                out: &mut self.scratch,
                root,
                schema_idx,
                is_filter_predicate: is_filter_predicate && passes_on_filter_predicate(expr),
            });
        }

        // After type coercion, as it can make an argument a scalar.
        for &root in &self.roots {
            ensure_scalar_arguments(root, expr_arena).map_err(|e| {
                e.with_expr_context(
                    ExprIRDisplay::display_node(root, expr_arena)
                        .to_string()
                        .into(),
                )
            })?;
        }

        #[cfg(feature = "dtype-trace")]
        if let Some(trace) = trace {
            trace.finish(expr_arena, &schema);
        }
        Ok(())
    }
}
