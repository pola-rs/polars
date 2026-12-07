use polars_core::prelude::{DataType, PlSmallStr, Schema};
#[cfg(feature = "dtype-struct")]
use polars_core::prelude::{Field, PlIndexMap};
use polars_dtype_spec::{
    Diagnostic, DiagnosticKind, Operand, invalid, unsupported, validate_concrete,
};
use serde_json::{Value, json};

use super::{Node, child, comparable, describe};
use crate::constants::{POLARS_ELEMENT, POLARS_STRUCTFIELDS};
use crate::dsl::{EvalVariant, Expr, FunctionExpr};
#[cfg(feature = "dtype-struct")]
use crate::dsl::{StructEvalVariant, StructFunction};
use crate::plans::LiteralValue;

#[derive(Clone, Copy)]
pub(super) enum Binding<'a> {
    Frame(&'a Schema),
    Element {
        dtype: &'a DataType,
        row_columns: Option<&'a Schema>,
    },
    #[cfg(feature = "dtype-struct")]
    Fields {
        fields: &'a [Field],
        frame_columns: Option<&'a Schema>,
    },
}

impl<'a> Binding<'a> {
    fn element(self, expr: &Expr) -> Option<&'a DataType> {
        let Self::Element { dtype, .. } = self else {
            return None;
        };
        // Native expansion also rewrites `col("")` when the schema has an element.
        match expr {
            Expr::Element => Some(dtype),
            Expr::Column(name) if name.is_empty() => Some(dtype),
            _ => None,
        }
    }

    fn capture(self, name: &str) -> Option<(&'a Schema, Shape)> {
        if matches!(name, POLARS_ELEMENT | POLARS_STRUCTFIELDS) {
            return None;
        }
        match self {
            Self::Element {
                row_columns: Some(schema),
                ..
            } => Some((schema, Shape::Scalar)),
            #[cfg(feature = "dtype-struct")]
            Self::Fields {
                frame_columns: Some(schema),
                ..
            } if !name.is_empty() || !schema.contains(POLARS_ELEMENT) => {
                Some((schema, Shape::Rows))
            },
            _ => None,
        }
    }
}

pub(super) fn binding(expr: &Expr, scope: Binding<'_>) -> Option<Node> {
    if let Some(dtype) = scope.element(expr) {
        let mut description = json!({"binding": "element", "dtype": describe(dtype)});
        if let Expr::Column(name) = expr {
            description["column"] = json!(name.as_str());
        }
        return Some(Node {
            name: Some(PlSmallStr::EMPTY),
            single: true,
            operand: Some(Operand::Typed(dtype.clone())),
            description,
        });
    }
    match (expr, scope) {
        (Expr::Element, _) => Some(Node::gap("element outside the supported element scope")),
        (Expr::Column(name), Binding::Frame(schema))
            if name.is_empty() && schema.contains(POLARS_ELEMENT) =>
        {
            Some(Node::gap(
                "empty column name can be rewritten outside element scope",
            ))
        },
        #[cfg(feature = "dtype-struct")]
        (Expr::Field(names), Binding::Fields { fields, .. }) => {
            let [name] = names.as_ref() else {
                return Some(Node::gap("multiple field bindings need expansion"));
            };
            let field = fields.iter().find(|f| f.name() == name);
            Some(Node {
                name: Some(name.clone()),
                single: true,
                operand: field.map(|f| Operand::Typed(f.dtype().clone())),
                description: match field {
                    Some(f) => {
                        json!({"binding": "field", "field": name.as_str(), "dtype": describe(f.dtype())})
                    },
                    None => json!({
                        "binding": "field",
                        "field": name.as_str(),
                        "diagnostic_kind": "Invalid",
                        "diagnostic": "missing field in struct binding",
                    }),
                },
            })
        },
        #[cfg(feature = "dtype-struct")]
        (Expr::Field(_), _) => Some(Node::gap("field outside the supported struct scope")),
        (Expr::Column(name), _) if let Some((schema, shape)) = scope.capture(name) => {
            let Some(dt) = schema.get(name).filter(|dt| comparable(dt)) else {
                return Some(Node::gap("captured column has no independent dtype"));
            };
            let binding = if shape == Shape::Scalar {
                "row_column"
            } else {
                "frame_column"
            };
            Some(Node {
                name: Some(name.clone()),
                single: true,
                operand: Some(Operand::Typed(dt.clone())),
                description: json!({"binding": binding, "column": name.as_str(), "dtype": describe(dt)}),
            })
        },
        (Expr::Column(_), Binding::Element { .. }) => {
            Some(Node::gap("column capture in element scope"))
        },
        #[cfg(feature = "dtype-struct")]
        (Expr::Column(_), Binding::Fields { .. }) => {
            Some(Node::gap("column capture in struct scope"))
        },
        _ => None,
    }
}

pub(super) fn call(expr: &Expr, scope: Binding<'_>, depth: usize) -> Option<Node> {
    match expr {
        Expr::Eval {
            expr,
            evaluation,
            variant,
        } => {
            // Element is lexically rebound; named captures still refer to the same frame row.
            let row_columns = match scope {
                Binding::Frame(schema) if !matches!(variant, EvalVariant::Cumulative { .. }) => {
                    Some(schema)
                },
                Binding::Element { row_columns, .. } => row_columns,
                _ => None,
            };
            Some(eval(expr, evaluation, *variant, scope, depth, row_columns))
        },
        #[cfg(feature = "dtype-struct")]
        Expr::StructEval {
            expr,
            evaluation,
            variant,
        } => Some(struct_eval(expr, evaluation, *variant, scope, depth)),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    Scalar,
    Rows,
    Variable,
}

impl Shape {
    fn broadcast(self, rhs: Shape) -> Shape {
        match (self, rhs) {
            (Self::Scalar, shape) | (shape, Self::Scalar) => shape,
            (Self::Variable, _) | (_, Self::Variable) => Self::Variable,
            (Self::Rows, Self::Rows) => Self::Rows,
        }
    }
}

// Only these forms establish shape without asking the planner or reading values.
fn body_shape(expr: &Expr, scope: Binding<'_>, depth: usize) -> Result<Shape, &'static str> {
    if depth > 8 {
        return Err("scoped body depth limit");
    }
    let shape = |expr| body_shape(expr, scope, depth + 1);
    if let Some(receiver) = super::group_output::row_transform_input(expr)
        && scope.element(receiver).is_some()
    {
        return shape(receiver);
    }
    match expr {
        expr if scope.element(expr).is_some() => Ok(Shape::Rows),
        #[cfg(feature = "dtype-struct")]
        Expr::Field(names) if names.len() == 1 && matches!(scope, Binding::Fields { .. }) => {
            Ok(Shape::Rows)
        },
        #[cfg(feature = "dtype-struct")]
        Expr::Field(_) => Err("field binding requires a single name in struct scope"),
        Expr::Column(name) => scope
            .capture(name)
            .map(|(_, shape)| shape)
            .ok_or("outer column capture in a scoped body"),
        Expr::Literal(LiteralValue::Scalar(_) | LiteralValue::Dyn(_)) => Ok(Shape::Scalar),
        Expr::Filter { .. } => Ok(Shape::Variable),
        Expr::Function {
            function: FunctionExpr::DropNulls | FunctionExpr::Unique(_),
            input,
        } if input.len() == 1 => Ok(Shape::Variable),
        #[cfg(feature = "mode")]
        Expr::Function {
            function: FunctionExpr::Mode { .. },
            input,
        } if input.len() == 1 => Ok(Shape::Variable),
        Expr::Alias(expr, _) | Expr::Cast { expr, .. } => shape(expr),
        Expr::BinaryExpr { left, right, .. } => Ok(shape(left)?.broadcast(shape(right)?)),
        Expr::Ternary {
            predicate,
            truthy,
            falsy,
        } => Ok(shape(predicate)?
            .broadcast(shape(truthy)?)
            .broadcast(shape(falsy)?)),
        Expr::Function {
            function: FunctionExpr::FillNull,
            input,
        } => {
            let [receiver, fill] = input.as_slice() else {
                return Err("scoped fill_null requires a receiver and a fill value");
            };
            let (receiver, fill) = (shape(receiver)?, shape(fill)?);
            match (receiver, fill) {
                (Shape::Scalar, _) | (_, Shape::Scalar) | (Shape::Rows, Shape::Rows) => {
                    Ok(receiver.broadcast(fill))
                },
                _ => Err("scoped fill_null cannot align variable-length non-scalar operands"),
            }
        },
        Expr::Agg(aggregate) => {
            shape(super::aggregate::describe(aggregate).2)?;
            Ok(Shape::Scalar)
        },
        #[cfg(feature = "rank")]
        Expr::Function {
            function: FunctionExpr::Rank { .. },
            input,
        } if input.len() == 1 => shape(&input[0]),
        Expr::Function {
            function: FunctionExpr::NullCount,
            input,
        } if input.len() == 1 => shape(&input[0]).map(|_| Shape::Scalar),
        #[cfg(feature = "moment")]
        Expr::Function {
            function: FunctionExpr::Skew(_) | FunctionExpr::Kurtosis(..),
            input,
        } => match input.as_slice() {
            [receiver] => {
                shape(receiver)?;
                Ok(Shape::Scalar)
            },
            _ => Err("scoped moment reduction requires a single receiver"),
        },
        #[cfg(feature = "dtype-struct")]
        Expr::Function {
            function: FunctionExpr::StructExpr(StructFunction::FieldByName(_)),
            input,
        } => match input.as_slice() {
            [receiver] => shape(receiver),
            _ => Err("scoped field projection has no single receiver"),
        },
        // A container produces one result per receiver, even when its inner sequence shrinks.
        Expr::Eval {
            expr,
            variant:
                EvalVariant::List
                | EvalVariant::ListAgg
                | EvalVariant::Array { .. }
                | EvalVariant::ArrayAgg,
            ..
        } => shape(expr),
        Expr::Eval { .. } => Err("nested evaluation scope"),
        #[cfg(feature = "dtype-struct")]
        Expr::StructEval { expr, .. } => shape(expr),
        _ => Err("scoped body shape is not independently known"),
    }
}

fn dtype(node: &Node, index: usize) -> Result<&DataType, Diagnostic> {
    if node.single
        && let Some(Operand::Typed(dt)) = &node.operand
    {
        validate_concrete(dt).map_err(|e| e.operand(index))?;
        return Ok(dt);
    }
    let err = match node.description["diagnostic_kind"].as_str() {
        Some("Invalid") => invalid("invalid scoped input"),
        Some("Malformed") => polars_dtype_spec::malformed("malformed scoped input"),
        Some("Internal") => {
            polars_dtype_spec::internal("scoped input resolution failed internally")
        },
        _ => unsupported("scoped input has no independent concrete dtype"),
    };
    Err(err.operand(index))
}

fn finish(
    name: &'static str,
    parameters: Value,
    payload: Node,
    bodies: Vec<Node>,
    output: Result<DataType, Diagnostic>,
) -> Node {
    let single = payload.single && bodies.iter().all(|n| n.single);
    let (dtype, kind, diagnostic) = match output {
        Ok(dtype) => (Some(dtype), None, None),
        Err(e) => (None, Some(format!("{:?}", e.kind)), Some(e.to_string())),
    };
    let mut inputs = Vec::with_capacity(1 + bodies.len());
    inputs.push(payload.description);
    inputs.extend(bodies.into_iter().map(|n| n.description));
    let description = json!({
        "operation": name,
        "family": "evaluation",
        "parameters": parameters,
        "inputs": inputs,
        "oracle": dtype.as_ref().map(describe),
        "diagnostic_kind": kind,
        "diagnostic": diagnostic,
    });
    Node {
        name: payload.name,
        single,
        operand: dtype.map(Operand::Typed),
        description,
    }
}

pub(super) fn eval(
    expr: &Expr,
    evaluation: &Expr,
    variant: EvalVariant,
    scope: Binding<'_>,
    depth: usize,
    row_columns: Option<&Schema>,
) -> Node {
    use EvalVariant::*;
    let parameters = match variant {
        List | ListAgg | ArrayAgg => json!({}),
        Array { as_list } => json!({"as_list": as_list}),
        Cumulative { min_samples } => json!({"min_samples": min_samples}),
    };
    if matches!(variant, Cumulative { .. }) && !matches!(scope, Binding::Frame(_)) {
        return finish(
            variant.to_name(),
            parameters,
            Node::gap("nested evaluation scope"),
            Vec::new(),
            Err(unsupported("nested evaluation scope")),
        );
    }
    let payload = child(expr, scope, depth + 1);
    let mut bodies = Vec::with_capacity(1);
    let output = (|| {
        let payload = dtype(&payload, 0)?;
        let element = match (variant, payload) {
            (List | ListAgg, DataType::List(inner)) => inner.as_ref(),
            (List | ListAgg, _) => return Err(invalid("expected List payload").operand(0)),
            #[cfg(feature = "dtype-array")]
            (Array { .. } | ArrayAgg, DataType::Array(inner, _)) => inner.as_ref(),
            #[cfg(feature = "dtype-array")]
            (Array { .. } | ArrayAgg, _) => {
                return Err(invalid("expected Array payload").operand(0));
            },
            #[cfg(not(feature = "dtype-array"))]
            (Array { .. } | ArrayAgg, _) => return Err(unsupported("requires dtype-array")),
            (Cumulative { .. }, dtype) if matches!(expr, Expr::Column(_)) => dtype,
            (Cumulative { .. }, _) => {
                return Err(
                    unsupported("cumulative evaluation requires a direct payload column")
                        .operand(0),
                );
            },
        };
        let scope = Binding::Element {
            dtype: element,
            row_columns,
        };
        if matches!(variant, List | Array { as_list: true }) {
            let mut body = child(evaluation, scope, depth + 1);
            // A variable-length list needs one output dtype, not a row-count proof.
            if !(body.single && body.dtype().is_some())
                && let Err(reason) = body_shape(evaluation, scope, depth + 1)
            {
                body = Node::gap(reason);
            }
            bodies.push(body);
            return Ok(dtype(&bodies[0], 1)?.clone().implode());
        }
        let (body, shape) = scoped_body(evaluation, scope, depth + 1);
        bodies.push(body);
        let body_dtype = dtype(&bodies[0], 1)?.clone();
        let shape = shape.ok_or_else(|| unsupported("scoped body shape is unresolved"))?;
        match (variant, payload, shape) {
            (ListAgg | ArrayAgg | Cumulative { .. }, _, Shape::Scalar) => Ok(body_dtype),
            (Cumulative { .. }, _, Shape::Rows | Shape::Variable) => {
                Err(invalid("cumulative evaluation requires a scalar body").operand(1))
            },
            (ListAgg | ArrayAgg, _, Shape::Rows | Shape::Variable) => Ok(body_dtype.implode()),
            #[cfg(feature = "dtype-array")]
            (Array { as_list: false }, DataType::Array(_, width), Shape::Rows) => {
                Ok(DataType::Array(Box::new(body_dtype), *width))
            },
            (Array { as_list: false }, _, Shape::Scalar | Shape::Variable) => Err(invalid(
                "fixed-width array evaluation requires a length-preserving body",
            )
            .operand(1)),
            _ => Err(unsupported("evaluation layout is not covered")),
        }
    })();
    if bodies.is_empty()
        && output
            .as_ref()
            .is_err_and(|e| e.kind == DiagnosticKind::Unsupported)
    {
        bodies.push(Node::gap("evaluation body was not bound"));
    }
    finish(variant.to_name(), parameters, payload, bodies, output)
}

fn scoped_body(expr: &Expr, scope: Binding<'_>, depth: usize) -> (Node, Option<Shape>) {
    match body_shape(expr, scope, depth) {
        #[cfg(feature = "dtype-struct")]
        Ok(Shape::Variable) if matches!(scope, Binding::Fields { .. }) => (
            Node::gap("variable-length field cannot be aligned to its struct"),
            None,
        ),
        Ok(shape) => (child(expr, scope, depth), Some(shape)),
        Err(reason) => (Node::gap(reason), None),
    }
}

#[cfg(feature = "dtype-struct")]
fn struct_eval(
    expr: &Expr,
    evaluation: &[Expr],
    variant: StructEvalVariant,
    scope: Binding<'_>,
    depth: usize,
) -> Node {
    let payload = child(expr, scope, depth + 1);
    let mut bodies = Vec::with_capacity(evaluation.len());
    let output = (|| {
        let DataType::Struct(fields) = dtype(&payload, 0)? else {
            return Err(invalid("expected Struct payload").operand(0));
        };
        // A direct struct column and its frame peers have the same height.
        let frame_columns = match (scope, expr) {
            (Binding::Frame(schema), Expr::Column(_)) => Some(schema),
            _ => None,
        };
        let scope = Binding::Fields {
            fields,
            frame_columns,
        };
        bodies.extend(
            evaluation
                .iter()
                .map(|expr| scoped_body(expr, scope, depth + 1).0),
        );
        let mut selected = PlIndexMap::default();
        for (i, body) in bodies.iter().enumerate() {
            let dtype = dtype(body, i + 1)?;
            let name = body
                .name
                .as_ref()
                .ok_or_else(|| unsupported("scoped field has no name"))?;
            if selected.insert(name, dtype).is_some() {
                return Err(invalid("duplicate field name in struct evaluation").operand(i + 1));
            }
        }
        let mut output = PlIndexMap::default();
        if variant == StructEvalVariant::WithFields {
            output.extend(fields.iter().map(|f| (f.name(), f.dtype())));
        }
        output.extend(selected);
        Ok(DataType::Struct(
            output
                .into_iter()
                .map(|(name, dtype)| Field::new(name.clone(), dtype.clone()))
                .collect(),
        ))
    })();
    finish(variant.to_name(), json!({}), payload, bodies, output)
}
