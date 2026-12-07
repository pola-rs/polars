use polars_core::prelude::{DataType, Schema};
#[cfg(feature = "dtype-struct")]
use polars_core::prelude::{Field, InitHashMaps, PlIndexSet};
use polars_dtype_spec::{Diagnostic, Operand, invalid, unsupported, validate_concrete};
use polars_utils::unitvec;
use serde_json::{Value, json};

use super::name_binding::bound_metadata;
use super::{Binding, aggregate, child};
use crate::dsl::{DataTypeExpr, Expr, IntDataTypeExpr, SequenceKind};
#[cfg(feature = "dtype-struct")]
use crate::dsl::{FunctionExpr, StructDataTypeExpr, StructFunction};

const MAX_DEPTH: usize = 8;
const MAX_METADATA: usize = 16 * 1024;
#[cfg(feature = "dtype-struct")]
const MAX_FIELDS: usize = 32;

pub(super) fn resolve(
    target: &DataTypeExpr,
    schema: &Schema,
    self_dtype: Option<&DataType>,
    depth: usize,
) -> Result<DataType, Diagnostic> {
    let mut budget = MAX_METADATA;
    let dtype = infer(target, schema, self_dtype, depth, &mut budget)?;
    let mut output_budget = MAX_METADATA;
    check_metadata(&dtype, &mut output_budget)?;
    Ok(dtype)
}

fn infer(
    target: &DataTypeExpr,
    schema: &Schema,
    self_dtype: Option<&DataType>,
    depth: usize,
    budget: &mut usize,
) -> Result<DataType, Diagnostic> {
    use DataTypeExpr as D;
    charge(depth, 32, budget)?;
    let mut visit = |input| infer(input, schema, self_dtype, depth + 1, budget);
    match target {
        D::Literal(dtype) => {
            check_metadata(dtype, budget)?;
            Ok(dtype.clone())
        },
        D::SelfDtype => {
            let dtype =
                self_dtype.ok_or_else(|| invalid("self_dtype has no binding in this context"))?;
            check_metadata(dtype, budget)?;
            Ok(dtype.clone())
        },
        D::OfExpr(expr) => {
            check_original_expr(expr, schema, depth + 1, budget)?;
            let node = child(expr, Binding::Frame(schema), depth + 1);
            match node.operand {
                Some(Operand::Typed(dtype)) if node.single => Ok(dtype),
                _ => Err(unsupported(
                    "dtype_of input has no independent concrete dtype",
                )),
            }
        },
        D::InnerDataType { input, validation } => match (visit(input)?, validation) {
            (DataType::List(inner), None | Some(SequenceKind::List)) => Ok(*inner),
            #[cfg(feature = "dtype-array")]
            (DataType::Array(inner, _), None | Some(SequenceKind::Array)) => Ok(*inner),
            _ => Err(invalid(
                "inner dtype projection needs a matching list or array",
            )),
        },
        D::WrapInList(input) => Ok(DataType::List(Box::new(visit(input)?))),
        #[cfg(feature = "dtype-array")]
        D::WrapInArray(input, width) => Ok(DataType::Array(Box::new(visit(input)?), *width)),
        D::Int(input, op) => integer_projection(visit(input)?, op),
        #[cfg(feature = "dtype-struct")]
        D::Struct(input, op) => struct_projection(visit(input)?, op),
        #[cfg(feature = "dtype-struct")]
        D::StructWithFields(fields) => {
            if fields.len() > MAX_FIELDS {
                return Err(unsupported(
                    "dtype expression exceeds its struct field budget",
                ));
            }
            let mut names = PlIndexSet::with_capacity(fields.len());
            let mut out = Vec::with_capacity(fields.len());
            for (name, target) in fields {
                charge(depth + 1, name.len(), budget)?;
                if !names.insert(name) {
                    return Err(invalid("dtype expression has a duplicate struct field"));
                }
                let dtype = infer(target, schema, self_dtype, depth + 1, budget)?;
                out.push(Field::new(name.clone(), dtype));
            }
            Ok(DataType::Struct(out))
        },
        #[cfg(not(feature = "dtype-array"))]
        D::WrapInArray(..) => Err(unsupported("array dtype expression needs dtype-array")),
        #[cfg(not(feature = "dtype-struct"))]
        D::Struct(..) | D::StructWithFields(_) => {
            Err(unsupported("struct dtype expression needs dtype-struct"))
        },
    }
}

fn check_original_expr(
    expr: &Expr,
    schema: &Schema,
    depth: usize,
    budget: &mut usize,
) -> Result<(), Diagnostic> {
    charge(depth, 32, budget)?;
    match expr {
        Expr::Column(name) => {
            charge(depth, name.len(), budget)?;
            let dtype = schema
                .get(name)
                .ok_or_else(|| invalid("dtype_of column is absent from the frame schema"))?;
            return check_metadata(dtype, budget);
        },
        Expr::Alias(_, name) => charge(depth, name.len(), budget)?,
        Expr::Agg(_) | Expr::BinaryExpr { .. } => {},
        #[cfg(feature = "dtype-struct")]
        Expr::Function {
            function: FunctionExpr::StructExpr(StructFunction::FieldByName(name)),
            input,
        } if input.len() == 1 => charge(depth, name.len(), budget)?,
        _ => {
            return Err(unsupported(
                "dtype_of needs a supported original expression",
            ));
        },
    }
    let mut children = unitvec![];
    expr.nodes(&mut children);
    for expr in children.as_slice() {
        check_original_expr(expr, schema, depth + 1, budget)?;
    }
    Ok(())
}

fn integer_projection(dtype: DataType, op: &IntDataTypeExpr) -> Result<DataType, Diagnostic> {
    use DataType::*;
    use IntDataTypeExpr::*;
    match (dtype, op) {
        (Int8 | UInt8, ToSigned) => Ok(Int8),
        (Int8 | UInt8, ToUnsigned) => Ok(UInt8),
        (Int16 | UInt16, ToSigned) => Ok(Int16),
        (Int16 | UInt16, ToUnsigned) => Ok(UInt16),
        (Int32 | UInt32, ToSigned) => Ok(Int32),
        (Int32 | UInt32, ToUnsigned) => Ok(UInt32),
        (Int64 | UInt64, ToSigned) => Ok(Int64),
        (Int64 | UInt64, ToUnsigned) => Ok(UInt64),
        (Int128, ToSigned) => Ok(Int128),
        (Int128, ToUnsigned) => Err(invalid("no covered unsigned projection of Int128")),
        (UInt128, _) => Err(unsupported("UInt128 signedness projection is not covered")),
        _ => Err(invalid("signedness projection requires an integer dtype")),
    }
}

#[cfg(feature = "dtype-struct")]
fn struct_projection(dtype: DataType, op: &StructDataTypeExpr) -> Result<DataType, Diagnostic> {
    let DataType::Struct(fields) = dtype else {
        return Err(invalid("field dtype projection requires a struct"));
    };
    let field = match op {
        StructDataTypeExpr::FieldDataTypeByName(name) => {
            fields.into_iter().find(|field| field.name() == name)
        },
        StructDataTypeExpr::FieldDataTypeByIndex(i) => {
            let magnitude = usize::try_from(i.unsigned_abs()).ok();
            let index = magnitude.and_then(|m| {
                if *i < 0 {
                    fields.len().checked_sub(m)
                } else {
                    Some(m)
                }
            });
            index.and_then(|i| fields.into_iter().nth(i))
        },
    };
    field
        .map(|field| field.dtype)
        .ok_or_else(|| invalid("requested field is absent from the struct dtype"))
}

fn check_metadata(dtype: &DataType, budget: &mut usize) -> Result<(), Diagnostic> {
    bound_metadata(dtype, 0, budget)
        .ok_or_else(|| unsupported("dtype expression metadata is opaque or exceeds its budget"))?;
    validate_concrete(dtype)
}

fn charge(depth: usize, units: usize, budget: &mut usize) -> Result<(), Diagnostic> {
    if depth > MAX_DEPTH {
        return Err(unsupported("dtype expression exceeds its depth budget"));
    }
    *budget = budget
        .checked_sub(units)
        .ok_or_else(|| unsupported("dtype expression exceeds its metadata budget"))?;
    Ok(())
}

pub(super) fn describe(target: &DataTypeExpr) -> Value {
    let mut budget = MAX_METADATA;
    describe_target(target, 0, &mut budget)
        .unwrap_or_else(|_| json!({"unavailable": "original target descriptor exceeds its budget"}))
}

fn describe_target(
    target: &DataTypeExpr,
    depth: usize,
    budget: &mut usize,
) -> Result<Value, Diagnostic> {
    use DataTypeExpr as D;
    charge(depth, 32, budget)?;
    let mut visit = |input| describe_target(input, depth + 1, budget);
    Ok(match target {
        D::Literal(dtype) => {
            if bound_metadata(dtype, 0, budget).is_some() {
                super::describe(dtype)
            } else {
                json!({"unavailable": "literal dtype metadata"})
            }
        },
        D::OfExpr(expr) => json!({"OfExpr": describe_original_expr(expr, depth + 1, budget)?}),
        D::SelfDtype => json!("SelfDtype"),
        D::WrapInList(input) => json!({"WrapInList": visit(input)?}),
        D::WrapInArray(input, width) => {
            json!({"WrapInArray": {"input": visit(input)?, "width": width}})
        },
        D::InnerDataType { input, validation } => {
            let kind = match validation {
                None => None,
                Some(SequenceKind::List) => Some("list"),
                Some(SequenceKind::Array) => Some("array"),
            };
            json!({"InnerDataType": {"input": visit(input)?, "validation": kind}})
        },
        D::Int(input, op) => {
            let op = match op {
                IntDataTypeExpr::ToSigned => "ToSigned",
                IntDataTypeExpr::ToUnsigned => "ToUnsigned",
            };
            json!({"Int": {"input": visit(input)?, "op": op}})
        },
        D::Struct(input, op) => {
            let input = visit(input)?;
            let field = match op {
                crate::dsl::StructDataTypeExpr::FieldDataTypeByIndex(i) => json!({"index": i}),
                crate::dsl::StructDataTypeExpr::FieldDataTypeByName(name) => {
                    charge(depth, name.len(), budget)?;
                    json!({"name": name.as_str()})
                },
            };
            json!({"Struct": {"input": input, "field": field}})
        },
        D::StructWithFields(fields) => {
            let mut out = Vec::new();
            for (name, target) in fields {
                charge(depth + 1, name.len(), budget)?;
                out.push(json!([
                    name.as_str(),
                    describe_target(target, depth + 1, budget)?
                ]));
            }
            json!({"StructWithFields": out})
        },
    })
}

fn describe_original_expr(
    expr: &Expr,
    depth: usize,
    budget: &mut usize,
) -> Result<Value, Diagnostic> {
    charge(depth, 32, budget)?;
    Ok(match expr {
        Expr::Column(name) => {
            charge(depth, name.len(), budget)?;
            json!({"column": name.as_str()})
        },
        Expr::Alias(input, name) => {
            charge(depth, name.len(), budget)?;
            json!({"Alias": {"name": name.as_str(), "input": describe_original_expr(input, depth + 1, budget)?}})
        },
        Expr::Agg(agg) => {
            let (op, parameters, input) = aggregate::describe(agg);
            json!({"Agg": {"operation": op, "parameters": parameters, "input": describe_original_expr(input, depth + 1, budget)?}})
        },
        Expr::BinaryExpr { left, op, right } => json!({"BinaryExpr": {
            "left": describe_original_expr(left, depth + 1, budget)?,
            "op": op.to_string(),
            "right": describe_original_expr(right, depth + 1, budget)?,
        }}),
        #[cfg(feature = "dtype-struct")]
        Expr::Function {
            function: FunctionExpr::StructExpr(StructFunction::FieldByName(name)),
            input,
        } if input.len() == 1 => {
            charge(depth, name.len(), budget)?;
            json!({"StructField": {"name": name.as_str(), "input": describe_original_expr(&input[0], depth + 1, budget)?}})
        },
        Expr::Selector(_) => json!({"unavailable": "selector expansion"}),
        _ => json!({"unavailable": "unsupported original expression"}),
    })
}
