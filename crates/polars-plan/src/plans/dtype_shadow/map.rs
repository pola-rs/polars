use polars_core::prelude::{DataType, IDX_DTYPE};
use polars_dtype_spec::{Diagnostic, Operand, Operation, invalid, malformed, resolve, unsupported};

use crate::dsl::MapFunction;

pub(super) fn infer(f: &MapFunction, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use MapFunction::*;
    let arity = match f {
        Get => return resolve(Operation::MapGet, inputs),
        ContainsKey => 2,
        Entries | Keys | Values | Length => 1,
    };
    if inputs.len() != arity {
        return Err(malformed("wrong number of Map operands"));
    }
    let Operand::Typed(map @ DataType::Map(key, value)) = &inputs[0] else {
        return Err(invalid("expected Map receiver").operand(0));
    };
    match f {
        Entries => Ok(map.map_storage_dtype().unwrap()),
        Keys => Ok(DataType::List(key.clone())),
        Values => Ok(DataType::List(value.clone())),
        Length => Ok(IDX_DTYPE),
        ContainsKey => {
            let Operand::Typed(needle) = &inputs[1] else {
                return Err(unsupported("dynamic map key literal").operand(1));
            };
            contains_key(key, needle)
        },
        Get => unreachable!(),
    }
}

fn contains_key(key: &DataType, needle: &DataType) -> Result<DataType, Diagnostic> {
    if key == needle
        || needle.is_null()
        || (key.is_integer() && needle.is_integer())
        || (key.is_float() && needle.is_float())
    {
        Ok(DataType::Boolean)
    } else if (key.is_integer() && needle.is_float())
        || (key.is_float() && needle.is_integer())
        || ((key.is_enum() || key.is_categorical())
            && (needle.is_enum() || needle.is_categorical()))
    {
        Err(invalid("incompatible Map key and needle dtype").operand(1))
    } else {
        Err(unsupported("Map membership coercion outside the covered key pairs").operand(1))
    }
}
