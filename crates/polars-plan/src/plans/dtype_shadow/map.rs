use polars_core::prelude::{DataType, IDX_DTYPE};
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed};

use crate::dsl::MapFunction;

pub(super) fn infer(f: &MapFunction, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use MapFunction::*;
    let arity = match f {
        Get => return super::domain_lookup::map_get(inputs),
        ContainsKey => return super::domain_lookup::map_contains_key(inputs),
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
        ContainsKey | Get => unreachable!(),
    }
}
