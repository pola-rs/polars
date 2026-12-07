use polars_core::prelude::DataType;
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed, unsupported, validate_concrete};
use serde_json::{Value, json};

use super::describe;
use crate::dsl::{CategoricalFunction, DataTypeExpr};

pub(super) fn parameters(f: &CategoricalFunction) -> Value {
    use CategoricalFunction::*;
    match f {
        #[cfg(feature = "strings")]
        LenBytes | LenChars => json!({}),
        #[cfg(feature = "strings")]
        StartsWith(prefix) => json!({"prefix": prefix}),
        #[cfg(feature = "strings")]
        EndsWith(suffix) => json!({"suffix": suffix}),
        #[cfg(feature = "strings")]
        Slice(offset, length) => json!({"offset": offset, "length": length}),
        To(target, strict) => {
            let target = match target {
                DataTypeExpr::Literal(dtype) => describe(dtype),
                _ => json!({"unavailable": "nonliteral dtype expression"}),
            };
            json!({"target": target, "strict": strict})
        },
        Physical => json!({}),
    }
}

pub(super) fn infer(f: &CategoricalFunction, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use CategoricalFunction::*;
    let [input] = inputs else {
        return Err(malformed("wrong number of categorical operands"));
    };
    let receiver = || match input {
        Operand::Typed(dt) => Ok(dt),
        Operand::IntLiteral(_) => Err(invalid("expected Categorical or Enum").operand(0)),
    };
    let physical = || {
        receiver()?
            .cat_physical()
            .map(DataType::from)
            .map_err(|_| invalid("expected Categorical or Enum").operand(0))
    };
    match f {
        #[cfg(feature = "strings")]
        LenBytes | LenChars => {
            physical()?;
            Ok(DataType::UInt32)
        },
        #[cfg(feature = "strings")]
        StartsWith(_) | EndsWith(_) => {
            physical()?;
            Ok(DataType::Boolean)
        },
        #[cfg(feature = "strings")]
        Slice(..) => {
            physical()?;
            Ok(DataType::String)
        },
        To(target, _) => {
            let DataTypeExpr::Literal(target) = target else {
                return Err(unsupported("nonliteral categorical target dtype").at("target"));
            };
            validate_concrete(target).map_err(|e| e.at("target"))?;
            let physical = target
                .cat_physical()
                .map(DataType::from)
                .map_err(|_| invalid("expected Categorical or Enum target").at("target"))?;
            if !matches!(input, Operand::Typed(dt) if dt == &physical) {
                return Err(unsupported("implicit cast to category ID dtype").operand(0));
            }
            // Validity of any specific ID is an execution question, even for an Enum.
            Ok(target.clone())
        },
        Physical => physical(),
    }
}
