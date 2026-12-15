use super::*;

#[cfg_attr(feature = "ir_serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, Eq, PartialEq, Debug, Hash)]
pub enum IRUnionFunction {
    Tag,
    Field(PlSmallStr),
    /// Every row holds the input as the variant `variant` of the union `dtype`.
    Value {
        dtype: DataType,
        variant: PlSmallStr,
    },
}

impl IRUnionFunction {
    pub(super) fn get_field(&self, mapper: FieldsMapper) -> PolarsResult<Field> {
        if let Self::Value { dtype, variant } = self {
            return mapper.try_map_dtype(|input| {
                let DataType::Union(fields) = dtype else {
                    unreachable!()
                };
                let expected = fields.variant(fields.try_index_of(variant)?).dtype();
                // Type coercion casts these to the variant's dtype.
                polars_ensure!(
                    value_fits(input, expected),
                    SchemaMismatch: "variant `{variant}` of `{dtype}` has dtype `{expected}`, \
                    got a value of dtype `{input}`; cast the value first"
                );
                Ok(dtype.clone())
            });
        }
        mapper.try_map_dtype(|dtype| {
            let DataType::Union(fields) = dtype else {
                polars_bail!(InvalidOperation: "`{self}` requires a Union dtype, got `{dtype}`");
            };
            Ok(match self {
                Self::Tag => fields.tag_dtype(),
                Self::Field(name) => fields.variant(fields.try_index_of(name)?).dtype().clone(),
                Self::Value { .. } => unreachable!(),
            })
        })
    }

    pub fn function_options(&self) -> FunctionOptions {
        FunctionOptions::elementwise()
    }
}

impl Display for IRUnionFunction {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tag => write!(f, "union.tag"),
            Self::Field(name) => write!(f, "union.field({name})"),
            Self::Value { variant, .. } => write!(f, "union.value({variant})"),
        }
    }
}

impl From<IRUnionFunction> for IRFunctionExpr {
    fn from(value: IRUnionFunction) -> Self {
        Self::UnionExpr(value)
    }
}

/// Whether a dynamic literal of dtype `input` can take the dtype `to` without changing kind.
pub(crate) fn literal_fits(input: &DataType, to: &DataType) -> bool {
    match input {
        DataType::Unknown(UnknownKind::Int(_)) => to.is_primitive_numeric() || to.is_decimal(),
        DataType::Unknown(UnknownKind::Float) => to.is_float() || to.is_decimal(),
        DataType::Unknown(UnknownKind::Str) => {
            to.is_string() || to.is_categorical() || to.is_enum()
        },
        _ => false,
    }
}

/// Whether a value of dtype `input` can become a variant of dtype `to`: it has that dtype, is
/// `Null`, or is a dynamic literal, or a list, array or struct of them, of `to`'s kind.
pub(crate) fn value_fits(input: &DataType, to: &DataType) -> bool {
    match (input, to) {
        _ if input == to || input.is_null() || literal_fits(input, to) => true,
        (DataType::List(input), DataType::List(to)) => value_fits(input, to),
        #[cfg(feature = "dtype-array")]
        (DataType::Array(input, iw), DataType::Array(to, tw)) => iw == tw && value_fits(input, to),
        #[cfg(feature = "dtype-struct")]
        (DataType::Struct(input), DataType::Struct(to)) => {
            input.len() == to.len()
                && input
                    .iter_field_refs()
                    .zip(to.iter_field_refs())
                    .all(|(i, t)| i.name() == t.name() && value_fits(i.dtype(), t.dtype()))
        },
        _ => false,
    }
}
