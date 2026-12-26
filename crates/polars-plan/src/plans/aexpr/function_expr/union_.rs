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
fn literal_fits(input: &DataType, to: &DataType) -> bool {
    match input {
        DataType::Unknown(UnknownKind::Int(_)) => to.is_primitive_numeric() || to.is_decimal(),
        DataType::Unknown(UnknownKind::Float) => to.is_float() || to.is_decimal(),
        DataType::Unknown(UnknownKind::Str) => {
            to.is_string() || to.is_categorical() || to.is_enum()
        },
        _ => false,
    }
}

/// A `union_value` can resolve literals in the input, but never change the variant's dtype.
pub(crate) fn value_fits(input: &DataType, to: &DataType) -> bool {
    input == to || input.is_null() || common_dtype(input, to).as_ref() == Some(to)
}

/// Resolve the named arms and optional trailing default before materializing any literal.
pub(crate) fn union_match_dtype(
    names: &[PlSmallStr],
    dtypes: &[DataType],
) -> PolarsResult<DataType> {
    let mut dtype = DataType::Null;
    for (i, dt) in dtypes.iter().enumerate() {
        // Equality ignores dynamic integer magnitudes, even inside containers.
        if dt.is_null() || (*dt == dtype && dt.is_known()) {
            continue;
        }
        let Some(common) = common_dtype(&dtype, dt) else {
            let label = |i: usize| match names.get(i) {
                Some(name) => format!("variant `{name}`"),
                None => "`default`".to_string(),
            };
            let other = dtypes[..i]
                .iter()
                .position(|other| common_dtype(other, dt).is_none())
                .unwrap_or(0);
            polars_bail!(
                SchemaMismatch: "the arms of `union.match` must have the same dtype, \
                but the arm for {} gives `{}` and the arm for {} gives `{dt}`",
                label(other), dtypes[other], label(i)
            );
        };
        dtype = common;
    }
    if dtype.is_known() {
        Ok(dtype)
    } else {
        dtype.materialize_unknown(false)
    }
}

/// Concrete dtypes must agree; only nulls and dynamic literals may adapt to their peer.
fn common_dtype(left: &DataType, right: &DataType) -> Option<DataType> {
    use DataType as D;
    Some(match (left, right) {
        (D::Null, dt) | (dt, D::Null) => dt.clone(),
        (D::Unknown(_), D::Unknown(_)) => polars_core::utils::get_supertype(left, right)?,
        (lit @ D::Unknown(_), dt) | (dt, lit @ D::Unknown(_)) => {
            literal_fits(lit, dt).then(|| dt.clone())?
        },
        (D::List(a), D::List(b)) => common_dtype(a, b)?.implode(),
        #[cfg(feature = "dtype-array")]
        (D::Array(a, aw), D::Array(b, bw)) if aw == bw => {
            D::Array(Box::new(common_dtype(a, b)?), *aw)
        },
        #[cfg(feature = "dtype-map")]
        (D::Map(a), D::Map(b)) => {
            if a.key() != b.key() || !a.key().is_known() {
                return None;
            }
            D::new_map(a.key().clone(), common_dtype(a.value(), b.value())?)
        },
        #[cfg(feature = "dtype-struct")]
        (D::Struct(a), D::Struct(b)) if a.len() == b.len() => {
            let mut fields = Schema::with_capacity(a.len());
            for ((name, lhs), (other, rhs)) in a.iter().zip(b.iter()) {
                if name != other {
                    return None;
                }
                fields.with_column(name.clone(), common_dtype(lhs, rhs)?);
            }
            D::Struct(Arc::new(fields))
        },
        _ => (left == right).then(|| left.clone())?,
    })
}
