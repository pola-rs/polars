use super::*;

/// A SQL operation whose semantics depend on the operand dtypes. Only the SQL frontend
/// creates these; they are lowered to ordinary expressions during DSL→IR conversion,
/// once the dtypes are known, so every SQL entry point gets the same result.
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
#[derive(Copy, Clone, PartialEq, Eq, Debug, Hash)]
pub enum SqlFunction {
    /// `lhs <op> rhs`. A decimal literal (or a `CASE` of them) combined with a float
    /// takes the float's type, as a float literal would.
    Binary(SqlBinaryOp),
    /// `IN`: number literals tested against a float take the float's type. Other floats
    /// tested against integers or decimals compare as floats, dates against datetimes as
    /// datetimes, and nested values of the same shape as their supertype. This only gives the
    /// membership; the SQL frontend adds the SQL null and empty set logic.
    #[cfg(feature = "is_in")]
    IsIn { nulls_equal: bool },
    /// A decimal as `Float64`, for SQL functions without decimal implementations.
    ToFloat,
    /// `ROUND`: decimals round half away from zero, as in Postgres.
    #[cfg(feature = "round_series")]
    Round { decimals: u32 },
}

#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
#[derive(Copy, Clone, PartialEq, Eq, Debug, Hash)]
pub enum SqlBinaryOp {
    Plus,
    Minus,
    Mul,
    Div,
    /// The remainder of truncating division, with the dividend's sign.
    Rem,
    /// The integer quotient rounded toward zero.
    IntDiv,
    Eq,
    EqMissing,
    Lt,
    LtEq,
    Gt,
    GtEq,
}

impl SqlBinaryOp {
    pub(crate) fn int_div_input(common: DataType) -> DataType {
        // A narrower quotient can overflow its input type, e.g. -128 DIV -1.
        match common {
            DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32 => DataType::Int64,
            dtype => dtype,
        }
    }

    #[cfg(feature = "dtype-decimal")]
    pub(crate) fn decimal_div_scale(left: usize) -> usize {
        left.max((left + 6).min(12))
    }

    #[cfg(feature = "dtype-decimal")]
    pub(crate) fn decimal_mul_scale(left: usize, right: usize) -> PolarsResult<usize> {
        use polars_compute::decimal::DEC128_MAX_PREC;

        let scale = left + right;
        polars_ensure!(
            scale <= DEC128_MAX_PREC,
            InvalidOperation: "numeric value out of range: multiplication result scale {} exceeds {}",
            scale, DEC128_MAX_PREC
        );
        Ok(scale)
    }
}

impl Display for SqlFunction {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        use SqlBinaryOp as B;
        let name = match self {
            Self::Binary(op) => match op {
                B::Plus => "sql_add",
                B::Minus => "sql_sub",
                B::Mul => "sql_mul",
                B::Div => "sql_div",
                B::Rem => "sql_rem",
                B::IntDiv => "sql_int_div",
                B::Eq => "sql_eq",
                B::EqMissing => "sql_eq_missing",
                B::Lt => "sql_lt",
                B::LtEq => "sql_lt_eq",
                B::Gt => "sql_gt",
                B::GtEq => "sql_gt_eq",
            },
            #[cfg(feature = "is_in")]
            Self::IsIn { .. } => "sql_is_in",
            Self::ToFloat => "sql_to_float",
            #[cfg(feature = "round_series")]
            Self::Round { .. } => "sql_round",
        };
        f.write_str(name)
    }
}
