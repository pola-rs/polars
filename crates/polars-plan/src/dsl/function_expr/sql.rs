use super::*;

/// A SQL operation whose semantics depend on the operand dtypes. Only the SQL frontend
/// creates these; they are lowered to ordinary expressions during DSL→IR conversion,
/// once the dtypes are known, so every SQL entry point gets the same result.
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
#[derive(Clone, PartialEq, Eq, Debug, Hash)]
pub enum SqlFunction {
    /// `lhs <op> rhs`. A decimal literal (or a `CASE` of them) combined with a float
    /// takes the float's type, as a float literal would. Timestamps are compared and
    /// subtracted in one time zone (see `align_operand_time_zones`). An ISO string literal takes
    /// the type of a date, time or timestamp that it is compared with or subtracted from.
    Binary(SqlBinaryOp),
    /// `IN`: number literals tested against a float take the float's type. Other floats
    /// tested against integers or decimals compare as floats, dates against datetimes as
    /// datetimes, timestamps in one time zone, and nested values of the same shape as their
    /// supertype. ISO strings in a literal list take the type of a date, time or timestamp. This
    /// only gives the membership; the SQL frontend adds the SQL null and empty
    /// set logic.
    #[cfg(feature = "is_in")]
    IsIn { nulls_equal: bool },
    /// A decimal as `Float64`, for SQL functions without decimal implementations.
    ToFloat,
    /// `ROUND`: decimals round half away from zero, as in Postgres.
    #[cfg(feature = "round_series")]
    Round { decimals: u32 },
    /// The input of a `CAST` to the given type, rounded as in Postgres: decimals half away
    /// from zero, and floats half to even into an integer. If `strict`, a value that doesn't
    /// fit raises.
    #[cfg(feature = "round_series")]
    RoundForCast { dtype: DataType, strict: bool },
    /// `ROUND` to the number of decimals in the second input.
    #[cfg(feature = "round_series")]
    RoundTo,
    /// `ARRAY_CONTAINS`, with the timestamps of the array and the value in one time zone.
    #[cfg(feature = "is_in")]
    ArrayContains,
    /// `map[key]`, with the timestamps of the key in the time zones of the keys of the map.
    #[cfg(feature = "dtype-map")]
    MapGet,
    /// The first input, with its timestamps in the time zone that it shares with the second
    /// (see `align_time_zones`).
    AlignTimeZone,
    /// `COALESCE` of values aligned as in `AlignTimeZone`. ISO string literals take the type of
    /// the other values if those are dates, times or timestamps.
    Coalesce,
    /// `GREATEST` of values as in `Coalesce`.
    Greatest,
    /// `LEAST` of values as in `Coalesce`.
    Least,
    /// `CASE` with results as the values in `Coalesce`. The inputs are the result and the
    /// condition of each branch, and the result of `ELSE`.
    Case,
    /// `NULLIF`, with the values compared as in `Binary`.
    NullIf,
    /// A list of values aligned as in `AlignTimeZone`.
    List,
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
    pub fn is_comparison(self) -> bool {
        matches!(
            self,
            Self::Eq | Self::EqMissing | Self::Lt | Self::LtEq | Self::Gt | Self::GtEq
        )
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
            #[cfg(feature = "round_series")]
            Self::RoundForCast { .. } => "sql_round_for_cast",
            #[cfg(feature = "round_series")]
            Self::RoundTo => "sql_round_to",
            #[cfg(feature = "is_in")]
            Self::ArrayContains => "sql_array_contains",
            #[cfg(feature = "dtype-map")]
            Self::MapGet => "sql_map_get",
            Self::AlignTimeZone => "sql_align_time_zone",
            Self::Coalesce => "sql_coalesce",
            Self::Greatest => "sql_greatest",
            Self::Least => "sql_least",
            Self::Case => "sql_case",
            Self::NullIf => "sql_nullif",
            Self::List => "sql_list",
        };
        f.write_str(name)
    }
}
