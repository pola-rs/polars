use super::*;

#[cfg_attr(feature = "ir_serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Clone, PartialEq, Debug, Eq, Hash)]
pub enum IRCategoricalFunction {
    #[cfg(feature = "strings")]
    LenBytes,
    #[cfg(feature = "strings")]
    LenChars,
    #[cfg(feature = "strings")]
    StartsWith(String),
    #[cfg(feature = "strings")]
    EndsWith(String),
    #[cfg(feature = "strings")]
    Slice(i64, Option<usize>),
    To(DataType, bool),
    Physical,
}

impl IRCategoricalFunction {
    pub(super) fn get_field(&self, mapper: FieldsMapper) -> PolarsResult<Field> {
        use IRCategoricalFunction::*;
        #[cfg(feature = "strings")]
        let is_cat = |dt: &DataType| dt.is_categorical() || dt.is_enum();
        match self {
            #[cfg(feature = "strings")]
            LenBytes | LenChars => {
                mapper.ensure_input(self, is_cat)?;
                mapper.with_dtype(DataType::UInt32)
            },
            #[cfg(feature = "strings")]
            StartsWith(_) | EndsWith(_) => {
                mapper.ensure_input(self, is_cat)?;
                mapper.with_dtype(DataType::Boolean)
            },
            #[cfg(feature = "strings")]
            Slice(_, _) => {
                mapper.ensure_input(self, is_cat)?;
                mapper.with_dtype(DataType::String)
            },
            To(dt, _strict) => mapper.with_dtype(dt.clone()),
            Physical => mapper.try_map_dtype(|dt| Ok(DataType::from(dt.cat_physical()?))),
        }
    }

    pub fn function_options(&self) -> FunctionOptions {
        FunctionOptions::elementwise()
    }
}

impl Display for IRCategoricalFunction {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        use IRCategoricalFunction::*;
        let s = match self {
            #[cfg(feature = "strings")]
            LenBytes => "len_bytes",
            #[cfg(feature = "strings")]
            LenChars => "len_chars",
            #[cfg(feature = "strings")]
            StartsWith(_) => "starts_with",
            #[cfg(feature = "strings")]
            EndsWith(_) => "ends_with",
            #[cfg(feature = "strings")]
            Slice(_, _) => "slice",
            To(_, _) => "to",
            Physical => "physical",
        };
        write!(f, "cat.{s}")
    }
}

impl From<IRCategoricalFunction> for IRFunctionExpr {
    fn from(func: IRCategoricalFunction) -> Self {
        IRFunctionExpr::Categorical(func)
    }
}
