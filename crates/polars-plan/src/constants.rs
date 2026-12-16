use polars_utils::pl_str::PlSmallStr;

pub const CSE_REPLACED: &str = "__POLARS_CSER_";
pub const POLARS_TMP_PREFIX: &str = "_POLARS_";
pub const POLARS_ELEMENT: &str = "__PL_ELEMENT";
pub const POLARS_STRUCTFIELDS: &str = "__PL_STRUCTFIELDS";
pub const LEN: &str = "len";

const LITERAL_NAME: PlSmallStr = PlSmallStr::from_static("literal");
const LEN_NAME: PlSmallStr = PlSmallStr::from_static(LEN);
const PL_ELEMENT_NAME: PlSmallStr = PlSmallStr::from_static(POLARS_ELEMENT);
const PL_STRUCTFIELDS_NAME: PlSmallStr = PlSmallStr::from_static(POLARS_STRUCTFIELDS);

pub fn get_literal_name() -> PlSmallStr {
    LITERAL_NAME.clone()
}

pub(crate) fn get_len_name() -> PlSmallStr {
    LEN_NAME.clone()
}

pub fn get_pl_element_name() -> PlSmallStr {
    PL_ELEMENT_NAME.clone()
}

pub fn get_pl_structfields_name() -> PlSmallStr {
    PL_STRUCTFIELDS_NAME.clone()
}

/// The prefix of every name that is not a column's own in the schema of a `union.match`.
#[cfg(feature = "dtype-union")]
pub(crate) const POLARS_INTERNAL_PREFIX: &str = "__PL_";

/// The prefix of the name under which a `union.match` holds a column whose own name has the
/// internal prefix.
#[cfg(feature = "dtype-union")]
pub(crate) const POLARS_UNION_MATCH_COLUMN: &str = "__PL_COLUMN.";

/// The prefix of the name under which an `eval` in an arm of a `union.match` holds a field of
/// the enclosing struct.
#[cfg(feature = "dtype-union")]
pub(crate) const POLARS_UNION_MATCH_FIELD: &str = "__PL_FIELD.";
