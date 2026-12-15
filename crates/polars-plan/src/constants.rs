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

/// The name under which a `union.match` reads the field `name` of the enclosing struct.
#[cfg(feature = "dtype-union")]
pub(crate) fn union_match_field_name(name: &str) -> PlSmallStr {
    polars_utils::format_pl_smallstr!("{POLARS_STRUCTFIELDS}.{name}")
}

/// The field of the enclosing struct that a `union.match` reads under `alias`, if any.
#[cfg(feature = "dtype-union")]
pub fn union_match_field_of(alias: &str) -> Option<&str> {
    alias.strip_prefix(POLARS_STRUCTFIELDS)?.strip_prefix('.')
}

/// The name under which the default of a `union.match` reads the enclosing `pl.element()`.
#[cfg(feature = "dtype-union")]
pub(crate) fn union_match_element_name() -> PlSmallStr {
    PlSmallStr::from_static("__PL_UNION_MATCH_ELEMENT")
}
