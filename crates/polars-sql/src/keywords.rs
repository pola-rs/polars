//! Keywords that are supported by the Polars SQL interface.
//!
//! This module defines:
//! - all recognised Polars SQL keywords [`all_keywords`]
//! - all recognised Polars SQL functions [`all_functions`]
//! - the named options of each table function [`table_function_options`]
use crate::functions::PolarsSQLFunctions;
use crate::table_functions::PolarsTableFunctions;

/// Get all keywords that are supported by Polars SQL
pub fn all_keywords() -> Vec<&'static str> {
    let mut keywords = vec![];
    keywords.extend_from_slice(PolarsTableFunctions::keywords());
    keywords.extend_from_slice(PolarsSQLFunctions::keywords());

    use sqlparser::keywords;
    let sql_keywords = &[
        keywords::AND,
        keywords::ANTI,
        keywords::ARRAY,
        keywords::AS,
        keywords::ASC,
        keywords::BOOLEAN,
        keywords::BY,
        keywords::CASE,
        keywords::CREATE,
        keywords::DATE,
        keywords::DATETIME,
        keywords::DESC,
        keywords::DISTINCT,
        keywords::DOUBLE,
        keywords::DROP,
        keywords::EXCEPT,
        keywords::EXCLUDE,
        keywords::FLOAT,
        keywords::FROM,
        keywords::FULL,
        keywords::GROUP,
        keywords::HAVING,
        keywords::IN,
        keywords::INNER,
        keywords::INT,
        keywords::INTERSECT,
        keywords::INTERVAL,
        keywords::JOIN,
        keywords::LEFT,
        keywords::LIMIT,
        keywords::NOT,
        keywords::NULL,
        keywords::OFFSET,
        keywords::ON,
        keywords::OR,
        keywords::ORDER,
        keywords::OUTER,
        keywords::REGEXP,
        keywords::RENAME,
        keywords::REPLACE,
        keywords::RIGHT,
        keywords::RLIKE,
        keywords::SELECT,
        keywords::SEMI,
        keywords::SHOW,
        keywords::TABLE,
        keywords::TABLES,
        keywords::THEN,
        keywords::TIME,
        keywords::TRUNCATE,
        keywords::UNION,
        keywords::USING,
        keywords::VARCHAR,
        keywords::WHEN,
        keywords::WHERE,
        keywords::WITH,
    ];
    keywords.extend_from_slice(sql_keywords);
    keywords
}

/// Get a list of all function names that are supported by Polars SQL
pub fn all_functions() -> Vec<&'static str> {
    let mut functions = vec![];
    functions.extend_from_slice(PolarsTableFunctions::keywords());
    functions.extend_from_slice(PolarsSQLFunctions::keywords());
    functions
}

/// The named options of table function `function` (any case), as in `read_csv(f, sep => ';')`.
///
/// `None` when it takes none, is unknown, or is not in this build.
pub fn table_function_options(function: &str) -> Option<&'static [&'static str]> {
    // Checked first: parsing an unknown name panics under POLARS_PANIC_ON_ERR.
    let name = function.to_lowercase();
    if !PolarsTableFunctions::keywords().contains(&name.as_str()) {
        return None;
    }
    name.parse::<PolarsTableFunctions>().ok()?.named_options()
}

#[cfg(test)]
mod tests {
    use super::all_functions;

    #[test]
    fn array_inner_product_aliases_are_discoverable() {
        let functions = all_functions();
        for name in ["array_inner_product", "array_dot_product"] {
            assert!(functions.contains(&name));
        }
    }

    #[test]
    #[cfg(feature = "json")]
    fn read_ndjson_is_discoverable() {
        assert!(all_functions().contains(&"read_ndjson"));
    }
}
