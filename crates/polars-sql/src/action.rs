//! What a SQL statement does, as [`SQLContext::resolve`](crate::SQLContext::resolve) gives it.

use polars_core::prelude::*;
use polars_lazy::frame::LazyFrame;

use crate::catalog::{CatalogPartitionField, CatalogStatement, CatalogTable};

/// What a SQL statement does, resolved without running anything. The caller performs it.
#[derive(Clone)]
pub enum SqlAction {
    /// The statement returns these rows: a query, `DESCRIBE`, `SHOW` or `EXPLAIN`.
    Rows(LazyFrame),
    /// `COPY ... TO '<file>'`: a plan that writes the rows to the file when it runs.
    WriteFile(LazyFrame),
    /// A change to a catalog.
    Catalog(Box<CatalogAction>),
    /// A change to the context, such as registering a table, a view or a macro.
    ///
    /// Not resolved yet: performing it can still fail, e.g. on a table that isn't registered.
    Context {
        /// The statement as written. It has no parameters.
        sql: String,
    },
}

/// A change to a catalog, for the caller to perform.
#[derive(Clone)]
pub enum CatalogAction {
    /// `INSERT INTO` or `INSERT OVERWRITE`: write `rows` to `table`.
    Write {
        /// The table name as the statement wrote it.
        name: String,
        /// The catalog table to write.
        table: CatalogTable,
        /// The columns that `rows` fill, by position. Empty for all of the table's columns, in
        /// the table's order.
        columns: Vec<String>,
        /// The rows, with the types that the query gives them. Converting them to the column
        /// types is up to the caller.
        rows: Box<LazyFrame>,
        /// Replace the table's rows, rather than add to them.
        overwrite: bool,
    },
    /// `CREATE TABLE`, empty or filled by a query.
    Create {
        /// The table name as the statement wrote it.
        name: String,
        /// The catalog table to create.
        table: CatalogTable,
        /// `OR REPLACE`.
        or_replace: bool,
        /// `IF NOT EXISTS`.
        if_not_exists: bool,
        /// What the new table holds.
        contents: TableContents,
        /// The columns declared `NOT NULL`.
        required: Vec<String>,
        /// The table location, from `LOCATION` or the `location` option.
        location: Option<String>,
        /// The other `WITH` options, as table properties.
        properties: Vec<(String, String)>,
        /// The partition fields, in the order written. Empty for an unpartitioned table.
        partition_by: Vec<CatalogPartitionField>,
    },
    /// Any other statement on a catalog: `DELETE`, `UPDATE`, `MERGE`, `TRUNCATE`, `DROP TABLE`,
    /// `ALTER TABLE`, `CALL`, `CREATE SCHEMA`, `DROP SCHEMA`, `SHOW TABLES` or `SHOW SCHEMAS`.
    /// Never `INSERT` or `CREATE TABLE`.
    ///
    /// Not resolved yet: the queries and conditions in `CatalogStatement` are SQL.
    Statement(CatalogStatement),
}

/// What a table that `CREATE TABLE` creates holds.
#[derive(Clone)]
pub enum TableContents {
    /// No rows, with the declared columns.
    Empty(Schema),
    /// The rows of `CREATE TABLE ... AS`. The columns of the table are those of the rows.
    Filled(Box<LazyFrame>),
}
