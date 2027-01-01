//! Iceberg tables, planned by the Iceberg planner that is linked into this binary.
use std::sync::Once;

use polars_iceberg::iceberg::PLUGIN_V2;
use polars_iceberg_host::{metadata_table, metadata_table_schema, open_table, pruning_filter};
use polars_plan::dsl::{TableFormat, TableFormatFns};

/// Makes `read_iceberg` and attached Iceberg catalogs available in SQL.
pub(crate) fn register() {
    static REGISTERED: Once = Once::new();
    REGISTERED.call_once(|| {
        let is_set = TableFormat::Iceberg.set_fns(TableFormatFns {
            open: |table, version, options| {
                open_table(&PLUGIN_V2, table, version, options, |_| Ok(()))
            },
            pruning_filter,
            metadata_table: |table, name| metadata_table(table, name, |_| Ok(())),
            metadata_table_schema,
        });
        assert!(is_set, "another function opens Iceberg tables");
        polars::sql::enable_read_iceberg();
    });
}
