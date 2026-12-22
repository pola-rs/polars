//! Iceberg tables, planned by the Iceberg planner that is linked into this binary.
use std::sync::Once;

use polars_iceberg::iceberg::PLUGIN_V2;
use polars_iceberg_host::open_table;
use polars_plan::dsl::TableFormat;

/// Makes `read_iceberg` available in SQL.
pub(crate) fn register() {
    static REGISTERED: Once = Once::new();
    REGISTERED.call_once(|| {
        let is_set = TableFormat::Iceberg
            .set_open_fn(|table, options| open_table(&PLUGIN_V2, table, options));
        assert!(is_set, "another function opens Iceberg tables");
    });
}
