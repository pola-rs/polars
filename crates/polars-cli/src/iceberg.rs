//! The SQL function `read_iceberg`, planned by the Iceberg planner that is linked into this binary.
use std::sync::Once;

use polars_iceberg::iceberg::PLUGIN_V2;
use polars_iceberg_host::{Planner, scan_metadata_file};

/// Makes `read_iceberg` available in SQL.
pub(crate) fn register() {
    static REGISTERED: Once = Once::new();
    REGISTERED.call_once(|| {
        let is_set =
            polars_sql::set_read_iceberg(|path| scan_metadata_file(Planner::V2(&PLUGIN_V2), path));
        assert!(is_set, "another function is registered as `read_iceberg`");
    });
}
