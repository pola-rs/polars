#![cfg(feature = "parquet")]
use polars_catalog::PinnedTable;
use polars_iceberg::iceberg::PLUGIN_V2;
use polars_iceberg_host::open_table;
use polars_io::cloud::CloudOptions;
use polars_plan::dsl::{DslPlan, ScanRequest, TableOpenOptions};

/// Scans are planned from the metadata file as it was when the table was opened.
#[test]
fn metadata_file_overwritten_after_open() {
    let metadata = r#"{
        "format-version": 2, "table-uuid": "9c12d441-03fe-4693-9a96-a0705ddf69c1",
        "location": "/t", "last-sequence-number": 0, "last-updated-ms": 0, "last-column-id": 1,
        "current-schema-id": 0, "schemas": [{"type": "struct", "schema-id": 0, "fields": [
            {"id": 1, "name": "k", "required": false, "type": "long"}]}],
        "default-spec-id": 0, "partition-specs": [{"spec-id": 0, "fields": []}],
        "last-partition-id": 999, "default-sort-order-id": 0,
        "sort-orders": [{"order-id": 0, "fields": []}]
    }"#;
    let path = std::env::temp_dir().join(format!("polars-{}.metadata.json", std::process::id()));
    for cloud_options in [None, Some(CloudOptions::default())] {
        let table = PinnedTable::iceberg(path.to_str().unwrap().into());
        std::fs::write(&path, metadata).unwrap();
        let options = TableOpenOptions {
            cloud_options,
            ..Default::default()
        };
        let provider = open_table(&PLUGIN_V2, &table, None, &options, |_| Ok(())).unwrap();
        std::fs::write(&path, metadata.replace("\"k\"", "\"l\"")).unwrap();

        assert!(provider.schema().contains("k"));
        let request = ScanRequest {
            limit: None,
            projection: None,
            filter: None,
            filter_columns: None,
            statistics_columns: None,
        };
        let DslPlan::Scan { scan_type, .. } = provider.plan(&request).unwrap().scan else {
            unreachable!()
        };
        let polars_plan::dsl::FileScanDsl::Parquet { options } = *scan_type else {
            unreachable!()
        };
        assert_eq!(options.schema.unwrap(), provider.schema());
    }
    std::fs::remove_file(path).unwrap();
}
