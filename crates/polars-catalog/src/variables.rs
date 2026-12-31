//! The environment variables of the catalogs of SQL.

/// The catalog of `CATALOG 'default'`.
pub const REST_URI: &str = "POLARS_ICEBERG_REST_URI";
pub const REST_TOKEN: &str = "POLARS_ICEBERG_REST_TOKEN";
pub const REST_WAREHOUSE: &str = "POLARS_ICEBERG_REST_WAREHOUSE";
pub const REST_AUTHORIZATION_TYPE: &str = "POLARS_ICEBERG_REST_AUTHORIZATION_TYPE";
pub const REST_SIGV4_SERVICE: &str = "POLARS_ICEBERG_REST_SIGV4_SERVICE";
pub const REST_SIGV4_REGION: &str = "POLARS_ICEBERG_REST_SIGV4_REGION";
pub const REST_CLIENT_ID: &str = "POLARS_ICEBERG_REST_CLIENT_ID";
pub const REST_CLIENT_SECRET: &str = "POLARS_ICEBERG_REST_CLIENT_SECRET";
pub const REST_OAUTH2_SERVER_URI: &str = "POLARS_ICEBERG_REST_OAUTH2_SERVER_URI";
pub const REST_OAUTH2_SCOPE: &str = "POLARS_ICEBERG_REST_OAUTH2_SCOPE";
pub const REST_ACCESS_DELEGATION_MODE: &str = "POLARS_ICEBERG_REST_ACCESS_DELEGATION_MODE";

/// Allows logins and storage keys over plain `http`, for every catalog.
pub const REST_ALLOW_HTTP: &str = "POLARS_ICEBERG_REST_ALLOW_HTTP";

/// The file of named catalogs, instead of `<config directory>/polars/catalogs.toml`.
pub const CATALOGS_FILE: &str = "POLARS_CATALOGS_FILE";

/// Whether [`REST_ALLOW_HTTP`] is `true` or `1`.
pub fn env_allows_http() -> bool {
    std::env::var(REST_ALLOW_HTTP)
        .is_ok_and(|value| value.eq_ignore_ascii_case("true") || value == "1")
}
