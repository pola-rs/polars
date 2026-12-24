//! Tables of catalogs: how a query names them, and the state of a table that it reads.
//!
//! A server has warehouses, which have namespaces, which have tables. In SQL, a catalog is one
//! warehouse of a server, under the name that `ATTACH` gives it:
//!
//! ```text
//! ATTACH 'sales' AS lake (TYPE iceberg, URI 'https://host/catalog')
//!
//! lake.public.orders
//! │    │      └ table
//! │    └ namespace, also called schema; some servers nest them, as in `lake.finance.eu.orders`
//! └ catalog: the warehouse `sales` of that server
//! ```
//!
//! [`CatalogSource`] is the catalog, [`TableIdent`] the namespace and table, [`TableRef`] both.
mod attempt_cell;
#[cfg(feature = "rest")]
pub mod rest;

use std::fmt;
use std::hash::{BuildHasher, RandomState};
use std::sync::{Arc, LazyLock, OnceLock};

pub use attempt_cell::AttemptCell;
use bytes::Bytes;
use polars_error::{PolarsResult, polars_bail, polars_ensure};
use polars_utils::pl_path::PlRefPath;
use polars_utils::pl_str::PlSmallStr;
use url::Url;

/// The name of a table in its catalog.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TableIdent {
    pub namespace: Vec<PlSmallStr>,
    pub name: PlSmallStr,
}

impl fmt::Display for TableIdent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for part in &self.namespace {
            write!(f, "{part}.")?;
        }
        write!(f, "{}", self.name)
    }
}

/// The identity of a catalog. Never an alias.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CatalogSource {
    /// An Iceberg REST catalog.
    Rest {
        /// The address before `/v1/config`, as [`rest_uri`] gives it.
        uri: PlSmallStr,
        warehouse: Option<PlSmallStr>,
    },
}

impl CatalogSource {
    /// A number that is the same for equal sources, in this process only.
    pub fn id(&self) -> u64 {
        static STATE: LazyLock<RandomState> = LazyLock::new(RandomState::new);
        STATE.hash_one(self)
    }
}

/// A table of a catalog.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TableRef {
    pub catalog: CatalogSource,
    pub ident: TableIdent,
}

/// The address of a REST catalog in one spelling. Errors do not quote it.
pub fn rest_uri(uri: &str) -> PolarsResult<PlSmallStr> {
    let url = Url::parse(uri).ok().filter(|url| url.has_host());
    let Some(url) = url.filter(|url| matches!(url.scheme(), "http" | "https")) else {
        polars_bail!(
            SQLInterface: "the address of a catalog must be a URL such as https://<host>/<path>."
        );
    };
    polars_ensure!(
        url.username().is_empty()
            && url.password().is_none()
            && url.query().is_none()
            && url.fragment().is_none(),
        SQLInterface: "the address of a catalog must have no user info, query or fragment."
    );
    Ok(PlSmallStr::from_str(url.as_str().trim_end_matches('/')))
}

/// One immutable state of a table, of which the metadata may be loaded. Not serializable.
// TODO: decide who looks up the version of a Delta table if a catalog (Unity) gives its location.
#[derive(Clone)]
pub enum PinnedTable {
    Iceberg {
        /// Absolute path or URL of the table metadata file, or a name if it has no location.
        metadata_location: PlRefPath,
        /// Whether `metadata_location` is not just a name.
        has_location: bool,
        from_catalog: bool,
        /// The bytes of the metadata file, once read. Every read of the table uses them.
        metadata: Arc<OnceLock<Bytes>>,
        /// Added to the error if the storage of the table cannot be read.
        storage_hint: Option<&'static str>,
    },
}

impl PinnedTable {
    /// An Iceberg table at the metadata file `metadata_location`, which is not read yet.
    pub fn iceberg(metadata_location: PlRefPath) -> Self {
        Self::Iceberg {
            metadata_location,
            has_location: true,
            from_catalog: false,
            metadata: Default::default(),
            storage_hint: None,
        }
    }
}

/// A catalog of tables.
pub trait Catalog: Send + Sync {
    /// The current state of a table. Errors do not name the catalog. Blocking.
    fn pin_table(&self, ident: &TableIdent) -> PolarsResult<PinnedTable>;

    /// The namespaces in `parent`, or at the top if it is empty; `None` if `parent` does not exist.
    /// Errors do not name the catalog. Blocking.
    fn list_namespaces(&self, parent: &[PlSmallStr]) -> PolarsResult<Option<Vec<Vec<PlSmallStr>>>>;

    /// As [`Self::list_namespaces`], for the tables in `namespace`.
    fn list_tables(&self, namespace: &[PlSmallStr]) -> PolarsResult<Option<Vec<TableIdent>>>;
}

/// A table of one statement. All its reads share this, so they see one state of the table.
pub struct TableBinding {
    table: TableRef,
    catalog: Arc<dyn Catalog>,
    pin: AttemptCell<PinnedTable>,
}

impl TableBinding {
    pub fn new(table: TableRef, catalog: Arc<dyn Catalog>) -> Self {
        Self {
            table,
            catalog,
            pin: AttemptCell::default(),
        }
    }

    /// The state of the table, looked up on the first call. Blocking.
    pub fn pin(&self) -> PolarsResult<PinnedTable> {
        self.pin
            .get_or_try_init(|| self.catalog.pin_table(&self.table.ident))
    }
}

impl fmt::Debug for TableBinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TableBinding")
            .field("table", &self.table)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rest_uris() {
        assert_eq!(rest_uri("http://H:80/").unwrap(), "http://h");
        assert_eq!(rest_uri("https://h/a/../c/").unwrap(), "https://h/c");
        for uri in [
            "h/c",
            "s3://bucket/w",
            "https://token@h",
            "https:///token@h/w",
            "https://h?token=1",
            "https://h#x",
        ] {
            assert!(rest_uri(uri).is_err(), "{uri}");
        }
    }
}
