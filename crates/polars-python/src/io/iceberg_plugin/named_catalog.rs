//! Tables of the Iceberg REST catalogs that Python knows by name (`_catalog_resolver.py`).

use std::collections::BTreeMap;

use polars_catalog::rest::{NamedAddress, NamedTable, RestCatalog, renew_from_origin};
use polars_catalog::{PinnedTable, TableIdent, TokenFunction};
use polars_error::{PolarsError, PolarsResult, polars_err};
use polars_iceberg_host::MetadataFile;
use polars_io::cloud::CloudOptions;
use polars_io::cloud::vended::set_renew_fn;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::utils::EnterPolarsExt;

/// Lets this process renew the storage keys of scans that another process planned.
pub(crate) fn register_renewal() {
    set_renew_fn(|origin, scope| renew_from_origin(origin, scope, find_address));
}

fn find_address(name: &str) -> PolarsResult<NamedAddress> {
    polars_utils::python_stack::attach(|py| {
        let address = py
            .import("polars.io.iceberg._catalog_resolver")?
            .call_method1("rest_address", (name,))?;
        match address.is_none() {
            true => Ok(None),
            false => Ok(Some(address.extract::<Address>()?.named(name))),
        }
    })
    .map_err(|e: PyErr| polars_err!(ComputeError: "{}", message(&e)))?
    .ok_or_else(|| {
        polars_err!(
            ComputeError:
            "this process has no address for the Iceberg catalog '{name}', which gives the storage credentials"
        )
    })
}

/// The message of an exception. This can run code of the user: not to be done under a lock.
fn message(e: &PyErr) -> String {
    polars_utils::python_stack::attach(|py| match e.value(py).str() {
        Ok(msg) => msg.to_string_lossy().into_owned(),
        Err(_) => "<exception str() failed>".to_string(),
    })
}

/// An `IcebergRestAddress`.
#[derive(FromPyObject)]
pub struct Address {
    uri: String,
    token: Option<Py<PyAny>>,
    show_messages: bool,
}

impl Address {
    fn named(self, catalog: &str) -> NamedAddress {
        let token = self.token.map(|function| {
            let catalog = catalog.to_string();
            TokenFunction::new(move || {
                polars_utils::python_stack::attach(|py| {
                    let token = function.call0(py).map_err(|e| {
                        let kind = e.get_type(py).name();
                        let kind = kind.map(|name| name.to_string()).unwrap_or_default();
                        let msg = message(&e);
                        polars_err!(
                            ComputeError: "the token function of catalog '{catalog}' failed: {kind}: {msg}"
                        )
                    })?;
                    // The error does not quote the token.
                    (token.extract::<String>(py)).map_err(|_| {
                        polars_err!(ComputeError: "the token of a catalog must be a string")
                    })
                })
            })
        });
        NamedAddress {
            uri: self.uri,
            token,
            show_messages: self.show_messages,
        }
    }
}

/// One state of a table, as its catalog gave it.
#[pyclass(frozen)]
pub struct PyIcebergCatalogTable(NamedTable);

impl PyIcebergCatalogTable {
    pub(super) fn metadata_file(&self) -> MetadataFile {
        let PinnedTable::Iceberg {
            metadata_location,
            metadata,
            ..
        } = &self.0.table;
        MetadataFile::with_bytes(metadata_location.to_string(), metadata.clone())
    }

    /// With the storage keys of the catalog, if it gave any.
    pub(super) fn cloud_options(&self) -> Option<CloudOptions> {
        let PinnedTable::Iceberg { cloud_options, .. } = &self.0.table;
        cloud_options.clone()
    }
}

#[pymethods]
impl PyIcebergCatalogTable {
    /// Asks the catalog.
    #[new]
    fn new(
        py: Python<'_>,
        catalog: String,
        address: Address,
        identifier: Vec<String>,
    ) -> PyResult<Self> {
        let address = address.named(&catalog);
        py.enter_polars(|| -> PolarsResult<Self> {
            let ident = TableIdent::new(identifier)?;
            let describe = |e: PolarsError| {
                e.wrap_msg(|msg| format!("table '{ident}' of catalog '{catalog}': {msg}"))
            };
            let catalog = RestCatalog::named(&catalog, address)?;
            let mut table = catalog.load(&ident).map_err(describe)?;
            table.refusal = table.refusal.map(describe);
            Ok(Self(table))
        })
    }

    /// Why PyIceberg has to read the table, if it has to.
    fn refusal(&self) -> Option<String> {
        self.0.refusal.as_ref().map(ToString::to_string)
    }

    fn uuid(&self) -> Option<&str> {
        self.0.facts.id.uuid.as_deref()
    }

    /// The settings of the catalog for the files, which can hold secrets.
    fn storage_properties(&self) -> BTreeMap<String, String> {
        self.0.facts.storage.clone()
    }

    /// The directory of the table.
    pub(super) fn location(&self) -> &str {
        &self.0.facts.id.location
    }

    fn metadata_location(&self) -> Option<&str> {
        self.0.facts.metadata_location.as_deref()
    }

    fn metadata_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        let PinnedTable::Iceberg { metadata, .. } = &self.0.table;
        PyBytes::new(py, metadata.get().expect("in the answer of the catalog"))
    }

    /// Whether the catalog gave storage keys.
    fn has_credentials(&self) -> bool {
        self.cloud_options().is_some()
    }
}
