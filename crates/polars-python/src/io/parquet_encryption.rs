use polars::prelude::PolarsError;
use polars_io::parquet::encryption::{ParquetDecryption, ParquetEncryption};
use polars_parquet::parquet::encryption::decrypt::FileDecryptionProperties;
use polars_parquet::parquet::encryption::encrypt::FileEncryptionProperties;
use polars_utils::pl_path::PlRefPath;
use pyo3::prelude::*;

use crate::error::PyPolarsErr;
use crate::prelude::Wrap;

/// Determines how to decrypt Parquet files.
///
/// Constructed from explicit keys here, or with keys from a KMS in `parquet_kms`.
#[pyclass(frozen, from_py_object)]
#[derive(Clone)]
pub struct PyParquetDecryption {
    pub inner: ParquetDecryption,
}

#[pymethods]
impl PyParquetDecryption {
    #[staticmethod]
    #[expect(clippy::type_complexity)]
    fn from_iceberg_keys(
        files: Vec<(Wrap<PlRefPath>, Vec<u8>, Option<Vec<u8>>)>,
        puffin: Vec<(Wrap<PlRefPath>, Vec<u8>)>,
    ) -> PyResult<Self> {
        let files = files
            .into_iter()
            .map(|(path, key, aad)| {
                let mut builder = FileDecryptionProperties::builder(key);
                if let Some(aad) = aad {
                    builder = builder.with_aad_prefix(aad);
                }
                builder.build().map(|properties| (path.0, properties))
            })
            .collect::<Result<_, _>>()
            .map_err(|e| PyPolarsErr::from(PolarsError::from(e)))?;
        Ok(Self {
            inner: ParquetDecryption::from_iceberg_keys(
                files,
                puffin
                    .into_iter()
                    .map(|(path, key)| (path.0, key.into()))
                    .collect(),
            ),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (footer_key, column_keys, aad_prefix, verify_footer_signature))]
    fn from_keys(
        footer_key: Vec<u8>,
        column_keys: Vec<(String, Vec<u8>)>,
        aad_prefix: Option<Vec<u8>>,
        verify_footer_signature: bool,
    ) -> PyResult<Self> {
        let mut builder = FileDecryptionProperties::builder(footer_key);
        for (column_name, key) in column_keys {
            builder = builder.with_column_key(&column_name, key);
        }
        if let Some(aad_prefix) = aad_prefix {
            builder = builder.with_aad_prefix(aad_prefix);
        }
        if !verify_footer_signature {
            builder = builder.disable_footer_signature_verification();
        }
        let properties = builder
            .build()
            .map_err(|e| PyPolarsErr::from(PolarsError::from(e)))?;
        Ok(Self {
            inner: properties.into(),
        })
    }
}

/// Determines how to encrypt Parquet files.
///
/// Constructed from explicit keys here, or with keys from a KMS in `parquet_kms`.
#[pyclass(frozen, from_py_object)]
#[derive(Clone)]
pub struct PyParquetEncryption {
    pub inner: ParquetEncryption,
}

#[pymethods]
impl PyParquetEncryption {
    #[staticmethod]
    #[pyo3(signature = (footer_key, column_keys, plaintext_footer, aad_prefix, store_aad_prefix))]
    fn from_keys(
        footer_key: Vec<u8>,
        column_keys: Vec<(String, Vec<u8>)>,
        plaintext_footer: bool,
        aad_prefix: Option<Vec<u8>>,
        store_aad_prefix: bool,
    ) -> PyResult<Self> {
        let mut builder =
            FileEncryptionProperties::builder(footer_key).with_plaintext_footer(plaintext_footer);
        for (column_name, key) in column_keys {
            builder = builder.with_column_key(&column_name, key);
        }
        if let Some(aad_prefix) = aad_prefix {
            builder = builder
                .with_aad_prefix(aad_prefix)
                .with_aad_prefix_storage(store_aad_prefix);
        }
        let properties = builder
            .build()
            .map_err(|e| PyPolarsErr::from(PolarsError::from(e)))?;
        Ok(Self {
            inner: properties.into(),
        })
    }
}
