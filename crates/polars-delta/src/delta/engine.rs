//! Run Kernel's default readers over the host store, with direct HTTP reads disabled.
use std::sync::{Arc, OnceLock};

use bytes::Bytes;
use delta_kernel::schema::SchemaRef;
use delta_kernel::{
    Engine, EngineData, EvaluationHandler, FileDataReadResultIterator, FileMeta, FileSize,
    FileSlice, JsonHandler, KernelError, KernelResult, KernelResultIteratorStatic, ParquetFooter,
    ParquetHandler, PredicateRef, StorageHandler,
};
use delta_kernel_default_engine::DefaultEngineBuilder;
use delta_kernel_default_engine::executor::tokio::TokioBackgroundExecutor;
use url::{Position, Url};

use super::error::RefusedRead;
use super::host::Storage;
use super::store::HostStore;

pub(super) struct HostEngine {
    evaluation: Arc<dyn EvaluationHandler>,
    json: Arc<dyn JsonHandler>,
    storage: Arc<dyn StorageHandler>,
    parquet: Arc<dyn ParquetHandler>,
}

impl HostEngine {
    pub(super) fn new(storage: Storage, root: &Url) -> Self {
        // One background thread for all requests, each with its own host storage.
        static EXECUTOR: OnceLock<Arc<TokioBackgroundExecutor>> = OnceLock::new();
        let executor = EXECUTOR.get_or_init(|| Arc::new(TokioBackgroundExecutor::new()));
        let engine = DefaultEngineBuilder::new(Arc::new(HostStore::new(storage.clone(), root)))
            .with_task_executor(Arc::clone(executor))
            .build();
        let origin: Arc<str> = root[..Position::BeforePath].into();
        Self {
            evaluation: engine.evaluation_handler(),
            json: engine.json_handler(),
            storage: Arc::new(HostOnly {
                handler: engine.storage_handler(),
                origin: Arc::clone(&origin),
                storage: storage.clone(),
            }),
            parquet: Arc::new(HostOnly {
                handler: engine.parquet_handler(),
                origin,
                storage,
            }),
        }
    }
}

impl Engine for HostEngine {
    fn evaluation_handler(&self) -> Arc<dyn EvaluationHandler> {
        Arc::clone(&self.evaluation)
    }

    fn storage_handler(&self) -> Arc<dyn StorageHandler> {
        Arc::clone(&self.storage)
    }

    fn json_handler(&self) -> Arc<dyn JsonHandler> {
        Arc::clone(&self.json)
    }

    fn parquet_handler(&self) -> Arc<dyn ParquetHandler> {
        Arc::clone(&self.parquet)
    }
}

// Kernel's default storage and Parquet handlers can use their own HTTP client for signed
// URLs, including sidecar locations taken from the log. Refuse all HTTP(S) queries at those
// entry points so the rule doesn't depend on Kernel's list of recognized signing parameters.
pub(super) fn check_url(url: &Url) -> Result<(), RefusedRead> {
    if matches!(url.scheme(), "http" | "https") && url.query().is_some() {
        // The query may contain credentials.
        return Err(RefusedRead::HttpQuery);
    }
    Ok(())
}

struct HostOnly<T: ?Sized> {
    handler: Arc<T>,
    origin: Arc<str>,
    storage: Storage,
}

impl<T: ?Sized> HostOnly<T> {
    fn check(&self, url: &Url) -> KernelResult<()> {
        let refuse = |error| KernelError::generic_err(self.storage.record_refusal(error));
        check_url(url).map_err(refuse)?;
        // The store supplies the table's scheme and authority when converting a file key
        // back to a URL. A sidecar at another origin could otherwise read the wrong object.
        if url[..Position::BeforePath] != *self.origin {
            return Err(refuse(RefusedRead::CrossOrigin));
        }
        Ok(())
    }
}

impl StorageHandler for HostOnly<dyn StorageHandler> {
    fn list_from(&self, path: &Url) -> KernelResult<KernelResultIteratorStatic<FileMeta>> {
        self.check(path)?;
        self.handler.list_from(path)
    }

    fn read_files(&self, files: Vec<FileSlice>) -> KernelResult<KernelResultIteratorStatic<Bytes>> {
        for (url, _) in &files {
            self.check(url)?;
        }
        self.handler.read_files(files)
    }

    fn copy_atomic(&self, src: &Url, dest: &Url) -> KernelResult<()> {
        self.handler.copy_atomic(src, dest)
    }

    fn put(&self, path: &Url, data: Bytes, overwrite: bool) -> KernelResult<()> {
        self.handler.put(path, data, overwrite)
    }

    fn head(&self, path: &Url) -> KernelResult<FileMeta> {
        self.check(path)?;
        self.handler.head(path)
    }

    fn delete(&self, path: &Url) -> KernelResult<()> {
        self.handler.delete(path)
    }
}

impl ParquetHandler for HostOnly<dyn ParquetHandler> {
    fn read_parquet_files(
        &self,
        files: &[FileMeta],
        physical_schema: SchemaRef,
        predicate: Option<PredicateRef>,
    ) -> KernelResult<FileDataReadResultIterator> {
        for file in files {
            self.check(&file.location)?;
        }
        self.handler
            .read_parquet_files(files, physical_schema, predicate)
    }

    fn read_parquet_footer(&self, file: &FileMeta) -> KernelResult<ParquetFooter> {
        self.check(&file.location)?;
        self.handler.read_parquet_footer(file)
    }

    fn write_parquet_file(
        &self,
        location: Url,
        data: KernelResultIteratorStatic<Box<dyn EngineData>>,
    ) -> KernelResult<FileSize> {
        self.handler.write_parquet_file(location, data)
    }
}

#[cfg(test)]
mod tests {
    use std::slice::from_ref;

    use delta_kernel::schema::StructType;
    use futures::executor::block_on;
    use polars_io_ext_ffi::common::FfiErrorKind;

    use super::*;
    use crate::delta::error::from_kernel;
    use crate::delta::test_host::TestHost;

    #[test]
    fn signed_urls_are_refused_before_reading() {
        let host = TestHost::new();
        let root = Url::parse("https://example.invalid/table/").unwrap();
        // The callbacks back this synthetic HTTPS origin with local storage.
        let storage = block_on(host.host().get_storage("file:///table/")).unwrap();
        let engine = HostEngine::new(storage, &root);
        let sidecar = FileMeta {
            location: Url::parse(
                "https://example.invalid/table/_delta_log/_sidecars/a.parquet?token=secret",
            )
            .unwrap(),
            last_modified: 0,
            size: 256,
        };
        let schema = Arc::new(StructType::try_new([]).unwrap());
        let refused = |err: Option<KernelError>| {
            let err = from_kernel(
                "cannot read log",
                err.expect("expected a signed URL refusal"),
            );
            assert_eq!(err.kind(), FfiErrorKind::INVALID_ARGUMENT);
            assert!(err.message().contains("HTTP(S) URLs with a query"));
            assert!(!err.message().contains("secret"));
        };
        refused(
            engine
                .storage_handler()
                .read_files(vec![(sidecar.location.clone(), None)])
                .err(),
        );
        refused(
            engine
                .parquet_handler()
                .read_parquet_files(from_ref(&sidecar), schema, None)
                .err(),
        );
        refused(engine.parquet_handler().read_parquet_footer(&sidecar).err());
        let other_origin = FileMeta {
            location: Url::parse("s3://another-bucket/sidecar").unwrap(),
            ..sidecar
        };
        let error = engine
            .parquet_handler()
            .read_parquet_footer(&other_origin)
            .err()
            .unwrap();
        let error = from_kernel("cannot read log", error);
        assert_eq!(error.kind(), FfiErrorKind::INVALID_ARGUMENT);
    }
    #[test]
    fn footer_preserves_host_storage_error_kinds() {
        use polars_io_ext_ffi::common::{FfiError, FfiFuture, FfiResult, FfiStr, FutureExt};
        use polars_io_ext_ffi::delta_v1::{RangeRead, StorageHandle};

        use crate::delta::host::Host;

        unsafe extern "C" fn fail_range(
            _: StorageHandle,
            _: FfiStr,
            _: u64,
            _: u64,
        ) -> FfiFuture<FfiResult<RangeRead>> {
            std::future::ready(FfiResult::Err(FfiError::new(
                FfiErrorKind::IO,
                "checkpoint read failed",
            )))
            .into_ffi()
        }

        unsafe extern "C" fn refuse_range(
            _: StorageHandle,
            _: FfiStr,
            _: u64,
            _: u64,
        ) -> FfiFuture<FfiResult<RangeRead>> {
            std::future::ready(FfiResult::Err(FfiError::new(
                FfiErrorKind::INVALID_ARGUMENT,
                "checkpoint read refused",
            )))
            .into_ffi()
        }

        let temp = tempfile::tempdir().unwrap();
        let root = Url::from_directory_path(temp.path()).unwrap();
        let file = FileMeta {
            location: root
                .join("00000000000000000000.checkpoint.parquet")
                .unwrap(),
            last_modified: 0,
            size: 256,
        };
        let host = TestHost::new();
        let footer_error_kind = |vtable| {
            let host = unsafe { Host::from_raw(&vtable).unwrap() };
            let storage = block_on(host.get_storage(root.as_str())).unwrap();
            let engine = HostEngine::new(storage, &root);
            let error = engine
                .parquet_handler()
                .read_parquet_footer(&file)
                .err()
                .unwrap();
            from_kernel("cannot read checkpoint", error).kind()
        };
        assert_eq!(footer_error_kind(host.vtable()), FfiErrorKind::NOT_FOUND);
        assert_eq!(
            footer_error_kind(polars_io_ext_ffi::delta_v1::Host {
                storage_get_range: fail_range,
                ..host.vtable()
            }),
            FfiErrorKind::IO,
        );
        assert_eq!(
            footer_error_kind(polars_io_ext_ffi::delta_v1::Host {
                storage_get_range: refuse_range,
                ..host.vtable()
            }),
            FfiErrorKind::INVALID_ARGUMENT,
        );
    }
}
