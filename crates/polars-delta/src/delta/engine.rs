//! Run Kernel's default readers over the host store, with direct HTTP reads disabled.
use std::sync::{Arc, Mutex, OnceLock};

use bytes::Bytes;
use delta_kernel::schema::SchemaRef;
use delta_kernel::{
    Engine, EngineData, EvaluationHandler, FileDataReadResultIterator, FileMeta, FileSize,
    FileSlice, JsonHandler, KernelError, KernelResult, KernelResultIteratorStatic, ParquetFooter,
    ParquetHandler, PredicateRef, StorageHandler,
};
use delta_kernel_default_engine::DefaultEngineBuilder;
use delta_kernel_default_engine::executor::tokio::TokioBackgroundExecutor;
use object_store::path::Path;
use url::{Position, Url};

use super::error::RefusedRead;
use super::host::Storage;
use super::store::HostStore;

pub(super) struct HostEngine {
    evaluation: Arc<dyn EvaluationHandler>,
    json: Arc<dyn JsonHandler>,
    storage: Arc<HostOnly<dyn StorageHandler>>,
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
                pin_search: None,
            }),
            parquet: Arc::new(HostOnly {
                handler: engine.parquet_handler(),
                origin,
                storage,
                pin_search: None,
            }),
        }
    }

    pub(super) fn for_pin(&self, log_root: &Url) -> Self {
        Self {
            evaluation: self.evaluation.clone(),
            json: self.json.clone(),
            storage: Arc::new(HostOnly {
                handler: self.storage.handler.clone(),
                origin: self.storage.origin.clone(),
                storage: self.storage.storage.clone(),
                pin_search: Some(PinSearch {
                    log_root: log_root.clone(),
                    log_prefix: Path::from_url_path(log_root.path()).ok(),
                    previous_start: Mutex::default(),
                    gap: OnceLock::new(),
                }),
            }),
            parquet: self.parquet.clone(),
        }
    }

    pub(super) fn pin_gap(&self) -> Option<u64> {
        self.storage.pin_search.as_ref()?.gap.get().copied()
    }
}

impl Engine for HostEngine {
    fn evaluation_handler(&self) -> Arc<dyn EvaluationHandler> {
        Arc::clone(&self.evaluation)
    }

    fn storage_handler(&self) -> Arc<dyn StorageHandler> {
        self.storage.clone()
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
    pin_search: Option<PinSearch>,
}

// Kernel's pinned builder lists consecutive, descending numeric windows when it has no
// usable checkpoint hint. A window with no files cannot connect a newer pin to an older
// replay base. Leave the ordinary listing and all checkpoint selection to Kernel.
struct PinSearch {
    log_root: Url,
    log_prefix: Option<Path>,
    previous_start: Mutex<Option<u64>>,
    gap: OnceLock<u64>,
}

impl PinSearch {
    fn is_past_window(&self, location: &Url, end: &str) -> bool {
        if let Some(name) = location.as_str().strip_prefix(self.log_root.as_str()) {
            return name >= end;
        }

        // Kernel reconstructs listing URLs from object keys, so a percent-encoded root
        // can look different in a listing. Match the decoded directory, then compare
        // the first child segment in the listing's URL spelling.
        let Some(prefix) = &self.log_prefix else {
            return false;
        };
        Path::from_url_path(location.path()).is_ok_and(|key| key.prefix_matches(prefix))
            && location
                .path_segments()
                .and_then(|mut parts| parts.nth(prefix.parts_count()))
                .is_some_and(|name| name >= end)
    }

    fn descending_window(&self, path: &Url) -> Option<(u64, u64)> {
        let start = path
            .as_str()
            .strip_prefix(self.log_root.as_str())
            .filter(|name| name.len() == 20 && name.bytes().all(|byte| byte.is_ascii_digit()))
            .and_then(|name| name.parse::<u64>().ok());
        let previous = std::mem::replace(&mut *self.previous_start.lock().unwrap(), start);
        let (start, end) = (start?, previous?);
        (start < end).then_some((start, end))
    }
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
        let files = self.handler.list_from(path)?;
        let Some(search) = &self.pin_search else {
            return Ok(files);
        };
        let Some((start, end)) = search.descending_window(path) else {
            return Ok(files);
        };
        let mut files = files.peekable();
        let end = format!("{end:020}");
        let empty = match files.peek() {
            None => true,
            Some(Ok(file)) => search.is_past_window(&file.location, &end),
            Some(Err(_)) => false,
        };
        if empty {
            search.gap.get_or_init(|| start);
            return Err(KernelError::MissingVersion(start));
        }
        Ok(Box::new(files))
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
    fn pin_search_detects_a_gap_under_an_encoded_cloud_root() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("table");
        let log = root.join("_delta_log");
        std::fs::create_dir_all(&log).unwrap();
        std::fs::write(log.join("00000000000004989960.json"), "{}").unwrap();

        // Back the synthetic S3 origin with local callbacks. Kernel will rebuild the returned
        // URL with "table" even though the requested log root spells it "%74able".
        let local = Url::from_directory_path(dir.path().canonicalize().unwrap()).unwrap();
        let root = Url::parse(&format!("s3://bucket{}%74able/", local.path())).unwrap();
        let log = root.join("_delta_log/").unwrap();
        let host = TestHost::with_listing_limit(2);
        let storage = block_on(host.host().get_storage(local.as_str())).unwrap();
        let engine = HostEngine::new(storage, &root).for_pin(&log);
        let storage = engine.storage_handler();
        let first = storage
            .list_from(&log.join("00000000000004988961").unwrap())
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        assert!(first.location.path().contains("/table/_delta_log/"));
        let error = storage
            .list_from(&log.join("00000000000004987961").unwrap())
            .err()
            .expect("empty interval must stop the search");
        assert!(matches!(error, KernelError::MissingVersion(4_987_961)));
        assert_eq!(engine.pin_gap(), Some(4_987_961));
    }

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
