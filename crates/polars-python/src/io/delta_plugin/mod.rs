mod convert;
mod host;
mod schema;
use std::ffi::CStr;
use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher};
use std::sync::{Arc, Condvar, Mutex};

use polars::prelude::CloudScheme;
use polars::prelude::deletion::{DeltaDeletionVectorDecoder, set_delta_deletion_vector_decoder};
use polars_arrow::bitmap::Bitmap;
use polars_buffer::SharedStorage;
use polars_error::{PolarsError, PolarsResult, polars_bail, polars_err};
use polars_io_ext_ffi::common::{FfiError, FfiErrorKind, FfiSlice};
use polars_io_ext_ffi::delta_v1;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods};

use super::iceberg_plugin::metadata_cache::{PyIcebergMetadataFileCache, ScopedMetadataCache};
use crate::error::PyPolarsErr;
use crate::io::cloud_options::OptPyCloudOptions;
use crate::lazyframe::PyLazyFrame;
use crate::utils::EnterPolarsExt;

/// Delta plugin IDs this Polars can call, oldest first. Removing an ID drops support for
/// plugins that only provide it.
pub const SUPPORTED_IDS: &[&CStr] = &[delta_v1::ID];

/// Python distribution name of the plugin, for error messages.
const PLUGIN_NAME: &str = "polars_delta";

enum Dispatch {
    V2(&'static delta_v1::Plugin),
}

fn dispatch(capsule: &Bound<'_, PyCapsule>) -> PolarsResult<Dispatch> {
    // SAFETY: Plugin capsule names are static; the name is only used during this call.
    let name = capsule
        .name()
        .map_err(|e| polars_err!(ComputeError: "invalid {PLUGIN_NAME} capsule: {e}"))?
        .map(|n| unsafe { n.as_cstr() }.to_owned());

    match name.as_deref() {
        Some(id) if id == delta_v1::ID => {
            let ptr = capsule
                .pointer_checked(Some(id))
                .map_err(|e| polars_err!(ComputeError: "invalid {PLUGIN_NAME} capsule: {e}"))?;
            // SAFETY: A capsule with this name points to a static `delta_v1::Plugin`, and plugin
            // extension modules are never unloaded.
            Ok(Dispatch::V2(unsafe {
                &*(ptr.as_ptr() as *const delta_v1::Plugin)
            }))
        },
        _ => polars_bail!(
            ComputeError:
            "unsupported {PLUGIN_NAME} plugin ID {}; this Polars supports {:?}",
            name.map_or_else(|| "<none>".to_owned(), |n| format!("{:?}", n.to_string_lossy())),
            SUPPORTED_IDS.iter().map(|id| id.to_str().unwrap()).collect::<Vec<_>>()
        ),
    }
}

/// Serves deletion-vector decoding from the plugin's vtable; registered with the host's scan
/// engine, which does all I/O itself.
struct PluginDecoder(&'static delta_v1::Plugin);

fn keep_mask_to_bitmap(mask: delta_v1::KeepMask) -> PolarsResult<Bitmap> {
    let len = usize::try_from(mask.len)
        .ok()
        .filter(|len| len.div_ceil(8) <= mask.bytes.len())
        .ok_or_else(|| polars_err!(ComputeError: "{PLUGIN_NAME}: invalid keep mask length"))?;
    // The buffer stays owned by the plugin's allocator (released through its callback when the
    // bitmap's last reference drops): no copy. The plugin module is never unloaded.
    let storage = SharedStorage::from_owner(mask.bytes);
    // SAFETY: `len` bits fit in the storage, checked above.
    Ok(unsafe { Bitmap::from_inner_unchecked(storage, 0, len, None) })
}

fn decode_err(e: FfiError) -> PolarsError {
    polars_err!(ComputeError: "{}", e.message())
}

impl DeltaDeletionVectorDecoder for PluginDecoder {
    fn decode_inline(
        &self,
        data: &[u8],
        size: u32,
        cardinality: u64,
        max_rows: usize,
    ) -> PolarsResult<Bitmap> {
        let mask = unsafe {
            (self.0.decode_inline)(FfiSlice::new(data), size, cardinality, max_rows as u64)
        }
        .into_result()
        .map_err(decode_err)?;
        keep_mask_to_bitmap(mask)
    }

    fn decode_frame(
        &self,
        frame: &[u8],
        offset: u64,
        expected_size: u32,
        cardinality: u64,
        max_rows: usize,
    ) -> PolarsResult<Bitmap> {
        let mask = unsafe {
            (self.0.decode_frame)(
                FfiSlice::new(frame),
                offset,
                expected_size,
                cardinality,
                max_rows as u64,
            )
        }
        .into_result()
        .map_err(decode_err)?;
        keep_mask_to_bitmap(mask)
    }

    fn check_file_version(&self, header: &[u8]) -> PolarsResult<()> {
        unsafe { (self.0.check_file_version)(FfiSlice::new(header)) }
            .into_result()
            .map_err(decode_err)
    }
}

fn register_decoder(plugin: &'static delta_v1::Plugin) {
    set_delta_deletion_vector_decoder(Arc::new(PluginDecoder(plugin)));
}

/// Loads the decoder run on Rust threads, and whether the interpreter is about to shut down.
/// Python state must not be touched by a foreign thread once finalization begins: CPython aborts
/// ("the GIL is released", "thread state must be current"), and `Py_IsFinalizing` alone leaves a
/// window between the check and taking the GIL. So an `atexit` hook, which runs before
/// finalization, refuses new loads and waits for the running ones.
static LOADS: Mutex<(bool, usize)> = Mutex::new((false, 0));
static LOADS_DONE: Condvar = Condvar::new();

struct LoadGuard;

impl LoadGuard {
    /// `None` once the interpreter is shutting down.
    fn begin() -> Option<Self> {
        let mut loads = LOADS.lock().unwrap();
        if loads.0 {
            return None;
        }
        loads.1 += 1;
        Some(Self)
    }
}

impl Drop for LoadGuard {
    fn drop(&mut self) {
        LOADS.lock().unwrap().1 -= 1;
        LOADS_DONE.notify_all();
    }
}

/// `atexit` hook: no decoder load starts after this, and none is running when it returns.
#[pyfunction]
fn _delta_plugin_stop_loading(py: Python<'_>) {
    py.detach(|| {
        let mut loads = LOADS.lock().unwrap();
        loads.0 = true;
        while loads.1 > 0 {
            loads = LOADS_DONE.wait(loads).unwrap();
        }
    });
}

/// Make scans find the decoder in a process that did not resolve the plan: on first need, import
/// the Python layer and let it load the installed plugin. Called at module init.
pub fn install_decoder_loader(py: Python<'_>) -> PyResult<()> {
    py.import("atexit")?.call_method1(
        "register",
        (wrap_pyfunction!(_delta_plugin_stop_loading, py)?,),
    )?;
    polars::prelude::deletion::set_delta_deletion_vector_decoder_loader(Box::new(|| {
        // This runs on a blocking-pool thread that can outlive the interpreter (a scan collected
        // from a daemon thread or an atexit hook): it must not attach once shutdown has begun.
        let Some(_guard) = LoadGuard::begin() else {
            return Err("the Python interpreter is shutting down".to_string());
        };
        // `attach` is reentrant for a thread that already holds the GIL.
        Python::try_attach(|py| {
            let reason = py
                .import("polars.io.delta._plugin")
                .and_then(|m| m.call_method0("dv_decoder_load_error"))
                .and_then(|r| r.extract::<Option<String>>());
            match reason {
                Ok(None) => Ok(()),
                Ok(Some(why)) => Err(why),
                Err(e) => Err(format!("failed to load: {e}")),
            }
        })
        .unwrap_or_else(|| Err("the Python interpreter is shutting down".to_string()))
    }));
    Ok(())
}

/// Register the plugin's deletion-vector decoder with the scan engine. Scans resolved by
/// `deltalake` can have native descriptors too, so the Python layer calls this whenever the
/// plugin is installed.
#[pyfunction]
pub fn _delta_plugin_register_decoder(capsule: &Bound<'_, PyAny>) -> PyResult<()> {
    let capsule = capsule.cast::<PyCapsule>()?;
    let Dispatch::V2(plugin) = dispatch(capsule).map_err(PyPolarsErr::from)?;
    register_decoder(plugin);
    Ok(())
}

/// Whether a deletion-vector decoder is registered.
#[pyfunction]
pub fn _delta_plugin_decoder_registered() -> bool {
    polars::prelude::deletion::delta_deletion_vector_decoder().is_some()
}

/// A `scheme://` prefix whose scheme Polars does not know, or `hf://`, which the
/// object store setup cannot open without resolving it first.
fn has_unknown_scheme(uri: &str) -> bool {
    let Some((scheme, _)) = uri.split_once("://") else {
        return false;
    };
    let mut chars = scheme.chars();
    chars.next().is_some_and(|c| c.is_ascii_alphabetic())
        && scheme.len() > 1 // A single letter is a Windows drive.
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        && CloudScheme::from_path(uri).is_none_or(|s| matches!(s, CloudScheme::Hf))
}

#[pyfunction]
#[pyo3(signature = (capsule, *, table_uri, version, timestamp_ms, projection, filter_columns, statistics_columns, limit, use_metadata_statistics, schema_only=false, verbose, testing_fail, storage_options, credential_provider, metadata_cache))]
#[allow(clippy::too_many_arguments)]
pub fn _delta_plugin_scan(
    py: Python<'_>,
    capsule: &Bound<'_, PyAny>,
    table_uri: String,
    version: Option<i64>,
    timestamp_ms: Option<i64>,
    projection: Option<Vec<String>>,
    filter_columns: Option<Vec<String>>,
    statistics_columns: Option<Vec<String>>,
    limit: Option<u64>,
    use_metadata_statistics: bool,
    schema_only: bool,
    verbose: bool,
    testing_fail: Option<String>,
    storage_options: OptPyCloudOptions,
    credential_provider: Option<Py<PyAny>>,
    metadata_cache: PyRef<'_, PyIcebergMetadataFileCache>,
) -> PyResult<(PyLazyFrame, i64, String)> {
    let capsule = capsule.cast::<PyCapsule>()?;
    let Dispatch::V2(plugin) = dispatch(capsule).map_err(PyPolarsErr::from)?;
    if has_unknown_scheme(&table_uri) {
        // Otherwise it would be read as a local path. The Python resolver may fall back to
        // deltalake, which has more storage backends.
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(format!(
            "{PLUGIN_NAME}: delta: unsupported URI scheme {:?}",
            // Only the scheme: the rest may carry credentials.
            table_uri
                .split_once(':')
                .map_or(table_uri.as_str(), |(s, _)| s)
        )));
    }
    register_decoder(plugin);
    let cloud_options = storage_options
        .extract_opt_cloud_options(CloudScheme::from_path(&table_uri), credential_provider)?;
    let request = delta_v1::Request {
        table_uri,
        version,
        timestamp_ms,
        projection,
        filter_columns,
        statistics_columns,
        limit,
        max_threads: Some(polars_config::config().max_threads() as u64),
        use_metadata_statistics,
        fast_deletion_count: true,
        schema_only,
        verbose,
        testing_fail,
    };
    let metadata_cache = ScopedMetadataCache {
        cache: metadata_cache.0.clone(),
        // The provider hashes by the address of a wrapper made for this call, so every plan
        // would get a scope of its own and miss the entries of the last. The cache belongs to
        // this resolver, whose provider does not change: leave it out.
        scope: BuildHasherDefault::<DefaultHasher>::default()
            .hash_one(
                cloud_options
                    .clone()
                    .map(|o| o.with_credential_provider(None)),
            )
            .to_string(),
        stats: Default::default(),
    };
    let (lf, version, table_id) = py.enter_polars(move || {
        let plan = |pinned_version: Option<i64>| {
            let ctx = host::HostCtx {
                cloud_options: cloud_options.clone(),
                metadata_cache: Some(metadata_cache.clone()),
                io_error_kinds: Default::default(),
                pinned_version,
                hint_served: Default::default(),
                hint_read: Default::default(),
            };
            let host = ctx.host();
            let mut stale_hint_possible = false;
            let result = request
                .with_ffi(|r| unsafe { (plugin.plan)(&host, r) })
                .into_result()
                .map_err(|e| {
                    stale_hint_possible = request.testing_fail.is_none() && stale_hint_error(&e);
                    let io_kind = ctx.io_error_kinds.kind_of(&e.message());
                    ffi_to_polars_err(e, PLUGIN_NAME, io_kind)
                });
            let retry =
                stale_hint_possible && ctx.hint_served.load(std::sync::atomic::Ordering::Relaxed);
            let hint_read = ctx.hint_read.lock().unwrap().take();
            (result, retry, hint_read)
        };
        // Only a plan pinned to the version a hint was recorded for may use it. A failure that
        // followed one (the table was replaced or its checkpoint deleted) is retried reading it
        // fresh.
        let (output, retry, hint_read) = plan(version);
        let (output, hint_read) = match output {
            Err(_) if retry => match plan(None) {
                (Ok(output), _, hint_read) => (output, hint_read),
                (Err(e), _, hint_read) => {
                    // Also failing fresh: do not plan from the cached hint again.
                    if let Some(read) = hint_read {
                        host::poison_hint(&metadata_cache, read);
                    }
                    return Err(e);
                },
            },
            output => (output?, hint_read),
        };
        let record = |version: i64| {
            if let Some(read) = hint_read {
                host::record_hint(&metadata_cache, read, version);
            }
        };
        if schema_only {
            // An empty frame with the table's schema: the plan listed no files.
            let (schema, version, table_id) = schema::schema_only(output)?;
            record(version);
            let lf = polars::prelude::IntoLazy::lazy(
                polars::prelude::DataFrame::empty_with_schema(&schema),
            );
            return PolarsResult::Ok((lf, version, table_id));
        }
        let (dsl, version, table_id) = convert::build_scan(output, cloud_options)?;
        record(version);
        Ok((polars::prelude::LazyFrame::from(dsl), version, table_id))
    })?;
    Ok((lf.into(), version, table_id))
}

/// Whether a failed plan may be the work of a stale `_last_checkpoint` hint: a checkpoint or
/// commit gone (NOT_FOUND) or replaced (OBJECT_CHANGED), or Kernel rejecting the checkpoint
/// or the log segment built from it (OTHER, told by its message: the kind has no finer split).
fn stale_hint_error(e: &FfiError) -> bool {
    match e.kind() {
        FfiErrorKind::NOT_FOUND | FfiErrorKind::OBJECT_CHANGED => true,
        FfiErrorKind::OTHER => {
            let message = e.message();
            [
                "Invalid Checkpoint",
                "Invalid log segment",
                "Invalid snapshot hint",
            ]
            .iter()
            .any(|m| message.contains(m))
                || message.contains("is missing or unavailable")
        },
        _ => false,
    }
}

/// Drop the credentials a URL in `msg` can carry: its user info, query and fragment (also as
/// percent escapes in an HTTP(S) URL). Storage and HTTP errors name the URL
/// of the request, which may be signed.
pub(super) fn redact_urls(msg: &str) -> String {
    let mut out = String::with_capacity(msg.len());
    let mut rest = msg;
    while let Some(at) = rest.find("://") {
        let body = at + 3;
        let end = rest[body..]
            .find(|c: char| c.is_whitespace() || matches!(c, ')' | ']' | '>' | '"' | '\'' | '`'))
            .map_or(rest.len(), |i| body + i);
        let (head, token) = (&rest[..body], &rest[body..end]);
        out.push_str(head);
        let is_file = head[..at].ends_with("file");
        // Everything up to the last `@` goes: a secret may hold an unescaped `/`, `?` or `#`.
        // An `@` in a path or query over-redacts, which is fine in a message.
        let token = match token.rfind('@') {
            Some(i) if !is_file => &token[i + 1..],
            _ => token,
        };
        // Only a signed HTTP(S) URL carries its query as escapes; in an object-store or
        // local path `%23`/`%3F` are part of a legitimate key (`k=x%23y`).
        let scheme = head[..at].rsplit(|c: char| !c.is_ascii_alphanumeric() && !"+.-".contains(c));
        let http = scheme
            .clone()
            .next()
            .is_some_and(|s| s.eq_ignore_ascii_case("http") || s.eq_ignore_ascii_case("https"));
        let markers: &[&str] = if http {
            &["?", "#", "%3F", "%3f", "%23"]
        } else {
            &["?", "#"]
        };
        let cut = markers.iter().filter_map(|m| token.find(m)).min();
        match cut {
            Some(i) => {
                out.push_str(&token[..i]);
                out.push_str("<redacted>");
            },
            None => out.push_str(token),
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}

fn ffi_to_polars_err(
    e: FfiError,
    plugin: &str,
    io_kind: Option<std::io::ErrorKind>,
) -> PolarsError {
    let e = FfiError::new(e.kind(), redact_urls(&e.message()));
    if e.kind() == FfiErrorKind::INVALID_INPUT {
        // Invalid user input (e.g. an unknown snapshot ID) is reported as a `ValueError` with the
        // plugin's message.
        return pyo3::exceptions::PyValueError::new_err(e.message()).into();
    }
    if e.kind() == FfiErrorKind::NOT_IMPLEMENTED {
        // Unsupported table features are raised as `NotImplementedError`,
        // on which the Delta resolver may fall back unless the plugin is required.
        return pyo3::exceptions::PyNotImplementedError::new_err(format!(
            "{plugin}: {}",
            e.message()
        ))
        .into();
    }
    let io_kind = match e.kind() {
        FfiErrorKind::NOT_FOUND => Some(std::io::ErrorKind::NotFound),
        FfiErrorKind::OBJECT_CHANGED => Some(std::io::ErrorKind::Other),
        // Storage errors keep their Python exception type (e.g. `PermissionError`), as with the
        // deltalake planner.
        FfiErrorKind::IO => Some(
            io_kind
                .filter(|k| *k != std::io::ErrorKind::NotFound)
                .unwrap_or(std::io::ErrorKind::Other),
        ),
        _ => None,
    };
    if let Some(kind) = io_kind {
        return std::io::Error::new(kind, format!("{plugin}: {}", e.message())).into();
    }
    polars_err!(
        ComputeError: "{} failed ({}): {}",
        plugin, e.kind().name(), e.message()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urls_in_errors_lose_credentials() {
        assert_eq!(
            redact_urls(
                "error sending request for url (https://u:p@h.io/a/b.parquet?sig=SECRET&x=1): boom"
            ),
            "error sending request for url (https://h.io/a/b.parquet<redacted>): boom"
        );
        assert_eq!(
            redact_urls("get s3://b/k?sig=SECRET failed; file:///tmp/t#frag ok; plain text"),
            "get s3://b/k<redacted> failed; file:///tmp/t<redacted> ok; plain text"
        );
        assert_eq!(
            redact_urls("get https://h.io/k%3Fsig=SECRET and http://h.io/k%23frag failed"),
            "get https://h.io/k<redacted> and http://h.io/k<redacted> failed"
        );
        // Escaped keys of Hive and local paths are kept.
        let kept = "no s3://b/t/k=x%23y/part-0.parquet or file:///t/hash%23x/f%3Fg.parquet here";
        assert_eq!(redact_urls(kept), kept);
        // The user info goes up to the last `@`, whatever the secret holds.
        assert_eq!(
            redact_urls("at s3://user:pa?SECRET@bucket/t, s3://AKIA:ab/SECRET%2Bef@bucket/t."),
            "at s3://bucket/t, s3://bucket/t."
        );
        assert_eq!(
            redact_urls("abfss://cont@acct.dfs.core.windows.net/t file:///d/u@c"),
            "abfss://acct.dfs.core.windows.net/t file:///d/u@c"
        );
        assert_eq!(redact_urls("no url ? here://"), "no url ? here://");
    }

    #[test]
    fn only_checkpoint_and_log_errors_may_come_from_a_stale_hint() {
        let error = |kind, msg: &str| stale_hint_error(&FfiError::new(kind, msg));
        assert!(error(FfiErrorKind::NOT_FOUND, "gone"));
        assert!(error(FfiErrorKind::OBJECT_CHANGED, "replaced"));
        assert!(error(FfiErrorKind::OTHER, "Invalid Checkpoint: bad part"));
        assert!(error(FfiErrorKind::OTHER, "Invalid log segment: gap"));
        assert!(!error(
            FfiErrorKind::OTHER,
            "invalid Delta log: duplicate add"
        ));
        assert!(!error(FfiErrorKind::IO, "Invalid Checkpoint"));
    }
}
