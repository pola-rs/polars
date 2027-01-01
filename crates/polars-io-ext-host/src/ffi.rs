use std::ffi::c_void;
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::sync::LazyLock;

use polars_async::ASYNC;
use polars_io_ext_ffi::common::{FfiError, FfiErrorKind, FfiFuture, FfiResult, FfiStr, FutureExt};
use polars_utils::async_utils::tokio_handle_ext::AbortOnDropHandle;
use polars_utils::pl_path::PlRefPath;

use crate::path::is_local;

pub fn str_arg(s: FfiStr) -> Result<String, FfiError> {
    s.as_str().map(str::to_owned).map_err(|e| {
        FfiError::new(
            FfiErrorKind::INVALID_ARGUMENT,
            format!("argument is not UTF-8: {e}"),
        )
    })
}

/// Run `fut` on the Polars IO runtime. Dropping the returned future aborts the task.
pub fn spawn_io<T: Send + 'static>(
    fut: impl Future<Output = Result<T, FfiError>> + Send + 'static,
) -> FfiFuture<FfiResult<T>> {
    spawn_on(spawn_io_task(false, fut))
}

/// Whether `url` is a local path.
pub fn is_local_url(url: &str) -> bool {
    is_local(&PlRefPath::new(url))
}

/// Run `fut` on [`LOCAL_IO`] if it reads a local path, else on the Polars IO runtime.
pub fn spawn_io_for<T: Send + 'static>(
    local: bool,
    fut: impl Future<Output = Result<T, FfiError>> + Send + 'static,
) -> FfiFuture<FfiResult<T>> {
    spawn_on(spawn_io_task(local, fut))
}

pub(crate) fn spawn_io_task<T: Send + 'static>(
    local: bool,
    fut: impl Future<Output = T> + Send + 'static,
) -> AbortOnDropHandle<T> {
    AbortOnDropHandle(if local {
        LOCAL_IO.spawn(fut)
    } else {
        ASYNC.spawn(fut)
    })
}

/// The runtime of local file reads. `LocalFileSystem` reads on its runtime's blocking pool, and
/// the caller may hold a thread of the Polars runtime's bounded blocking pool while it waits.
static LOCAL_IO: LazyLock<tokio::runtime::Runtime> = LazyLock::new(|| {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .thread_name("polars-plugin-local-io")
        .enable_time()
        .build()
        .expect("cannot start the runtime of local plugin reads")
});

fn spawn_on<T: Send + 'static>(
    handle: AbortOnDropHandle<Result<T, FfiError>>,
) -> FfiFuture<FfiResult<T>> {
    async move {
        match handle.await {
            Ok(result) => result.into(),
            Err(join_err) => FfiResult::Err(FfiError::new(
                FfiErrorKind::OTHER,
                format!("host IO task failed: {join_err}"),
            )),
        }
    }
    .into_ffi()
}

pub fn ready<T: Send + 'static>(result: Result<T, FfiError>) -> FfiFuture<FfiResult<T>> {
    async move { FfiResult::from(result) }.into_ffi()
}

// `extern "C"` entry points called by the plugin. Unwinding across them would abort the process,
// so panics are turned into errors. Panics inside the returned futures are caught by the IO task
// (`spawn_io`).
pub fn guard_future<T: Send + 'static>(
    name: &'static str,
    f: impl FnOnce() -> FfiFuture<FfiResult<T>>,
) -> FfiFuture<FfiResult<T>> {
    std::panic::catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| {
        ready(Err(FfiError::new(
            FfiErrorKind::PANIC,
            format!("Polars host function '{name}' panicked"),
        )))
    })
}

/// Print a plugin log message. The context pointer is unused.
///
/// # Safety
/// `msg` must point to readable bytes for the duration of this call.
pub unsafe extern "C" fn host_log(_ctx: *const c_void, msg: FfiStr) {
    // Logging must never unwind into the plugin.
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        eprintln!("{}", msg.as_str().unwrap_or("<non-UTF-8 message>"));
    }));
}
