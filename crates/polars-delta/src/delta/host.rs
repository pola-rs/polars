//! Safe wrappers around the host functions of `delta.v1`.
use std::sync::{Arc, OnceLock};

use polars_io_ext_ffi::common::{FfiBuf, FfiError, FfiErrorKind, FfiOption, FfiStr};
use polars_io_ext_ffi::delta_v1::{self, ListEntry, StorageHandle};

use super::error::RefusedRead;

pub type PluginResult<T> = Result<T, FfiError>;

/// Access to the host for the duration of one `plan` or `dv_masks` call.
#[derive(Clone, Copy)]
pub struct Host<'a> {
    vtable: &'a delta_v1::Host,
}

impl<'a> Host<'a> {
    /// # Safety
    /// `vtable` must be the pointer passed to the current call, and the returned `Host` must not
    /// be used after that call returns. A [`Storage`] obtained from it may be: it keeps a copy
    /// of the storage callbacks (`storage_*`), which stay valid until the storage is released
    /// (when its last clone drops); `ctx` and `log` are copied with it but never used after the call.
    pub unsafe fn from_raw(vtable: *const delta_v1::Host) -> PluginResult<Host<'a>> {
        if vtable.is_null() {
            return Err(FfiError::new(
                FfiErrorKind::OTHER,
                "host passed a null host struct",
            ));
        }
        // SAFETY: valid for the call (above); `'a` is bound by the caller to that call, never
        // `'static`: do not capture a `Host` or its reference beyond it.
        Ok(Self {
            vtable: unsafe { &*vtable },
        })
    }

    /// Storage for URLs with the scheme of `url`, with the host's options for the table.
    pub async fn get_storage(&self, url: &str) -> PluginResult<Storage> {
        let fut = unsafe { (self.vtable.get_storage)(self.vtable.ctx, FfiStr::new(url)) };
        let handle = fut.await.into_result()?;
        // The storage functions outlive this call (until released); `ctx`
        // and `log` do not and are never called through this copy.
        Ok(Storage(Arc::new(StorageInner {
            vtable: *self.vtable,
            handle,
            refusal: OnceLock::new(),
        })))
    }

    /// Print a message; the host only prints it when it is verbose.
    pub fn log(&self, msg: &str) {
        unsafe { (self.vtable.log)(self.vtable.ctx, FfiStr::new(msg)) }
    }
}

struct StorageInner {
    vtable: delta_v1::Host,
    handle: StorageHandle,
    refusal: OnceLock<RefusedRead>,
}

impl Drop for StorageInner {
    fn drop(&mut self) {
        unsafe { (self.vtable.storage_release)(self.handle) }
    }
}

/// Host storage, shared by the tasks of a call and by the engine built from it. Released
/// (`storage_release`) when the last clone drops. All paths are absolute URLs.
#[derive(Clone)]
pub struct Storage(Arc<StorageInner>);

impl Storage {
    pub(super) fn record_refusal(&self, refusal: RefusedRead) -> RefusedRead {
        self.0.refusal.get_or_init(|| refusal.clone());
        refusal
    }

    pub(super) fn refusal(&self) -> Option<&RefusedRead> {
        self.0.refusal.get()
    }

    fn vtable(&self) -> &delta_v1::Host {
        &self.0.vtable
    }

    pub async fn get(&self, url: &str) -> PluginResult<FfiBuf> {
        let fut = unsafe { (self.vtable().storage_get)(self.0.handle, FfiStr::new(url)) };
        fut.await.into_result()
    }

    /// The bytes of the range, and the size of the whole object (from the same response).
    pub async fn get_range(
        &self,
        url: &str,
        offset: u64,
        length: u64,
    ) -> PluginResult<(FfiBuf, u64)> {
        let fut = unsafe {
            (self.vtable().storage_get_range)(self.0.handle, FfiStr::new(url), offset, length)
        };
        let r = fut.await.into_result()?;
        Ok((r.bytes, r.size))
    }

    pub async fn head(&self, url: &str) -> PluginResult<u64> {
        let fut = unsafe { (self.vtable().storage_head)(self.0.handle, FfiStr::new(url)) };
        fut.await.into_result()
    }

    /// Objects under `prefix` (recursive), after `after` (exclusive), in no particular order.
    pub async fn list(&self, prefix: &str, after: Option<&str>) -> PluginResult<Vec<ListEntryRef>> {
        let after = after.map(FfiStr::new);
        let fut = unsafe {
            (self.vtable().storage_list)(self.0.handle, FfiStr::new(prefix), FfiOption::from(after))
        };
        let entries = fut.await.into_result()?;
        Ok((entries.as_slice().iter())
            .map(|e: &ListEntry| ListEntryRef {
                path: e.path.to_string_lossy(),
                size: e.size,
                last_modified_ms: e.last_modified_ms,
            })
            .collect())
    }
}

/// Copy of a [`ListEntry`].
pub struct ListEntryRef {
    pub path: String,
    pub size: u64,
    pub last_modified_ms: i64,
}

#[cfg(test)]
mod tests {
    use futures::executor::block_on;

    use crate::delta::test_host::TestHost;

    #[test]
    fn storage_is_released_when_its_last_clone_drops() {
        let host = TestHost::new();
        let url = url::Url::from_directory_path(std::env::temp_dir()).unwrap();
        let storage = block_on(host.host().get_storage(url.as_str())).unwrap();
        let clone = storage.clone();
        assert_eq!(host.handles(), (1, 0));
        drop(storage);
        assert_eq!(host.handles(), (1, 0));
        drop(clone);
        assert_eq!(host.handles(), (1, 1));
    }
}
