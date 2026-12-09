//! Contract `polars.io_plugin.delta.v1`: Delta Lake scan planning.
//!
//! **Frozen once released**: any change requires a new module and ID (see the crate docs).
//!
//! Modelled on [`iceberg_v1`](crate::iceberg_v1), whose conventions apply unless stated here. The
//! host (Polars) calls [`Plugin::plan`] from a blocking thread without holding the GIL. The
//! plugin reads the table's log and checkpoints through [`Host`], whose futures run on the
//! host's IO runtime and may be awaited from any executor. `Host` and everything borrowed from
//! it are valid only until `plan` returns, except what a snapshot handle keeps alive (below).
//! The plugin keeps no state between calls beyond the snapshot handles the host holds.
//!
//! **Snapshot handle.** Every `plan` returns [`Output::snapshot`], an opaque handle to the table
//! snapshot it planned (Kernel's snapshot, its engine and its host storage), owned by the host
//! until it calls [`Plugin::snapshot_release`] on it (any thread, any time, once; a snapshot
//! outlives the handle that made it for as long as other handles or calls use it). The host may
//! pass a handle in [`Request::snapshot`]: the call then uses that snapshot instead of opening
//! one (no log read for the snapshot), and the returned handle is another reference to it, to
//! release as well. A request that gives both a handle and a version must name the handle's
//! version (else `INVALID_ARGUMENT`); with a handle, the output is at the handle's version.
//! Handles are `Send + Sync` and may be used by concurrent calls. Threading: a release drops the
//! plugin's reference, on the calling thread, and does not block: the plugin's engines share one
//! background executor of the process, which no release joins. Whoever drops the last reference
//! also drops the snapshot, its engine and its storage objects (`Host::storage_release`), so the
//! host may release from any thread, an async runtime's included.
//! A handle keeps the host's storage objects alive: [`Host::get_storage`]'s object and the
//! storage functions of [`Host`] (`storage_*`) stay valid for as long as any handle does;
//! [`Host::ctx`] and [`Host::log`] are valid only for their own call.
//!
//! The request is an [`FfiRequest`], borrowed for the call. The output is an [`Output`]:
//! * `header`: [`FfiOutputHeader`].
//! * `schema`: the logical table schema at `header.version` as an Arrow struct schema.
//! * `files`: stream of struct arrays, one row per data file in scan order, with the columns
//!   below (and no others). In a schema-only request ([`Request::schema_only`]) it is an
//!   already-released stream (`release` is `None`) and no file replay is done.
//!
//! The stream follows the Arrow C stream interface: `get_next` signals the end with a released
//! array, and an error by a non-zero return with the message from `get_last_error`.
//!
//! `files` columns:
//! * `path: utf8view`: absolute path, in the exact form to give to a Parquet scan: a URL for a
//!   cloud table (`s3://...`), a plain filesystem path for a local one (not a `file://` URL).
//! * `size: i64`: bytes. `num_records: i64`: nullable, from the add action's statistics.
//! * `partition: struct{<partition column>: <value>}`: typed partition values; null if the
//!   file has no value. Absent if the table has no partition columns.
//! * `min`, `max: struct{<col>: <value>}` and `null_count: struct{<col>: i64}`: per-file
//!   statistics of the [`Request::stats_columns`] that have statistics, null if unknown. Absent
//!   if no statistics columns were requested.
//! * `selection_vector: large_list<bool>`: present only if the table has the `deletionVectors`
//!   reader feature (`header.reader_features`), else the column is omitted. Null if the file has
//!   no deletion vector, else a keep mask over the file's physical rows (`true` keeps the row),
//!   eagerly decoded.
use std::ffi::{CStr, c_void};

use crate::common::{
    ArrowArrayStream, ArrowSchema, FfiBuf, FfiFuture, FfiOption, FfiResult, FfiSlice, FfiStr,
    FfiVec,
};

pub const ID: &CStr = c"polars.io_plugin.delta.v1";

/// Opaque host storage object, released with [`Host::storage_release`].
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct StorageHandle(pub *const c_void);

// Host storage objects are thread-safe.
unsafe impl Send for StorageHandle {}
unsafe impl Sync for StorageHandle {}

/// Opaque plugin-owned reference to a planned table snapshot, released with
/// [`Plugin::snapshot_release`].
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SnapshotHandle(pub *const c_void);

// The plugin's snapshots are thread-safe.
unsafe impl Send for SnapshotHandle {}
unsafe impl Sync for SnapshotHandle {}

/// A storage option, borrowed. Keys and values are UTF-8.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct FfiOptionPair<'a> {
    pub key: FfiStr<'a>,
    pub value: FfiStr<'a>,
}

/// The result of [`Host::storage_get_range`]: the bytes, and the size of the whole object as
/// `ObjectMeta::size` (from the same response, not the end of the range).
#[repr(C)]
pub struct RangeRead {
    pub bytes: FfiBuf,
    pub size: u64,
}

/// One object found by [`Host::storage_list`].
#[repr(C)]
pub struct ListEntry {
    /// The key: `ObjectMeta::location`, relative to the root of the store of the listed URL.
    pub path: FfiBuf,
    pub size: u64,
    /// Milliseconds since the Unix epoch.
    pub last_modified_ms: i64,
}

/// Functions the host provides for the duration of one [`Plugin::plan`] call. URL and slice
/// arguments are borrowed only for the call; the host copies them before returning the future.
/// `storage_get`, `storage_get_range` and `storage_head` behave as the `ObjectStore` methods of
/// the same name; a missing object errors with kind `NOT_FOUND`. URLs are absolute.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Host {
    pub ctx: *const c_void,
    /// Storage for URLs with the scheme of `url`, configured by `options` (static, resolved
    /// credentials; the plugin passes [`Request::storage_options`]). Differs from
    /// `iceberg.v1`, where the host has the options of a scan.
    pub get_storage: unsafe extern "C" fn(
        ctx: *const c_void,
        url: FfiStr,
        options: FfiSlice<FfiOptionPair>,
    ) -> FfiFuture<FfiResult<StorageHandle>>,
    /// Whole object.
    pub storage_get:
        unsafe extern "C" fn(storage: StorageHandle, url: FfiStr) -> FfiFuture<FfiResult<FfiBuf>>,
    /// Same as `ObjectStore::get_range` (`offset..offset + length`), including out-of-range
    /// behaviour: the host adds no clamping of its own. One request: the object's size comes
    /// with the response (`GetResult::meta.size`).
    pub storage_get_range: unsafe extern "C" fn(
        storage: StorageHandle,
        url: FfiStr,
        offset: u64,
        length: u64,
    ) -> FfiFuture<FfiResult<RangeRead>>,
    /// Size of the object in bytes, as `ObjectStore::head`.
    pub storage_head:
        unsafe extern "C" fn(storage: StorageHandle, url: FfiStr) -> FfiFuture<FfiResult<u64>>,
    /// Same as `ObjectStore::list_with_offset(prefix, after)`, where `prefix` is a URL and `after` a
    /// key as in [`ListEntry::path`]: recursive, `after` exclusive,
    /// order not guaranteed (the plugin sorts where it needs to), a missing prefix is an empty
    /// list. All in one result, about 100 bytes per object: a `_delta_log` of a million
    /// commits is about 100 MB, and listing starts at the last checkpoint, so one call is the
    /// common case.
    pub storage_list: unsafe extern "C" fn(
        storage: StorageHandle,
        prefix: FfiStr,
        after: FfiOption<FfiStr>,
    ) -> FfiFuture<FfiResult<FfiVec<ListEntry>>>,
    /// Release a storage object. Futures returned for it must have completed or been dropped.
    pub storage_release: unsafe extern "C" fn(storage: StorageHandle),
    /// Print a verbose log message. Only called when [`FfiRequest::verbose`] is set.
    pub log: unsafe extern "C" fn(ctx: *const c_void, msg: FfiStr),
}

unsafe impl Send for Host {}
unsafe impl Sync for Host {}

#[repr(C)]
pub struct Output {
    pub header: FfiOutputHeader,
    pub schema: ArrowSchema,
    pub files: ArrowArrayStream,
    /// An owned reference to the planned snapshot, to release with [`Plugin::snapshot_release`].
    pub snapshot: SnapshotHandle,
}

/// The contract's entry point, pointed to by the capsule named [`ID`].
#[repr(C)]
pub struct Plugin {
    /// Errors with kind `INVALID_INPUT` are invalid user parameters (e.g. a version that does
    /// not exist) and are reported with their message unchanged; `NOT_FOUND`: no Delta table at
    /// the path. The plugin applies no protocol gate of its own (the host checks the header's
    /// reader version and features). `INVALID_OPERATION`: Kernel cannot read this table (no
    /// snapshot or scan can be built, e.g. for a protocol feature): the caller falls back to
    /// the deltalake route. Other errors propagate.
    pub plan:
        unsafe extern "C" fn(host: *const Host, request: *const FfiRequest) -> FfiResult<Output>,
    /// Release one reference to a snapshot (see the module docs).
    pub snapshot_release: unsafe extern "C" fn(snapshot: SnapshotHandle),
}

/// The request, borrowed for the duration of [`Plugin::plan`]. See [`Request`] for the fields.
#[repr(C)]
pub struct FfiRequest<'a> {
    pub table_uri: FfiStr<'a>,
    pub version: FfiOption<i64>,
    pub storage_options: FfiSlice<'a, FfiOptionPair<'a>>,
    pub stats_columns: FfiSlice<'a, FfiStr<'a>>,
    pub snapshot: FfiOption<SnapshotHandle>,
    pub schema_only: bool,
    pub verbose: bool,
}

/// Owned form of [`FfiRequest`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Request {
    /// Absolute location of the table root.
    pub table_uri: String,
    /// Version to read; the latest if `None`.
    pub version: Option<i64>,
    /// Options for [`Host::get_storage`].
    pub storage_options: Vec<(String, String)>,
    /// Top-level columns whose `min`, `max` and `null_count` are returned; others get none.
    pub stats_columns: Vec<String>,
    /// Return the header and schema only, with no file replay and no `files` stream.
    /// Plan at this snapshot (from an earlier call's [`Output::snapshot`]) instead of opening one.
    pub snapshot: Option<SnapshotHandle>,
    pub schema_only: bool,
    pub verbose: bool,
}

impl Request {
    /// Call `f` with the borrowed FFI form of this request.
    pub fn with_ffi<R>(&self, f: impl FnOnce(&FfiRequest<'_>) -> R) -> R {
        let options: Vec<_> = (self.storage_options.iter())
            .map(|(k, v)| FfiOptionPair {
                key: FfiStr::new(k),
                value: FfiStr::new(v),
            })
            .collect();
        let stats: Vec<_> = self.stats_columns.iter().map(|s| FfiStr::new(s)).collect();
        f(&FfiRequest {
            table_uri: FfiStr::new(&self.table_uri),
            version: self.version.into(),
            storage_options: FfiSlice::new(&options),
            stats_columns: FfiSlice::new(&stats),
            snapshot: self.snapshot.into(),
            schema_only: self.schema_only,
            verbose: self.verbose,
        })
    }

    /// Copy a borrowed request. Errors if a string is not UTF-8.
    pub fn from_ffi(r: &FfiRequest<'_>) -> Result<Self, std::str::Utf8Error> {
        let string = |s: FfiStr<'_>| s.as_str().map(str::to_owned);
        Ok(Self {
            table_uri: string(r.table_uri)?,
            version: r.version.into_option(),
            storage_options: (r.storage_options.as_slice().iter())
                .map(|p| Ok((string(p.key)?, string(p.value)?)))
                .collect::<Result<_, _>>()?,
            stats_columns: (r.stats_columns.as_slice().iter())
                .map(|s| string(*s))
                .collect::<Result<_, _>>()?,
            snapshot: r.snapshot.into_option(),
            schema_only: r.schema_only,
            verbose: r.verbose,
        })
    }
}

/// Output metadata, owned by the plugin. See [`OutputHeader`] for the fields.
#[repr(C)]
pub struct FfiOutputHeader {
    pub version: i64,
    pub min_reader_version: i64,
    pub reader_features: FfiOption<FfiVec<FfiBuf>>,
    pub partition_columns: FfiVec<FfiBuf>,
}

/// Owned form of [`FfiOutputHeader`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OutputHeader {
    /// The table version the output is at (the requested one, or the latest).
    pub version: i64,
    /// `minReaderVersion` of the protocol.
    pub min_reader_version: i64,
    /// `readerFeatures` of the protocol; `None` if absent (reader version below 3), which is
    /// not the same as empty.
    pub reader_features: Option<Vec<String>>,
    /// Partition column names, in the table's order.
    pub partition_columns: Vec<String>,
}

fn strings_into_ffi(v: Vec<String>) -> FfiVec<FfiBuf> {
    FfiVec::from_vec(v.into_iter().map(FfiBuf::from_string).collect())
}

fn strings_from_ffi(v: &FfiVec<FfiBuf>) -> Vec<String> {
    v.as_slice().iter().map(|s| s.to_string_lossy()).collect()
}

impl OutputHeader {
    pub fn into_ffi(self) -> FfiOutputHeader {
        FfiOutputHeader {
            version: self.version,
            min_reader_version: self.min_reader_version,
            reader_features: self.reader_features.map(strings_into_ffi).into(),
            partition_columns: strings_into_ffi(self.partition_columns),
        }
    }

    /// Copy the plugin's header; invalid UTF-8 is replaced.
    pub fn from_ffi(h: &FfiOutputHeader) -> Self {
        Self {
            version: h.version,
            min_reader_version: h.min_reader_version,
            reader_features: match &h.reader_features {
                FfiOption::None => None,
                FfiOption::Some(v) => Some(strings_from_ffi(v)),
            },
            partition_columns: strings_from_ffi(&h.partition_columns),
        }
    }
}

// The frozen layout.
const _: () = {
    let ptr = size_of::<*const c_void>();
    assert!(size_of::<StorageHandle>() == ptr);
    assert!(size_of::<Host>() == 8 * ptr);
    assert!(size_of::<Plugin>() == 2 * ptr);
    assert!(size_of::<SnapshotHandle>() == ptr);
    assert!(size_of::<FfiBuf>() == 4 * ptr);
    assert!(size_of::<ArrowSchema>() == 9 * 8);
    assert!(size_of::<ArrowArrayStream>() == 5 * 8);
    assert!(size_of::<FfiStr>() == 2 * ptr);
    assert!(size_of::<FfiSlice<FfiStr>>() == 2 * ptr);
    assert!(size_of::<FfiOptionPair>() == 4 * ptr);
    assert!(size_of::<FfiVec<FfiBuf>>() == 4 * ptr);
    assert!(size_of::<ListEntry>() == 4 * ptr + 16);
    assert!(size_of::<RangeRead>() == 4 * ptr + 8);
    assert!(size_of::<FfiOption<i64>>() == 16);
    assert!(size_of::<FfiOption<FfiStr>>() == 3 * ptr);
    assert!(size_of::<FfiOption<FfiVec<FfiBuf>>>() == 5 * ptr);
    assert!(size_of::<FfiOption<SnapshotHandle>>() == 2 * ptr);
    assert!(size_of::<FfiRequest>() == 2 * ptr + 16 + 2 * 2 * ptr + 2 * ptr + 8);
    assert!(size_of::<FfiOutputHeader>() == 16 + 5 * ptr + 4 * ptr);
    assert!(size_of::<Output>() == size_of::<FfiOutputHeader>() + 9 * 8 + 5 * 8 + ptr);
};
