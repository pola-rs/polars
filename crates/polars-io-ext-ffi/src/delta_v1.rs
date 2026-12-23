//! Contract `polars.io_plugin.delta.v1`: Delta Lake scan planning.
//!
//! **Frozen once released**: any change requires a new module and ID (see the crate docs).
//!
//! Modelled on `iceberg_v1` (feature `iceberg`), whose conventions apply unless stated here. The
//! host (Polars) calls [`Plugin::plan`] from a blocking thread
//! with the Python GIL released, since host storage may need Python to obtain credentials. The
//! plugin reads the table's log and checkpoints through [`Host`], whose futures run on the
//! host's IO runtime and may be awaited from any executor. `Host` and everything borrowed from
//! it are valid only until the call returns, except storage objects (below). The plugin keeps no
//! table state between calls.
//!
//! **Resolve once.** A host calls [`Plugin::plan`] once per table, when it first opens it: the
//! plugin opens the snapshot (at [`Request::version`], or at the latest version as of
//! [`Request::timestamp_ms`]) and replays the log once, returning every file with the
//! statistics of the table's indexed columns. The host keeps that file list and plans every
//! query from it. The plugin returns deletion vector descriptors, which the host decodes as
//! needed, without another plugin call.
//!
//! **Storage objects.** The plugin releases each [`StorageHandle`] it got once, from any thread.
//! Until then the object and the storage functions of [`Host`] (`storage_*`) stay valid, also
//! after the call returned: Kernel's background tasks may drop their reference a little later.
//! The [`Host`] struct itself is gone by then, so the plugin copies the function pointers it
//! needs. [`Host::ctx`], [`Host::get_storage`] and [`Host::log`] are valid only during their own
//! call. Bytes and listings returned by a storage function own their memory and may outlive the
//! storage object.
//!
//! **Cancellation.** Dropping an unpolled `get_storage` future releases its state without
//! handing out a handle. Dropping a pending storage operation requests cancellation. The task
//! owns the state it needs until it stops, so releasing the handle and ending the plugin call
//! after dropping the future does not require waiting for task cleanup. IO already submitted
//! may still complete.
//!
//! **Object versions.** All range reads ([`Host::storage_get_range`]) of one object through one
//! storage object see one version of it, without the plugin passing a version. If the object has
//! changed since the first range read, the read fails with `IO`. The host checks this where
//! the store identifies versions, for example by ETag. A whole read ([`Host::storage_get`])
//! sees one version by itself, but a later whole read may see a newer version. For example,
//! `_last_checkpoint` is overwritten in place.
//!
//! **Object names.** An object's key is exact: `a b` and `a%20b` name two objects. A URL in
//! [`Request::table_uri`] or passed to a function of [`Host`] has a percent-encoded path, which
//! its receiver decodes exactly once to get the key. A key ([`ListEntry::path`], `after` of
//! [`Host::storage_list`]) and the `path` of `files` are not encoded and are never decoded. The
//! log's `add.path` is encoded, so the plugin decodes it once.
//!
//! The request is an [`FfiRequest`], borrowed for the call. The output is an [`Output`]:
//! * `header`: [`FfiOutputHeader`].
//! * `schema`: the logical table schema at `header.version` as an Arrow struct schema.
//! * `files`: stream of struct arrays, one row per data file in scan order, with the columns
//!   below (and no others).
//!
//! The stream follows the Arrow C stream interface: `get_next` signals the end with a released
//! array, and an error by a non-zero return with the message from `get_last_error`. Such an error
//! has no kind, so every error about the table is returned by the call itself, not by its stream.
//!
//! `files` columns:
//! * `path: utf8view`: absolute path, in the exact form to give to a Parquet scan:
//!   `scheme://authority/` and the object's key for a cloud table (`s3://bucket/t/p=a b/x.parquet`,
//!   nothing percent-encoded), a plain filesystem path for a local one (not a `file://` URL).
//! * `size: i64`: bytes. `num_records: i64`: nullable, from the add action's statistics: the
//!   rows in the data file, deletion-vector rows included.
//! * `partition: struct{<partition column>: <value>}`: typed partition values; null if the
//!   file has no value. Absent if the table has no partition columns. A timestamp the log writes
//!   without an offset is taken as UTC.
//! * `min`, `max: struct{<col>: <value>}` and `null_count: struct{<col>: <count>}`: per-file
//!   statistics of the table's indexed columns (`delta.dataSkippingNumIndexedCols`,
//!   `delta.dataSkippingStatsColumns`) that are not partition columns, null if unknown. They
//!   mirror the column schema recursively: a struct column's `<value>` and `<count>` are
//!   structs of its indexed leaves, each leaf's `<count>` an `i64`. Columns of types without
//!   bounds (Boolean, binary, arrays, maps and others Kernel gives none) have a null count but
//!   no min or max field, and a struct with no bounded leaf is left out of `min` and `max`: a
//!   column may be missing from `min` and `max` where it is in `null_count`, and `min` and
//!   `max` themselves may be empty structs. All three columns are absent together when no
//!   column has statistics.
//!
//!   Values are the log's statistics as written, not adjusted. Delta writes timestamp
//!   statistics at millisecond precision, so a file may hold values up to 1 ms above its `max`:
//!   a host pruning on the `max` of a timestamp (struct fields included) must widen it by 1 ms
//!   first. The log's `tightBounds` flag is not returned, so a host must read every file's
//!   statistics as possibly wide (Delta protocol, "Per-file Statistics"): `min` and `max` bound
//!   the valid values without being attained, and a `null_count` tells something only when it
//!   is 0 (no valid row null) or equals `num_records` (every valid row null). They are not exact
//!   answers for aggregates.
//! * `deletion_vector: struct{storage_type: utf8, path_or_inline_dv: utf8, offset: i32,
//!   size_in_bytes: i32, cardinality: i64}`: present only if the table has the `deletionVectors`
//!   reader feature (`header.reader_features`), else the column is omitted, and
//!   a file with a deletion vector is an error (`INVALID_ARGUMENT`). Null if the file has no
//!   deletion vector. For a stored vector (`u` or `p`), `offset` is the byte offset in the vector
//!   file. An absent log offset is returned as 1 (after the version byte). Explicit offsets,
//!   including zero, are preserved. For an inline vector (`i`), `offset` is null and an explicit
//!   log offset is an error (`INVALID_ARGUMENT`). `path_or_inline_dv` preserves the log
//!   spelling. `plan` does not decode vectors. For `p` it is an absolute URI with a percent-encoded path. The host decodes the
//!   path once when reading stored vectors, using the same confinement as other reads. When
//!   decoding a vector, bound the mask size before allocation. A null `num_records` means the
//!   file's row count is unknown. The vector's cardinality counts deleted rows only.
use std::ffi::{CStr, c_void};

use crate::common::{
    ArrowArrayStream, ArrowSchema, FfiBuf, FfiFuture, FfiOption, FfiResult, FfiStr, FfiVec,
};

pub const ID: &CStr = c"polars.io_plugin.delta.v1";

/// Opaque host storage object, released with [`Host::storage_release`].
#[repr(transparent)]
#[derive(Clone, Copy)]
pub struct StorageHandle(pub *const c_void);

// Host storage objects are thread-safe.
unsafe impl Send for StorageHandle {}
unsafe impl Sync for StorageHandle {}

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

/// Functions the host provides for the duration of one call of a [`Plugin`] function. URL and slice
/// arguments are borrowed only for the call; the host copies them before returning the future.
/// `storage_get`, `storage_get_range` and `storage_head` behave as the `ObjectStore` methods of
/// the same name; a missing object errors with kind `NOT_FOUND`. URLs are absolute. Reads must
/// address objects strictly below the table root. A storage request refused by confinement is
/// terminal. The plugin must propagate the refusal as `INVALID_ARGUMENT`. The host must not
/// fall back after a confinement refusal even if the plugin returns a different error kind.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Host {
    pub ctx: *const c_void,
    /// Storage for URLs within the table root, using the cloud options and credentials the
    /// host has for the table, as in `iceberg.v1`. The plugin never sees them. The host may return
    /// one object several times: each handle returned is released once.
    pub get_storage: unsafe extern "C" fn(
        ctx: *const c_void,
        url: FfiStr,
    ) -> FfiFuture<FfiResult<StorageHandle>>,
    /// Whole object.
    pub storage_get:
        unsafe extern "C" fn(storage: StorageHandle, url: FfiStr) -> FfiFuture<FfiResult<FfiBuf>>,
    /// Same as `ObjectStore::get_range` (`offset..offset + length`), including out-of-range
    /// behaviour: the host adds no clamping of its own. One request: the object's size comes
    /// with the response (`GetResult::meta.size`). Errors with `IO` if the object changed since
    /// an earlier range read (see "Object versions" in the module docs).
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
    /// in any order (the plugin sorts), a missing prefix is an empty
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
}

/// The contract's entry point, pointed to by the capsule named [`ID`].
/// Nonempty borrowed strings and slices must have valid, aligned backing memory throughout
/// the call, including strings inside a slice's elements.
#[repr(C)]
pub struct Plugin {
    /// Error kinds say what went wrong:
    /// * `INVALID_INPUT`: an invalid user parameter, e.g. a version that does not exist.
    /// * `NOT_FOUND`: no Delta table at the path, or a missing file.
    /// * `INVALID_OPERATION`: Kernel does not support this table (e.g. a protocol feature or a data
    ///   type), or may not.
    /// * `INVALID_ARGUMENT`: the table is malformed (e.g. no `protocol` or `metaData` in the log, or
    ///   a deletion vector without the reader feature), or a read was refused by confinement
    ///   (e.g. a cross-origin log reference). A catalog-managed table requires a catalog-approved
    ///   snapshot version even for explicit time travel. If Kernel reports missing catalog
    ///   approval, the plugin returns `INVALID_ARGUMENT` and the host must not fall back.
    /// * `OTHER`: an unclassified failure or a detectable contract violation, such as a null
    ///   top-level host or request pointer, or invalid UTF-8 in otherwise valid memory.
    /// * `IO`: the host's storage failed. Any other kind: no more is known.
    ///
    /// The host may plan the table by another route after any error but `INVALID_ARGUMENT` and
    /// `INVALID_INPUT`, which it raises (the latter as a Python `ValueError`, message unchanged).
    /// A host storage confinement refusal also forbids fallback, regardless of the plugin error.
    ///
    /// The plugin applies no protocol gate of its own: the host must check the header's reader
    /// version and features, and refuse a table that needs one it does not implement. It must
    /// always refuse column mapping (reader version 2 or the `columnMapping` feature) and type
    /// widening (`typeWidening`, `typeWidening-preview`): the files' column names or types can
    /// then differ from `schema`, and the output does not say how.
    pub plan:
        unsafe extern "C" fn(host: *const Host, request: *const FfiRequest) -> FfiResult<Output>,
}

/// The request, borrowed for the duration of [`Plugin::plan`]. See [`Request`] for the fields.
#[repr(C)]
pub struct FfiRequest<'a> {
    pub table_uri: FfiStr<'a>,
    pub version: FfiOption<i64>,
    pub timestamp_ms: FfiOption<i64>,
    pub verbose: bool,
}

/// Owned form of [`FfiRequest`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Request {
    /// Absolute location of the table root.
    pub table_uri: String,
    /// Version to read; the latest if neither this nor `timestamp_ms` is set.
    pub version: Option<i64>,
    /// Resolve a time in milliseconds since the Unix epoch. Supplying both `timestamp_ms` and
    /// `version` is `OTHER`. A timestamp request on a table using in-commit timestamps may
    /// return `INVALID_OPERATION` (the host's other route resolves it); a plugin that supports it
    /// resolves the time by those timestamps, as Kernel does.
    ///
    /// For other tables, use Kernel's `latest_version_as_of` and commit file modification times.
    /// At or after the latest commit's raw time, return the latest version even if an earlier
    /// commit has the same or a later modification time. Otherwise, search the visible contiguous
    /// history for the last commit at or before this time after making the times strictly
    /// increasing: a time at or before its predecessor's adjusted time counts as 1 ms after that
    /// predecessor. (deltalake before 1.7 searches the raw times.) If that search finds no such
    /// commit, return `INVALID_OPERATION`.
    pub timestamp_ms: Option<i64>,
    pub verbose: bool,
}

impl Request {
    /// Call `f` with the borrowed FFI form of this request.
    pub fn with_ffi<R>(&self, f: impl FnOnce(&FfiRequest<'_>) -> R) -> R {
        f(&FfiRequest {
            table_uri: FfiStr::new(&self.table_uri),
            version: self.version.into(),
            timestamp_ms: self.timestamp_ms.into(),
            verbose: self.verbose,
        })
    }

    /// Copy a borrowed request. Errors if a string is not UTF-8.
    pub fn from_ffi(r: &FfiRequest<'_>) -> Result<Self, std::str::Utf8Error> {
        let string = |s: FfiStr<'_>| s.as_str().map(str::to_owned);
        Ok(Self {
            table_uri: string(r.table_uri)?,
            version: r.version.into_option(),
            timestamp_ms: r.timestamp_ms.into_option(),
            verbose: r.verbose,
        })
    }
}

/// Output metadata, owned by the plugin. See [`OutputHeader`] for the fields.
#[repr(C)]
pub struct FfiOutputHeader {
    pub table_id: FfiBuf,
    pub version: i64,
    pub min_reader_version: i64,
    pub reader_features: FfiOption<FfiVec<FfiBuf>>,
    pub partition_columns: FfiVec<FfiBuf>,
}

/// Owned form of [`FfiOutputHeader`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OutputHeader {
    /// The log's `metaData.id`, as written. It tells apart tables recreated at one path, whose
    /// versions start over; a copy of a table has the id of the original.
    pub table_id: String,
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
            table_id: FfiBuf::from_string(self.table_id),
            version: self.version,
            min_reader_version: self.min_reader_version,
            reader_features: self.reader_features.map(strings_into_ffi).into(),
            partition_columns: strings_into_ffi(self.partition_columns),
        }
    }

    /// Copy the plugin's header; invalid UTF-8 is replaced.
    pub fn from_ffi(h: &FfiOutputHeader) -> Self {
        Self {
            table_id: h.table_id.to_string_lossy(),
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
    assert!(size_of::<Plugin>() == ptr);
    assert!(size_of::<FfiBuf>() == 4 * ptr);
    assert!(size_of::<ArrowSchema>() == 9 * 8);
    assert!(size_of::<ArrowArrayStream>() == 5 * 8);
    assert!(size_of::<FfiStr>() == 2 * ptr);
    assert!(size_of::<FfiVec<FfiBuf>>() == 4 * ptr);
    assert!(size_of::<ListEntry>() == 4 * ptr + 16);
    assert!(size_of::<RangeRead>() == 4 * ptr + 8);
    assert!(size_of::<FfiOption<i64>>() == 16);
    assert!(size_of::<FfiOption<FfiStr>>() == 3 * ptr);
    assert!(size_of::<FfiOption<FfiVec<FfiBuf>>>() == 5 * ptr);
    assert!(size_of::<FfiRequest>() == 2 * ptr + 16 + 16 + 8);
    assert!(size_of::<FfiOutputHeader>() == 4 * ptr + 16 + 5 * ptr + 4 * ptr);
    assert!(size_of::<Output>() == size_of::<FfiOutputHeader>() + 9 * 8 + 5 * 8);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_round_trip() {
        let request = Request {
            table_uri: "file:///t/".into(),
            version: None,
            timestamp_ms: Some(1_700_000_000_123),
            verbose: true,
        };
        let back = request.with_ffi(|r| Request::from_ffi(r).unwrap());
        assert_eq!(back, request);
    }

    #[test]
    fn output_headers_round_trip() {
        let header = OutputHeader {
            table_id: "5fba94ed-9794-4965-ba6e-6ee3c0d22af9".into(),
            version: 7,
            min_reader_version: 3,
            reader_features: Some(vec!["deletionVectors".into()]),
            partition_columns: vec!["a".into(), "b".into()],
        };
        for reader_features in [header.reader_features.clone(), Some(vec![]), None] {
            let header = OutputHeader {
                reader_features,
                ..header.clone()
            };
            assert_eq!(OutputHeader::from_ffi(&header.clone().into_ffi()), header);
        }
    }
}
