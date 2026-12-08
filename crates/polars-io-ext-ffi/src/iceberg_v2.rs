//! Contract `polars.io_plugin.iceberg.v2`: Iceberg scan planning with equality deletes.
//!
//! **Frozen once released**: any change requires a new module and ID (see the crate docs).
//!
//! Host, output header and calling rules are those of [`crate::iceberg_v1`]. The request
//! ([`FfiRequest`]) is the `iceberg.v1` request and `schema_id`. The [`Output`] has the four parts
//! of the `iceberg.v1` output, changed as below, and `equality_keys` and `equality_groups`.
//!
//! `schema_id`: a schema of the metadata file to read the selected snapshots with: `schema`, the
//! projection, the filter and statistics columns, `row_filter`, `constants`, `initial_defaults`
//! and the key types (6) follow it. Unset: as in `iceberg.v1`. An ID not in the metadata is
//! `INVALID_INPUT`; whether the schema fits the snapshot is not checked.
//!
//! Types in `schema` and `equality_keys`, nested fields included: boolean, int, long, float,
//! double: bool, int32, int64, float32, float64; decimal(P, S): decimal128(P, S); date: date32;
//! time: time64[us]; timestamp, timestamp_ns: timestamp[us], timestamp[ns]; timestamptz,
//! timestamptz_ns: the same with time zone `UTC`; string: large_utf8; binary: large_binary;
//! fixed(L): fixed_size_binary(L); uuid: extension `arrow.uuid` over fixed_size_binary(16);
//! unknown: null; struct: struct; list: large_list of `element`; map: map of
//! `entries: struct{key, value}`. Fields hold their field ID in the `PARQUET:field_id` metadata
//! key (not `entries`) and are nullable unless required. Any other type (e.g. variant) is a field
//! of type null with its type string from the table metadata in the metadata key `ICEBERG:type`
//! ([`ICEBERG_TYPE_KEY`]); the planner sends no value of it, or refuses the table. A host checks
//! every field before it converts the types and refuses an `ICEBERG:type` it cannot read as not
//! implemented. Values built by the planner (`constants`, `initial_defaults`, bounds in `stats`)
//! use the same types without metadata, nullable except map keys, but string: utf8view; binary,
//! fixed, uuid: binaryview; time: time64[ns]; lists of `item`.
//!
//! `files` columns, as in `iceberg.v1` except:
//! * `path`: the manifest's string, unchanged (12).
//! * `record_count: u64`, null if unknown.
//! * `data_sequence_number: i64`, null only if unknown; such a file has no equality groups and no
//!   deletes whose applicability depends on it (11).
//! * `first_row_id: i64`: after inheritance (Iceberg spec, "First Row ID Inheritance"): the stored
//!   value, else the manifest's `first_row_id` plus the record counts of the data files before it
//!   in the manifest as written that are not deleted and have no stored value. Null if the
//!   manifest has none. Pruning and filters do not change it. A host may ignore it.
//! * `deletes: large_list<struct{kind: utf8view, path: utf8view, content_offset: i64, size: u64,
//!   record_count: u64, content_size_in_bytes: u64}>`: the list, its elements, `kind`, `path` and
//!   `size` are never null. `kind` is `position` (a Parquet position delete file whose rows are
//!   all of this data file), `position_shared` (a Parquet position delete file that may target
//!   any number of this file's rows, and other files) or `deletion_vector` (a blob in a Puffin
//!   file); a new kind needs a new ID. `size`: bytes of the whole file. `record_count`: rows of a
//!   position delete file, cardinality of a vector; null if unknown. `content_offset`,
//!   `content_size_in_bytes`: absolute offset and exact stored length of a vector's blob; null for
//!   position delete files and if unknown. A null offset is never 0 or "the latest blob": a host
//!   then finds the vector only if the Puffin file holds exactly one blob for this data file.
//! * `equality_groups: large_list<u32>`: never null, no null element; distinct row numbers of the
//!   `equality_groups` stream, counted from zero over the whole stream; empty if no equality
//!   delete applies.
//! * `constants`, `constants_present`: also for key fields. A field of `constants_present` is in
//!   `constants` or in the header's `constant_errors`.
//!
//! `table_values.initial_defaults`: also for key fields.
//!
//! `equality_keys`: an Arrow struct schema, one field per key field of any group, named by its
//! decimal field ID, nullable, of the type rule 6 gives (also for a dropped field). No fields
//! without groups.
//!
//! `equality_groups`: stream of struct arrays, one row per group, in any number of batches:
//! * `equality_ids: large_list<u32>`: the key field IDs, ascending and distinct, each a field of
//!   `equality_keys`. Never null, not empty, no null element.
//! * `files: large_list<struct{path: utf8view, data_sequence_number: i64, size: u64,
//!   record_count: u64}>`: the group's Parquet equality delete files, distinct paths. Never null,
//!   not empty, no null element; only `record_count` is nullable (unknown).
//!
//! What the planner guarantees:
//! 1. `files` are in scan order (manifests in manifest-list order, entries in manifest order).
//!    The order of groups and of a group's files has no meaning.
//! 2. Sequence numbers are data sequence numbers after inheritance, 0 in a format v1 table.
//! 3. A group holds equality delete files of one set of equality field IDs and one scope (not
//!    sent). A data file F references a group only within its scope: the delete file's spec has
//!    no non-void field (every partition), or it has F's spec ID and an equal partition tuple.
//!    Tuples compare field by field on the logical value: null equals null; booleans, integers,
//!    dates, times, timestamps and bucket and time transform results by value, int and long
//!    alike; decimals by unscaled value; strings by characters; uuid, fixed and binary by bytes
//!    (a uuid written as text by its 16 bytes); floats widened to double, every NaN equal, -0.0
//!    distinct from 0.0. Values of a transform the planner does not know are equal if stored
//!    alike (Avro type, `fixed` width, value), else unequal if only the value differs, except
//!    `+0.0` against `-0.0` and two NaNs of different bits, which like other stored types
//!    cannot be compared (11).
//! 4. A row of F is deleted if a file D of a group F references has a greater data sequence
//!    number than F and a row equal to it on the group's key fields, null equal to null. A host
//!    checks the sequence numbers per delete file: a group may hold files not newer than F.
//! 5. Every equality delete file of the snapshot that applies to F by scope and sequence number
//!    is in a group F references, unless omitted under 7. Every group is referenced.
//! 6. Key fields are top-level, primitive and not floating point. A key's type is the scanned
//!    schema's, or for a dropped field the widest it had (int to long, decimal precision, date to
//!    timestamp or timestamp_ns, unknown to any type); one type per field ID. Values compare after
//!    a cast to it. A data file without the key column takes its `constants` value (with the
//!    identity field in the file's spec the partition value, also when null, else the
//!    `initial-default`); without `constants`, `initial_defaults`, else null. `constants_present`
//!    means what it means for a projected field; a field in `constant_errors` raises when needed.
//!    The host raises if a delete file lacks a key column.
//! 7. Relative to the requested scan, the planner may omit data and delete files with zero
//!    records, delete files not newer than any data file that references their group, and a
//!    reference or delete file it proves cannot match a row of the scan. Nothing may be added.
//! 8. The header's `row_count` is absent if any file has equality groups or a `position_shared`
//!    delete, also with `fast_deletion_count`.
//! 9. F's `deletes` lists every live position delete file and vector that applies to F, unless
//!    omitted under 7 or superseded by a vector. One applies if it has F's spec ID and an equal
//!    partition tuple (as in 3; the every-partition scope is for equality deletes only), also
//!    when it names F as its only data file; its data sequence number is `>=` F's; and its
//!    referenced data file or `file_path` bounds, where present, can match F's `path` (12). F has
//!    zero or more `position` and `position_shared` entries, or one `deletion_vector`, which
//!    supersedes both for F only. Positions are zero-based in the original physical file, before
//!    filters, slices and deletes, and combine as a set union. A host keeps the rows of a
//!    `position_shared` file whose `file_path` matches F's `path` (12); one file may be listed for
//!    many data files. Equality deletes apply independently of position deletes and vectors, in
//!    any order.
//! 10. A host sends `limit` only when the scan needs just its first `limit` rows and no filter
//!     comes before them (so never with `row_filter`). The planner may then leave out files at the
//!     end of the scan order, as long as the files it returns surely hold at least `limit` rows
//!     after deletes. If the header has a `row_count`, it counts the returned files.
//! 11. The planner refuses with `NOT_IMPLEMENTED` what it cannot describe, e.g.: non-Parquet
//!     files; nested or floating-point keys; a partition value it cannot compare where a delete
//!     may apply; an unknown sequence number where it decides whether a delete applies (never
//!     taken as 0); a position delete file or vector that names a planned data file of another
//!     spec or partition and is not older than it; a vector older than the data file it names.
//!     These checks cover the delete files of the manifests the planner reads; a delete manifest
//!     that partition pruning by `row_filter` excludes, or whose sequence number is below every
//!     data file's, is not inspected (7). Incremental scans have no deletes.
//! 12. Paths are the manifest's strings, unchanged: `files.path`, the `path` of `deletes` and of
//!     the equality delete files. A data file's identity is its `path`: the planner matches a
//!     delete's referenced data file and `file_path` bounds, and a host the `file_path` of a
//!     position delete row, to it by exact string equality, without decoding, case folding,
//!     scheme aliasing, slash cleanup or rewrite. Only to open a file does a host change a path
//!     ([`path_to_open`]): `file://<drive letter>:` followed by `/` or `\` becomes
//!     `file:///<drive letter>:...`; every other path is opened unchanged. A host checks that a
//!     vector's blob is F's by exact string equality of its referenced data file and F's `path`.
//! 13. The values of `testing_fail` are defined by each plugin release, not by this contract.
use crate::common::{ArrowArrayStream, ArrowSchema, FfiOption, FfiResult};
use crate::iceberg_v1;
pub use crate::iceberg_v1::{
    ConstantError, FfiOutputHeader, Host, OutputHeader, RowCount, StorageHandle,
};

pub const ID: &std::ffi::CStr = c"polars.io_plugin.iceberg.v2";

/// Metadata key of a field whose type has no Arrow form in this contract.
pub const ICEBERG_TYPE_KEY: &str = "ICEBERG:type";

/// The request, borrowed for the duration of [`Plugin::plan`]. See [`Request`] for the fields.
#[repr(C)]
pub struct FfiRequest<'a> {
    pub v1: iceberg_v1::FfiRequest<'a>,
    pub schema_id: FfiOption<i32>,
}

/// Owned form of [`FfiRequest`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Request {
    pub v1: iceberg_v1::Request,
    /// The schema to read the snapshot with; the snapshot's (or the current) schema if `None`.
    pub schema_id: Option<i32>,
}

impl Request {
    /// Call `f` with the borrowed FFI form of this request.
    pub fn with_ffi<R>(&self, f: impl FnOnce(&FfiRequest<'_>) -> R) -> R {
        self.v1.with_ffi(|v1| {
            f(&FfiRequest {
                // SAFETY: `iceberg_v1::FfiRequest` holds only `Copy` fields and has no destructor.
                v1: unsafe { std::ptr::read(v1) },
                schema_id: self.schema_id.into(),
            })
        })
    }

    /// Copy a borrowed request. Errors if a string is not UTF-8.
    pub fn from_ffi(r: &FfiRequest<'_>) -> Result<Self, std::str::Utf8Error> {
        Ok(Self {
            v1: iceberg_v1::Request::from_ffi(&r.v1)?,
            schema_id: r.schema_id.into_option(),
        })
    }
}

/// The path a host opens for a manifest path (rule 12): `file://<drive letter>:` followed by `/`
/// or `\` becomes `file:///<drive letter>:...`; every other path is unchanged (e.g.
/// `file://h:8020/x`, a host with a port). Idempotent.
pub fn path_to_open(path: &str) -> std::borrow::Cow<'_, str> {
    match path.strip_prefix("file://") {
        Some(rest) if matches!(rest.as_bytes(), [d, b':', b'/' | b'\\', ..] if d.is_ascii_alphabetic()) => {
            format!("file:///{rest}").into()
        },
        _ => path.into(),
    }
}

#[repr(C)]
pub struct Output {
    pub header: FfiOutputHeader,
    pub schema: ArrowSchema,
    pub files: ArrowArrayStream,
    pub table_values: ArrowArrayStream,
    pub equality_keys: ArrowSchema,
    pub equality_groups: ArrowArrayStream,
}

/// The contract's entry point, pointed to by the capsule named [`ID`].
#[repr(C)]
pub struct Plugin {
    /// As `iceberg_v1::Plugin::plan`.
    pub plan:
        unsafe extern "C" fn(host: *const Host, request: *const FfiRequest) -> FfiResult<Output>,
}

// The frozen layout.
const _: () = {
    let ptr = size_of::<*const std::ffi::c_void>();
    assert!(size_of::<Plugin>() == ptr);
    assert!(size_of::<FfiRequest>() == size_of::<iceberg_v1::FfiRequest>() + 8);
    assert!(size_of::<ArrowSchema>() == 9 * 8);
    assert!(size_of::<ArrowArrayStream>() == 5 * 8);
    assert!(size_of::<FfiOutputHeader>() == 24 + 4 * ptr + 8);
    assert!(size_of::<Output>() == size_of::<FfiOutputHeader>() + 2 * 9 * 8 + 3 * 5 * 8);
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_to_open_rewrites_drive_letter_authorities_only() {
        assert_eq!(path_to_open("file://C:/x"), "file:///C:/x");
        assert_eq!(
            path_to_open("file://C:\\w\\a.parquet"),
            "file:///C:\\w\\a.parquet"
        );
        assert_eq!(path_to_open("file:///C:/x"), "file:///C:/x");
        assert_eq!(path_to_open("file://h:8020/x"), "file://h:8020/x");
        assert_eq!(path_to_open("file://C:"), "file://C:");
        assert_eq!(path_to_open("s3://b/C:/x"), "s3://b/C:/x");
    }
}
