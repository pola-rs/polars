use std::sync::{Arc, OnceLock, RwLock};

use polars_arrow::bitmap::Bitmap;
use polars_buffer::Buffer;
use polars_core::prelude::{InitHashMaps, PlIndexMap, PlIndexSet};
use polars_core::schema::iceberg::{IcebergColumnType, IcebergSchemaRef};
use polars_error::{PolarsResult, polars_bail, polars_ensure, polars_err};
use polars_utils::pl_path::PlRefPath;
use polars_utils::pl_str::PlSmallStr;

#[cfg(feature = "python")]
pub use super::python_delta_dv_provider::{
    DELTA_DV_PROVIDER_VTABLE, DeltaDeletionVectorProvider, DeltaDeletionVectorProviderVTable,
};

#[derive(Debug, Clone, Eq, PartialEq, strum_macros::IntoStaticStr)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub enum DeletionFilesList {
    /// Iceberg deletes
    Iceberg(Arc<IcebergDeletionFiles>),
    /// Native, lazily loaded Delta deletion vectors, keyed by scan source index.
    Delta(Arc<PlIndexMap<usize, DeltaDeletionVector>>),
    /// Delta deletion vector
    #[cfg(feature = "python")]
    DeltaPythonCallback(DeltaDeletionVectorProvider),
}

#[derive(Debug, Clone, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct IcebergDeletionFiles {
    /// By scan source index. Sources without deletes have no entry; an entry has at least one
    /// part. `PlIndexMap` for schemars compatibility.
    pub by_source: PlIndexMap<usize, IcebergFileDeletes>,
    /// Equality delete groups, referenced by index from [`IcebergEqualityRefs::groups`].
    pub equality_groups: Buffer<IcebergEqualityGroup>,
}

#[derive(Debug, Clone, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct IcebergFileDeletes {
    pub position: Option<IcebergPositionDeletes>,
    pub equality: Option<IcebergEqualityRefs>,
}

/// The equality delete groups of one data file.
#[derive(Debug, Clone, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct IcebergEqualityRefs {
    /// A row is deleted if a delete file of `groups` with a greater sequence number has its key.
    pub data_sequence_number: i64,
    /// Indices into [`IcebergDeletionFiles::equality_groups`], non-empty and distinct.
    pub groups: Buffer<u32>,
}

/// Equality delete files with the same equality field IDs and scope (all or one partition).
#[derive(Debug, Clone, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct IcebergEqualityGroup {
    /// By ascending field ID. Top-level, primitive, not floating point. Keys missing from a data
    /// file take the scan's default values.
    pub key_schema: IcebergSchemaRef,
    /// Non-empty.
    pub files: Buffer<IcebergEqualityDeleteFile>,
}

#[derive(Debug, Clone, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct IcebergEqualityDeleteFile {
    pub path: PlRefPath,
    pub data_sequence_number: i64,
}

impl IcebergDeletionFiles {
    /// Checks the field invariants and, with `num_sources`, that source indices are in range.
    pub fn validate(&self, num_sources: Option<usize>) -> PolarsResult<()> {
        for (source_idx, deletes) in &self.by_source {
            if let Some(n) = num_sources {
                polars_ensure!(
                    *source_idx < n,
                    ComputeError: "iceberg deletes of source {source_idx}: only {n} sources"
                );
            }
            polars_ensure!(
                deletes.position.is_some() || deletes.equality.is_some(),
                ComputeError: "iceberg deletes of source {source_idx} are empty"
            );
            let Some(equality) = &deletes.equality else {
                continue;
            };
            polars_ensure!(
                !equality.groups.is_empty(),
                ComputeError: "iceberg equality deletes of source {source_idx} have no group"
            );
            let mut seen = PlIndexSet::with_capacity(equality.groups.len());
            for group in equality.groups.iter() {
                polars_ensure!(
                    (*group as usize) < self.equality_groups.len(),
                    ComputeError: "iceberg equality deletes of source {source_idx} reference unknown group {group}"
                );
                polars_ensure!(
                    seen.insert(*group),
                    ComputeError: "iceberg equality deletes of source {source_idx} reference group {group} twice"
                );
            }
        }
        // Field ID -> key type, the same in every group.
        let mut key_types = PlIndexMap::new();
        for (i, group) in self.equality_groups.iter().enumerate() {
            polars_ensure!(
                !group.files.is_empty(),
                ComputeError: "iceberg equality delete group {i} has no files"
            );
            polars_ensure!(
                !group.key_schema.is_empty()
                    && group.key_schema.keys().is_sorted_by(|a, b| a < b),
                ComputeError: "iceberg equality delete group {i}: key field IDs must be ascending"
            );
            for (id, column) in group.key_schema.iter() {
                polars_ensure!(
                    *id == column.physical_id,
                    ComputeError: "iceberg equality delete group {i}: key {id} has field ID {}",
                    column.physical_id
                );
                let IcebergColumnType::Primitive { dtype } = &column.type_ else {
                    polars_bail!(
                        ComputeError: "iceberg equality delete group {i}: key {id} is not primitive"
                    );
                };
                polars_ensure!(
                    !dtype.is_nested() && !dtype.is_float(),
                    ComputeError: "iceberg equality delete group {i}: key {id} has type {dtype}"
                );
                if let Some(other) = key_types.insert(*id, dtype) {
                    polars_ensure!(
                        other == dtype,
                        ComputeError: "iceberg equality delete key {id} has types {other} and {dtype}"
                    );
                }
            }
        }
        Ok(())
    }

    pub fn has_equality_deletes(&self) -> bool {
        self.by_source.values().any(|d| d.equality.is_some())
    }
}

impl DeletionFilesList {
    pub fn has_equality_deletes(&self) -> bool {
        matches!(self, Self::Iceberg(deletes) if deletes.has_equality_deletes())
    }
}

#[derive(Debug, Clone, Eq, PartialEq, strum_macros::IntoStaticStr)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub enum IcebergPositionDeletes {
    PositionDeletes {
        delete_files: Buffer<IcebergPositionDeleteFile>,
        /// Raw manifest path, matched exactly against `file_path`, so not a normalized `PlRefPath`.
        data_file_path: Option<PlSmallStr>,
    },
    DeletionVector {
        path: PlRefPath,
        /// Offset of the blob in the Puffin file. Without it, the blob is found by its
        /// referenced data file, which must then be unique in the Puffin file.
        content_offset: Option<u64>,
    },
}

/// A position delete file of a data file.
#[derive(Debug, Clone, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct IcebergPositionDeleteFile {
    pub path: PlRefPath,
    /// Whether the file may hold deletes of other data files.
    pub shared: bool,
}

impl IcebergPositionDeletes {
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn len(&self) -> usize {
        match self {
            IcebergPositionDeletes::PositionDeletes { delete_files, .. } => delete_files.len(),
            IcebergPositionDeletes::DeletionVector { .. } => 1,
        }
    }
}

impl DeletionFilesList {
    /// Converts `Some(v)` to `None` if `v` is empty.
    pub fn filter_empty(this: Option<Self>) -> Option<Self> {
        use DeletionFilesList::*;

        match this {
            Some(Iceberg(deletes)) => (!deletes.by_source.is_empty()).then_some(Iceberg(deletes)),
            #[cfg(feature = "python")]
            Some(DeltaPythonCallback(provider)) => Some(DeltaPythonCallback(provider)),
            Some(Delta(vectors)) => (!vectors.is_empty()).then_some(Delta(vectors)),
            None => None,
        }
    }

    /// Returns the number of files with deletions, but only if known at plan time.
    pub fn num_files_with_deletions(&self) -> Option<usize> {
        use DeletionFilesList::*;

        match self {
            Iceberg(deletes) => Some(deletes.by_source.len()),
            #[cfg(feature = "python")]
            DeltaPythonCallback(_) => None,
            Delta(vectors) => Some(vectors.len()),
        }
    }
}

impl std::hash::Hash for DeletionFilesList {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        use DeletionFilesList::*;

        std::mem::discriminant(self).hash(state);

        match self {
            // Counts only: map equality ignores insertion order.
            Iceberg(deletes) => {
                deletes.by_source.len().hash(state);
                deletes.equality_groups.len().hash(state);
            },
            #[cfg(feature = "python")]
            DeltaPythonCallback(provider) => provider.hash(state),
            Delta(vectors) => {
                for (k, v) in vectors.iter().take(8) {
                    k.hash(state);
                    v.hash(state);
                }
            },
        }
    }
}

impl std::fmt::Display for DeletionFilesList {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use DeletionFilesList::*;

        match self {
            Delta(vectors) => write!(f, "delta-deletion-vector: {} sources", vectors.len())?,
            Iceberg(deletes) => {
                let n = deletes.by_source.len();
                let s = if n == 1 { "" } else { "s" };
                if deletes.has_equality_deletes() {
                    let n_equality = deletes
                        .by_source
                        .values()
                        .filter(|d| d.equality.is_some())
                        .count();
                    write!(
                        f,
                        "iceberg-delete: {n} source{s}, {n_equality} with equality deletes"
                    )?;
                } else {
                    write!(f, "iceberg-position-delete: {n} source{s}")?;
                }
            },
            #[cfg(feature = "python")]
            DeltaPythonCallback(_) => {
                write!(f, "delta-deletion-vector-python-callback")?;
            },
        }

        Ok(())
    }
}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct DeltaDeletionVector {
    pub location: DeltaDeletionVectorLocation,
    pub size_in_bytes: u32,
    pub cardinality: u64,
}

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub enum DeltaDeletionVectorLocation {
    Inline(Buffer<u8>),
    File { path: PlRefPath, offset: u64 },
}

/// Per-vector resource limit on the serialized size of a Delta deletion vector (host policy).
pub const DELTA_DV_MAX_SERIALIZED_BYTES: usize = 512 * 1024 * 1024;

/// Decodes the Delta deletion-vector format into keep masks.
///
/// Polars does not implement the format itself: the `polars-delta` plugin provides this over the
/// `polars.io_plugin.delta.v1` contract, and the Python layer registers it with
/// [`set_delta_deletion_vector_decoder`]. The host does all I/O; only decoding crosses the plugin
/// boundary. Masks are Arrow keep masks (set bit = keep); rows after the last deleted row are
/// kept and not part of the mask.
pub trait DeltaDeletionVectorDecoder: Send + Sync {
    /// Decode an inline vector (the portable bitmap, without frame).
    fn decode_inline(
        &self,
        data: &[u8],
        size: u32,
        cardinality: u64,
        max_rows: usize,
    ) -> PolarsResult<Bitmap>;

    /// Decode a vector stored in a file at `offset`, including its size prefix and CRC.
    fn decode_frame(
        &self,
        frame: &[u8],
        offset: u64,
        expected_size: u32,
        cardinality: u64,
        max_rows: usize,
    ) -> PolarsResult<Bitmap>;

    /// Validate the first bytes of a deletion vector file.
    fn check_file_version(&self, header: &[u8]) -> PolarsResult<()>;
}

static DELTA_DV_DECODER: RwLock<Option<Arc<dyn DeltaDeletionVectorDecoder>>> = RwLock::new(None);

/// Loads and registers the decoder on first need (see [`set_delta_deletion_vector_decoder_loader`]).
/// It returns the reason when it cannot (not installed, incompatible, failed to load).
type DecoderLoader = Box<dyn Fn() -> Result<(), String> + Send + Sync>;
static DELTA_DV_LOADER: OnceLock<DecoderLoader> = OnceLock::new();
/// When the loader last failed, and why. Retried after [`DELTA_DV_LOAD_RETRY_AFTER`], so a
/// package installed or fixed while the process runs is found, without retrying per vector.
static DELTA_DV_LOAD_FAILURE: std::sync::Mutex<Option<(std::time::Instant, String)>> =
    std::sync::Mutex::new(None);
const DELTA_DV_LOAD_RETRY_AFTER: std::time::Duration = std::time::Duration::from_secs(5);

/// Register the decoder; replaces a previous one.
pub fn set_delta_deletion_vector_decoder(decoder: Arc<dyn DeltaDeletionVectorDecoder>) {
    *DELTA_DV_DECODER.write().unwrap() = Some(decoder);
}

/// Register a callback that finds and registers the decoder (returning the reason if it did not),
/// for processes that run a plan which was resolved in another one. After a failure the callback
/// is not run again for a few seconds. It may block (it takes the Python GIL), so no lock is held while it
/// runs: concurrent callers each try it, and none waits on another.
pub fn set_delta_deletion_vector_decoder_loader(loader: DecoderLoader) {
    let _ = DELTA_DV_LOADER.set(loader);
}

pub fn delta_deletion_vector_decoder() -> Option<Arc<dyn DeltaDeletionVectorDecoder>> {
    DELTA_DV_DECODER.read().unwrap().clone()
}

/// The registered decoder, loading it first if a loader is set and none is registered, or an
/// error naming the package that provides it. May block while loading: call it off the async
/// executor's hot path (e.g. `spawn_blocking`) when [`delta_deletion_vector_decoder`] is `None`.
pub fn require_delta_deletion_vector_decoder() -> PolarsResult<Arc<dyn DeltaDeletionVectorDecoder>>
{
    if let Some(d) = delta_deletion_vector_decoder() {
        return Ok(d);
    }
    let mut reason = None;
    if let Some(loader) = DELTA_DV_LOADER.get() {
        let recent = {
            let failure = DELTA_DV_LOAD_FAILURE.lock().unwrap();
            match &*failure {
                Some((at, why)) if at.elapsed() < DELTA_DV_LOAD_RETRY_AFTER => Some(why.clone()),
                _ => None,
            }
        };
        reason = match recent {
            Some(why) => Some(why),
            None => match loader() {
                Ok(()) => None,
                Err(why) => {
                    *DELTA_DV_LOAD_FAILURE.lock().unwrap() =
                        Some((std::time::Instant::now(), why.clone()));
                    Some(why)
                },
            },
        };
    }
    delta_deletion_vector_decoder().ok_or_else(|| match (DELTA_DV_LOADER.get(), reason) {
        // This build cannot load the plugin (no Python, or none with cloud and parquet): the
        // plan was made elsewhere.
        (None, _) => polars_err!(
            ComputeError:
            "reading Delta deletion vectors natively requires a decoder, which this build of \
            Polars cannot load (builds with Python, cloud and parquet support load the \
            `polars-delta` package's)"
        ),
        (Some(_), why) => {
            let why = why
                .as_deref()
                .unwrap_or("the `polars-delta` package is not installed or could not be loaded");
            polars_err!(
                ComputeError:
                "reading Delta deletion vectors natively requires the `polars-delta` package: {why} \
                (`pip install -U polars-delta`)"
            )
        },
    })
}
