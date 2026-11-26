use std::sync::Arc;

use polars_buffer::Buffer;
use polars_core::prelude::{InitHashMaps, PlIndexMap, PlIndexSet};
use polars_core::schema::iceberg::{IcebergColumnType, IcebergSchemaRef};
use polars_error::{PolarsResult, polars_bail, polars_ensure};
use polars_utils::pl_path::PlRefPath;

#[cfg(feature = "python")]
pub use super::python_delta_dv_provider::{
    DELTA_DV_PROVIDER_VTABLE, DeltaDeletionVectorProvider, DeltaDeletionVectorProviderVTable,
};

// Note, there are a lot of single variant enums here, but the intention is that we'll support
// Delta deletion vectors as well at some point in the future.

#[derive(Debug, Clone, Eq, PartialEq, strum_macros::IntoStaticStr)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub enum DeletionFilesList {
    /// Iceberg deletes
    Iceberg(Arc<IcebergDeletionFiles>),
    /// Delta deletion vector
    #[cfg(feature = "python")]
    Delta(DeltaDeletionVectorProvider),
}

/// The Iceberg delete files of a scan.
#[derive(Debug, Clone, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct IcebergDeletionFiles {
    /// Deletes by scan source index. Sources without deletes have no entry, and an entry has at
    /// least one part. `PlIndexMap` instead of `PlHashMap` for schemars compatibility.
    pub by_source: PlIndexMap<usize, IcebergFileDeletes>,
    /// Equality delete groups, referenced by index from [`IcebergEqualityRefs::groups`].
    pub equality_groups: Buffer<IcebergEqualityGroup>,
}

/// The deletes of one data file.
#[derive(Debug, Clone, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct IcebergFileDeletes {
    pub position: Option<IcebergPositionDeletes>,
    pub equality: Option<IcebergEqualityRefs>,
}

/// The equality delete groups that apply to one data file.
#[derive(Debug, Clone, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct IcebergEqualityRefs {
    /// Data sequence number of the data file. A row is deleted if a delete file of one of
    /// `groups` with a greater data sequence number has its key.
    pub data_sequence_number: i64,
    /// Indices into [`IcebergDeletionFiles::equality_groups`], non-empty and distinct.
    pub groups: Buffer<u32>,
}

/// Equality delete files with the same equality field IDs and the same scope (all partitions, or
/// one partition).
#[derive(Debug, Clone, Eq, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct IcebergEqualityGroup {
    /// The key columns by field ID, in ascending field ID order. Top-level, primitive, not
    /// floating point. Defaults of keys missing from a data file come from the scan's default
    /// values.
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
    /// Checks the invariants documented on the fields. With `num_sources`, also that every
    /// source index is in range.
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

    /// Whether a source has equality deletes.
    pub fn has_equality_deletes(&self) -> bool {
        self.by_source.values().any(|d| d.equality.is_some())
    }
}

impl DeletionFilesList {
    /// Whether some source has Iceberg equality deletes.
    pub fn has_equality_deletes(&self) -> bool {
        matches!(self, Self::Iceberg(deletes) if deletes.has_equality_deletes())
    }
}

#[derive(Debug, Clone, Eq, PartialEq, strum_macros::IntoStaticStr)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub enum IcebergPositionDeletes {
    PositionDeletes(Buffer<PlRefPath>),
    DeletionVector {
        path: PlRefPath,
        /// Offset of the blob in the Puffin file. Without it, the blob is found by its
        /// referenced data file, which must then be unique in the Puffin file.
        content_offset: Option<u64>,
    },
}

impl IcebergPositionDeletes {
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn len(&self) -> usize {
        match self {
            IcebergPositionDeletes::PositionDeletes(x) => x.len(),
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
            Some(Delta(provider)) => Some(Delta(provider)),
            None => None,
        }
    }

    /// Returns the number of files with deletions, but only if known at plan time.
    pub fn num_files_with_deletions(&self) -> Option<usize> {
        use DeletionFilesList::*;

        match self {
            Iceberg(deletes) => Some(deletes.by_source.len()),
            #[cfg(feature = "python")]
            Delta(_) => None,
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
            Delta(provider) => provider.hash(state),
        }
    }
}

impl std::fmt::Display for DeletionFilesList {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        use DeletionFilesList::*;

        match self {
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
            Delta(_) => {
                write!(f, "delta-deletion-vector-python-callback")?;
            },
        }

        Ok(())
    }
}
