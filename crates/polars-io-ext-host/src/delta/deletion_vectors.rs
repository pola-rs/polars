use std::sync::Arc;

use futures::{StreamExt, stream};
use object_store::path::Path;
use polars_arrow::array::Array;
use polars_arrow::bitmap::Bitmap;
use polars_core::prelude::{DataFrame, StringChunked};
use polars_error::{PolarsResult, polars_bail, polars_ensure, polars_err, to_compute_err};
use polars_io::cloud::concurrency::get_inflight_request_budget;
use polars_io::deletion_vector::{
    DELETION_VECTOR_MAGIC, RoaringPositions, decode_framed_deletion_vector,
    decode_portable_roaring64,
};
use polars_utils::aliases::{PlHashMap, PlHashSet};
use tokio::sync::Semaphore;
use uuid::Uuid;

use super::{DeltaStorage, Plan, PlanError, decode_url_path};
use crate::error::storage_refusal_message;
use crate::ffi::{is_local_url, spawn_io_task};
use crate::storage::{Resolved, TableStorage};

const MAX_MASK_ROWS: usize = 1 << 30;
const MAX_BATCH_MASK_BYTES: usize = MAX_MASK_ROWS / 8;
const MAX_BATCH_OBJECT_BYTES: u32 = 128 * 1024 * 1024;

struct MaskSpec {
    output_index: usize,
    rows: usize,
    cardinality: u64,
    size: usize,
}

impl MaskSpec {
    fn keep_mask(&self, positions: RoaringPositions<'_>) -> PolarsResult<Bitmap> {
        polars_ensure!(
            positions.cardinality() == self.cardinality,
            ComputeError: "Delta deletion vector: bitmap cardinality {} differs from descriptor cardinality {}",
            positions.cardinality(), self.cardinality
        );
        positions.to_keep_mask_with_len(self.rows)
    }
}

/// Reads deletion vectors using the storage pinned during planning.
#[derive(Clone)]
pub struct DeletionVectorReader {
    storage: Arc<DeltaStorage>,
}

impl Plan {
    pub fn deletion_vector_reader(&self) -> DeletionVectorReader {
        DeletionVectorReader {
            storage: self.storage.clone(),
        }
    }
}

type StoredRecords = Vec<(MaskSpec, usize)>;

#[derive(Default)]
struct StoredGroup {
    aliases: Vec<Resolved>,
    records: StoredRecords,
}

async fn resolve_groups(
    storage: &TableStorage,
    stored: PlHashMap<String, StoredRecords>,
) -> PolarsResult<PlHashMap<Path, StoredGroup>> {
    let mut groups = PlHashMap::<Path, StoredGroup>::default();
    for (url, records) in stored {
        let resolved = storage.resolve_object(&url).await?;
        let group = groups.entry(resolved.path.clone()).or_default();
        group.aliases.push(resolved);
        group.records.extend(records);
    }
    Ok(groups)
}

impl DeletionVectorReader {
    /// Validate every descriptor and the total retained mask size before exposing a native plan.
    pub fn preflight(&self, files: &DataFrame) -> Result<(), PlanError> {
        if files.get_column_index("deletion_vector").is_none() {
            return Ok(());
        }
        let mut checked = PlHashSet::default();
        self.visit_descriptors(files, |_, stored| {
            if let Some((url, _)) = stored
                && !checked.contains(&url)
            {
                self.storage.0.check_object_url(&url)?;
                checked.insert(url);
            }
            Ok(())
        })
        .map_err(|error| match error {
            PlanError::Polars(error) => match storage_refusal_message(&error) {
                Some(message) => PlanError::MalformedTable(message.to_owned()),
                None => PlanError::Polars(error),
            },
            error => error,
        })?;
        Ok(())
    }

    fn visit_descriptors(
        &self,
        files: &DataFrame,
        mut visit: impl FnMut(MaskSpec, Option<(String, usize)>) -> PolarsResult<()>,
    ) -> Result<StringChunked, PlanError> {
        let dv = files.column("deletion_vector")?.struct_()?;
        let validity = dv
            .downcast_iter()
            .flat_map(|chunk| (0..chunk.len()).map(|i| chunk.is_valid(i)));
        let fields = dv.fields_as_series();
        let field = |name: &str| {
            fields
                .iter()
                .find(|s| s.name() == name)
                .ok_or_else(|| polars_err!(StructFieldNotFound: "{name}"))
        };
        let kind = field("storage_type")?.str()?;
        let location = field("path_or_inline_dv")?.str()?;
        let offset = field("offset")?.i32()?;
        let size = field("size_in_bytes")?.i32()?;
        let cardinality = field("cardinality")?.i64()?;
        let counts = files.column("num_records")?.i64()?;

        let malformed = |message: String| {
            PlanError::MalformedTable(format!("Delta deletion vector: {message}"))
        };
        let mut mask_bytes = 0usize;
        let mut unsupported = None;
        let descriptors = validity
            .zip(kind.iter())
            .zip(location.iter())
            .zip(offset.iter())
            .zip(size.iter())
            .zip(cardinality.iter())
            .zip(counts.iter());
        for (row, ((((((valid, kind), location), offset), size), cardinality), count)) in
            descriptors.enumerate()
        {
            if !valid {
                continue;
            }
            let (Some(kind), Some(location), Some(size), Some(cardinality)) =
                (kind, location, size, cardinality)
            else {
                return Err(malformed(format!(
                    "missing descriptor field for file row {row}"
                )));
            };
            let empty = kind == "i" && size == 0 && location.is_empty() && cardinality == 0;
            if !(empty || size >= 12) || cardinality < 0 || count.is_some_and(|n| cardinality > n) {
                return Err(malformed(format!(
                    "invalid descriptor size or cardinality for file row {row}"
                )));
            }
            let stored = if kind == "i" {
                if offset.is_some() {
                    return Err(malformed("inline descriptor has an offset".to_owned()));
                }
                if location.len() != (size as usize).div_ceil(4) * 5 {
                    return Err(malformed("inline size mismatch".to_owned()));
                }
                None
            } else {
                let offset = offset.filter(|&offset| offset >= 1).ok_or_else(|| {
                    malformed("stored offset must be after the version byte".to_owned())
                })?;
                let url = stored_url(kind, location, self.storage.0.table_url())
                    .map_err(|error| PlanError::MalformedTable(error.to_string()))?;
                Some((url, offset as usize))
            };
            let rows = match count {
                Some(count) if count <= MAX_MASK_ROWS as i64 => count as usize,
                Some(count) => {
                    unsupported.get_or_insert_with(|| format!(
                        "Delta deletion vector: physical num_records {count} is outside 0..={MAX_MASK_ROWS}"
                    ));
                    0
                },
                None => {
                    unsupported.get_or_insert_with(|| {
                        format!(
                            "Delta deletion vector: missing physical num_records for file row {row}"
                        )
                    });
                    0
                },
            };
            mask_bytes = mask_bytes.saturating_add(rows.div_ceil(8));
            if mask_bytes > MAX_BATCH_MASK_BYTES {
                unsupported.get_or_insert_with(|| format!(
                    "Delta deletion vector: batch exceeds the {MAX_BATCH_MASK_BYTES}-byte mask limit; split the request"
                ));
            }
            // A malformed or refused descriptor must take priority over an unsupported plan.
            visit(
                MaskSpec {
                    output_index: row,
                    rows,
                    cardinality: cardinality as u64,
                    size: size as usize,
                },
                stored,
            )?;
        }
        match unsupported {
            Some(message) => Err(PlanError::Unsupported(message)),
            None => Ok(location.clone()),
        }
    }

    /// Read masks from a blocking caller, such as a Python scan callback.
    pub fn masks_blocking(&self, files: &DataFrame) -> PolarsResult<Vec<Option<Bitmap>>> {
        futures::executor::block_on(self.masks(files))
    }

    /// Read keep masks in row order from a batch with `deletion_vector` and `num_records`.
    /// A null descriptor returns `None`. A mask covers every physical row with deleted rows
    /// unset. Split requests that exceed the 128 MiB batch limit.
    pub async fn masks(&self, files: &DataFrame) -> PolarsResult<Vec<Option<Bitmap>>> {
        let mut inline = Vec::new();
        let mut stored = PlHashMap::<String, StoredRecords>::default();
        let locations = self
            .visit_descriptors(files, |spec, source| {
                if let Some((url, offset)) = source {
                    stored.entry(url).or_default().push((spec, offset));
                } else {
                    inline.push(spec);
                }
                Ok(())
            })
            .map_err(|error| match error {
                PlanError::MalformedTable(message) | PlanError::Unsupported(message) => {
                    polars_err!(ComputeError: "{}", message)
                },
                PlanError::Polars(error) => error,
                _ => unreachable!("unexpected deletion vector validation error"),
            })?;
        let mut masks = vec![None; files.height()];
        for spec in inline {
            let encoded = locations.get(spec.output_index).unwrap();
            masks[spec.output_index] = Some(inline_mask(&spec, encoded)?);
        }
        if stored.is_empty() {
            return Ok(masks);
        }

        let storage = self.storage.clone();
        let local = is_local_url(storage.0.table_url());
        let groups = spawn_io_task(local, {
            let storage = storage.clone();
            async move { resolve_groups(&storage.0, stored).await }
        })
        .await
        .map_err(to_compute_err)??;
        let concurrency = if local {
            1
        } else {
            get_inflight_request_budget().min(32) as usize
        };
        let budget = (!local).then(|| {
            (
                Arc::new(Semaphore::new(MAX_BATCH_OBJECT_BYTES as usize)),
                MAX_BATCH_OBJECT_BYTES,
            )
        });
        let mut reads = stream::iter(groups.into_values())
            .map(|StoredGroup { aliases, records }| {
                let storage = storage.clone();
                let budget = budget.clone();
                spawn_io_task(local, async move {
                    let object = storage.0.get_checked(&aliases, budget).await?;
                    PolarsResult::Ok((records, object))
                })
            })
            .buffer_unordered(concurrency);
        while let Some(read) = reads.next().await {
            let (records, object) = read.map_err(to_compute_err)??;
            let bytes = &object.bytes;
            polars_ensure!(
                bytes.first() == Some(&1),
                ComputeError: "Delta deletion vector: missing or invalid file version"
            );
            for (spec, offset) in records {
                masks[spec.output_index] = Some(stored_mask(&spec, bytes, offset)?);
            }
        }
        Ok(masks)
    }
}

fn stored_url(kind: &str, location: &str, root: &str) -> PolarsResult<String> {
    match kind {
        "p" => {
            let file_path = location.split_once(':').and_then(|(scheme, rest)| {
                (scheme.eq_ignore_ascii_case("file") && rest.starts_with('/')).then_some(rest)
            });
            polars_ensure!(
                !location.contains(['?', '#']) && (location.contains("://") || file_path.is_some()),
                ComputeError: "Delta deletion vector: expected an absolute storage URI without a query or fragment"
            );
            let local_path = file_path.and_then(|rest| {
                if let Some(authority_and_path) = rest.strip_prefix("//") {
                    let (authority, _) = authority_and_path.split_once('/')?;
                    (authority.is_empty() || authority.eq_ignore_ascii_case("localhost"))
                        .then(|| &authority_and_path[authority.len()..])
                } else {
                    Some(rest)
                }
            });
            if let Some(path) = local_path {
                decode_url_path(&format!("file://{path}"))
            } else {
                decode_url_path(location)
            }
        },
        "u" => {
            let split = location
                .len()
                .checked_sub(20)
                .and_then(|i| location.split_at_checked(i));
            let (prefix, suffix) = split.ok_or_else(
                || polars_err!(ComputeError: "Delta deletion vector: missing Z85 UUID suffix"),
            )?;
            let uuid = {
                let bytes = z85::decode(suffix).map_err(polars_error::to_compute_err)?;
                Uuid::from_slice(&bytes).map_err(polars_error::to_compute_err)?
            };
            polars_ensure!(
                !prefix.contains(['?', '#']),
                ComputeError: "Delta deletion vector: UUID path prefix has a query or fragment"
            );
            let prefix = crate::path::decode_path(prefix).map_err(polars_error::to_compute_err)?;
            polars_ensure!(
                !prefix.starts_with('/') && !prefix.contains(['\\', ':'])
                    && !prefix.split('/').any(|part| matches!(part, "." | "..")),
                ComputeError: "Delta deletion vector: invalid UUID path prefix"
            );
            let root_sep = if root.ends_with('/') { "" } else { "/" };
            let prefix_sep = if prefix.is_empty() { "" } else { "/" };
            Ok(format!(
                "{root}{root_sep}{prefix}{prefix_sep}deletion_vector_{uuid}.bin"
            ))
        },
        _ => polars_bail!(ComputeError: "Delta deletion vector: unknown storage type"),
    }
}

fn inline_mask(spec: &MaskSpec, encoded: &str) -> PolarsResult<Bitmap> {
    polars_ensure!(
        encoded.len() == spec.size.div_ceil(4) * 5,
        ComputeError: "Delta deletion vector: inline size mismatch"
    );
    if spec.size == 0 {
        // Spark's empty descriptor omits the serialized bitmap.
        return spec.keep_mask(decode_portable_roaring64(&0u64.to_le_bytes())?);
    }
    let bytes = z85::decode(encoded).map_err(polars_error::to_compute_err)?;
    // Spark pads to a multiple of four. Kernel's Z85 codec can encode a partial group.
    polars_ensure!(
        bytes.len() == spec.size || bytes.len() == spec.size.div_ceil(4) * 4,
        ComputeError: "Delta deletion vector: inline size mismatch"
    );
    let (body, padding) = bytes.split_at(spec.size);
    polars_ensure!(
        padding.iter().all(|&b| b == 0),
        ComputeError: "Delta deletion vector: invalid inline padding"
    );
    let bitmap = body
        .strip_prefix(&DELETION_VECTOR_MAGIC)
        .ok_or_else(|| polars_err!(ComputeError: "Delta deletion vector: invalid inline magic"))?;
    spec.keep_mask(decode_portable_roaring64(bitmap)?)
}

fn stored_mask(spec: &MaskSpec, bytes: &[u8], offset: usize) -> PolarsResult<Bitmap> {
    let frame = bytes
        .get(offset..)
        .and_then(|tail| tail.get(..spec.size + 8))
        .ok_or_else(|| polars_err!(ComputeError: "Delta deletion vector: stored offset or size exceeds object length"))?;
    spec.keep_mask(decode_framed_deletion_vector(frame)?)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use polars_core::df;
    use polars_core::prelude::{IntoColumn, IntoSeries, Schema, StructChunked};
    use polars_io::cloud::credential_provider::{
        AwsCredential, ObjectStoreCredential, PlCredentialProvider,
    };
    use polars_io::cloud::{AmazonS3ConfigKey, CloudOptions};
    use polars_io_ext_ffi::common::FfiStr;
    use polars_io_ext_ffi::delta_v2::OutputHeader;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;

    use super::*;
    use crate::delta::HostCtx;

    #[test]
    fn preflights_mask_limits_before_allocating_and_keeps_malformed_errors() {
        let reader = DeletionVectorReader {
            storage: Arc::new(DeltaStorage::new("s3://bucket/table", None).unwrap()),
        };
        let make_files = |counts: [Option<i64>; 2], offset: i32, stored_path: &str| {
            let fields = df!(
                "storage_type" => ["i", "p"],
                "path_or_inline_dv" => ["", stored_path],
                "offset" => [None, Some(offset)],
                "size_in_bytes" => [0i32, 36],
                "cardinality" => [0i64, 1],
            )
            .unwrap();
            let dv = StructChunked::from_columns("deletion_vector".into(), 2, fields.columns())
                .unwrap()
                .into_series()
                .into_column();
            let mut files = df!("num_records" => counts).unwrap();
            files.with_column(dv).unwrap();
            files
        };
        let path = "s3://bucket/table/vector.bin";
        let max = MAX_MASK_ROWS as i64;
        assert!(
            reader
                .preflight(&make_files([Some(max - 8), Some(8)], 1, path))
                .is_ok()
        );
        for (counts, expected) in [
            ([Some(max), Some(1)], "batch exceeds"),
            ([Some(max + 1), Some(1)], "outside"),
            ([None, Some(1)], "missing physical num_records"),
        ] {
            assert!(matches!(
                reader.preflight(&make_files(counts, 1, path)),
                Err(PlanError::Unsupported(message)) if message.contains(expected)
            ));
        }
        assert!(matches!(
            reader.preflight(&make_files([None, Some(1)], 0, path)),
            Err(PlanError::MalformedTable(message)) if message.contains("stored offset")
        ));
        assert!(matches!(
            reader.preflight(&make_files([None, Some(1)], 1, "s3://bucket/outside.bin")),
            Err(PlanError::MalformedTable(message)) if message.contains("outside the Delta table root")
        ));
    }

    // A portable one-position bitmap for row 2. Delta pads the inline body to 36 bytes.
    const SINGLE: [u8; 34] = [
        0xd1, 0xd3, 0x39, 0x64, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3a, 0x30, 0, 0, 1, 0, 0, 0,
        0, 0, 0, 0, 16, 0, 0, 0, 2, 0,
    ];

    #[test]
    fn validates_inline_padding_and_descriptor_values() {
        let mut padded = [SINGLE.as_slice(), &[0, 0]].concat();
        let mut spec = MaskSpec {
            output_index: 0,
            rows: 5,
            cardinality: 1,
            size: SINGLE.len(),
        };
        let mask = inline_mask(&spec, &z85::encode(&padded)).unwrap();
        assert!(mask.iter().eq([true, true, false, true, true]));
        assert_eq!(inline_mask(&spec, &z85::encode(SINGLE)).unwrap(), mask);

        padded[35] = 1;
        let error = inline_mask(&spec, &z85::encode(&padded)).unwrap_err();
        assert!(error.to_string().contains("padding"), "{error}");
        assert!(inline_mask(&spec, "bad").is_err());
        spec.cardinality = 0;
        let error =
            inline_mask(&spec, &z85::encode([SINGLE.as_slice(), &[0, 0]].concat())).unwrap_err();
        assert!(error.to_string().contains("cardinality"), "{error}");
    }

    // A stored record deleting rows 1 and 4.
    const FRAME: [u8; 44] = [
        0, 0, 0, 36, 0xd1, 0xd3, 0x39, 0x64, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3a, 0x30, 0, 0,
        1, 0, 0, 0, 0, 0, 1, 0, 16, 0, 0, 0, 1, 0, 4, 0, 0x27, 0x75, 0x01, 0x6e,
    ];

    const SECOND_FRAME: [u8; 44] = [
        0, 0, 0, 36, 0xd1, 0xd3, 0x39, 0x64, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x3a, 0x30, 0, 0,
        1, 0, 0, 0, 0, 0, 1, 0, 16, 0, 0, 0, 2, 0, 5, 0, 0x2c, 0xdb, 0x9f, 0xc1,
    ];

    #[test]
    fn validates_stored_frame_boundaries_and_checksum() {
        let mut spec = MaskSpec {
            output_index: 0,
            rows: 6,
            cardinality: 2,
            size: 36,
        };
        let mut frame = FRAME;
        frame[43] ^= 1;
        let error = stored_mask(&spec, &frame, 0).unwrap_err();
        assert!(error.to_string().contains("CRC"), "{error}");
        assert!(stored_mask(&spec, &FRAME, 1).is_err());
        assert!(stored_mask(&spec, &FRAME[..43], 0).is_err());
        spec.size -= 1;
        let error = stored_mask(&spec, &FRAME, 0).unwrap_err();
        assert!(error.to_string().contains("length"), "{error}");
    }

    #[cfg(unix)]
    #[test]
    fn groups_canonical_aliases_and_checks_each_tag() {
        use std::fs;
        use std::os::unix::fs::symlink;

        let dir =
            std::env::temp_dir().join(format!("polars-delta-dv-alias-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let packed = [[1].as_slice(), &FRAME, &SECOND_FRAME].concat();
        fs::write(dir.join("first"), &packed).unwrap();
        fs::write(dir.join("second"), &packed).unwrap();
        symlink("first", dir.join("alias")).unwrap();
        let root = dir.to_str().unwrap();
        let first = format!("{root}/first");
        let second = format!("{root}/second");
        let alias = format!("{root}/alias");
        let storage = DeltaStorage::new(root, None).unwrap();
        let records = |url: &str| {
            [
                (
                    url.to_owned(),
                    vec![(
                        MaskSpec {
                            output_index: 0,
                            rows: 6,
                            cardinality: 2,
                            size: 36,
                        },
                        1,
                    )],
                ),
                (
                    alias.clone(),
                    vec![(
                        MaskSpec {
                            output_index: 1,
                            rows: 7,
                            cardinality: 2,
                            size: 36,
                        },
                        45,
                    )],
                ),
            ]
            .into_iter()
            .collect()
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        runtime.block_on(async {
            let groups = resolve_groups(&storage.0, records(&first)).await.unwrap();
            assert_eq!(groups.len(), 1);
            let group = groups.into_values().next().unwrap();
            assert_eq!(group.aliases.len(), 2);
            let object = storage.0.get_checked(&group.aliases, None).await.unwrap();
            for (spec, offset) in group.records {
                let mask = stored_mask(&spec, &object.bytes, offset).unwrap();
                let expected: &[bool] = if offset == 1 {
                    &[true, false, true, true, false, true]
                } else {
                    &[true, true, false, true, true, false, true]
                };
                assert!(mask.iter().eq(expected.iter().copied()));
            }

            fs::remove_file(dir.join("alias")).unwrap();
            symlink("second", dir.join("alias")).unwrap();
            let groups = resolve_groups(&storage.0, records(&second)).await.unwrap();
            let group = groups.into_values().next().unwrap();
            let error = storage
                .0
                .get_checked(&group.aliases, None)
                .await
                .unwrap_err();
            assert!(error.to_string().contains("alias changed while"), "{error}");
        });
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn budgets_checked_object_buffers_until_the_caller_drops_them() {
        let dir = std::env::temp_dir().join(format!("polars-dv-budget-{}", Uuid::new_v4()));
        std::fs::create_dir(&dir).unwrap();
        let file = dir.join("packed");
        std::fs::write(&file, [1, 2, 3]).unwrap();
        let storage = TableStorage::new(dir.to_str().unwrap(), None, "test").unwrap();
        let budget = Arc::new(Semaphore::new(2));
        futures::executor::block_on(spawn_io_task(true, async move {
            let loc = storage
                .resolve_object(file.to_str().unwrap())
                .await
                .unwrap();
            let aliases = [loc];
            let read = || storage.get_checked(&aliases, Some((budget.clone(), 2)));
            let first = read().await.unwrap();
            assert_eq!(first.bytes.as_ref(), &[1, 2, 3]);
            assert_eq!(budget.available_permits(), 0);

            let mut second = std::pin::pin!(read());
            assert!(futures::poll!(&mut second).is_pending());
            drop(first);
            let second = second.await.unwrap();
            assert_eq!(second.bytes.as_ref(), &[1, 2, 3]);
            assert_eq!(budget.available_permits(), 0);
            drop(second);
            assert_eq!(budget.available_permits(), 2);
        }))
        .unwrap();
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn reads_packed_vectors_once_after_planning_gets_and_retries() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let check = async {
            let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
            let endpoint = format!("http://{}", listener.local_addr().unwrap());
            let requests = async move {
                let packed = [[1].as_slice(), &FRAME, &SECOND_FRAME].concat();
                for (path, key, range, status, content_range, size, body) in [
                    // Interrupt the body after headers. The store retries with a bounded range.
                    (
                        "log",
                        "planning",
                        "bytes=0-",
                        "206 Partial Content",
                        "bytes 0-2/3",
                        3,
                        &b""[..],
                    ),
                    (
                        "log",
                        "planning",
                        "bytes=0-2",
                        "206 Partial Content",
                        "bytes 0-2/3",
                        3,
                        &b"log"[..],
                    ),
                    (
                        "ignored",
                        "planning",
                        "bytes=0-",
                        "200 OK",
                        "",
                        3,
                        &b"log"[..],
                    ),
                    ("ignored", "planning", "", "200 OK", "", 3, &b"log"[..]),
                    (
                        "empty",
                        "planning",
                        "bytes=0-",
                        "416 Range Not Satisfiable",
                        "bytes */0",
                        0,
                        &b""[..],
                    ),
                    ("empty", "planning", "", "200 OK", "", 0, &b""[..]),
                    (
                        "packed",
                        "renewed",
                        "bytes=0-",
                        "206 Partial Content",
                        "bytes 0-88/89",
                        packed.len(),
                        packed.as_slice(),
                    ),
                    ("unconfined", "renewed", "", "200 OK", "", 3, &b"log"[..]),
                ] {
                    let (socket, _) = listener.accept().await.unwrap();
                    let mut connection = BufReader::new(socket);
                    let mut request = String::new();
                    loop {
                        let start = request.len();
                        assert_ne!(connection.read_line(&mut request).await.unwrap(), 0);
                        if &request[start..] == "\r\n" {
                            break;
                        }
                    }
                    assert!(
                        request.starts_with(&format!("GET /dv-test-bucket/table/{path} ")),
                        "{request}"
                    );
                    assert!(request.contains(&format!("Credential={key}/")), "{request}");
                    let request_range = request
                        .lines()
                        .find_map(|line| {
                            let (name, value) = line.split_once(':')?;
                            name.eq_ignore_ascii_case("range").then(|| value.trim())
                        })
                        .unwrap_or("");
                    assert_eq!(request_range, range, "{request}");
                    let content_range = if content_range.is_empty() {
                        String::new()
                    } else {
                        format!("Content-Range: {content_range}\r\n")
                    };
                    let header = format!(
                        "HTTP/1.1 {status}\r\nContent-Length: {size}\r\n{content_range}ETag: \"test\"\r\nLast-Modified: Mon, 01 Jan 2024 00:00:00 GMT\r\nConnection: close\r\n\r\n",
                    );
                    connection.write_all(header.as_bytes()).await.unwrap();
                    connection.write_all(body).await.unwrap();
                }
                // Any additional request must fail instead of getting another response.
            };

            let planning_finished = Arc::new(AtomicBool::new(false));
            let provider = PlCredentialProvider::from_func({
                let planning_finished = planning_finished.clone();
                move || {
                    let planning_finished = planning_finished.load(Ordering::Relaxed);
                    Box::pin(async move {
                        let (key, expiry) = if planning_finished {
                            ("renewed", u64::MAX)
                        } else {
                            ("planning", 0)
                        };
                        Ok((
                            ObjectStoreCredential::Aws(Arc::new(AwsCredential {
                                key_id: key.to_owned(),
                                secret_key: "test-secret".to_owned(),
                                token: None,
                            })),
                            expiry,
                        ))
                    })
                }
            });
            let options = CloudOptions::default()
                .with_aws([
                    (AmazonS3ConfigKey::Endpoint, endpoint.as_str()),
                    (AmazonS3ConfigKey::Region, "us-east-1"),
                    ("aws_allow_http".parse().unwrap(), "true"),
                ])
                .with_credential_provider(Some(provider));
            let client = async move {
                let root = "s3://dv-test-bucket/table/";
                let storage = Arc::new(DeltaStorage::new(root, Some(options.clone())).unwrap());
                let ctx = HostCtx::new(storage.clone());
                let host = ctx.host();
                let handle = unsafe { (host.get_storage)(host.ctx, FfiStr::new(root)) }
                    .await
                    .into_result()
                    .unwrap();
                for (path, body) in [
                    ("log", &b"log"[..]),
                    ("ignored", &b"log"[..]),
                    ("empty", &b""[..]),
                ] {
                    let url = format!("{root}{path}");
                    let bytes = unsafe { (host.storage_get)(handle, FfiStr::new(&url)) }
                        .await
                        .into_result()
                        .unwrap();
                    assert_eq!(bytes.as_slice(), body);
                }
                unsafe { (host.storage_release)(handle) };
                planning_finished.store(true, Ordering::Relaxed);

                let descriptors = df!(
                    "storage_type" => ["p", "p"],
                    "path_or_inline_dv" => ["s3://dv-test-bucket/table/packed"; 2],
                    "offset" => [45i32, 1],
                    "size_in_bytes" => [36i32; 2],
                    "cardinality" => [2i64; 2],
                )
                .unwrap();
                let dv =
                    StructChunked::from_columns("deletion_vector".into(), 2, descriptors.columns())
                        .unwrap()
                        .into_series()
                        .into_column();
                let mut files = df!("num_records" => [7i64, 6]).unwrap();
                files.with_column(dv).unwrap();
                let plan = Plan {
                    header: OutputHeader::default(),
                    schema: Schema::default(),
                    files,
                    storage,
                };
                let masks = plan
                    .deletion_vector_reader()
                    .masks(&plan.files)
                    .await
                    .unwrap();
                assert!(
                    masks[0]
                        .as_ref()
                        .unwrap()
                        .iter()
                        .eq([true, true, false, true, true, false, true])
                );
                assert!(
                    masks[1]
                        .as_ref()
                        .unwrap()
                        .iter()
                        .eq([true, false, true, true, false, true])
                );

                let bytes = spawn_io_task(false, async move {
                    TableStorage::new(root, Some(options), "test")?
                        .get("s3://dv-test-bucket/table/unconfined")
                        .await
                })
                .await
                .unwrap()
                .unwrap();
                assert_eq!(bytes.as_ref(), b"log");
            };
            let (done, completed) = futures::channel::oneshot::channel();
            std::thread::spawn(move || {
                futures::executor::block_on(client);
                done.send(()).unwrap();
            });
            let ((), result) = futures::join!(requests, completed);
            result.unwrap();
        };
        runtime.block_on(async {
            tokio::time::timeout(Duration::from_secs(10), check)
                .await
                .unwrap()
        });
    }
}
