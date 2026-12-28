use polars_arrow::bitmap::Bitmap;
use polars_error::{PolarsResult, polars_bail, polars_ensure, polars_err};
use polars_io::deletion_vector::{
    DELETION_VECTOR_MAGIC, RoaringPositions, decode_framed_deletion_vector,
    decode_portable_roaring64,
};
use polars_utils::aliases::PlHashMap;
use uuid::Uuid;

use super::{Plan, decode_url_path};

const MAX_MASK_ROWS: usize = 1 << 30;
const MAX_BATCH_MASK_BYTES: usize = MAX_MASK_ROWS / 8;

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

impl Plan {
    /// Read keep masks for the selected rows of `files`, in request order. A file without a
    /// vector returns `None`. Each mask includes every physical row, with deleted rows unset.
    /// A batch can allocate up to 128 MiB of mask data. Split larger requests into batches.
    pub async fn deletion_vector_masks(
        &self,
        file_rows: &[usize],
    ) -> PolarsResult<Vec<Option<Bitmap>>> {
        polars_ensure!(
            file_rows.iter().all(|&row| row < self.files.height()),
            OutOfBounds: "Delta deletion vector: file row outside the plan"
        );
        let mut masks = vec![None; file_rows.len()];
        if file_rows.is_empty() {
            return Ok(masks);
        }

        let Ok(column) = self.files.column("deletion_vector") else {
            polars_ensure!(
                !self.header.reader_features.as_ref().is_some_and(|features| features.iter().any(|f| f == "deletionVectors")),
                ComputeError: "Delta plan is missing the deletion_vector column"
            );
            return Ok(masks);
        };
        let dv = column.struct_()?;
        let validity = dv.rechunk_validity();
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
        let counts = self.files.column("num_records")?.i64()?;

        let mut mask_bytes = 0;
        let mut inline = Vec::new();
        let mut stored = PlHashMap::<String, Vec<(MaskSpec, usize)>>::default();
        for (output_index, &row) in file_rows.iter().enumerate() {
            if validity.as_ref().is_some_and(|valid| !valid.get_bit(row)) {
                continue;
            }
            let (Some(kind), Some(location), Some(size), Some(cardinality)) = (
                kind.get(row),
                location.get(row),
                size.get(row),
                cardinality.get(row),
            ) else {
                polars_bail!(ComputeError: "Delta deletion vector: missing descriptor field for file row {}", row);
            };
            let count = counts.get(row).ok_or_else(|| {
                polars_err!(ComputeError: "Delta deletion vector: missing physical num_records for file row {}", row)
            })?;
            polars_ensure!(
                (0..=MAX_MASK_ROWS as i64).contains(&count),
                ComputeError: "Delta deletion vector: physical num_records {} is outside 0..={}", count, MAX_MASK_ROWS
            );
            let empty = kind == "i" && size == 0 && location.is_empty() && cardinality == 0;
            polars_ensure!(
                (empty || size >= 12) && (0..=count).contains(&cardinality),
                ComputeError: "Delta deletion vector: invalid descriptor size or cardinality for file row {}", row
            );
            let spec = MaskSpec {
                output_index,
                rows: count as usize,
                cardinality: cardinality as u64,
                size: size as usize,
            };
            mask_bytes += spec.rows.div_ceil(8);
            polars_ensure!(
                mask_bytes <= MAX_BATCH_MASK_BYTES,
                ComputeError: "Delta deletion vector: batch exceeds the {}-byte mask limit; split the request", MAX_BATCH_MASK_BYTES
            );

            let offset = offset.get(row);
            if kind == "i" {
                polars_ensure!(offset.is_none(), ComputeError: "Delta deletion vector: inline descriptor has an offset");
                inline.push((spec, location));
            } else {
                let offset = offset.filter(|&offset| offset >= 1).ok_or_else(|| {
                    polars_err!(ComputeError: "Delta deletion vector: stored offset must be after the version byte")
                })?;
                let url = stored_url(kind, location, self.storage.0.table_url())?;
                stored.entry(url).or_default().push((spec, offset as usize));
            }
        }

        for (spec, encoded) in inline {
            masks[spec.output_index] = Some(inline_mask(&spec, encoded)?);
        }
        // One checked read per object. Drop its bytes before opening the next one.
        for (url, group) in stored {
            let bytes = self.storage.0.get_checked(&url).await?;
            polars_ensure!(
                bytes.first() == Some(&1),
                ComputeError: "Delta deletion vector: missing or invalid file version"
            );
            for (spec, offset) in group {
                masks[spec.output_index] = Some(stored_mask(&spec, &bytes, offset)?);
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
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use polars_core::df;
    use polars_core::prelude::{IntoColumn, IntoSeries, Schema, StructChunked};
    use polars_io::cloud::credential_provider::{
        AwsCredential, ObjectStoreCredential, PlCredentialProvider,
    };
    use polars_io::cloud::{AmazonS3ConfigKey, CloudOptions};
    use polars_io_ext_ffi::common::FfiStr;
    use polars_io_ext_ffi::delta_v1::OutputHeader;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;

    use super::*;
    use crate::delta::{DeltaStorage, HostCtx};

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

    #[test]
    fn reads_packed_vectors_once_with_refreshed_planning_credentials() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let check = async {
            let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
            let endpoint = format!("http://{}", listener.local_addr().unwrap());
            let requests = async move {
                let packed = [[1].as_slice(), &FRAME, &SECOND_FRAME].concat();
                for (path, key, body) in [
                    ("log", "initial", b"log".as_slice()),
                    ("packed", "renewed", packed.as_slice()),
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
                    let header = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nETag: \"test\"\r\nLast-Modified: Mon, 01 Jan 2024 00:00:00 GMT\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    connection.write_all(header.as_bytes()).await.unwrap();
                    connection.write_all(body).await.unwrap();
                }
                // Any additional request must fail instead of getting another response.
            };

            let provider_calls = Arc::new(AtomicUsize::new(0));
            let provider = PlCredentialProvider::from_func({
                let provider_calls = provider_calls.clone();
                move || {
                    let initial = provider_calls.fetch_add(1, Ordering::Relaxed) == 0;
                    Box::pin(async move {
                        let (key, expiry) = if initial {
                            ("initial", 0)
                        } else {
                            ("renewed", u64::MAX)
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
            let client = async {
                let root = "s3://dv-test-bucket/table/";
                let storage = Arc::new(DeltaStorage::new(root, Some(options)).unwrap());
                let ctx = HostCtx::new(storage.clone());
                let host = ctx.host();
                let handle = unsafe { (host.get_storage)(host.ctx, FfiStr::new(root)) }
                    .await
                    .into_result()
                    .unwrap();
                let log = unsafe {
                    (host.storage_get)(handle, FfiStr::new("s3://dv-test-bucket/table/log"))
                }
                .await
                .into_result()
                .unwrap();
                assert_eq!(log.as_slice(), b"log");
                unsafe { (host.storage_release)(handle) };

                let descriptors = df!(
                    "storage_type" => ["p", "p"],
                    "path_or_inline_dv" => ["s3://dv-test-bucket/table/packed"; 2],
                    "offset" => [1i32, 45],
                    "size_in_bytes" => [36i32; 2],
                    "cardinality" => [2i64; 2],
                )
                .unwrap();
                let dv =
                    StructChunked::from_columns("deletion_vector".into(), 2, descriptors.columns())
                        .unwrap()
                        .into_series()
                        .into_column();
                let mut files = df!("num_records" => [6i64, 7]).unwrap();
                files.with_column(dv).unwrap();
                let plan = Plan {
                    header: OutputHeader::default(),
                    schema: Schema::default(),
                    files,
                    storage,
                };
                let masks = plan.deletion_vector_masks(&[1, 0]).await.unwrap();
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
            };
            futures::join!(requests, client);
            assert_eq!(provider_calls.load(Ordering::Relaxed), 2);
        };
        runtime.block_on(async {
            tokio::time::timeout(Duration::from_secs(10), check)
                .await
                .unwrap()
        });
    }
}
