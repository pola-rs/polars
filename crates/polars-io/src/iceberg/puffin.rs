//! Puffin files (<https://iceberg.apache.org/puffin-spec/>) and their `deletion-vector-v1` blobs.

use std::ops::Range;

use polars_error::{PolarsContext, PolarsResult, polars_bail, polars_ensure, polars_err};
use polars_utils::aliases::{InitHashMaps, PlHashMap, PlHashSet};
use serde::Deserialize;

use crate::deletion_vector::{RoaringPositions, decode_framed_deletion_vector};

const MAGIC: &[u8; 4] = b"PFA1";
pub const DELETION_VECTOR_V1: &str = "deletion-vector-v1";
/// Flags byte 0, bit 0: the footer payload is compressed.
const FOOTER_COMPRESSED: u8 = 1;
/// Footer: magic, payload, payload size (4), flags (4), magic.
const FOOTER_FIXED_BYTES: usize = 16;

#[derive(Debug, Deserialize)]
pub struct FileMetadata {
    pub blobs: Vec<BlobMetadata>,
    #[serde(default)]
    pub properties: PlHashMap<String, String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub struct BlobMetadata {
    pub r#type: String,
    pub fields: Vec<i32>,
    pub snapshot_id: i64,
    pub sequence_number: i64,
    pub offset: u64,
    pub length: u64,
    #[serde(default)]
    pub compression_codec: Option<String>,
    #[serde(default)]
    pub properties: PlHashMap<String, String>,
}

pub struct Footer {
    pub metadata: FileMetadata,
    /// The bytes between the leading magic and the footer.
    pub blob_region: Range<usize>,
}

/// Parses the footer of a whole Puffin file.
pub fn read_footer(file: &[u8]) -> PolarsResult<Footer> {
    polars_ensure!(
        file.len() >= MAGIC.len() + FOOTER_FIXED_BYTES && file.starts_with(MAGIC),
        ComputeError: "puffin: not a Puffin file"
    );
    let tail = &file[file.len() - 12..];
    polars_ensure!(&tail[8..] == MAGIC, ComputeError: "puffin: no trailing magic");

    let payload_size = i32::from_le_bytes(tail[..4].try_into().unwrap());
    let footer_start = usize::try_from(payload_size)
        .ok()
        .and_then(|n| file.len().checked_sub(n + FOOTER_FIXED_BYTES))
        .filter(|start| *start >= MAGIC.len())
        .ok_or_else(|| polars_err!(ComputeError: "puffin: invalid footer size {}", payload_size))?;
    polars_ensure!(
        file[footer_start..].starts_with(MAGIC),
        ComputeError: "puffin: no footer magic"
    );
    let payload = &file[footer_start + MAGIC.len()..file.len() - 12];

    let flags = &tail[4..8];
    polars_ensure!(
        flags[0] & !FOOTER_COMPRESSED == 0 && flags[1..] == [0; 3],
        ComputeError: "puffin: unsupported footer flags {:?}", flags
    );

    polars_ensure!(
        flags[0] & FOOTER_COMPRESSED == 0,
        ComputeError: "compressed Puffin footers are not supported"
    );

    let metadata = serde_json::from_slice(payload)
        .map_err(|e| polars_err!(ComputeError: "puffin: invalid footer: {}", e))?;

    Ok(Footer {
        metadata,
        blob_region: MAGIC.len()..footer_start,
    })
}

/// A `deletion-vector-v1` blob, not decoded.
#[derive(Debug, Clone)]
pub struct DeletionVectorBlob {
    pub offset: u64,
    pub referenced_data_file: String,
    range: Range<usize>,
    compression_codec: Option<String>,
    cardinality: Option<String>,
}

/// The `deletion-vector-v1` blobs of a whole Puffin file.
pub fn deletion_vector_blobs(file: &[u8]) -> PolarsResult<Vec<DeletionVectorBlob>> {
    let Footer {
        metadata,
        blob_region,
    } = read_footer(file)?;
    let mut offsets = PlHashSet::with_capacity(metadata.blobs.len());

    let blobs = metadata
        .blobs
        .into_iter()
        .filter(|blob| blob.r#type == DELETION_VECTOR_V1)
        .map(|mut blob| {
            let range = usize::try_from(blob.offset)
                .ok()
                .zip(usize::try_from(blob.length).ok())
                .and_then(|(offset, len)| Some(offset..offset.checked_add(len)?))
                .filter(|r| blob_region.start <= r.start && r.end <= blob_region.end)
                .ok_or_else(|| {
                    polars_err!(
                        ComputeError:
                        "puffin: deletion vector at offset {} of length {} is outside the blobs \
                        ({}..{})",
                        blob.offset, blob.length, blob_region.start, blob_region.end
                    )
                })?;
            polars_ensure!(
                offsets.insert(blob.offset),
                ComputeError: "puffin: several deletion vectors at offset {}", blob.offset
            );
            let Some(referenced_data_file) = blob.properties.remove("referenced-data-file") else {
                polars_bail!(
                    ComputeError:
                    "puffin: deletion vector at offset {} has no referenced-data-file",
                    blob.offset
                )
            };

            Ok(DeletionVectorBlob {
                offset: blob.offset,
                referenced_data_file,
                range,
                compression_codec: blob.compression_codec,
                cardinality: blob.properties.remove("cardinality"),
            })
        })
        .collect::<PolarsResult<Vec<_>>>()?;

    let mut ranges: Vec<&Range<usize>> = blobs.iter().map(|b| &b.range).collect();
    ranges.sort_unstable_by_key(|r| r.start);
    for pair in ranges.windows(2) {
        polars_ensure!(
            pair[0].end <= pair[1].start,
            ComputeError: "puffin: deletion vectors at {:?} and {:?} overlap", pair[0], pair[1]
        );
    }

    Ok(blobs)
}

impl DeletionVectorBlob {
    /// The blob's bytes in its file.
    pub fn bytes<'a>(&self, file: &'a [u8]) -> PolarsResult<&'a [u8]> {
        file.get(self.range.clone()).ok_or_else(|| {
            polars_err!(
                ComputeError: "puffin: deletion vector at offset {} outside the file", self.offset
            )
        })
    }

    /// Decodes the blob's bytes, checking its `cardinality` property when present.
    pub fn decode<'a>(&self, bytes: &'a [u8]) -> PolarsResult<RoaringPositions<'a>> {
        self.decode_impl(bytes)
            .with_context(|| format!("invalid deletion vector at offset {}", self.offset))
    }

    fn decode_impl<'a>(&self, bytes: &'a [u8]) -> PolarsResult<RoaringPositions<'a>> {
        if let Some(codec) = &self.compression_codec {
            polars_bail!(ComputeError: "puffin: deletion vector is compressed ({})", codec)
        }
        let positions = decode_framed_deletion_vector(bytes)?;

        if let Some(cardinality) = &self.cardinality {
            let cardinality = cardinality.parse::<u64>().map_err(|_| {
                polars_err!(
                    ComputeError: "puffin: deletion vector has cardinality {:?}", cardinality
                )
            })?;
            polars_ensure!(
                positions.cardinality() == cardinality,
                ComputeError: "deletion vector: {} positions, cardinality property says {}",
                positions.cardinality(), cardinality
            );
        }

        Ok(positions)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deletion_vector::tests::FRAMED;

    /// A Puffin file of `blobs` (each a framed vector) and a footer.
    fn puffin(blobs: &[&[u8]], footer: &[u8], compressed: bool) -> Vec<u8> {
        let mut file = [MAGIC.as_slice(), &blobs.concat(), MAGIC, footer].concat();
        file.extend((footer.len() as i32).to_le_bytes());
        file.extend([compressed as u8, 0, 0, 0]);
        file.extend(MAGIC);
        file
    }

    fn blob_json(offset: usize, length: usize, cardinality: &str) -> String {
        format!(
            r#"{{"type": "deletion-vector-v1", "fields": [2147483645], "snapshot-id": -1,
            "sequence-number": -1, "offset": {offset}, "length": {length},
            "properties": {{"referenced-data-file": "s3://b/d.parquet"{cardinality}}}}}"#
        )
    }

    fn footer(blobs: &[String]) -> Vec<u8> {
        format!(r#"{{"blobs": [{}]}}"#, blobs.join(",")).into_bytes()
    }

    #[test]
    fn deletion_vector_blobs_in_puffin() {
        // A corrupt vector at offset 4 and a valid one at offset 79.
        let mut corrupt = FRAMED;
        corrupt[74] ^= 1;
        let json = footer(&[
            blob_json(4, 75, r#", "cardinality": "26""#),
            blob_json(79, 75, r#", "cardinality": "26""#),
        ]);
        let file = puffin(&[&corrupt, &FRAMED], &json, false);
        let blobs = deletion_vector_blobs(&file).unwrap();
        assert_eq!(blobs.len(), 2);
        assert_eq!(blobs[1].referenced_data_file, "s3://b/d.parquet");
        let decode = |i: usize| blobs[i].decode(blobs[i].bytes(&file).unwrap());
        assert_eq!(decode(1).unwrap().cardinality(), 26);
        let err = decode(0).err().unwrap();
        assert!(err.innermost_layer().to_string().contains("CRC"), "{err:#}");

        let err = read_footer(&puffin(&[&FRAMED], &json, true)).err().unwrap();
        assert!(
            err.to_string().contains("compressed Puffin footers"),
            "{err}"
        );

        let decode = |blob: String| {
            let file = puffin(&[&FRAMED], &footer(&[blob]), false);
            deletion_vector_blobs(&file).and_then(|b| b[0].decode(b[0].bytes(&file)?).map(|_| ()))
        };
        assert!(decode(blob_json(4, 75, "")).is_ok());
        for (blob, msg) in [
            (blob_json(4, 75, r#", "cardinality": "25""#), "cardinality"),
            // Into the footer.
            (blob_json(5, 75, ""), "outside the blobs"),
            (
                blob_json(4, 75, "")
                    .replace(r#""length""#, r#""compression-codec": "zstd", "length""#),
                "compressed",
            ),
            (
                format!("{}, {}", blob_json(4, 75, ""), blob_json(4, 75, "")),
                "several",
            ),
            (
                format!("{}, {}", blob_json(4, 75, ""), blob_json(78, 1, "")),
                "overlap",
            ),
        ] {
            let err = decode(blob).err().unwrap();
            assert!(format!("{err:#}").contains(msg), "{msg}: {err:#}");
        }
    }
}
