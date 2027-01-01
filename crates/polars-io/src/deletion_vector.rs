//! Deletion vectors: portable 64-bit Roaring bitmaps
//! (<https://github.com/RoaringBitmap/RoaringFormatSpec>) and their Iceberg and Delta framing.

use polars_arrow::bitmap::{Bitmap, MutableBitmap};
use polars_error::constants::LENGTH_LIMIT_MSG;
use polars_error::{PolarsResult, polars_bail, polars_ensure, polars_err};

pub const DELETION_VECTOR_MAGIC: [u8; 4] = [0xD1, 0xD3, 0x39, 0x64];

const SERIAL_COOKIE_NO_RUNCONTAINER: u32 = 12346;
const SERIAL_COOKIE: u32 = 12347;
const NO_OFFSET_THRESHOLD: usize = 4;
const MAX_ARRAY_CARDINALITY: usize = 4096;
const BITSET_BYTES: usize = 8192;
/// A 32-bit key and an empty 32-bit bitmap (cookie and container count).
const MIN_BUCKET_BYTES: usize = 12;

#[derive(Clone, Copy)]
enum ContainerKind {
    /// Ascending 16-bit values.
    Array,
    /// 1024 64-bit words.
    Bitset,
    /// `(start, length - 1)` pairs of 16-bit values.
    Run,
}

#[derive(Clone, Copy)]
struct Container<'a> {
    /// The upper 48 bits of the container's positions.
    base: u64,
    kind: ContainerKind,
    /// Little-endian, without the run count of run containers.
    data: &'a [u8],
}

/// The positions of a validated portable 64-bit Roaring bitmap.
pub struct RoaringPositions<'a> {
    /// Ascending, non-empty.
    containers: Vec<Container<'a>>,
    cardinality: u64,
}

/// Decodes a framed deletion vector: big-endian length, magic, bitmap (positions below 2^63) and
/// big-endian CRC-32 of magic and bitmap.
pub fn decode_framed_deletion_vector(bytes: &[u8]) -> PolarsResult<RoaringPositions<'_>> {
    polars_ensure!(
        bytes.len() >= 12,
        ComputeError: "deletion vector: {} bytes", bytes.len()
    );
    let (len, rest) = bytes.split_at(4);
    let (body, crc) = rest.split_at(rest.len() - 4);
    let len = u32::from_be_bytes(len.try_into().unwrap());
    polars_ensure!(
        len as usize == body.len(),
        ComputeError: "deletion vector: length {} in {} bytes", len, bytes.len()
    );
    polars_ensure!(
        body.starts_with(&DELETION_VECTOR_MAGIC),
        ComputeError: "deletion vector: invalid magic"
    );
    polars_ensure!(
        crc32fast::hash(body) == u32::from_be_bytes(crc.try_into().unwrap()),
        ComputeError: "deletion vector: CRC mismatch"
    );

    let positions = decode_portable_roaring64(&body[DELETION_VECTOR_MAGIC.len()..])?;
    polars_ensure!(
        positions.max().is_none_or(|max| max < 1 << 63),
        ComputeError: "deletion vector: negative position"
    );
    Ok(positions)
}

/// Decodes a portable 64-bit Roaring bitmap: an 8-byte bucket count, then per bucket, in
/// ascending order, a 4-byte key (the upper 32 bits) and a 32-bit portable Roaring bitmap.
pub fn decode_portable_roaring64(bytes: &[u8]) -> PolarsResult<RoaringPositions<'_>> {
    let mut rest = bytes;
    let num_buckets = u64::from_le_bytes(*take_array(&mut rest)?);
    polars_ensure!(
        num_buckets <= u64::from(u32::MAX) && num_buckets <= (rest.len() / MIN_BUCKET_BYTES) as u64,
        ComputeError: "roaring bitmap: {} buckets in {} bytes", num_buckets, bytes.len()
    );

    let mut containers = Vec::new();
    let mut cardinality = 0;
    let mut prev_key = None;

    for _ in 0..num_buckets {
        let key = u32::from_le_bytes(*take_array(&mut rest)?);
        polars_ensure!(
            prev_key.is_none_or(|prev| prev < key),
            ComputeError: "roaring bitmap: bucket keys are not ascending"
        );
        prev_key = Some(key);
        cardinality += decode_roaring32(&mut rest, u64::from(key) << 32, &mut containers)?;
    }

    polars_ensure!(
        rest.is_empty(),
        ComputeError: "roaring bitmap: {} trailing bytes", rest.len()
    );

    Ok(RoaringPositions {
        containers,
        cardinality,
    })
}

/// Decodes a 32-bit portable Roaring bitmap from the front of `rest`, returning its cardinality.
fn decode_roaring32<'a>(
    rest: &mut &'a [u8],
    high: u64,
    out: &mut Vec<Container<'a>>,
) -> PolarsResult<u64> {
    let start_len = rest.len();
    let cookie = u32::from_le_bytes(*take_array(rest)?);
    let (size, run_flags) = if cookie & 0xFFFF == SERIAL_COOKIE {
        let size = (cookie >> 16) as usize + 1;
        (size, Some(take(rest, size.div_ceil(8))?))
    } else if cookie == SERIAL_COOKIE_NO_RUNCONTAINER {
        let size = u32::from_le_bytes(*take_array(rest)?) as usize;
        polars_ensure!(
            size <= 1 << 16,
            ComputeError: "roaring bitmap: {} containers", size
        );
        (size, None)
    } else {
        polars_bail!(ComputeError: "roaring bitmap: unknown cookie {}", cookie)
    };

    // Keys and cardinalities minus one.
    let headers = take(rest, 4 * size)?;
    // Container offsets from the start of the bitmap; the containers follow in order.
    let offsets = if run_flags.is_none() || size >= NO_OFFSET_THRESHOLD {
        Some(take(rest, 4 * size)?)
    } else {
        None
    };

    out.reserve(size);
    let mut cardinality = 0;
    let mut prev_key = None;

    for i in 0..size {
        let key = u16_at(headers, 2 * i);
        let card = usize::from(u16_at(headers, 2 * i + 1)) + 1;
        polars_ensure!(
            prev_key.is_none_or(|prev| prev < key),
            ComputeError: "roaring bitmap: container keys are not ascending"
        );
        prev_key = Some(key);

        if let Some(offsets) = offsets {
            let offset = u32::from_le_bytes(offsets[4 * i..4 * i + 4].try_into().unwrap());
            polars_ensure!(
                offset as usize == start_len - rest.len(),
                ComputeError: "roaring bitmap: container offset {} does not match its position {}",
                offset, start_len - rest.len()
            );
        }

        let is_run = run_flags.is_some_and(|flags| flags[i / 8] & (1 << (i % 8)) != 0);
        let (kind, data) = if is_run {
            let num_runs = usize::from(u16::from_le_bytes(*take_array(rest)?));
            let data = take(rest, 4 * num_runs)?;
            let mut run_card = 0;
            let mut prev_end = None;
            for r in 0..num_runs {
                let start = u32::from(u16_at(data, 2 * r));
                let end = start + u32::from(u16_at(data, 2 * r + 1));
                polars_ensure!(
                    end <= u32::from(u16::MAX) && prev_end.is_none_or(|prev| prev < start),
                    ComputeError: "roaring bitmap: invalid run container"
                );
                prev_end = Some(end);
                run_card += (end - start + 1) as usize;
            }
            polars_ensure!(
                run_card == card,
                ComputeError: "roaring bitmap: run container of {} values, header says {}",
                run_card, card
            );
            (ContainerKind::Run, data)
        } else if card <= MAX_ARRAY_CARDINALITY {
            let data = take(rest, 2 * card)?;
            polars_ensure!(
                (1..card).all(|j| u16_at(data, j - 1) < u16_at(data, j)),
                ComputeError: "roaring bitmap: array container values are not ascending"
            );
            (ContainerKind::Array, data)
        } else {
            let data = take(rest, BITSET_BYTES)?;
            let ones: u32 = words(data).map(u64::count_ones).sum();
            polars_ensure!(
                ones as usize == card,
                ComputeError: "roaring bitmap: bitset container of {} values, header says {}",
                ones, card
            );
            (ContainerKind::Bitset, data)
        };

        cardinality += card as u64;
        out.push(Container {
            base: high | (u64::from(key) << 16),
            kind,
            data,
        });
    }

    Ok(cardinality)
}

impl RoaringPositions<'_> {
    pub fn cardinality(&self) -> u64 {
        self.cardinality
    }

    pub fn max(&self) -> Option<u64> {
        let c = self.containers.last()?;
        let low = match c.kind {
            ContainerKind::Array => u64::from(u16_at(c.data, c.data.len() / 2 - 1)),
            ContainerKind::Run => {
                let last = c.data.len() / 2 - 2;
                u64::from(u16_at(c.data, last)) + u64::from(u16_at(c.data, last + 1))
            },
            ContainerKind::Bitset => {
                let (i, word) = words(c.data)
                    .enumerate()
                    .rfind(|(_, w)| *w != 0)
                    .expect("bitset containers are not empty");
                64 * i as u64 + u64::from(63 - word.leading_zeros())
            },
        };
        Some(c.base | low)
    }

    /// Calls `f(start, len)` for each maximal run of consecutive positions, in ascending order.
    pub fn for_each_run(&self, mut f: impl FnMut(u64, u64)) {
        let mut pending: Option<(u64, u64)> = None;
        let mut push = |start: u64, len: u64| match &mut pending {
            Some((s, l)) if *s + *l == start => *l += len,
            Some((s, l)) => {
                f(*s, *l);
                (*s, *l) = (start, len);
            },
            None => pending = Some((start, len)),
        };

        for c in &self.containers {
            match c.kind {
                ContainerKind::Array => {
                    for v in c.data.chunks_exact(2) {
                        push(c.base | u64::from(u16::from_le_bytes([v[0], v[1]])), 1);
                    }
                },
                ContainerKind::Run => {
                    for run in c.data.chunks_exact(4) {
                        let start = u16::from_le_bytes([run[0], run[1]]);
                        let len_minus_one = u16::from_le_bytes([run[2], run[3]]);
                        push(c.base | u64::from(start), u64::from(len_minus_one) + 1);
                    }
                },
                ContainerKind::Bitset => {
                    for (i, mut word) in words(c.data).enumerate() {
                        while word != 0 {
                            let start = word.trailing_zeros();
                            let len = (word >> start).trailing_ones();
                            push(c.base + 64 * i as u64 + u64::from(start), u64::from(len));
                            let end = start + len;
                            word = if end >= 64 {
                                0
                            } else {
                                word & (u64::MAX << end)
                            };
                        }
                    }
                },
            }
        }

        if let Some((s, l)) = pending {
            f(s, l);
        }
    }

    /// A mask of `max + 1` bits, unset at the positions.
    pub fn to_keep_mask(&self) -> PolarsResult<Bitmap> {
        let len = match self.max() {
            None => 0,
            Some(max) => usize::try_from(max)
                .ok()
                .and_then(|max| max.checked_add(1))
                .ok_or_else(|| polars_err!(ComputeError: LENGTH_LIMIT_MSG))?,
        };

        self.to_keep_mask_with_len(len)
    }

    /// A mask of exactly `len` bits, unset at the positions.
    pub fn to_keep_mask_with_len(&self, len: usize) -> PolarsResult<Bitmap> {
        polars_ensure!(
            self.max().is_none_or(|max| max < len as u64),
            ComputeError: "deletion vector: position outside a file with {} physical rows", len
        );

        // `MutableBitmap` rounds lengths up to bytes.
        polars_ensure!(len.checked_add(7).is_some(), ComputeError: LENGTH_LIMIT_MSG);
        let mut buffer = Vec::new();
        buffer.try_reserve_exact(len.div_ceil(8)).map_err(|_| {
            polars_err!(ComputeError: "deletion vector: cannot allocate a mask of {} rows", len)
        })?;
        let mut mask = MutableBitmap::from_vec(buffer, 0);
        self.for_each_run(|start, n| {
            mask.extend_constant(start as usize - mask.len(), true);
            mask.extend_constant(n as usize, false);
        });
        mask.extend_constant(len - mask.len(), true);

        Ok(mask.freeze())
    }
}

fn take<'a>(rest: &mut &'a [u8], n: usize) -> PolarsResult<&'a [u8]> {
    let Some((head, tail)) = rest.split_at_checked(n) else {
        polars_bail!(
            ComputeError: "roaring bitmap: truncated, {} bytes needed, {} left", n, rest.len()
        )
    };
    *rest = tail;
    Ok(head)
}

fn take_array<'a, const N: usize>(rest: &mut &'a [u8]) -> PolarsResult<&'a [u8; N]> {
    Ok(take(rest, N)?.try_into().unwrap())
}

fn u16_at(bytes: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]])
}

fn words(bytes: &[u8]) -> impl DoubleEndedIterator<Item = u64> + ExactSizeIterator + '_ {
    bytes
        .chunks_exact(8)
        .map(|w| u64::from_le_bytes(w.try_into().unwrap()))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Positions 10..30, 70000, 70002, 70005 (key 0: a run and an array container) and
    /// 2^32 + {3, 7, 9} (key 1, without the run cookie), written by pyroaring's `BitMap64`.
    pub(crate) const FRAMED: [u8; 75] = [
        0x00, 0x00, 0x00, 0x43, 0xd1, 0xd3, 0x39, 0x64, 0x02, 0x00, 0x00, 0x00, //
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3b, 0x30, 0x01, 0x00, //
        0x01, 0x00, 0x00, 0x13, 0x00, 0x01, 0x00, 0x02, 0x00, 0x01, 0x00, 0x0a, //
        0x00, 0x13, 0x00, 0x70, 0x11, 0x72, 0x11, 0x75, 0x11, 0x01, 0x00, 0x00, //
        0x00, 0x3a, 0x30, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, //
        0x00, 0x10, 0x00, 0x00, 0x00, 0x03, 0x00, 0x07, 0x00, 0x09, 0x00, 0x34, //
        0x56, 0x47, 0x83,
    ];

    fn positions(p: &RoaringPositions<'_>) -> Vec<u64> {
        let mut out = vec![];
        p.for_each_run(|start, len| out.extend(start..start + len));
        out
    }

    fn frame(vector: &[u8]) -> Vec<u8> {
        let body = [DELETION_VECTOR_MAGIC.as_slice(), vector].concat();
        let len = (body.len() as u32).to_be_bytes();
        let crc = crc32fast::hash(&body).to_be_bytes();
        [&len, body.as_slice(), &crc].concat()
    }

    #[test]
    fn framed_deletion_vector() {
        assert_eq!(frame(&FRAMED[8..71]), FRAMED);
        let p = decode_framed_deletion_vector(&FRAMED).unwrap();
        let expected: Vec<u64> = (10..30)
            .chain([70000, 70002, 70005])
            .chain([3, 7, 9].map(|x| (1 << 32) + x))
            .collect();
        assert_eq!(positions(&p), expected);
        assert_eq!((p.cardinality(), p.max()), (26, Some((1 << 32) + 9)));

        // The first bucket only.
        let mut vector = FRAMED[8..45].to_vec();
        vector[0] = 1;
        let mask = decode_framed_deletion_vector(&frame(&vector))
            .unwrap()
            .to_keep_mask()
            .unwrap();
        assert_eq!((mask.len(), mask.unset_bits()), (70006, 23));
        assert!(mask.get_bit(9) && !mask.get_bit(10) && !mask.get_bit(29) && mask.get_bit(30));
        assert!(mask.get_bit(70004) && !mask.get_bit(70005));
    }

    #[test]
    fn framed_deletion_vector_malformed() {
        let with = |i: usize, b: u8| {
            let mut v = FRAMED.to_vec();
            v[i] = b;
            v
        };
        let vector_with = |i: usize, b: u8| {
            let mut v = FRAMED[8..71].to_vec();
            v[i - 8] = b;
            frame(&v)
        };
        for (blob, msg) in [
            (with(4, 0), "magic"),
            (with(74, 0), "CRC"),
            (with(3, 0x42), "length"),
            (FRAMED[..40].to_vec(), "length"),
            (frame(&FRAMED[8..70]), "truncated"),
            (frame(&FRAMED[8..]), "trailing"),
            // Second bucket key 1 -> 0.
            (vector_with(45, 0), "ascending"),
            (vector_with(8, 200), "buckets"),
            (vector_with(20, 0), "cookie"),
            // Array value 70002 -> 69999.
            (vector_with(41, 0x6f), "ascending"),
            // Run of 19 + 1 values.
            (vector_with(37, 0x12), "run container"),
            // Second bucket's container offset 16 -> 17.
            (vector_with(61, 17), "offset"),
            // Bucket key 2^31: positions from 2^63.
            (vector_with(48, 0x80), "negative"),
        ] {
            let err = decode_framed_deletion_vector(&blob).err().unwrap();
            assert!(err.to_string().contains(msg), "{msg}: {err}");
        }
    }

    #[test]
    fn run_cookie_with_offsets() {
        // 0..100 (run), 65537, 65541, 131082..131092 (run), 196615: four containers of key 0,
        // so the run cookie has an offset header. Written by pyroaring's `BitMap64`.
        let mut vector = vec![
            0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, //
            0x3b, 0x30, 0x03, 0x00, 0x05, 0x00, 0x00, 0x63, 0x00, 0x01, 0x00, 0x01, //
            0x00, 0x02, 0x00, 0x09, 0x00, 0x03, 0x00, 0x00, 0x00, 0x25, 0x00, 0x00, //
            0x00, 0x2b, 0x00, 0x00, 0x00, 0x2f, 0x00, 0x00, 0x00, 0x35, 0x00, 0x00, //
            0x00, 0x01, 0x00, 0x00, 0x00, 0x63, 0x00, 0x01, 0x00, 0x05, 0x00, 0x01, //
            0x00, 0x0a, 0x00, 0x09, 0x00, 0x07, 0x00,
        ];
        let p = decode_portable_roaring64(&vector).unwrap();
        let expected: Vec<u64> = (0..100)
            .chain([65537, 65541])
            .chain(131082..131092)
            .chain([196615])
            .collect();
        assert_eq!(positions(&p), expected);

        // The third container's offset.
        vector[41] = 0x30;
        let err = decode_portable_roaring64(&vector).err().unwrap();
        assert!(err.to_string().contains("offset"), "{err}");
    }

    #[test]
    fn bitset_container() {
        // Key 7: one 32-bit bitmap without the run cookie, holding a bitset container of the
        // 4097 positions 2, 4, .., 8192 and 65535.
        let mut words = [0u64; 1024];
        for p in (2..=8192).step_by(2) {
            words[p / 64] |= 1 << (p % 64);
        }
        words[1023] |= 1 << 63;
        let mut bytes = [1u64.to_le_bytes(), [7, 0, 0, 0, 0x3a, 0x30, 0, 0]].concat();
        bytes.extend([1, 0, 0, 0]);
        // Key 0, cardinality 4097 - 1, offset 16.
        bytes.extend([0, 0, 0x00, 0x10, 16, 0, 0, 0]);
        bytes.extend(words.iter().flat_map(|w| w.to_le_bytes()));

        let p = decode_portable_roaring64(&bytes).unwrap();
        let base = 7 << 32;
        assert_eq!(p.cardinality(), 4097);
        assert_eq!(p.max(), Some(base + 65535));
        let mut runs = vec![];
        p.for_each_run(|start, len| runs.push((start - base, len)));
        assert_eq!(runs.len(), 4097);
        assert_eq!(runs[..2], [(2, 1), (4, 1)]);
        assert_eq!(runs[4095..], [(8192, 1), (65535, 1)]);

        // A wrong cardinality.
        bytes[22] = 0x11;
        assert!(decode_portable_roaring64(&bytes).is_err());
    }
}
