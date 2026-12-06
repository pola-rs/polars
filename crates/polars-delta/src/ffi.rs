//! `delta_dv.v1` deletion-vector decoders over the C ABI, served from [`crate::codec`].
use polars_io_ext_ffi::common::{FfiBuf, FfiError, FfiErrorKind, FfiResult, FfiSlice};
use polars_io_ext_ffi::delta_v1::{KeepMask, Plugin};

use crate::codec::{self, DecodeError};

fn mask(result: Result<codec::KeepMask, DecodeError>) -> Result<KeepMask, FfiError> {
    let m = result.map_err(|e| FfiError::new(FfiErrorKind::OTHER, e.to_string()))?;
    Ok(KeepMask {
        len: m.len as u64,
        // Ownership moves across without a copy; the host drops it through the release callback.
        bytes: FfiBuf::from_vec(m.bytes),
    })
}

/// The contract's entry point.
pub static PLUGIN: Plugin = Plugin {
    decode_inline,
    decode_frame,
};

fn to_usize(v: u64) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}

pub(crate) unsafe extern "C" fn decode_inline(
    data: FfiSlice<'_, u8>,
    size: u32,
    cardinality: u64,
    max_rows: u64,
    max_bytes: u64,
) -> FfiResult<KeepMask> {
    crate::catch_panic("deletion vector decoding", || {
        mask(codec::decode_inline(
            data.as_slice(),
            size,
            cardinality,
            to_usize(max_rows),
            to_usize(max_bytes),
        ))
    })
    .into()
}

pub(crate) unsafe extern "C" fn decode_frame(
    frame: FfiSlice<'_, u8>,
    expected_size: u32,
    cardinality: u64,
    max_rows: u64,
    max_bytes: u64,
) -> FfiResult<KeepMask> {
    crate::catch_panic("deletion vector decoding", || {
        mask(codec::decode_framed(
            frame.as_slice(),
            Some(expected_size),
            Some(cardinality),
            to_usize(max_rows),
            to_usize(max_bytes),
        ))
    })
    .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAX_BYTES: u64 = 512 * 1024 * 1024;

    fn bitmap() -> Vec<u8> {
        // Rows 3 and 5 of a single array container.
        let mut b = 1681511377u32.to_le_bytes().to_vec();
        b.extend_from_slice(&1u64.to_le_bytes());
        b.extend_from_slice(&0u32.to_le_bytes());
        b.extend_from_slice(&12346u32.to_le_bytes());
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&0u16.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&16u32.to_le_bytes());
        b.extend_from_slice(&3u16.to_le_bytes());
        b.extend_from_slice(&5u16.to_le_bytes());
        b
    }

    fn frame(body: &[u8]) -> Vec<u8> {
        let mut f = (body.len() as u32).to_be_bytes().to_vec();
        f.extend_from_slice(body);
        f.extend_from_slice(&crc32fast::hash(body).to_be_bytes());
        f
    }

    #[test]
    fn decode_over_the_abi() {
        let body = bitmap();
        let f = frame(&body);
        let size = body.len() as u32;
        for mask in [
            unsafe { decode_inline(FfiSlice::new(&body), size, 2, 100, MAX_BYTES) },
            unsafe { decode_frame(FfiSlice::new(&f), size, 2, 100, MAX_BYTES) },
        ] {
            let mask = mask.into_result().unwrap();
            assert_eq!(mask.len, 6);
            assert_eq!(mask.bytes.as_slice(), [0b1101_0111]);
        }
        let mut bad = f.clone();
        bad[6] ^= 1;
        let Err(err) =
            unsafe { decode_frame(FfiSlice::new(&bad), size, 2, 100, MAX_BYTES) }.into_result()
        else {
            panic!("CRC mismatch must fail")
        };
        assert!(err.message().contains("CRC"));
        // Wrong size prefix, short frame and max_rows.
        assert!(
            unsafe { decode_frame(FfiSlice::new(&f), size + 1, 2, 100, MAX_BYTES) }
                .into_result()
                .is_err()
        );
        assert!(
            unsafe { decode_frame(FfiSlice::new(&f[..f.len() - 1]), size, 2, 100, MAX_BYTES) }
                .into_result()
                .is_err()
        );
        assert!(
            unsafe { decode_frame(FfiSlice::new(&f), size, 2, 5, MAX_BYTES) }
                .into_result()
                .is_err()
        );
        // The byte limit crosses the ABI.
        assert!(
            unsafe { decode_frame(FfiSlice::new(&f), size, 2, 100, u64::from(size) - 1) }
                .into_result()
                .is_err()
        );
    }
}
