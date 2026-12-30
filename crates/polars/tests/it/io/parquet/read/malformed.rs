//! Malformed page data gives an error rather than a panic.

use polars_parquet::parquet::encoding::{bitpacked, byte_stream_split, delta_byte_array};
use polars_parquet::parquet::error::ParquetResult;

fn assert_err_contains<T>(result: ParquetResult<T>, msg: &str) {
    match result {
        Ok(_) => panic!("expected an error containing {msg:?}"),
        Err(e) => assert!(e.to_string().contains(msg), "{e}"),
    }
}

#[test]
fn delta_header_rejects_invalid_block_layout() {
    // The prefix lengths' DELTA_BINARY_PACKED header:
    // <block size> <miniblocks per block> <total count> <first value>
    let headers: [(&[u8], &str); 5] = [
        (&[0x0a], "block size"),                           // block size 10
        (&[0x00, 0x04, 0x02, 0x00], "block size"),         // block size 0
        (&[0x80, 0x01, 0x00, 0x02, 0x00], "0 miniblocks"), // no miniblocks
        (&[0x80, 0x01, 0x03, 0x02, 0x00], "3 miniblocks"), // 128 values over 3 miniblocks
        (&[0x80, 0x01, 0x08, 0x02, 0x00], "8 miniblocks"), // 16 values per miniblock
    ];
    for (header, msg) in headers {
        assert_err_contains(delta_byte_array::Decoder::try_new(header), msg);
    }
}

#[test]
fn bitpacked_rejects_more_bits_than_the_type() {
    assert_err_contains(
        bitpacked::Decoder::<u32>::try_new(&[0; 7], 49, 1),
        "at most 32 bits, not 49",
    );
    assert_err_contains(
        bitpacked::Decoder::<u64>::try_new(&[0; 9], 65, 1),
        "at most 64 bits, not 65",
    );
    assert_err_contains(
        bitpacked::Decoder::<u32>::try_new_allow_zero(&[0; 5], 33, 1),
        "at most 32 bits, not 33",
    );
    assert!(bitpacked::Decoder::<u32>::try_new(&[0; 4], 32, 1).is_ok());
}

#[test]
fn byte_stream_split_rejects_zero_element_size() {
    assert_err_contains(
        byte_stream_split::Decoder::try_new(&[], 0),
        "positive element size",
    );
}
