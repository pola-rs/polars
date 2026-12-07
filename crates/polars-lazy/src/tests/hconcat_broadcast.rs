use super::*;

/// `values` as a union of frames of `chunk` rows, so the streaming engine sees several morsels.
fn chunked(name: &str, values: &[i32], chunk: usize) -> LazyFrame {
    let frames: Vec<LazyFrame> = values
        .chunks(chunk)
        .map(|v| df![name => v].unwrap().lazy())
        .collect();
    concat(
        frames,
        UnionArgs {
            rechunk: false,
            ..Default::default()
        },
    )
    .unwrap()
}

fn hconcat(inputs: Vec<LazyFrame>, strict: bool, broadcast_unit_length: bool) -> LazyFrame {
    concat_lf_horizontal(
        inputs,
        HConcatOptions {
            strict,
            broadcast_unit_length,
            ..Default::default()
        },
    )
    .unwrap()
}

/// A non-strict concatenation that broadcasts unit-length inputs also null-extends the shorter
/// non-unit ones, as it does in memory, regardless of where the morsels of each input end.
#[test]
fn test_broadcast_hconcat_null_extends_shorter_inputs() -> PolarsResult<()> {
    let long: Vec<i32> = (0..10).collect();
    let short: Vec<i32> = (100..104).collect();
    for chunk in [1, 3, 4, 10] {
        let inputs = || {
            vec![
                chunked("unit", &[7], 1),
                chunked("long", &long, chunk),
                chunked("short", &short, chunk),
                // A zero-column input has no value to contribute, only a height.
                chunked("empty", &[1, 2], chunk).select([] as [Expr; 0]),
            ]
        };
        let expected = hconcat(inputs(), false, true).collect()?;
        assert_eq!(expected.shape(), (10, 3));
        assert_eq!(
            expected.column("unit")?.i32()?.iter().collect::<Vec<_>>(),
            vec![Some(7); 10]
        );
        assert_eq!(expected.column("short")?.null_count(), 6);

        let streamed = hconcat(inputs(), false, true)
            .with_streaming(true)
            .collect()?;
        assert!(streamed.equals_missing(&expected), "chunk size {chunk}");

        // Unit-length input last, and the short one first.
        let reordered = vec![
            chunked("short", &short, chunk),
            chunked("long", &long, chunk),
            chunked("unit", &[7], 1),
        ];
        let expected = hconcat(reordered.clone(), false, true).collect()?;
        let streamed = hconcat(reordered, false, true)
            .with_streaming(true)
            .collect()?;
        assert_eq!(expected.shape(), (10, 3));
        assert!(streamed.equals_missing(&expected), "chunk size {chunk}");
    }
    Ok(())
}

/// A strict concatenation keeps raising on unequal heights, even when asked to broadcast.
#[test]
fn test_broadcast_hconcat_strict_still_raises() {
    let long: Vec<i32> = (0..10).collect();
    let short: Vec<i32> = (100..104).collect();
    let lf = hconcat(
        vec![chunked("long", &long, 3), chunked("short", &short, 3)],
        true,
        true,
    );
    assert!(lf.with_streaming(true).collect().is_err());
}
