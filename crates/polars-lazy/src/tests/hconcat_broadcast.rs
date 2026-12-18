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

fn collect_on(lf: LazyFrame, streaming: bool, slice_pushdown: bool) -> PolarsResult<DataFrame> {
    lf.with_slice_pushdown(slice_pushdown)
        .with_streaming(streaming)
        .collect()
}

/// A slice above a broadcasting concatenation must not reach its inputs: it would turn the
/// unit-length one into an empty frame that is null-extended instead of broadcast.
#[test]
fn test_broadcast_hconcat_slice_stays_above_concat() -> PolarsResult<()> {
    let zero_columns_height_two = DataFrame::empty_with_height(2).lazy();
    let cases: Vec<(Vec<LazyFrame>, (i64, usize))> = vec![
        (
            vec![chunked("a", &[0, 1, 2], 1), chunked("c", &[7], 1)],
            (1, 2),
        ),
        (
            vec![chunked("a", &[0, 1, 2], 2), chunked("c", &[7], 1)],
            (0, 1),
        ),
        // Heights 2 and 0.
        (
            vec![
                chunked("a", &[0, 1], 1),
                df!["c" => Vec::<i32>::new()].unwrap().lazy(),
            ],
            (0, 1),
        ),
        (
            vec![
                chunked("a", &[0, 1], 1),
                df!["c" => Vec::<i32>::new()].unwrap().lazy(),
            ],
            (0, 2),
        ),
        (
            vec![chunked("a", &[0, 1, 2], 1), zero_columns_height_two.clone()],
            (1, 2),
        ),
    ];
    for (i, (inputs, (offset, len))) in cases.into_iter().enumerate() {
        let sliced = |streaming, slice_pushdown| {
            collect_on(
                hconcat(inputs.clone(), false, true).slice((offset, len)),
                streaming,
                slice_pushdown,
            )
        };
        let expected =
            collect_on(hconcat(inputs.clone(), false, true), false, false)?.slice((offset, len));
        for streaming in [false, true] {
            for slice_pushdown in [false, true] {
                let out = sliced(streaming, slice_pushdown)?;
                assert!(
                    out.equals_missing(&expected),
                    "case {i}, streaming {streaming}, slice pushdown {slice_pushdown}:\n{out}\n{expected}"
                );
            }
        }
        if i == 0 {
            let c = expected.column("c")?.i32()?;
            assert_eq!(c.iter().collect::<Vec<_>>(), vec![Some(7); 2]);
        }
        if i == 2 {
            // Heights 2 and 0 are null-extended, not broadcast.
            let c = expected.column("c")?.i32()?;
            assert_eq!(c.iter().collect::<Vec<_>>(), vec![None]);
        }
    }
    Ok(())
}

/// A frame without columns but with a height still pads the others of the unsliced
/// concatenation.
#[test]
fn test_broadcast_hconcat_zero_column_input_with_height_pads() -> PolarsResult<()> {
    let inputs = vec![
        chunked("a", &[1, 2, 3], 2),
        DataFrame::empty_with_height(5).lazy(),
    ];
    for streaming in [false, true] {
        let out = collect_on(hconcat(inputs.clone(), false, true), streaming, true)?;
        assert_eq!(out.shape(), (5, 1), "streaming {streaming}");
        assert_eq!(out.column("a")?.null_count(), 2, "streaming {streaming}");
    }
    Ok(())
}

/// The slice stays above the concatenation, and each input is bounded to `offset + len` rows
/// (at least two, so that every input keeps its height class: 0, 1 or more), which the normal
/// pushdown carries further into the inputs (here, into their unions).
#[test]
fn test_broadcast_hconcat_bounds_inputs_below_slice() -> PolarsResult<()> {
    let inputs = || vec![chunked("a", &[0, 1, 2, 3, 4, 5], 1), chunked("c", &[7], 1)];
    let plan_of = |lf: LazyFrame| lf.describe_optimized_plan();

    // Both inputs carry the bound; the first one's frames beyond it are cut off further down.
    for (slice, bound) in [((1i64, 2usize), 3), ((0, 1), 2)] {
        let plan = plan_of(hconcat(inputs(), false, true).slice(slice))?;
        assert!(plan.trim_start().starts_with("SLICE"), "{plan}");
        let bounded = format!("SLICED UNION[maintain_order: true]: (0, {bound})");
        assert_eq!(plan.matches(&bounded).count(), 4, "{plan}");
    }

    // Negative offset and strict concatenation: inputs are not bounded.
    for lf in [
        hconcat(inputs(), false, true).slice((-2i64, 1usize)),
        hconcat(inputs(), true, true).slice((1i64, 2usize)),
    ] {
        let plan = plan_of(lf)?;
        assert!(!plan.contains("SLICED UNION"), "{plan}");
    }
    Ok(())
}
