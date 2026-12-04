use super::*;

fn rows(mut batches: CollectBatches) -> PolarsResult<usize> {
    batches.try_fold(0, |n, df| PolarsResult::Ok(n + df?.height()))
}

#[test]
fn collect_batches_inside_a_current_thread_runtime() {
    // Planning must not `block_in_place` on the calling thread, which Tokio rejects here.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let n = runtime.block_on(async {
        let batches = load_df()
            .lazy()
            .collect_batches(Engine::Streaming, true, None, false)?;
        rows(batches)
    });
    assert_eq!(n.unwrap(), 5);
}

#[test]
fn collect_batches_planning_error_reaches_iteration() {
    let mut batches = load_df()
        .lazy()
        .select([col("missing")])
        .collect_batches(Engine::Streaming, true, None, true)
        .unwrap();
    // The result of `start` is ignored.
    let _ = batches.start();
    let err = batches.next().unwrap().unwrap_err();
    assert!(err.to_string().contains("missing"), "{err}");
    assert!(batches.next().is_none());
}
