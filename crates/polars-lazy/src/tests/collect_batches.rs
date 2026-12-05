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

#[test]
fn collect_batches_without_resolvers_executes_before_the_first_poll() {
    let (tx, rx) = std::sync::mpsc::channel();
    let tx = std::sync::Mutex::new(tx);
    let batches = load_df()
        .lazy()
        .map(
            move |df| {
                tx.lock().unwrap().send(()).ok();
                Ok(df)
            },
            AllowedOptimizations::default(),
            None,
            None,
        )
        .collect_batches(Engine::Streaming, true, None, false)
        .unwrap();
    // Not polled: it ran by itself.
    rx.recv_timeout(std::time::Duration::from_secs(10)).unwrap();
    assert_eq!(rows(batches).unwrap(), 5);
}
