use std::io::Write;
use std::sync::atomic::AtomicUsize;

use polars_buffer::Buffer;
use polars_core::prelude::{DataType, Schema};
use polars_io::utils::byte_source::DynByteSourceBuilder;
use polars_io::utils::compression::CompressedWriter;

use super::*;
use crate::nodes::io_sources::multi_scan::reader_interface::FetchStrategy;

/// Gzip-compressed NDJSON with corrupt bytes near the end, so that reading too far raises.
fn corrupt_compressed_ndjson() -> Vec<u8> {
    let mut line = Vec::new();
    while line.len() < (1 << 16) {
        line.extend_from_slice(b"{\"line_val\": 45}\n");
    }

    let mut compressed = Vec::new();
    {
        let mut writer = CompressedWriter::gzip(&mut compressed, Some(0));
        for _ in 0..4 {
            writer.write_all(&line).unwrap();
        }
        writer.finish().unwrap();
    }

    let corrupt_start = compressed.len() * 9 / 10;
    compressed[corrupt_start..corrupt_start + 500].fill(0);
    compressed
}

/// A slice must stop the reader before it reads past what the slice needs, also when there are
/// many pipelines.
#[test]
fn test_slice_does_not_read_past_needed_rows_with_many_pipelines() {
    const NUM_PIPELINES: usize = 100;
    const SLICE_COUNT: usize = 11;
    const PREFETCH_LIMIT: usize = 2 * NUM_PIPELINES;

    let schema = Arc::new(Schema::from_iter([("line_val".into(), DataType::Int64)]));

    let mut reader = NDJsonFileReader {
        scan_source: ScanSource::Buffer(Buffer::from_vec(corrupt_compressed_ndjson())),
        cloud_options: None,
        chunk_reader_builder: ChunkReaderBuilder::NDJson {
            ignore_errors: false,
            file_schema: schema.clone(),
            raise_on_extra_keys: false,
            source: None,
        },
        count_rows_fn: polars_io::ndjson::count_rows,
        verbose: false,
        byte_source_builder: DynByteSourceBuilder::Mmap,
        chunk_prefetch_sync: ChunkPrefetchSync {
            prefetch_limit: PREFETCH_LIMIT,
            prefetch_semaphore: Arc::new(tokio::sync::Semaphore::new(PREFETCH_LIMIT)),
            shared_prefetch_wait_group_slot: Default::default(),
            prev_all_spawned: None,
            current_all_spawned: None,
            progressive_carry: Arc::new(AtomicUsize::new(0)),
        },
        init_data: None,
        io_metrics: OptIOMetrics(None),
        task_metrics: None,
    };

    ASYNC.block_on(async {
        reader.initialize().await.unwrap();
        reader.prepare_read().unwrap();

        let (mut morsel_rx, handle) = reader
            .begin_read(BeginReadArgs {
                projection: Projection::Plain(schema),
                pre_slice: Some(Slice::head(SLICE_COUNT)),
                num_pipelines: NUM_PIPELINES,
                fetch_strategy: FetchStrategy::Progressive,
                ..Default::default()
            })
            .unwrap();

        let mut values = Vec::new();
        while let Ok(morsel) = morsel_rx.recv().await {
            let df = morsel.df().await;
            let col = df.column("line_val").unwrap().i64().unwrap();
            values.extend(col.into_no_null_iter());
        }

        handle.await.unwrap();
        assert_eq!(values, vec![45; SLICE_COUNT]);
    });
}
