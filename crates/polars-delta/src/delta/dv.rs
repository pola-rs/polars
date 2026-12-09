//! Deletion vector masks: Kernel's decode of the descriptors the file table carries
//! (`deletion_vector`), on request of the host (`dv_masks` of the contract).
use std::str::FromStr;
use std::sync::Arc;

use delta_kernel::actions::deletion_vector::{DeletionVectorDescriptor, DeletionVectorStorageType};
use delta_kernel::arrow::array::{Array, ArrayRef, BooleanArray, LargeListArray, RecordBatch};
use delta_kernel::arrow::buffer::OffsetBuffer;
use delta_kernel::arrow::datatypes::{DataType, Field, Schema};
use delta_kernel::scan::state::DvInfo;
use polars_io_ext_ffi::common::{FfiError, FfiErrorKind};
use polars_io_ext_ffi::delta_v1::DvDescriptor;

use crate::delta::error::from_kernel;
use crate::delta::files::check_descriptor;
use crate::delta::host::PluginResult;
use crate::delta::snapshot::Table;

/// Deletion vectors decoded at once.
const DV_THREADS: usize = 16;

/// `f` over `items` on up to `threads` scoped threads, results in the order of `items`.
fn parallel_map<T: Sync, R: Send>(
    items: &[T],
    threads: usize,
    f: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut parts: Vec<Vec<(usize, R)>> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads.min(items.len()))
            .map(|_| {
                s.spawn(|| {
                    let mut out = vec![];
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(item) = items.get(i) else { break out };
                        out.push((i, f(item)));
                    }
                })
            })
            .collect();
        // A panic of `f` is the plugin's panic: it reaches `catch_panic`.
        workers.into_iter().map(|w| w.join().unwrap()).collect()
    });
    let mut all: Vec<(usize, R)> = parts.drain(..).flatten().collect();
    all.sort_unstable_by_key(|(i, _)| *i);
    all.into_iter().map(|(_, r)| r).collect()
}

fn arrow_err(e: delta_kernel::arrow::error::ArrowError) -> FfiError {
    from_kernel(
        "cannot build the deletion vector masks",
        delta_kernel::KernelError::Arrow(e),
    )
}

impl Table {
    /// The keep masks of `descriptors`, one row each in the order given: a `selection_vector:
    /// large_list<bool>` column, each mask as long as the descriptor's `num_records`. The
    /// descriptors are checked as the file table's were (`check_descriptor`): this reads only
    /// through the host's storage.
    pub fn dv_masks(
        &self,
        descriptors: &[DvDescriptor],
        log: &dyn Fn(String),
    ) -> PluginResult<RecordBatch> {
        let t_all = std::time::Instant::now();
        let table_root = self.snapshot.table_root().clone();
        let kernel: Vec<(DvInfo, usize)> = descriptors
            .iter()
            .map(|d| {
                check_descriptor(&d.storage_type, &d.path_or_inline_dv, &table_root)?;
                let invalid = |m: String| FfiError::new(FfiErrorKind::INVALID_ARGUMENT, m);
                let rows = usize::try_from(d.num_records)
                    .map_err(|_| invalid(format!("num_records {} is negative", d.num_records)))?;
                let kind = DeletionVectorStorageType::from_str(&d.storage_type)
                    .map_err(|e| from_kernel("deletion vector", e))?;
                let descriptor = DeletionVectorDescriptor::try_new(
                    kind,
                    d.path_or_inline_dv.clone(),
                    d.offset,
                    d.size_in_bytes,
                    d.cardinality,
                )
                .map_err(|e| invalid(format!("deletion vector descriptor: {e}")))?;
                Ok((DvInfo::from(descriptor), rows))
            })
            .collect::<PluginResult<_>>()?;

        // The caching engine reads each DV file once, however many threads ask for it.
        let (engine, cache) = self.caching_engine();
        let decoded = parallel_map(&kernel, DV_THREADS, |(info, rows)| {
            let mask = (info.get_selection_vector(engine.as_ref(), &table_root))
                .map_err(|e| from_kernel("cannot read a deletion vector", e))?
                .unwrap_or_default();
            // Kernel's mask ends at the last deleted row; rows after it are kept.
            let mut mask = mask;
            mask.resize(mask.len().max(*rows), true);
            Ok(BooleanArray::from(mask))
        });
        let parts: Vec<BooleanArray> = decoded.into_iter().collect::<PluginResult<_>>()?;
        let values = if parts.is_empty() {
            Arc::new(BooleanArray::from(Vec::<bool>::new())) as ArrayRef
        } else {
            let refs: Vec<&dyn Array> = parts.iter().map(|a| a as &dyn Array).collect();
            delta_kernel::arrow::compute::concat(&refs).map_err(arrow_err)?
        };
        let item = Arc::new(Field::new("item", DataType::Boolean, true));
        let masks = LargeListArray::try_new(
            item.clone(),
            OffsetBuffer::from_lengths(parts.iter().map(|p| p.len())),
            values,
            None,
        )
        .map_err(arrow_err)?;
        let schema = Arc::new(Schema::new(vec![Field::new(
            "selection_vector",
            DataType::LargeList(item),
            false,
        )]));
        let (reads, bytes, read_ms) = cache.stats();
        log(format!(
            "delta: {} deletion vectors, {reads} DV files read ({bytes} bytes, {read_ms:.1} ms \
             summed read time), {:.1} ms total",
            descriptors.len(),
            t_all.elapsed().as_secs_f64() * 1e3
        ));
        RecordBatch::try_new(schema, vec![Arc::new(masks)]).map_err(arrow_err)
    }
}
