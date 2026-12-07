use std::num::NonZeroUsize;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use bytes::Bytes;
use polars_arrow::io::ipc::write::arrow_ipc_block;
use polars_arrow::io::ipc::write::schema::serialize_schema;
use polars_arrow::io::ipc::write2::footer::serialize_ipc_footer_and_magic_bytes;
use polars_arrow::io::ipc::write2::message::finish_ipc_message_bytes;
use polars_arrow::io::ipc::write2::schema::serialize_ipc_schema_message_bytes;
use polars_arrow::io::ipc::{ARROW_MAGIC_V2_PADDED, IpcField};
use polars_async::executor;
use polars_async::primitives::wait_group::WaitToken;
use polars_buffer::Buffer;
use polars_core::schema::Schema;
use polars_core::utils::polars_arrow;
use polars_error::{PolarsResult, to_compute_err};
use polars_io::ipc::IpcWriterOptions;
use polars_io::ipc::pl_ipc_metadata::{
    POLARS_IPC_METADATA_KEY, PlIpcBatchStatistics, PlIpcColumnStatistics, PlIpcMetadata,
};
use polars_io::schema_to_arrow_checked;
use polars_io::utils::bytes_bufferer::{BytesBufferer, BytesBuffererConfig};

use crate::nodes::io_sinks::components::writable::Writable;
use crate::nodes::io_sinks::writers::interface::FileOpenTaskHandle;
use crate::nodes::io_sinks::writers::ipc::{IpcBatch, IpcBatchType};

pub struct IOWriter {
    pub file: FileOpenTaskHandle,
    pub ipc_batch_rx: tokio::sync::mpsc::Receiver<(
        executor::AbortOnDropHandle<PolarsResult<IpcBatch>>,
        Option<WaitToken>,
    )>,
    pub options: Arc<IpcWriterOptions>,
    pub schema: Arc<Schema>,
    pub ipc_fields: Vec<IpcField>,
    pub write_custom_pl_metadata: bool,
}

impl IOWriter {
    pub async fn run(self) -> PolarsResult<u64> {
        let IOWriter {
            file,
            mut ipc_batch_rx,
            options,
            schema,
            ipc_fields,
            write_custom_pl_metadata,
        } = self;

        let (mut target, sync_on_close, finish) = file.await?;

        let mut writer = WritableWrap {
            writable: target.as_writable(),
        };

        let mut custom_pl_metadata = write_custom_pl_metadata.then_some(PlIpcMetadata::default());
        // The position in `column_statistics` of each column of the schema that has statistics.
        let mut statistics_positions: Vec<Option<usize>> = vec![None; schema.len()];

        let mut record_blocks = vec![];
        let mut dictionary_blocks = vec![];
        let mut num_bytes_written: u64 = ARROW_MAGIC_V2_PADDED.len() as u64;

        writer
            .write_multiple_owned([Buffer::from_static(&ARROW_MAGIC_V2_PADDED)])
            .await?;

        let mut current_byte_offset: usize = ARROW_MAGIC_V2_PADDED.len();

        let arrow_schema = schema_to_arrow_checked(&schema, options.compat_level, "ipc")?;
        let serialized_ipc_schema = Box::new(serialize_schema(&arrow_schema, &ipc_fields, None));

        let mut schema_bytes = BytesBufferer::new(schema_bytes_bufferer_config());

        schema_bytes.push_owned(&serialize_ipc_schema_message_bytes(
            serialized_ipc_schema.clone(),
        ));
        finish_ipc_message_bytes(&mut schema_bytes)?;

        let schema_bytes_len = schema_bytes.len();
        num_bytes_written = num_bytes_written.saturating_add(schema_bytes_len as u64);
        writer.write_multiple_owned(schema_bytes).await?;

        current_byte_offset += schema_bytes_len;

        while let Some((batch, finish_write_token)) = ipc_batch_rx.recv().await {
            let IpcBatch {
                batch_type,
                num_rows,
                column_statistics,
                continuation_bytes,
                message_bytes,
                message_num_bytes,
                arrow_data_bytes,
                arrow_data_num_bytes,
                morsel_permit,
            } = batch.await?;

            let metadata_num_bytes = continuation_bytes.len() + message_num_bytes;

            let ipc_block = arrow_ipc_block(
                current_byte_offset,
                metadata_num_bytes,
                arrow_data_num_bytes,
            );

            match batch_type {
                IpcBatchType::Record => {
                    record_blocks.push(ipc_block);

                    if let Some(md) = custom_pl_metadata.as_mut() {
                        push_column_statistics(
                            md,
                            &mut statistics_positions,
                            &schema,
                            column_statistics,
                        );
                        if let Some(end_offset) = num_rows.checked_add(md.num_rows().unwrap_or(0)) {
                            md.record_batch_cum_len.push(end_offset);
                        } else {
                            custom_pl_metadata = None;
                        };
                    }
                },
                IpcBatchType::Dictionary => dictionary_blocks.push(ipc_block),
            };

            current_byte_offset += metadata_num_bytes + arrow_data_num_bytes;

            writer
                .write_multiple_owned(
                    std::iter::once(Buffer::from_vec(continuation_bytes))
                        .chain(message_bytes)
                        .chain(arrow_data_bytes)
                        .inspect(|n| {
                            num_bytes_written = num_bytes_written.saturating_add(n.len() as u64)
                        }),
                )
                .await?;

            drop(morsel_permit);
            drop(finish_write_token);
        }

        finish.wait().await?;

        let custom_metadata = if let Some(custom_pl_metadata) = custom_pl_metadata {
            Some(vec![(
                POLARS_IPC_METADATA_KEY.into(),
                serde_json::to_string(&custom_pl_metadata).map_err(to_compute_err)?,
            )])
        } else {
            None
        };

        let mut schema_bytes = BytesBufferer::new(schema_bytes_bufferer_config());

        serialize_ipc_footer_and_magic_bytes(
            &mut schema_bytes,
            serialized_ipc_schema,
            dictionary_blocks,
            record_blocks,
            custom_metadata,
        )?;

        num_bytes_written = num_bytes_written.saturating_add(schema_bytes.len() as u64);
        writer.write_multiple_owned(schema_bytes).await?;
        writer.flush().await?;
        drop(writer);
        target.close(sync_on_close).await?;

        Ok(num_bytes_written)
    }
}

/// Adds the statistics of the next record batch to `md`, and unknown statistics for the columns
/// that have statistics in other record batches only.
///
/// `positions` holds the position in `md.column_statistics` of each column of `schema`, and gains
/// the columns that get statistics for the first time.
fn push_column_statistics(
    md: &mut PlIpcMetadata,
    positions: &mut [Option<usize>],
    schema: &Schema,
    batch_statistics: Vec<(usize, PlIpcBatchStatistics)>,
) {
    let num_batches = md.record_batch_cum_len.len();

    for (column_idx, statistics) in batch_statistics {
        let position = *positions[column_idx].get_or_insert_with(|| {
            let name = schema.get_at_index(column_idx).unwrap().0.clone();
            let mut column = PlIpcColumnStatistics::new(name);
            for _ in 0..num_batches {
                column.push(None);
            }
            md.column_statistics.push(column);
            md.column_statistics.len() - 1
        });
        md.column_statistics[position].push(Some(statistics));
    }

    for column in md.column_statistics.iter_mut() {
        if column.null_count.len() == num_batches {
            column.push(None);
        }
    }
}

/// Use smaller limits for IPC schema messages.
fn schema_bytes_bufferer_config() -> &'static BytesBuffererConfig {
    &const {
        BytesBuffererConfig {
            target_size: NonZeroUsize::new(8192).unwrap()..=NonZeroUsize::MAX,
            copy_buffer_reserve_size: NonZeroUsize::new(8192).unwrap()..=NonZeroUsize::MAX,
        }
    }
}

struct WritableWrap<'a> {
    writable: Writable<'a>,
}

impl<'a> Deref for WritableWrap<'a> {
    type Target = Writable<'a>;

    fn deref(&self) -> &Self::Target {
        &self.writable
    }
}

impl<'a> DerefMut for WritableWrap<'a> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.writable
    }
}

impl<'a> WritableWrap<'a> {
    async fn write_multiple_owned<I>(&mut self, bytes: I) -> PolarsResult<()>
    where
        I: IntoIterator<Item = Buffer<u8>>,
    {
        if self.writable.is_cloud() {
            for buffer in bytes {
                self.write_all_owned(&mut Bytes::from_owner(buffer)).await?;
            }
        } else {
            for buffer in bytes {
                self.write_all(Buffer::as_slice(&buffer)).await?;
            }
        }

        Ok(())
    }
}
