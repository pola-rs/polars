use std::sync::Arc;

use polars_arrow::datatypes::ArrowSchemaRef;
use polars_async::executor::{self};
use polars_buffer::Buffer;
use polars_error::PolarsResult;
use polars_io::parquet::encryption::ParquetEncryption;
use polars_io::parquet::write::BatchedWriter;
use polars_io::prelude::KeyValueMetadata;
use polars_parquet::write::{
    Encoding, FileWriter, SchemaDescriptor, SortingKey, WriteOptions, write_metadata_sidecar,
};

use crate::nodes::io_sinks::writers::interface::FileOpenTaskHandle;
use crate::nodes::io_sinks::writers::parquet::EncodedRowGroup;

pub struct IOWriter {
    pub file: FileOpenTaskHandle,
    pub encoded_row_group_rx:
        tokio::sync::mpsc::Receiver<executor::AbortOnDropHandle<PolarsResult<EncodedRowGroup>>>,
    pub arrow_schema: ArrowSchemaRef,
    pub schema_descriptor: Arc<SchemaDescriptor>,
    pub write_options: WriteOptions,
    pub encodings: Buffer<Vec<Encoding>>,
    pub key_value_metadata: Option<KeyValueMetadata>,
    pub num_leaf_columns: usize,
    pub encryption: Option<ParquetEncryption>,
    /// Whether the row groups come with the order of their columns (or there are `parted` sets):
    /// the order of the file is stated.
    pub state_sorting: bool,
    pub sorting_keys: Arc<[SortingKey]>,
    /// Sets of columns whose equal values are contiguous, known from the plan.
    pub parted: Vec<Vec<String>>,
}

impl IOWriter {
    pub async fn run(self) -> PolarsResult<()> {
        let IOWriter {
            file,
            mut encoded_row_group_rx,
            arrow_schema,
            schema_descriptor,
            write_options,
            encodings,
            key_value_metadata,
            num_leaf_columns,
            encryption,
            state_sorting,
            sorting_keys,
            parted,
        } = self;

        let encryption_properties = encryption
            .as_ref()
            .map(ParquetEncryption::file_properties)
            .transpose()?;
        let (mut file, sync_on_close, finish) = file.await?;
        let mut buffered_file = file.as_buffered_writable();

        let mut parquet_writer = BatchedWriter::new(
            std::sync::Mutex::new(FileWriter::try_new_with_parquet_schema(
                &mut buffered_file,
                Arc::unwrap_or_clone(arrow_schema),
                schema_descriptor.as_ref().clone(),
                write_options,
                encryption_properties,
            )?),
            encodings,
            write_options,
            false,
            key_value_metadata,
        );
        if state_sorting {
            parquet_writer = parquet_writer.with_sorting(
                schema_descriptor.fields(),
                false,
                sorting_keys.to_vec(),
                parted,
            );
        }

        while let Some(handle) = encoded_row_group_rx.recv().await {
            let EncodedRowGroup {
                num_rows,
                data,
                orders,
                morsel_permit,
            } = handle.await?;
            assert_eq!(data.len(), num_leaf_columns);
            parquet_writer.write_row_group_with_sorting(num_rows as u64, &data, &orders)?;
            drop(data);
            drop(morsel_permit);
        }

        finish.wait().await?;
        parquet_writer.finish()?;
        // Encrypted files have no plaintext metadata to expose.
        let parquet_metadata = {
            let writer = parquet_writer.get_writer().lock().unwrap();
            writer
                .metadata()
                .map(|metadata| {
                    let mut out = Vec::new();
                    write_metadata_sidecar(&mut out, metadata)?;
                    PolarsResult::Ok(out)
                })
                .transpose()?
        };
        drop(parquet_writer);
        buffered_file.flush()?;
        drop(buffered_file);

        if let Some(parquet_metadata) = parquet_metadata {
            file.set_parquet_metadata(parquet_metadata);
        }
        file.close(sync_on_close).await?;

        Ok(())
    }
}
