use std::sync::Arc;

use polars_config::config;
use polars_core::schema::SchemaRef;
use polars_error::PolarsResult;
use polars_io::utils::bytes_bufferer::BytesBuffererConfig;
use polars_plan::dsl::FileWriteFormat;
use polars_plan::plans::Sorted;
use polars_utils::IdxSize;

use crate::nodes::io_sinks::writers::interface::FileWriterStarter;

#[cfg(feature = "csv")]
mod csv;
pub mod interface;
#[cfg(feature = "ipc")]
mod ipc;
#[cfg(feature = "json")]
mod ndjson;
#[cfg(feature = "parquet")]
mod parquet;

pub fn create_file_writer_starter(
    file_format: &FileWriteFormat,
    file_schema: &SchemaRef,
    bytes_bufferer_config: BytesBuffererConfig,
    input_sorted: Option<&[Sorted]>,
) -> PolarsResult<Arc<dyn FileWriterStarter>> {
    Ok(match file_format {
        #[cfg(feature = "parquet")]
        FileWriteFormat::Parquet(options) => {
            use polars_core::prelude::CompatLevel;
            use polars_io::schema_to_arrow_checked;

            use crate::nodes::io_sinks::writers::parquet::ParquetWriterStarter;

            let arrow_schema = if let Some(arrow_schema) = options.arrow_schema.clone() {
                arrow_schema
            } else {
                Arc::new(schema_to_arrow_checked(
                    file_schema.as_ref(),
                    options.compat_level(),
                    "",
                )?)
            };

            // Encode Polars views directly while keeping the requested Arrow schema in the footer.
            let mut row_group_schema = Arc::clone(&arrow_schema);
            if options.arrow_schema.is_none() && options.compat_level() != CompatLevel::newest() {
                for (name, dtype) in file_schema.iter() {
                    if dtype.contains_views() {
                        Arc::make_mut(&mut row_group_schema)
                            .get_mut(name)
                            .unwrap()
                            .dtype = dtype.to_arrow(CompatLevel::newest());
                    }
                }
            }

            Arc::new(ParquetWriterStarter::try_new(
                Arc::clone(options),
                arrow_schema,
                row_group_schema,
                file_schema,
                input_sorted,
                // The sets the plan knows to be parted, once it has them.
                Vec::new(),
            )?) as _
        },
        #[cfg(feature = "ipc")]
        FileWriteFormat::Ipc(options) => {
            if config().verbose() {
                let write_statistics_flags = options.record_batch_statistics;
                eprintln!(
                    "[IpcWriterStarter]: write_record_batch_statistics_flags: {write_statistics_flags}"
                );
                eprintln!("[IpcWriterStarter]: {bytes_bufferer_config:?}")
            }

            Arc::new(crate::nodes::io_sinks::writers::ipc::IpcWriterStarter {
                options: Arc::new(*options),
                schema: file_schema.clone(),
                record_batch_size: options
                    .record_batch_size
                    .map(|x| IdxSize::try_from(x).unwrap()),
                bytes_bufferer_config,
            }) as _
        },
        #[cfg(feature = "csv")]
        FileWriteFormat::Csv(options) => {
            use polars_io::prelude::CsvSerializer;

            use crate::nodes::io_sinks::writers::csv::CsvWriterStarter;

            Arc::new(CsvWriterStarter {
                options: Arc::new(options.clone()),
                base_serializer: CsvSerializer::new(
                    file_schema.clone(),
                    Arc::clone(&options.serialize_options),
                )?
                .into(),
                schema: file_schema.clone(),
                initialized_state: Default::default(),
            }) as _
        },
        #[cfg(feature = "json")]
        FileWriteFormat::NDJson(options) => {
            // The NDJSON serializer runs on a spawned task, where a panic surfaces as a
            // `JoinError` instead of a query error.
            for dtype in file_schema.iter_values() {
                polars_io::json::ensure_json_writable(dtype)?;
            }

            Arc::new(
                crate::nodes::io_sinks::writers::ndjson::NDJsonWriterStarter {
                    options: *options,
                    schema: file_schema.clone(),
                    initialized_state: Default::default(),
                },
            ) as _
        },
        #[cfg(not(any(
            feature = "parquet",
            feature = "ipc",
            feature = "csv",
            feature = "json"
        )))]
        _ => panic!("no enum variants on FileType (hint: missing feature flags?)"),
    })
}
