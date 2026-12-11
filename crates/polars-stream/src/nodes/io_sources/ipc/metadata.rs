use polars_arrow::io::ipc::read::OutOfSpecKind;
use polars_buffer::Buffer;
use polars_error::{PolarsResult, polars_bail, polars_ensure, polars_err};
use polars_io::utils::byte_source::{ByteSource, DynByteSource};

/// Read the metadata bytes of an IPC file, does not decode the bytes. If during metadata fetch
/// the bytes of the entire file are loaded, it is returned in the second return value.
///
/// `footer_read_size` is how many bytes the first request reads from the end of the file. A
/// footer larger than that takes a second request.
pub async fn read_ipc_metadata_bytes(
    byte_source: &DynByteSource,
    footer_read_size: usize,
    verbose: bool,
) -> PolarsResult<(Buffer<u8>, Option<Buffer<u8>>)> {
    const FOOTER_HEADER_SIZE: usize = 10;
    const ARROW_MAGIC_V1: [u8; 4] = *b"FEA1";
    const ARROW_MAGIC_V2: [u8; 6] = *b"ARROW1";

    let prefetch_size = if let DynByteSource::Buffer(_) = byte_source {
        // Mmapped or in-memory, reads are free.
        usize::MAX
    } else {
        // The first request must at least reach the footer length and the magic bytes.
        footer_read_size.max(FOOTER_HEADER_SIZE)
    };

    // A suffix request returns the file size along with the tail, saving a round trip to
    // request the size separately.
    let (bytes, file_size) = byte_source.get_suffix(prefetch_size).await?;

    polars_ensure!(
        bytes.len() >= FOOTER_HEADER_SIZE,
        ComputeError: "ipc file size is smaller than the minimum"
    );

    let footer_header_bytes = bytes.clone().sliced((bytes.len() - FOOTER_HEADER_SIZE)..);

    if footer_header_bytes[4..] != ARROW_MAGIC_V2 {
        if footer_header_bytes[..4] == ARROW_MAGIC_V1 {
            polars_bail!(ComputeError: "feather v1 not supported");
        }
        return Err(polars_err!(oos = OutOfSpecKind::InvalidFooter));
    }

    let footer_size = u32::from_le_bytes(footer_header_bytes[..4].try_into().unwrap());
    let footer_size = footer_size as usize + FOOTER_HEADER_SIZE;

    polars_ensure!(
        file_size >= footer_size,
        ComputeError:
        "file size ({file_size}) is less than the indicated footer size ({footer_size})",
    );

    if bytes.len() < footer_size {
        debug_assert!(!matches!(byte_source, DynByteSource::Buffer(_)));
        if verbose {
            eprintln!(
                "[IpcFileReader]: Extra {} bytes need to be fetched for metadata \
                (prefetched = {}, actual size = {})",
                footer_size - bytes.len(),
                bytes.len(),
                footer_size,
            );
        }

        let mut out = Vec::with_capacity(footer_size);
        let offset = file_size - footer_size;
        let len = footer_size - bytes.len();
        let delta_bytes = byte_source.get_range(offset..(offset + len)).await?;

        debug_assert!(out.capacity() >= delta_bytes.len() + bytes.len());

        out.extend_from_slice(&delta_bytes);
        out.extend_from_slice(&bytes);

        Ok((Buffer::from_vec(out), None))
    } else {
        if verbose && !matches!(byte_source, DynByteSource::Buffer(_)) {
            eprintln!(
                "[IpcFileReader]: Fetched all bytes for metadata on first try \
                (prefetched = {}, actual size = {}, excess = {}, total file size = {})",
                bytes.len(),
                footer_size,
                bytes.len() - footer_size,
                file_size,
            );
        }

        let metadata_bytes = bytes.clone().sliced((bytes.len() - footer_size)..);

        if bytes.len() == file_size {
            Ok((metadata_bytes, Some(bytes)))
        } else {
            debug_assert!(!matches!(byte_source, DynByteSource::Buffer(_)));
            Ok((metadata_bytes, None))
        }
    }
}

#[cfg(all(test, feature = "cloud"))]
mod tests {
    use polars_core::df;
    use polars_core::runtime::ASYNC;
    use polars_io::SerWriter;
    use polars_io::cloud::concurrency_config::FetchConfig;
    use polars_io::ipc::IpcWriter;
    use polars_io::utils::byte_source::DynByteSourceBuilder;
    use polars_plan::dsl::ScanSource;
    use polars_utils::pl_path::PlRefPath;

    use super::*;

    #[test]
    fn footer_read_size_sets_first_request() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("0.ipc");
        let mut df = df!("a" => [1i64, 2, 3], "b" => ["x", "y", "z"]).unwrap();
        IpcWriter::new(std::fs::File::create(&path).unwrap())
            .finish(&mut df)
            .unwrap();

        let file = std::fs::read(&path).unwrap();
        // The footer, its length and the magic bytes.
        let footer_len = u32::from_le_bytes(file[file.len() - 10..][..4].try_into().unwrap());
        let footer_size = footer_len as usize + 10;
        assert!(footer_size < file.len());

        let source = ScanSource::Path(PlRefPath::new(path.to_str().unwrap()));
        let builder = DynByteSourceBuilder::ObjectStore(FetchConfig::random_access());
        let read = |footer_read_size: usize| {
            ASYNC
                .block_on(async {
                    let byte_source = source
                        .as_scan_source_ref()
                        .to_dyn_byte_source(&builder, None, None)
                        .await?;
                    read_ipc_metadata_bytes(&byte_source, footer_read_size, false).await
                })
                .unwrap()
        };
        let footer = &file[file.len() - footer_size..];

        // Smaller than the footer, and smaller than the footer length and magic bytes: the
        // rest of the footer takes a second request.
        for footer_read_size in [1, 16] {
            let (metadata, full) = read(footer_read_size);
            assert_eq!(metadata.as_ref(), footer);
            assert!(full.is_none());
        }

        // Exactly the footer: one request, which does not reach the record batches.
        let (metadata, full) = read(footer_size);
        assert_eq!(metadata.as_ref(), footer);
        assert!(full.is_none());

        // The whole file: the request also returns the record batches.
        let (metadata, full) = read(file.len() + 1);
        assert_eq!(metadata.as_ref(), footer);
        assert_eq!(full.unwrap().as_ref(), &file[..]);
    }
}
