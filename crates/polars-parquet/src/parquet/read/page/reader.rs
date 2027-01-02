use std::io::{Cursor, Seek};
use std::sync::OnceLock;

use polars_buffer::Buffer;
use polars_parquet_format::thrift::protocol::TCompactInputProtocol;

use super::PageIterator;
use crate::parquet::CowBuffer;
use crate::parquet::compression::Compression;
use crate::parquet::encryption::decrypt::{CryptoContext, decrypt_module};
use crate::parquet::error::{ParquetError, ParquetResult};
use crate::parquet::metadata::{ColumnChunkMetadata, ColumnDescriptorRef, Descriptor};
use crate::parquet::page::{
    CompressedDataPage, CompressedDictPage, CompressedPage, DataPageHeader, PageType,
    ParquetPageHeader,
};
use crate::write::Encoding;

/// This meta is a small part of [`ColumnChunkMetadata`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PageMetaData {
    /// The start offset of this column chunk in file.
    pub column_start: u64,
    /// The number of values in this column chunk.
    pub num_values: i64,
    /// Compression type
    pub compression: Compression,
    /// The descriptor of this parquet column
    pub descriptor: Descriptor,
}

impl PageMetaData {
    /// Returns a new [`PageMetaData`].
    pub fn new(
        column_start: u64,
        num_values: i64,
        compression: Compression,
        descriptor: Descriptor,
    ) -> Self {
        Self {
            column_start,
            num_values,
            compression,
            descriptor,
        }
    }
}

impl TryFrom<&ColumnChunkMetadata> for PageMetaData {
    type Error = ParquetError;

    fn try_from(column: &ColumnChunkMetadata) -> ParquetResult<Self> {
        Ok(Self {
            column_start: column.byte_range()?.start,
            num_values: column.num_values()?,
            compression: column.compression()?,
            descriptor: column.descriptor().descriptor.clone(),
        })
    }
}

/// A fallible [`Iterator`] of [`CompressedDataPage`]. This iterator reads pages back
/// to back until all pages have been consumed.
///
/// The pages from this iterator always have [`None`] [`crate::parquet::page::CompressedDataPage::selected_rows()`] since
/// filter pushdown is not supported without a
/// pre-computed [page index](https://github.com/apache/parquet-format/blob/master/PageIndex.md).
pub struct PageReader {
    // The source
    reader: Cursor<Buffer<u8>>,

    compression: Compression,

    // The number of values we have seen so far.
    seen_num_values: i64,

    // The number of total values in this column chunk.
    total_num_values: i64,

    descriptor: Descriptor,

    // The column, for errors; `None` if the reader was made without the column chunk's metadata.
    column: Option<ColumnDescriptorRef>,

    // The currently allocated buffer.
    pub(crate) scratch: Vec<u8>,

    // Maximum page size (compressed or uncompressed) to limit allocations
    max_page_size: usize,

    // Set if this column chunk is encrypted with Parquet modular encryption
    crypto_context: Option<CryptoContext>,

    // Whether the next page should be a dictionary page. Only tracked for encrypted
    // columns, where decrypting a page requires knowing the page type up front.
    dictionary_page_expected: bool,

    // The index of the next data page within this column chunk. Only tracked for
    // encrypted columns, where it is needed to decrypt a data page.
    page_ordinal: usize,
}

impl PageReader {
    /// Returns a new [`PageReader`].
    ///
    /// It assumes that the reader has been `sought` (`seek`) to the beginning of `column`.
    /// The parameter `max_header_size`
    ///
    /// Errors if the column is encrypted and can't be decrypted, e.g. if decryption
    /// properties weren't provided or the column key is missing.
    pub fn new(
        reader: Cursor<Buffer<u8>>,
        column: &ColumnChunkMetadata,
        scratch: Vec<u8>,
        max_page_size: usize,
    ) -> ParquetResult<Self> {
        let mut page_reader =
            Self::new_with_page_meta(reader, column.try_into()?, scratch, max_page_size);
        page_reader.column = Some(column.column_descr.clone());
        page_reader.crypto_context = column.crypto_context()?;
        page_reader.dictionary_page_expected = column.dictionary_page_offset()?.is_some();
        Ok(page_reader)
    }

    /// Create a new [`PageReader`] with [`PageMetaData`].
    ///
    /// It assumes that the reader has been `sought` (`seek`) to the beginning of `column`.
    pub fn new_with_page_meta(
        reader: Cursor<Buffer<u8>>,
        reader_meta: PageMetaData,
        scratch: Vec<u8>,
        max_page_size: usize,
    ) -> Self {
        Self {
            reader,
            total_num_values: reader_meta.num_values,
            compression: reader_meta.compression,
            seen_num_values: 0,
            column: None,
            descriptor: reader_meta.descriptor,
            scratch,
            max_page_size,
            crypto_context: None,
            dictionary_page_expected: false,
            page_ordinal: 0,
        }
    }

    /// Returns the reader and this Reader's internal buffer
    pub fn into_inner(self) -> (Cursor<Buffer<u8>>, Vec<u8>) {
        (self.reader, self.scratch)
    }

    pub fn total_num_values(&self) -> usize {
        debug_assert!(self.total_num_values >= 0);
        self.total_num_values as usize
    }

    pub fn descriptor(&self) -> &Descriptor {
        &self.descriptor
    }

    /// The column's path in the schema, such as `s.a` for field `a` of struct `s`.
    pub fn column_path(&self) -> String {
        match &self.column {
            Some(column) => column.path_in_schema.join("."),
            None => self.descriptor.primitive_type.field_info.name.to_string(),
        }
    }

    /// The number of values and the uncompressed size in bytes of the dictionary page, if the
    /// column chunk has one and every data page is dictionary-encoded; `None` otherwise, and for
    /// encrypted columns. Reads only the page headers.
    pub fn dictionary_only_len(mut self) -> ParquetResult<Option<(usize, usize)>> {
        use crate::parquet::page::FormatEncoding;

        if self.crypto_context.is_some() {
            return Ok(None);
        }
        let is_dict = |e: FormatEncoding| {
            matches!(
                e,
                FormatEncoding::RLE_DICTIONARY | FormatEncoding::PLAIN_DICTIONARY
            )
        };

        let mut dict_len = None;
        while self.seen_num_values < self.total_num_values {
            let header = self.read_page_header()?;
            let size: u64 = header.compressed_page_size.try_into()?;
            self.reader.set_position(self.reader.position() + size);
            match header.type_.try_into()? {
                PageType::DictionaryPage => {
                    let Some(h) = header.dictionary_page_header.as_ref() else {
                        return Ok(None);
                    };
                    dict_len = Some((
                        h.num_values.try_into()?,
                        header.uncompressed_page_size.try_into()?,
                    ));
                },
                PageType::DataPage => match header.data_page_header.as_ref() {
                    Some(h) if is_dict(h.encoding) => {},
                    _ => return Ok(None),
                },
                PageType::DataPageV2 => match header.data_page_header_v2.as_ref() {
                    Some(h) if is_dict(h.encoding) => {},
                    _ => return Ok(None),
                },
            }
            self.seen_num_values += get_page_num_values(&header, &self)? as i64;
            if dict_len.is_none() {
                // The dictionary page comes first.
                return Ok(None);
            }
        }
        Ok(dict_len)
    }

    pub fn read_dict(&mut self) -> ParquetResult<Option<CompressedDictPage>> {
        // If there are no pages, we cannot check if the first page is a dictionary page. Just
        // return the fact there is no dictionary page.
        if self.reader.position() == self.reader.get_ref().len() as u64 {
            return Ok(None);
        }

        // The header of an encrypted page can only be decrypted if we know the page type,
        // so rely on the column metadata to determine whether there's a dictionary page.
        if self.crypto_context.is_some() && !self.dictionary_page_expected {
            return Ok(None);
        }

        // a dictionary page exists iff the first data page is not at the start of
        // the column
        let seek_offset = self.reader.position();
        let page_header = self.read_page_header()?;
        let page_type = page_header.type_.try_into()?;

        if !matches!(page_type, PageType::DictionaryPage) {
            self.reader.seek(std::io::SeekFrom::Start(seek_offset))?;
            return Ok(None);
        }

        let read_size: usize = page_header.compressed_page_size.try_into()?;

        if read_size > self.max_page_size {
            return Err(ParquetError::WouldOverAllocate);
        }

        // Read read_size into new buffer and advance reader.
        let orig_buf = self.reader.get_ref();
        let pos = self.reader.position() as usize;
        let new_pos = (pos + read_size).min(orig_buf.len());
        let buffer = orig_buf.clone().sliced(pos..new_pos);
        self.reader.set_position(new_pos as u64);

        if buffer.len() != read_size {
            return Err(ParquetError::oos(
                "The page header reported the wrong page size",
            ));
        }

        let buffer = self.decrypt_page(buffer)?;
        self.dictionary_page_expected = false;

        finish_page(page_header, buffer, self.compression, &self.descriptor).map(|p| {
            if let CompressedPage::Dict(d) = p {
                Some(d)
            } else {
                unreachable!()
            }
        })
    }

    /// The crypto context for the next page, if this column is encrypted.
    fn page_crypto_context(&self) -> Option<CryptoContext> {
        self.crypto_context.as_ref().map(|context| {
            if self.dictionary_page_expected {
                context.for_dictionary_page()
            } else {
                context.with_page_ordinal(self.page_ordinal)
            }
        })
    }

    /// Read the header of the next page, decrypting it if this column is encrypted.
    fn read_page_header(&mut self) -> ParquetResult<ParquetPageHeader> {
        let Some(context) = self.page_crypto_context() else {
            // Read unencrypted page header
            return read_page_header(&mut self.reader, self.max_page_size);
        };

        // Decrypt page header
        let aad = context.create_page_header_aad()?;
        let position = self.reader.position() as usize;
        let remaining = self.reader.get_ref().get(position..).unwrap_or_default();
        let (header_bytes, header_len) = decrypt_module(context.data_decryptor(), remaining, &aad)
            .map_err(|e| match e {
                ParquetError::Encryption(_) => encryption_err!(
                    "Error decrypting page header for column '{}'",
                    self.descriptor.primitive_type.field_info.name
                ),
                e => e,
            })?;
        self.reader.set_position((position + header_len) as u64);

        let mut prot = TCompactInputProtocol::new(header_bytes.as_slice(), self.max_page_size);
        Ok(ParquetPageHeader::read_from_in_protocol(&mut prot)?)
    }

    /// Decrypt the data of the next page if this column is encrypted.
    fn decrypt_page(&self, buffer: Buffer<u8>) -> ParquetResult<Buffer<u8>> {
        let Some(context) = self.page_crypto_context() else {
            return Ok(buffer);
        };

        let aad = context.create_page_aad()?;
        let decrypted = context.data_decryptor().decrypt(&buffer, &aad)?;
        Ok(Buffer::from_vec(decrypted))
    }
}

impl PageIterator for PageReader {
    fn swap_buffer(&mut self, scratch: &mut Vec<u8>) {
        std::mem::swap(&mut self.scratch, scratch)
    }
}

impl Iterator for PageReader {
    type Item = ParquetResult<CompressedPage>;

    fn next(&mut self) -> Option<Self::Item> {
        let mut buffer = std::mem::take(&mut self.scratch);
        let maybe_maybe_page = next_page(self).transpose();
        if maybe_maybe_page.is_none() {
            // no page => we take back the buffer
            self.scratch = std::mem::take(&mut buffer);
        }
        maybe_maybe_page
    }
}

/// Reads Page header from Thrift.
pub(super) fn read_page_header(
    reader: &mut Cursor<Buffer<u8>>,
    max_size: usize,
) -> ParquetResult<ParquetPageHeader> {
    let mut prot = TCompactInputProtocol::new(reader, max_size);
    let page_header = ParquetPageHeader::read_from_in_protocol(&mut prot)?;
    Ok(page_header)
}

/// This function is lightweight and executes a minimal amount of work so that it is IO bounded.
// Any un-necessary CPU-intensive tasks SHOULD be executed on individual pages.
fn next_page(reader: &mut PageReader) -> ParquetResult<Option<CompressedPage>> {
    if reader.seen_num_values >= reader.total_num_values {
        return Ok(None);
    };
    build_page(reader)
}

pub(super) fn build_page(reader: &mut PageReader) -> ParquetResult<Option<CompressedPage>> {
    let page_header = reader.read_page_header()?;

    reader.seen_num_values += get_page_num_values(&page_header, reader)? as i64;

    let read_size: usize = page_header.compressed_page_size.try_into()?;

    if read_size > reader.max_page_size {
        return Err(ParquetError::WouldOverAllocate);
    }

    // Read read_size into new buffer and advance reader.
    let orig_buf = reader.reader.get_ref();
    let pos = reader.reader.position() as usize;
    let new_pos = (pos + read_size).min(orig_buf.len());
    let buffer = orig_buf.clone().sliced(pos..new_pos);
    reader.reader.set_position(new_pos as u64);

    if buffer.len() != read_size {
        return Err(ParquetError::oos(
            "The page header reported the wrong page size",
        ));
    }

    let buffer = reader.decrypt_page(buffer)?;
    let page = finish_page(page_header, buffer, reader.compression, &reader.descriptor)?;
    match page {
        CompressedPage::Dict(_) => reader.dictionary_page_expected = false,
        CompressedPage::Data(_) => reader.page_ordinal += 1,
    }
    Ok(Some(page))
}

pub(super) fn finish_page(
    page_header: ParquetPageHeader,
    data: Buffer<u8>,
    compression: Compression,
    descriptor: &Descriptor,
) -> ParquetResult<CompressedPage> {
    let type_ = page_header.type_.try_into()?;
    let uncompressed_page_size = page_header.uncompressed_page_size.try_into()?;

    static DO_VERBOSE: OnceLock<bool> = OnceLock::new();
    let do_verbose = *DO_VERBOSE.get_or_init(|| std::env::var("PARQUET_DO_VERBOSE").is_ok());

    match type_ {
        PageType::DictionaryPage => {
            let dict_header = page_header.dictionary_page_header.as_ref().ok_or_else(|| {
                ParquetError::oos(
                    "The page header type is a dictionary page but the dictionary header is empty",
                )
            })?;

            if do_verbose {
                eprintln!(
                    "Parquet DictPage ( num_values: {}, datatype: {:?} )",
                    dict_header.num_values, descriptor.primitive_type
                );
            }

            let is_sorted = dict_header.is_sorted.unwrap_or(false);

            // move the buffer to `dict_page`
            let page = CompressedDictPage::new(
                CowBuffer::Borrowed(data),
                compression,
                uncompressed_page_size,
                dict_header.num_values.try_into()?,
                is_sorted,
            );

            Ok(CompressedPage::Dict(page))
        },
        PageType::DataPage => {
            let header = page_header.data_page_header.ok_or_else(|| {
                ParquetError::oos(
                    "The page header type is a v1 data page but the v1 data header is empty",
                )
            })?;
            validate_data_page_num_values(header.num_values)?;

            if do_verbose {
                eprintln!(
                    "Parquet DataPageV1 ( num_values: {}, datatype: {:?}, encoding: {:?} )",
                    header.num_values,
                    descriptor.primitive_type,
                    Encoding::try_from(header.encoding).ok()
                );
            }

            Ok(CompressedPage::Data(CompressedDataPage::new_read(
                DataPageHeader::V1(header),
                CowBuffer::Borrowed(data),
                compression,
                uncompressed_page_size,
                descriptor.clone(),
            )))
        },
        PageType::DataPageV2 => {
            let header = page_header.data_page_header_v2.ok_or_else(|| {
                ParquetError::oos(
                    "The page header type is a v2 data page but the v2 data header is empty",
                )
            })?;
            validate_data_page_num_values(header.num_values)?;
            if header.num_nulls < 0 {
                return Err(ParquetError::oos(format!(
                    "A data page has a negative number of nulls ({})",
                    header.num_nulls
                )));
            }
            if header.num_nulls > header.num_values {
                return Err(ParquetError::oos(format!(
                    "A data page declares more nulls ({}) than values ({})",
                    header.num_nulls, header.num_values
                )));
            }

            if do_verbose {
                println!(
                    "Parquet DataPageV2 ( num_values: {}, datatype: {:?}, encoding: {:?} )",
                    header.num_values,
                    descriptor.primitive_type,
                    Encoding::try_from(header.encoding).ok()
                );
            }

            Ok(CompressedPage::Data(CompressedDataPage::new_read(
                DataPageHeader::V2(header),
                CowBuffer::Borrowed(data),
                compression,
                uncompressed_page_size,
                descriptor.clone(),
            )))
        },
    }
}

/// Rejects a negative page-header `num_values` before it is cast to `usize` for decoding.
fn validate_data_page_num_values(num_values: i32) -> ParquetResult<()> {
    if num_values < 0 {
        return Err(ParquetError::oos(format!(
            "A data page has a negative number of values ({num_values})"
        )));
    }
    Ok(())
}

/// The number of values of a data page, or 0 for other pages. Errors if it is negative, as the
/// decoders read it as a `usize`.
pub(super) fn get_page_num_values(
    header: &ParquetPageHeader,
    reader: &PageReader,
) -> ParquetResult<i32> {
    let type_ = header.type_.try_into()?;
    let num_values = match type_ {
        PageType::DataPage => {
            header
                .data_page_header
                .as_ref()
                .ok_or_else(|| {
                    ParquetError::oos(
                        "The page header type is a v1 data page but the v1 header is empty",
                    )
                })?
                .num_values
        },
        PageType::DataPageV2 => {
            header
                .data_page_header_v2
                .as_ref()
                .ok_or_else(|| {
                    ParquetError::oos(
                        "The page header type is a v2 data page but the v2 header is empty",
                    )
                })?
                .num_values
        },
        _ => 0,
    };
    if num_values < 0 {
        return Err(ParquetError::oos(format!(
            "A data page of column '{}' has a negative number of values ({num_values})",
            reader.column_path(),
        )));
    }
    Ok(num_values)
}
