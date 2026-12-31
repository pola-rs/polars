mod column_chunk;
mod compression;
mod file;
mod indexes;
pub(crate) mod page;
mod row_group;
mod statistics;

mod dyn_iter;
pub use compression::{Compressor, compress};
pub use dyn_iter::{DynIter, DynStreamingIterator};
pub use file::{FileWriter, write_metadata_sidecar};
use polars_parquet_format::thrift::protocol::{TCompactOutputProtocol, TSerializable};
pub use row_group::ColumnOffsetsMetadata;

use crate::parquet::error::ParquetResult;
use crate::parquet::page::CompressedPage;

/// Thrift objects that can be serialized with the compact protocol.
pub(crate) trait WriteThrift {
    /// Serialize the object to bytes.
    fn to_thrift_bytes(&self) -> ParquetResult<Vec<u8>>;
}

impl<T: TSerializable> WriteThrift for T {
    fn to_thrift_bytes(&self) -> ParquetResult<Vec<u8>> {
        let mut buf = vec![];
        self.write_to_out_protocol(&mut TCompactOutputProtocol::new(&mut buf))?;
        Ok(buf)
    }
}

pub type RowGroupIterColumns<'a, E> =
    DynIter<'a, Result<DynStreamingIterator<'a, CompressedPage, E>, E>>;

/// Write options of different interfaces on this crate
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct WriteOptions {
    /// Whether to write statistics, including indexes
    pub write_statistics: bool,
    /// Which Parquet version to use
    pub version: Version,
}

/// The parquet version to use
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum Version {
    V1,
    V2,
}

/// Used to recall the state of the parquet writer.
#[derive(PartialEq)]
enum State {
    Initialised,
    Started,
    Finished,
}

impl From<Version> for i32 {
    fn from(version: Version) -> Self {
        match version {
            Version::V1 => 1,
            Version::V2 => 2,
        }
    }
}
