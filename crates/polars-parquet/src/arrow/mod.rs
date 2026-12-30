pub mod geo;
pub mod read;
pub(crate) mod union;
pub mod write;

#[cfg(feature = "bloom_filter")]
#[cfg_attr(docsrs, doc(cfg(feature = "bloom_filter")))]
pub use crate::parquet::bloom_filter;

pub(crate) const ARROW_SCHEMA_META_KEY: &str = "ARROW:schema";
