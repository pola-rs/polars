use polars_compute::hyperloglogplus::HyperLogLog;
use polars_utils::total_ord::{BuildHasherTotalExt, TotalHash};

use super::*;

/// Hashes a nullable physical value for the in-memory and streaming cardinality sketches.
pub trait SketchHash<T> {
    fn sketch_hash(&self, value: Option<T>) -> u64;
}

impl<T: TotalHash> SketchHash<T> for PlFixedStateQuality {
    #[inline]
    fn sketch_hash(&self, value: Option<T>) -> u64 {
        self.tot_hash_one(value)
    }
}

#[cfg(feature = "dtype-categorical")]
impl<T: CatNative + TotalHash> SketchHash<T> for Arc<CategoricalMapping> {
    #[inline]
    fn sketch_hash(&self, value: Option<T>) -> u64 {
        match value {
            Some(cat) => self.cat_to_hash(cat.as_cat()).unwrap(),
            None => PlFixedStateQuality::default().tot_hash_one(value),
        }
    }
}

fn estimate<T>(values: impl Iterator<Item = Option<T>>, hasher: &impl SketchHash<T>) -> IdxSize {
    let mut hllp = HyperLogLog::<u64>::new();
    for value in values {
        hllp.add_hash(hasher.sketch_hash(value));
    }
    hllp.count() as IdxSize
}

impl<T> ChunkApproxNUnique for ChunkedArray<T>
where
    T: PolarsDataType,
    for<'a> T::Physical<'a>: TotalHash,
{
    fn approx_n_unique(&self) -> IdxSize {
        estimate(self.iter(), &PlFixedStateQuality::default())
    }
}

#[cfg(feature = "dtype-categorical")]
impl<T: PolarsCategoricalType> ChunkApproxNUnique for CategoricalChunked<T> {
    fn approx_n_unique(&self) -> IdxSize {
        if self.is_enum() {
            self.physical().approx_n_unique()
        } else {
            estimate(self.physical().iter(), self.get_mapping())
        }
    }
}
