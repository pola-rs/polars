use num_traits::{FromBytes, ToBytes, Zero};
use polars_arrow::types::{
    AlignedBytes, Bytes2Alignment2, Bytes4Alignment4, Bytes8Alignment8, Bytes12Alignment4,
};
use polars_utils::float16::pf16;

use crate::parquet::schema::types::PhysicalType;
use crate::read::expr::ParquetScalar;

/// A physical native representation of a Parquet fixed-sized type.
pub trait NativeType:
    std::fmt::Debug
    + Send
    + Sync
    + 'static
    + Copy
    + Clone
    + bytemuck::Pod
    + for<'a> TryFrom<&'a ParquetScalar>
{
    type Bytes: AsRef<[u8]>
        + bytemuck::Pod
        + IntoIterator<Item = u8>
        + for<'a> TryFrom<&'a [u8], Error = std::array::TryFromSliceError>
        + std::fmt::Debug
        + Clone
        + Copy;
    type AlignedBytes: AlignedBytes<Unaligned = Self::Bytes> + From<Self> + Into<Self>;

    fn to_le_bytes(&self) -> Self::Bytes;

    fn from_le_bytes(bytes: Self::Bytes) -> Self;

    fn ord(&self, other: &Self) -> std::cmp::Ordering;

    /// Normalize a minimum statistic value per the Parquet specification.
    /// For floating-point types, if the value is zero, returns -0.0.
    #[inline]
    fn norm_min(self) -> Self {
        self
    }

    /// Normalize a maximum statistic value per the Parquet specification.
    /// For floating-point types, if the value is zero, returns +0.0.
    #[inline]
    fn norm_max(self) -> Self {
        self
    }

    /// Whether the value is a NaN, which the Parquet specification leaves out of min/max statistics.
    #[inline]
    fn is_nan(self) -> bool {
        false
    }

    const TYPE: PhysicalType;
}

macro_rules! native {
    ($type:ty, $unaligned:ty, $physical_type:expr$(, $pq_scalar:ident)?$(; zero = $zero:expr)?) => {
        impl TryFrom<&ParquetScalar> for $type {
            type Error = ();
            fn try_from(value: &ParquetScalar) -> Result<$type, Self::Error> {
                match value {
                    $(
                    ParquetScalar::$pq_scalar(v) => Ok(*v),
                    )?
                    _ => Err(()),
                }
            }
        }

        impl NativeType for $type {
            type Bytes = [u8; size_of::<Self>()];
            type AlignedBytes = $unaligned;

            #[inline]
            fn to_le_bytes(&self) -> Self::Bytes {
                Self::to_le_bytes(*self)
            }

            #[inline]
            fn from_le_bytes(bytes: Self::Bytes) -> Self {
                Self::from_le_bytes(bytes)
            }

            #[inline]
            fn ord(&self, other: &Self) -> std::cmp::Ordering {
                self.partial_cmp(other).unwrap_or(std::cmp::Ordering::Equal)
            }

            $(
            #[inline]
            fn norm_min(self) -> Self {
                if self == $zero { -$zero } else { self }
            }

            #[inline]
            fn norm_max(self) -> Self {
                if self == $zero { $zero } else { self }
            }

            #[inline]
            fn is_nan(self) -> bool {
                <$type>::is_nan(self)
            }
            )?

            const TYPE: PhysicalType = $physical_type;
        }
    };
}

macro_rules! no_parquet_scalar_impl {
    ($type:ty) => {
        impl TryFrom<&ParquetScalar> for $type {
            type Error = ();
            fn try_from(_: &ParquetScalar) -> Result<$type, Self::Error> {
                Err(())
            }
        }
    };
}

native!(i32, Bytes4Alignment4, PhysicalType::Int32, Int32);
native!(i64, Bytes8Alignment8, PhysicalType::Int64, Int64);
native!(f32, Bytes4Alignment4, PhysicalType::Float, Float32; zero = 0.0f32);
native!(f64, Bytes8Alignment8, PhysicalType::Double, Float64; zero = 0.0f64);

use crate::parquet::types::PhysicalType::FixedLenByteArray;

no_parquet_scalar_impl!(pf16);
impl NativeType for pf16 {
    const TYPE: PhysicalType = FixedLenByteArray(2);
    type Bytes = [u8; size_of::<Self>()];
    type AlignedBytes = Bytes2Alignment2;

    #[inline]
    fn to_le_bytes(&self) -> Self::Bytes {
        <Self as ToBytes>::to_le_bytes(self)
    }

    #[inline]
    fn from_le_bytes(bytes: Self::Bytes) -> Self {
        <Self as FromBytes>::from_le_bytes(&bytes)
    }

    #[inline]
    fn ord(&self, other: &Self) -> std::cmp::Ordering {
        self.partial_cmp(other).unwrap_or(std::cmp::Ordering::Equal)
    }

    #[inline]
    fn norm_min(self) -> Self {
        if self == pf16::zero() {
            -pf16::zero()
        } else {
            self
        }
    }

    #[inline]
    fn norm_max(self) -> Self {
        if self == pf16::zero() {
            pf16::zero()
        } else {
            self
        }
    }

    #[inline]
    fn is_nan(self) -> bool {
        pf16::is_nan(self)
    }
}

no_parquet_scalar_impl!([u32; 3]);
impl NativeType for [u32; 3] {
    const TYPE: PhysicalType = PhysicalType::Int96;

    type Bytes = [u8; size_of::<Self>()];
    type AlignedBytes = Bytes12Alignment4;

    #[inline]
    fn to_le_bytes(&self) -> Self::Bytes {
        let mut bytes = [0; 12];
        let first = self[0].to_le_bytes();
        bytes[0] = first[0];
        bytes[1] = first[1];
        bytes[2] = first[2];
        bytes[3] = first[3];
        let second = self[1].to_le_bytes();
        bytes[4] = second[0];
        bytes[5] = second[1];
        bytes[6] = second[2];
        bytes[7] = second[3];
        let third = self[2].to_le_bytes();
        bytes[8] = third[0];
        bytes[9] = third[1];
        bytes[10] = third[2];
        bytes[11] = third[3];
        bytes
    }

    #[inline]
    fn from_le_bytes(bytes: Self::Bytes) -> Self {
        let mut first = [0; 4];
        first[0] = bytes[0];
        first[1] = bytes[1];
        first[2] = bytes[2];
        first[3] = bytes[3];
        let mut second = [0; 4];
        second[0] = bytes[4];
        second[1] = bytes[5];
        second[2] = bytes[6];
        second[3] = bytes[7];
        let mut third = [0; 4];
        third[0] = bytes[8];
        third[1] = bytes[9];
        third[2] = bytes[10];
        third[3] = bytes[11];
        [
            u32::from_le_bytes(first),
            u32::from_le_bytes(second),
            u32::from_le_bytes(third),
        ]
    }

    #[inline]
    fn ord(&self, other: &Self) -> std::cmp::Ordering {
        // An INT96 timestamp is a Julian day (index 2) plus nanoseconds-of-day (indices 1, 0),
        // so comparing those lexicographically is exact chronological order. Converting to
        // nanoseconds first would clamp out-of-range values to i64::MAX, misordering them.
        let key = |x: &[u32; 3]| (x[2], x[1], x[0]);
        key(self).cmp(&key(other))
    }
}

#[inline]
pub fn int96_to_i64_ns(value: [u32; 3]) -> Option<i64> {
    const JULIAN_DAY_OF_EPOCH: i128 = 2_440_588;
    const NANOS_PER_DAY: i128 = 86_400_000_000_000;

    // Whole timestamp first: the start of the first representable day can lie below
    // `i64::MIN` while the timestamp itself is in range.
    let nanoseconds = (((value[1] as i64) << 32) + value[0] as i64) as i128;
    let total = (value[2] as i128 - JULIAN_DAY_OF_EPOCH) * NANOS_PER_DAY + nanoseconds;
    i64::try_from(total).ok()
}

#[inline]
pub fn decode<T: NativeType>(chunk: &[u8]) -> T {
    assert!(chunk.len() >= size_of::<<T as NativeType>::Bytes>());
    unsafe { decode_unchecked(chunk) }
}

/// Convert a Little-Endian byte-slice into the `T`
///
/// # Safety
///
/// This is safe if the length is properly checked.
#[inline]
pub unsafe fn decode_unchecked<T: NativeType>(chunk: &[u8]) -> T {
    let chunk: <T as NativeType>::Bytes = unsafe {
        chunk
            .get_unchecked(..size_of::<T>())
            .try_into()
            .unwrap_unchecked()
    };
    T::from_le_bytes(chunk)
}
