use polars_core::downcast_as_macro_arg_physical;
use polars_core::error::{PolarsResult, polars_bail, polars_ensure};
use polars_core::prelude::{
    AnyValue, ChunkShiftFill, ChunkedArray, Column, DataType, FromData, IntoColumn,
    PolarsNumericType,
};

fn shift_and_fill_numeric<T>(ca: &ChunkedArray<T>, n: i64, fill_value: AnyValue) -> ChunkedArray<T>
where
    T: PolarsNumericType,
    ChunkedArray<T>: ChunkShiftFill<T, Option<T::Native>>,
{
    let fill_value = fill_value.to_physical().extract::<T::Native>();
    ca.shift_and_fill(n, fill_value)
}

#[cfg(any(
    feature = "object",
    feature = "dtype-array",
    feature = "dtype-struct",
    feature = "dtype-map",
    feature = "dtype-union",
    feature = "dtype-categorical"
))]
fn shift_and_fill_with_mask(s: &Column, n: i64, fill_value: &Column) -> PolarsResult<Column> {
    use polars_arrow::array::BooleanArray;
    use polars_arrow::bitmap::BitmapBuilder;
    use polars_core::prelude::BooleanChunked;

    let mask: BooleanChunked = if n > 0 {
        let len = s.len();
        let mut bits = BitmapBuilder::with_capacity(s.len());
        let n = std::cmp::min(n as usize, len);
        bits.extend_constant(n, false);
        bits.extend_constant(len - n, true);
        let mask = BooleanArray::from_data_default(bits.freeze(), None);
        mask.into()
    } else {
        let length = s.len() as i64;
        // n is negative, so subtraction.
        let tipping_point = std::cmp::max(length + n, 0);
        let mut bits = BitmapBuilder::with_capacity(s.len());
        bits.extend_constant(tipping_point as usize, true);
        bits.extend_constant(std::cmp::min(-n as usize, s.len()), false);
        let mask = BooleanArray::from_data_default(bits.freeze(), None);
        mask.into()
    };
    s.shift(n).zip_with_same_type(&mask, fill_value)
}

pub(super) fn shift_and_fill(args: &[Column]) -> PolarsResult<Column> {
    let s = &args[0];
    let n_s = &args[1].cast(&DataType::Int64)?;
    let n = n_s.i64()?;

    let Some(n) = n.get(0) else {
        polars_bail!(ComputeError: "shift value 'n' must not be null.");
    };
    let logical = s.dtype();
    let physical = s.to_physical_repr();
    let fill_value_s = &args[2];
    let fill_value = fill_value_s.get(0).unwrap();

    use DataType::*;
    match logical {
        Boolean => {
            let ca = s.bool()?;
            let fill_value = match fill_value {
                AnyValue::Boolean(v) => Some(v),
                AnyValue::Null => None,
                v => polars_bail!(ComputeError: "fill value '{}' is not supported", v),
            };
            ca.shift_and_fill(n, fill_value).into_column().cast(logical)
        },
        String => {
            let ca = s.str()?;
            let fill_value = match fill_value {
                AnyValue::String(v) => Some(v),
                AnyValue::StringOwned(ref v) => Some(v.as_str()),
                AnyValue::Null => None,
                v => polars_bail!(ComputeError: "fill value '{}' is not supported", v),
            };
            ca.shift_and_fill(n, fill_value).into_column().cast(logical)
        },
        List(_) => {
            let ca = s.list()?;
            let fill_value = match fill_value {
                AnyValue::List(v) => Some(v),
                AnyValue::Null => None,
                v => polars_bail!(ComputeError: "fill value '{}' is not supported", v),
            };
            Ok(ca.shift_and_fill(n, fill_value.as_ref()).into_column())
        },
        #[cfg(feature = "object")]
        Object(_) => shift_and_fill_with_mask(s, n, fill_value_s),
        #[cfg(feature = "dtype-array")]
        Array(_, _) => shift_and_fill_with_mask(s, n, fill_value_s),
        #[cfg(feature = "dtype-struct")]
        Struct(_) => shift_and_fill_with_mask(s, n, fill_value_s),
        #[cfg(feature = "dtype-map")]
        Map(_, _) => shift_and_fill_with_mask(s, n, fill_value_s),
        #[cfg(feature = "dtype-union")]
        Union(_) => shift_and_fill_with_mask(s, n, fill_value_s),
        #[cfg(feature = "dtype-categorical")]
        Categorical(_, _) | Enum(_, _) => shift_and_fill_with_mask(s, n, fill_value_s),
        // Not `is_logical`: a nested logical dtype has no primitive physical downcast.
        dt if dt.to_physical().is_primitive_numeric() => {
            macro_rules! dispatch {
                ($ca:expr, $n:expr, $fill_value:expr) => {{ shift_and_fill_numeric($ca, $n, $fill_value).into_column() }};
            }
            let out = downcast_as_macro_arg_physical!(physical, dispatch, n, fill_value);
            unsafe { out.from_physical_unchecked(logical) }
        },
        dt => polars_bail!(opq = shift_and_fill, dt),
    }
}

pub(super) fn shift(args: &[Column]) -> PolarsResult<Column> {
    let s = &args[0];
    let n_s = &args[1];
    polars_ensure!(
    n_s.len() == 1,
    ComputeError: "n must be a single value."
    );

    let n_s = n_s.cast(&DataType::Int64)?;
    let n = n_s.i64()?;

    match n.get(0) {
        Some(n) => Ok(s.shift(n)),
        None => polars_bail!(ComputeError: "shift value 'n' must not be null."),
    }
}
