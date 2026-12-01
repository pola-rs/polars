//! JSON support for dtypes the JSON deserializer can't build directly. A Map is a JSON object,
//! so its keys must be strings. Readers decode a Map as `List(Struct {key: String, value})` in
//! source order, an Array as a List and an Extension as its storage, and rebuild them with
//! [`Series::from_json_decoded`].
#[cfg(feature = "dtype-map")]
use polars_arrow::bitmap::Bitmap;
#[cfg(any(feature = "dtype-map", feature = "dtype-array"))]
use polars_arrow::bitmap::BitmapBuilder;

use crate::chunked_array::cast::CastOptions;
#[cfg(feature = "dtype-map")]
use crate::chunked_array::logical::try_apply_map_entries;
use crate::prelude::*;

impl DataType {
    /// Reject Maps with unsupported JSON key types, including nested Maps.
    pub fn ensure_json_map_keys(&self) -> PolarsResult<()> {
        if !self.contains_map() {
            return Ok(());
        }
        self.try_visit_with(|_dtype| {
            #[cfg(feature = "dtype-map")]
            if let DataType::Map(key, _) = _dtype {
                polars_ensure!(
                    is_json_map_key(key),
                    ComputeError:
                    "JSON Map keys must be String, Categorical or Enum, got `{key}`.\n\nCast keys to String or use `Expr.map.entries` to write a list of structs."
                );
            }
            Ok(())
        })
    }

    /// The dtype a JSON reader decodes into before [`Series::from_json_decoded`].
    ///
    /// Maps become `List(Struct {key: String, value})`, Arrays become Lists, Extensions become
    /// their storage and Enum/Categorical leaves become String.
    pub fn json_decode_dtype(&self) -> DataType {
        use DataType as D;
        match self {
            #[cfg(feature = "dtype-map")]
            D::Map(_, value) => D::Map(Box::new(D::String), Box::new(value.json_decode_dtype()))
                .map_storage_dtype()
                .unwrap(),
            D::List(inner) => D::List(Box::new(inner.json_decode_dtype())),
            #[cfg(feature = "dtype-array")]
            D::Array(inner, _) => D::List(Box::new(inner.json_decode_dtype())),
            #[cfg(feature = "dtype-struct")]
            D::Struct(fields) => D::Struct(
                fields
                    .iter()
                    .map(|f| Field::new(f.name.clone(), f.dtype.json_decode_dtype()))
                    .collect(),
            ),
            #[cfg(feature = "dtype-extension")]
            D::Extension(_, storage) => storage.json_decode_dtype(),
            #[cfg(feature = "dtype-categorical")]
            D::Enum(..) | D::Categorical(..) => D::String,
            dt => dt.clone(),
        }
    }
}

#[cfg(feature = "dtype-map")]
fn is_json_map_key(dtype: &DataType) -> bool {
    match dtype {
        DataType::String => true,
        #[cfg(feature = "dtype-categorical")]
        DataType::Categorical(..) | DataType::Enum(..) => true,
        _ => false,
    }
}

impl Series {
    /// Build `target` from a series decoded as [`DataType::json_decode_dtype`].
    ///
    /// Map keys are cast to the key dtype and deduplicated with first-position/last-value
    /// semantics. With `ignore_errors`, rows with an unknown Enum key or a wrong Array width
    /// become null.
    pub fn from_json_decoded(self, target: &DataType, ignore_errors: bool) -> PolarsResult<Series> {
        target.ensure_json_map_keys()?;
        from_json_decoded_rec(&self, target, ignore_errors)
    }
}

fn cast_leaf(s: Series, target: &DataType, ignore_errors: bool) -> PolarsResult<Series> {
    if s.dtype() == target {
        return Ok(s);
    }
    let options = if ignore_errors {
        CastOptions::NonStrict
    } else {
        CastOptions::Strict
    };
    s.cast_with_options(target, options)
}

fn from_json_decoded_rec(
    series: &Series,
    target: &DataType,
    ignore_errors: bool,
) -> PolarsResult<Series> {
    if series.dtype() == target {
        return Ok(series.clone());
    }
    match target {
        #[cfg(feature = "dtype-map")]
        DataType::Map(key_dtype, value_dtype) => {
            let mut ok_keys: Option<Bitmap> = None;
            let storage = try_apply_map_entries(series.list()?, |key, value| {
                // JSON object keys are never null, so a null marks an unknown Enum label.
                let decoded = key.cast_with_options(key_dtype, CastOptions::NonStrict)?;
                if let Some(ok) = decoded.rechunk_validity().filter(|v| v.unset_bits() > 0) {
                    if !ignore_errors {
                        let idx = ok.iter().position(|ok| !ok).unwrap();
                        let key = key.str()?.get(idx).unwrap();
                        polars_bail!(
                            ComputeError:
                            "JSON object key \"{key}\" is not a valid Map key of type `{key_dtype}`"
                        );
                    }
                    ok_keys = Some(ok);
                }
                let value = from_json_decoded_rec(value, value_dtype, ignore_errors)?;
                Ok((decoded, value))
            })?
            .into_series();

            let storage = match ok_keys {
                Some(ok) => {
                    null_rows_where(&storage, |start, len| ok.null_count_range(start, len) > 0)
                },
                None => storage,
            };
            Ok(MapChunked::try_from_storage(target.clone(), storage)?.into_series())
        },
        DataType::List(inner) => {
            let ca = series.list()?;
            let values = from_json_decoded_rec(&ca.get_inner(), inner, ignore_errors)?;
            Ok(ca.with_inner_values(&values).into_series())
        },
        #[cfg(feature = "dtype-array")]
        DataType::Array(inner, width) => {
            let ca = series.list()?;
            let values = from_json_decoded_rec(&ca.get_inner(), inner, ignore_errors)?;
            let mut list = ca.with_inner_values(&values).into_series();
            if ignore_errors {
                list = null_rows_where(&list, |_, len| len != *width);
            }
            list.cast_with_options(target, CastOptions::Strict)
        },
        #[cfg(feature = "dtype-struct")]
        DataType::Struct(fields) => {
            let ca = series.struct_()?;
            // The decode dtype keeps the target's fields in order.
            let mut fields = fields.iter();
            let out = ca.try_apply_fields(|field| {
                let f = fields.next().unwrap();
                debug_assert_eq!(f.name(), field.name());
                from_json_decoded_rec(field, f.dtype(), ignore_errors)
            })?;
            Ok(out.into_series())
        },
        #[cfg(feature = "dtype-extension")]
        DataType::Extension(typ, storage) => {
            polars_ensure!(
                !storage.is_extension(),
                InvalidOperation: "cannot decode JSON into `{target}`: extension types cannot be nested directly"
            );
            Ok(from_json_decoded_rec(series, storage, ignore_errors)?.into_extension(typ.clone()))
        },
        _ => cast_leaf(series.clone(), target, ignore_errors),
    }
}

/// Null the valid rows of a list series for which `bad(start, len)` holds. `start` indexes
/// the concatenated offset windows of all chunks.
#[cfg(any(feature = "dtype-map", feature = "dtype-array"))]
fn null_rows_where(list: &Series, mut bad: impl FnMut(usize, usize) -> bool) -> Series {
    let ca = list.list().unwrap();
    let mut validity = BitmapBuilder::with_capacity(ca.len());
    let mut changed = false;
    let mut base = 0;
    for arr in ca.downcast_iter() {
        let offsets = arr.offsets();
        let first = *offsets.first() as usize;
        for row in 0..arr.len() {
            let (start, end) = offsets.start_end(row);
            let valid = arr.is_valid(row);
            let keep = valid && !bad(base + start - first, end - start);
            changed |= valid != keep;
            validity.push(keep);
        }
        base += offsets.range() as usize;
    }

    if changed {
        list.with_validity(Some(validity.freeze()))
    } else {
        list.clone()
    }
}
