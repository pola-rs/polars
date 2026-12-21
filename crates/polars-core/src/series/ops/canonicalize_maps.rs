#[cfg(feature = "dtype-map")]
use crate::chunked_array::logical::canonicalize_map_storage;
use crate::prelude::*;

impl Series {
    /// Canonicalize all nested `Map`s bottom-up using first-position/last-value
    /// semantics. Returns `None` if unchanged.
    pub fn canonicalize_maps(&self) -> PolarsResult<Option<Series>> {
        #[cfg(feature = "dtype-map")]
        {
            canonicalize_maps_rec(self)
        }
        #[cfg(not(feature = "dtype-map"))]
        {
            Ok(None)
        }
    }
}

#[cfg(feature = "dtype-map")]
fn canonicalize_maps_rec(series: &Series) -> PolarsResult<Option<Series>> {
    if !series.dtype().contains_map() {
        return Ok(None);
    }

    match series.dtype() {
        DataType::Map(_, _) => {
            let map = series.map().unwrap();

            // Visit children first so canonicalization row-encodes normalized keys.
            let nested = canonicalize_maps_rec(map.storage())?;
            let storage = nested.as_ref().unwrap_or(map.storage());
            let changed = canonicalize_map_storage(storage)?;

            match changed.or(nested) {
                None => Ok(None),
                Some(storage) => Ok(Some(
                    unsafe { MapChunked::from_storage_unchecked(map.dtype().clone(), storage) }
                        .into_series(),
                )),
            }
        },
        DataType::List(_) => {
            let ca = series.list().unwrap();
            Ok(canonicalize_maps_rec(&ca.get_inner())?
                .map(|values| ca.with_inner_values(&values).into_series()))
        },
        #[cfg(feature = "dtype-array")]
        DataType::Array(_, _) => {
            let ca = series.array().unwrap();
            Ok(canonicalize_maps_rec(&ca.get_inner())?
                .map(|values| ca.with_inner_values(&values).into_series()))
        },
        #[cfg(feature = "dtype-struct")]
        DataType::Struct(_) => {
            let ca = series.struct_().unwrap();

            // Avoid rebuilding the struct when no field changes.
            let fields = ca.fields_as_series();
            let mut new_fields = Vec::with_capacity(fields.len());
            let mut changed = false;
            for field in &fields {
                let new_field = canonicalize_maps_rec(field)?;
                changed |= new_field.is_some();
                new_fields.push(new_field);
            }

            if !changed {
                return Ok(None);
            }

            // `try_apply_fields` preserves the outer validity.
            let mut new_fields = new_fields.into_iter();
            let out = ca.try_apply_fields(|field| {
                Ok(new_fields.next().unwrap().unwrap_or_else(|| field.clone()))
            })?;

            Ok(Some(out.into_series()))
        },
        #[cfg(feature = "dtype-union")]
        DataType::Union(fields) => {
            use polars_arrow::array::LargeUnionArray;

            let ca = series.union().unwrap();
            let mut chunks = None;
            for (i, arr) in ca.downcast_iter().enumerate() {
                let mut children = None;
                for (j, field) in fields.iter().enumerate() {
                    if !field.dtype().contains_map() {
                        continue;
                    }
                    // SAFETY: the child has the physical dtype of its variant.
                    let child = unsafe {
                        Series::from_chunks_and_dtype_unchecked(
                            field.name().clone(),
                            vec![arr.fields()[j].clone()],
                            field.dtype(),
                        )
                    };
                    if let Some(new) = canonicalize_maps_rec(&child)? {
                        children.get_or_insert_with(|| arr.fields().to_vec())[j] =
                            new.rechunk().chunks()[0].clone();
                    }
                }
                if let Some(children) = children {
                    // SAFETY: canonicalization preserves child lengths, dtypes and validity.
                    let new = unsafe {
                        LargeUnionArray::new_unchecked(
                            arr.dtype().clone(),
                            arr.types().clone(),
                            arr.offsets().clone(),
                            children,
                            arr.validity().cloned(),
                        )
                    };
                    chunks.get_or_insert_with(|| ca.chunks().to_vec())[i] = new.boxed();
                }
            }
            // SAFETY: only nested Map entries changed.
            Ok(chunks.map(|chunks| unsafe {
                Series::from_chunks_and_dtype_unchecked(
                    series.name().clone(),
                    chunks,
                    series.dtype(),
                )
            }))
        },
        #[cfg(feature = "dtype-extension")]
        DataType::Extension(typ, _) => Ok(canonicalize_maps_rec(series.ext().unwrap().storage())?
            .map(|s| s.into_extension(typ.clone()))),
        _ => Ok(None),
    }
}
