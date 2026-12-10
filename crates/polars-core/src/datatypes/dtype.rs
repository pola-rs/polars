use std::borrow::{Borrow, Cow};
use std::collections::BTreeMap;

use polars_arrow::datatypes::{
    DTYPE_CATEGORICAL_NEW, DTYPE_ENUM_VALUES_LEGACY, DTYPE_ENUM_VALUES_NEW, MAINTAIN_PL_TYPE,
    Metadata, PL_KEY,
};
#[cfg(feature = "dtype-array")]
use polars_utils::format_tuple;
#[cfg(any(feature = "serde-lazy", feature = "serde"))]
use serde::{Deserialize, Serialize};
pub use temporal::time_zone::TimeZone;

use super::*;
#[cfg(feature = "object")]
use crate::chunked_array::object::registry::get_object_physical_type;
#[cfg(feature = "dtype-extension")]
pub use crate::datatypes::extension::ExtensionTypeInstance;
use crate::utils::materialize_dyn_int;

pub trait MetaDataExt: IntoMetadata {
    fn pl_enum_metadata(&self) -> Option<&str> {
        let md = self.into_metadata_ref();
        let values = md
            .get(DTYPE_ENUM_VALUES_NEW)
            .or_else(|| md.get(DTYPE_ENUM_VALUES_LEGACY));
        Some(values?.as_str())
    }

    fn pl_categorical_metadata(&self) -> Option<&str> {
        // We ignore DTYPE_CATEGORICAL_LEGACY here, as we already map all
        // string-typed arrow dictionaries to the global Categories, and the
        // legacy metadata format only specifies the now-removed physical
        // ordering parameter.
        Some(
            self.into_metadata_ref()
                .get(DTYPE_CATEGORICAL_NEW)?
                .as_str(),
        )
    }

    fn maintain_type(&self) -> bool {
        let metadata = self.into_metadata_ref();
        metadata.get(PL_KEY).map(|s| s.as_str()) == Some(MAINTAIN_PL_TYPE)
    }
}

impl MetaDataExt for Metadata {}
pub trait IntoMetadata {
    #[allow(clippy::wrong_self_convention)]
    fn into_metadata_ref(&self) -> &Metadata;
}

impl IntoMetadata for Metadata {
    fn into_metadata_ref(&self) -> &Metadata {
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[cfg_attr(
    any(feature = "serde", feature = "serde-lazy"),
    derive(Serialize, Deserialize)
)]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub enum UnknownKind {
    // Hold the value to determine the concrete size.
    Int(i128),
    Float,
    // Can be Categorical or String
    Str,
    #[default]
    Any,
}

impl UnknownKind {
    pub fn materialize(&self) -> Option<DataType> {
        let dtype = match self {
            UnknownKind::Int(v) => materialize_dyn_int(*v).dtype(),
            UnknownKind::Float => DataType::Float64,
            UnknownKind::Str => DataType::String,
            UnknownKind::Any => return None,
        };
        Some(dtype)
    }
}

#[derive(Clone, strum_macros::IntoStaticStr)]
pub enum DataType {
    Boolean,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    UInt128,
    Int8,
    Int16,
    Int32,
    Int64,
    Int128,
    Float16,
    Float32,
    Float64,
    /// Fixed point decimal type optional precision and non-negative scale.
    /// This is backed by a signed 128-bit integer which allows for up to 38 significant digits.
    /// Meaning max precision is 38.
    #[cfg(feature = "dtype-decimal")]
    Decimal(usize, usize), // (precision, scale), invariant: 1 <= precision <= 38.
    /// String data
    String,
    Binary,
    BinaryOffset,
    /// A 32-bit date representing the elapsed time since UNIX epoch (1970-01-01)
    /// in days (32 bits).
    Date,
    /// A 64-bit date representing the elapsed time since UNIX epoch (1970-01-01)
    /// in the given timeunit (64 bits).
    Datetime(TimeUnit, Option<TimeZone>),
    /// 64-bit integer representing difference between times in milliseconds or nanoseconds
    Duration(TimeUnit),
    /// A 64-bit time representing the elapsed time since midnight in nanoseconds
    Time,
    /// A nested list with a fixed size in each row
    #[cfg(feature = "dtype-array")]
    Array(Box<DataType>, usize),
    /// A nested list with a variable size in each row
    List(Box<DataType>),
    /// A generic type that can be used in a `Series`
    /// &'static str can be used to determine/set inner type
    #[cfg(feature = "object")]
    Object(&'static str),
    Null,
    #[cfg(feature = "dtype-categorical")]
    Categorical(Arc<Categories>, Arc<CategoricalMapping>),
    // It is an Option, so that matching Enum/Categoricals can take the same guards.
    #[cfg(feature = "dtype-categorical")]
    Enum(Arc<FrozenCategories>, Arc<CategoricalMapping>),
    #[cfg(feature = "dtype-struct")]
    Struct(Arc<Schema>),
    /// A map from keys to values, keys are unique and non-null.
    #[cfg(feature = "dtype-map")]
    Map(Box<DataType>, Box<DataType>),
    /// A tagged union: each value belongs to exactly one of the uniquely named variants.
    #[cfg(feature = "dtype-union")]
    Union(UnionFields),
    #[cfg(feature = "dtype-extension")]
    Extension(ExtensionTypeInstance, Box<DataType>),
    // some logical types we cannot know statically, e.g. Datetime
    Unknown(UnknownKind),
}

pub trait AsRefDataType {
    fn as_ref_dtype(&self) -> &DataType;
}

impl Hash for DataType {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state)
    }
}

impl PartialEq for DataType {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        std::mem::discriminant(self) == std::mem::discriminant(other)
            && (!self.has_params() || self.eq_params(other))
    }
}

impl Eq for DataType {}

impl DataType {
    /// Indicate if this dtype variant has parameters.
    #[inline]
    fn has_params(&self) -> bool {
        use DataType::*;
        match self {
            // Types with no parameters
            UInt8 | UInt16 | UInt32 | UInt64 | UInt128 => false,
            Int8 | Int16 | Int32 | Int64 | Int128 => false,
            Float16 | Float32 | Float64 => false,
            Boolean | String | Binary | BinaryOffset => false,
            Date | Time => false,
            Null => false,

            // Types with parameters
            #[cfg(feature = "dtype-decimal")]
            Decimal(..) => true,
            Datetime(..) | Duration(..) => true,
            #[cfg(feature = "dtype-array")]
            Array(..) => true,
            List(..) => true,
            #[cfg(feature = "dtype-struct")]
            Struct(..) => true,
            #[cfg(feature = "dtype-map")]
            Map(..) => true,
            #[cfg(feature = "dtype-union")]
            Union(..) => true,
            #[cfg(feature = "dtype-categorical")]
            Categorical(..) | Enum(..) => true,
            #[cfg(feature = "object")]
            Object(..) => true,
            #[cfg(feature = "dtype-extension")]
            Extension(..) => true,
            Unknown(..) => true,
        }
    }

    /// Compares the parameters of data types of the same variant (see [`Self::has_params`]).
    /// Like `has_params`, this matches every variant, so new ones must say how they compare.
    fn eq_params(&self, other: &Self) -> bool {
        use DataType::*;
        debug_assert_eq!(std::mem::discriminant(self), std::mem::discriminant(other));
        match self {
            #[cfg(feature = "dtype-decimal")]
            Decimal(p_l, s_l) => matches!(other, Decimal(p_r, s_r) if p_l == p_r && s_l == s_r),
            Datetime(tu_l, tz_l) => {
                matches!(other, Datetime(tu_r, tz_r) if tu_l == tu_r && tz_l == tz_r)
            },
            Duration(tu_l) => matches!(other, Duration(tu_r) if tu_l == tu_r),
            #[cfg(feature = "dtype-array")]
            Array(inner_l, width_l) => {
                matches!(other, Array(inner_r, width_r) if width_l == width_r && inner_l == inner_r)
            },
            List(inner_l) => matches!(other, List(inner_r) if inner_l == inner_r),
            #[cfg(feature = "dtype-map")]
            Map(key_l, value_l) => {
                matches!(other, Map(key_r, value_r) if key_l == key_r && value_l == value_r)
            },
            #[cfg(feature = "dtype-struct")]
            Struct(fields_l) => matches!(other, Struct(fields_r) if fields_l == fields_r),
            #[cfg(feature = "dtype-union")]
            Union(fields_l) => matches!(other, Union(fields_r) if fields_l == fields_r),
            #[cfg(feature = "dtype-categorical")]
            Categorical(cats_l, _) => {
                matches!(other, Categorical(cats_r, _) if Arc::ptr_eq(cats_l, cats_r))
            },
            #[cfg(feature = "dtype-categorical")]
            Enum(fcats_l, _) => matches!(other, Enum(fcats_r, _) if Arc::ptr_eq(fcats_l, fcats_r)),
            #[cfg(feature = "object")]
            Object(name_l) => matches!(other, Object(name_r) if name_l == name_r),
            #[cfg(feature = "dtype-extension")]
            Extension(ext_l, storage_l) => matches!(other, Extension(ext_r, storage_r) if
                ext_l == ext_r && storage_l == storage_r),
            Unknown(l) => matches!(other, Unknown(r) if match (l, r) {
                (UnknownKind::Int(_), UnknownKind::Int(_)) => true,
                _ => l == r,
            }),

            // Types without parameters; `eq_params` is private and `eq` checks the
            // dtypes before calling it, so we won't reach these cases - can return true
            UInt8 | UInt16 | UInt32 | UInt64 | UInt128 | Int8 | Int16 | Int32 | Int64 | Int128
            | Float16 | Float32 | Float64 | Boolean | String | Binary | BinaryOffset | Date
            | Time | Null => true,
        }
    }
}

impl DataType {
    pub const IDX_DTYPE: Self = {
        #[cfg(not(feature = "bigidx"))]
        {
            DataType::UInt32
        }
        #[cfg(feature = "bigidx")]
        {
            DataType::UInt64
        }
    };

    pub fn pretty_format(&self) -> String {
        match self {
            #[cfg(feature = "dtype-struct")]
            Self::Struct(fields) => {
                let formatted_fields = fields
                    .iter_field_refs()
                    .map(|field| format!("{}: {}", field.name, field.dtype.pretty_format()))
                    .collect::<Vec<String>>()
                    .join(", ");
                format!("struct {{{}}}", formatted_fields)
            },
            Self::List(inner_dtype) => {
                let formatted_dtype = inner_dtype.pretty_format();
                format!("list[{}]", formatted_dtype)
            },
            #[cfg(feature = "dtype-array")]
            Self::Array(inner_dtype, size) => {
                let formatted_dtype = inner_dtype.pretty_format();
                format!("array[{}, {}]", formatted_dtype, size)
            },
            #[cfg(feature = "dtype-map")]
            Self::Map(key, value) => {
                format!("map[{}, {}]", key.pretty_format(), value.pretty_format())
            },
            #[cfg(feature = "dtype-union")]
            Self::Union(fields) => {
                let formatted_fields = fields
                    .iter_field_refs()
                    .map(|field| format!("{}: {}", field.name, field.dtype.pretty_format()))
                    .collect::<Vec<String>>()
                    .join(", ");
                format!("union[{}]", formatted_fields)
            },
            _ => {
                format!("{}", self)
            },
        }
    }

    pub fn value_within_range(&self, other: AnyValue) -> bool {
        use DataType::*;
        match self {
            UInt8 => other.extract::<u8>().is_some(),
            #[cfg(feature = "dtype-u16")]
            UInt16 => other.extract::<u16>().is_some(),
            UInt32 => other.extract::<u32>().is_some(),
            UInt64 => other.extract::<u64>().is_some(),
            #[cfg(feature = "dtype-u128")]
            UInt128 => other.extract::<u128>().is_some(),
            #[cfg(feature = "dtype-i8")]
            Int8 => other.extract::<i8>().is_some(),
            #[cfg(feature = "dtype-i16")]
            Int16 => other.extract::<i16>().is_some(),
            Int32 => other.extract::<i32>().is_some(),
            Int64 => other.extract::<i64>().is_some(),
            #[cfg(feature = "dtype-i128")]
            Int128 => other.extract::<i128>().is_some(),
            _ => false,
        }
    }

    /// A struct of `fields`, panicking on a repeated name.
    #[cfg(feature = "dtype-struct")]
    pub fn new_struct(fields: impl IntoIterator<Item = Field>) -> Self {
        Self::Struct(Arc::new(Schema::from_iter(fields)))
    }

    /// A union of `fields`, panicking if they aren't valid [`UnionFields`].
    #[cfg(feature = "dtype-union")]
    pub fn new_union(fields: impl IntoIterator<Item = Field>) -> Self {
        Self::try_new_union(fields).unwrap()
    }

    /// A union of `fields`, raising if they aren't valid [`UnionFields`].
    #[cfg(feature = "dtype-union")]
    pub fn try_new_union(fields: impl IntoIterator<Item = Field>) -> PolarsResult<Self> {
        UnionFields::try_new(fields).map(Self::Union)
    }

    /// A struct of `fields`, raising `DuplicateError` on a repeated name.
    #[cfg(feature = "dtype-struct")]
    pub fn try_new_struct(fields: impl IntoIterator<Item = Field>) -> PolarsResult<Self> {
        Self::try_struct_fields(fields).map(Self::Struct)
    }

    /// The fields of a struct dtype, raising `DuplicateError` on a repeated name.
    #[cfg(feature = "dtype-struct")]
    pub fn try_struct_fields(fields: impl IntoIterator<Item = Field>) -> PolarsResult<Arc<Schema>> {
        Schema::try_from_iter_check_duplicates_with(fields.into_iter().map(Ok), |name| {
            polars_err!(duplicate_field = name)
        })
        .map(Arc::new)
    }

    /// Struct representation of the arrow `month_day_nano_interval` type.
    #[cfg(feature = "dtype-struct")]
    pub fn _month_days_ns_struct_type() -> Self {
        let fields = vec![
            Field::new(PlSmallStr::from_static("months"), DataType::Int32),
            Field::new(PlSmallStr::from_static("days"), DataType::Int32),
            Field::new(
                PlSmallStr::from_static("nanoseconds"),
                DataType::Duration(TimeUnit::Nanoseconds),
            ),
        ];
        DataType::new_struct(fields)
    }

    /// Check if the whole dtype is known.
    pub fn is_known(&self) -> bool {
        match self {
            DataType::List(inner) => inner.is_known(),
            #[cfg(feature = "dtype-array")]
            DataType::Array(inner, _) => inner.is_known(),
            #[cfg(feature = "dtype-struct")]
            DataType::Struct(fields) => fields.iter_field_refs().all(|fld| fld.dtype.is_known()),
            #[cfg(feature = "dtype-map")]
            DataType::Map(key, value) => key.is_known() && value.is_known(),
            #[cfg(feature = "dtype-union")]
            DataType::Union(fields) => fields.iter_field_refs().all(|fld| fld.dtype.is_known()),
            DataType::Unknown(_) => false,
            _ => true,
        }
    }

    /// Materialize this datatype if it is unknown. All other datatypes
    /// are left unchanged.
    pub fn materialize_unknown(self, allow_unknown: bool) -> PolarsResult<DataType> {
        match self {
            DataType::Unknown(u) => match u.materialize() {
                Some(known) => Ok(known),
                None => {
                    if allow_unknown {
                        Ok(DataType::Unknown(u))
                    } else {
                        polars_bail!(SchemaMismatch: "failed to materialize unknown type")
                    }
                },
            },
            DataType::List(inner) => Ok(DataType::List(Box::new(
                inner.materialize_unknown(allow_unknown)?,
            ))),
            #[cfg(feature = "dtype-array")]
            DataType::Array(inner, size) => Ok(DataType::Array(
                Box::new(inner.materialize_unknown(allow_unknown)?),
                size,
            )),
            #[cfg(feature = "dtype-struct")]
            DataType::Struct(mut fields) => {
                for dtype in Arc::make_mut(&mut fields).iter_values_mut() {
                    *dtype = std::mem::replace(dtype, DataType::Null)
                        .materialize_unknown(allow_unknown)?;
                }
                Ok(DataType::Struct(fields))
            },
            #[cfg(feature = "dtype-map")]
            DataType::Map(key, value) => Ok(DataType::Map(
                Box::new(key.materialize_unknown(allow_unknown)?),
                Box::new(value.materialize_unknown(allow_unknown)?),
            )),
            #[cfg(feature = "dtype-union")]
            DataType::Union(fields) => {
                Ok(DataType::Union(fields.try_map_dtypes(|dt| {
                    dt.clone().materialize_unknown(allow_unknown)
                })?))
            },
            _ => Ok(self),
        }
    }

    #[cfg(feature = "dtype-array")]
    /// Get the full shape of a multidimensional array.
    pub fn get_shape(&self) -> Option<Vec<usize>> {
        fn get_shape_impl(dt: &DataType, shape: &mut Vec<usize>) {
            if let DataType::Array(inner, size) = dt {
                shape.push(*size);
                get_shape_impl(inner, shape);
            }
        }

        if let DataType::Array(inner, size) = self {
            let mut shape = vec![*size];
            get_shape_impl(inner, &mut shape);
            Some(shape)
        } else {
            None
        }
    }

    /// Get the inner data type of a nested type.
    #[inline]
    pub fn inner_dtype(&self) -> Option<&DataType> {
        match self {
            DataType::List(inner) => Some(inner),
            #[cfg(feature = "dtype-array")]
            DataType::Array(inner, _) => Some(inner),
            _ => None,
        }
    }

    /// Get the inner data type of a nested type.
    pub fn into_inner_dtype(self) -> Option<DataType> {
        match self {
            DataType::List(inner) => Some(*inner),
            #[cfg(feature = "dtype-array")]
            DataType::Array(inner, _) => Some(*inner),
            _ => None,
        }
    }

    /// Get the inner data type of a nested type.
    pub fn try_into_inner_dtype(self) -> PolarsResult<DataType> {
        match self {
            DataType::List(inner) => Ok(*inner),
            #[cfg(feature = "dtype-array")]
            DataType::Array(inner, _) => Ok(*inner),
            dt => polars_bail!(InvalidOperation: "cannot get inner datatype of `{dt}`"),
        }
    }

    /// Get the absolute inner data type of a nested type.
    pub fn leaf_dtype(&self) -> &DataType {
        let mut prev = self;
        while let Some(dtype) = prev.inner_dtype() {
            prev = dtype
        }
        prev
    }

    #[cfg(feature = "dtype-array")]
    /// Get the inner data type of a multidimensional array.
    pub fn array_leaf_dtype(&self) -> Option<&DataType> {
        let mut prev = self;
        match prev {
            DataType::Array(_, _) => {
                while let DataType::Array(inner, _) = &prev {
                    prev = inner;
                }
                Some(prev)
            },
            _ => None,
        }
    }

    /// Cast the leaf types of Lists/Arrays and keep the nesting.
    pub fn cast_leaf(&self, to: DataType) -> DataType {
        use DataType::*;
        match self {
            List(inner) => List(Box::new(inner.cast_leaf(to))),
            #[cfg(feature = "dtype-array")]
            Array(inner, size) => Array(Box::new(inner.cast_leaf(to)), *size),
            _ => to,
        }
    }

    /// Map all leaf types of nested dtypes (list, array, struct) using the
    /// supplied function.
    pub fn map_leaves<F: FnMut(DataType) -> DataType>(self, f: &mut F) -> DataType {
        use DataType::*;
        match self {
            List(inner) => List(Box::new(inner.map_leaves(f))),
            #[cfg(feature = "dtype-array")]
            Array(inner, size) => Array(Box::new(inner.map_leaves(f)), size),
            #[cfg(feature = "dtype-struct")]
            Struct(mut fields) => {
                for dtype in Arc::make_mut(&mut fields).iter_values_mut() {
                    *dtype = std::mem::replace(dtype, Null).map_leaves(f);
                }
                Struct(fields)
            },
            #[cfg(feature = "dtype-map")]
            Map(key, value) => Map(Box::new(key.map_leaves(f)), Box::new(value.map_leaves(f))),
            #[cfg(feature = "dtype-union")]
            Union(fields) => Union(
                fields
                    .try_map_dtypes(|dt| Ok(dt.clone().map_leaves(f)))
                    .expect("`map_leaves` produced an invalid Union variant"),
            ),
            #[cfg(feature = "dtype-extension")]
            Extension(ext, storage) => Extension(ext, Box::new(storage.map_leaves(f))),
            _ => f(self),
        }
    }

    /// Return whether the cast to `to` makes sense.
    ///
    /// If it `None`, we are not sure.
    pub fn can_cast_to(&self, to: &DataType) -> Option<bool> {
        if self == to {
            return Some(true);
        }
        if self.is_primitive_numeric() && to.is_primitive_numeric() {
            return Some(true);
        }

        if self.is_null() {
            return Some(true);
        }

        use DataType as D;
        Some(match (self, to) {
            #[cfg(feature = "dtype-categorical")]
            (D::Categorical(_, _) | D::Enum(_, _), D::Binary)
            | (D::Binary, D::Categorical(_, _) | D::Enum(_, _)) => false, // TODO @ cat-rework: why can we not cast to Binary?

            #[cfg(feature = "dtype-categorical")]
            (D::Categorical(_, _) | D::Enum(_, _), D::String)
            | (D::String, D::Categorical(_, _) | D::Enum(_, _)) => true,

            #[cfg(feature = "object")]
            (D::Object(_), D::Object(_)) => true,
            #[cfg(feature = "object")]
            (D::Object(_), _) | (_, D::Object(_)) => false,

            (D::Boolean, dt) | (dt, D::Boolean) => match dt {
                dt if dt.is_primitive_numeric() => true,
                #[cfg(feature = "dtype-decimal")]
                D::Decimal(_, _) => true,
                D::String | D::Binary => true,
                _ => false,
            },

            (D::List(from), D::List(to)) => from.can_cast_to(to)?,
            #[cfg(feature = "dtype-map")]
            (D::Map(from_key, from_value), D::Map(to_key, to_value)) => {
                // Same key rule as `MapChunked::cast_with_options`.
                from_key.matches_schema_type(to_key).is_ok() && from_value.can_cast_to(to_value)?
            },
            #[cfg(feature = "dtype-map")]
            (from @ D::Map(_, _), D::List(to)) => {
                from.map_entries_dtype().unwrap().can_cast_to(to)?
            },
            #[cfg(feature = "dtype-map")]
            (D::List(from), to @ D::Map(_, _)) => {
                from.can_cast_to(&to.map_entries_dtype().unwrap())?
            },
            #[cfg(feature = "dtype-array")]
            (D::Array(from, l_width), D::Array(to, r_width)) => {
                l_width == r_width && from.can_cast_to(to)?
            },
            #[cfg(feature = "dtype-struct")]
            (D::Struct(l_fields), D::Struct(r_fields)) => {
                if l_fields.is_empty() {
                    return Some(true);
                }

                if l_fields.len() != r_fields.len() {
                    return Some(false);
                }

                for (l, r) in l_fields.iter_field_refs().zip(r_fields.iter_field_refs()) {
                    if !l.dtype().can_cast_to(r.dtype())? {
                        return Some(false);
                    }
                }

                true
            },

            #[cfg(feature = "dtype-union")]
            (D::Union(_), _) | (_, D::Union(_)) => self.ensure_union_cast(to).is_ok(),

            // @NOTE: we are being conservative
            _ => return None,
        })
    }

    pub fn implode(self) -> DataType {
        DataType::List(Box::new(self))
    }

    /// Convert to the physical data type
    #[must_use]
    pub fn to_physical(&self) -> DataType {
        use DataType::*;
        match self {
            Date => Int32,
            Datetime(_, _) => Int64,
            Duration(_) => Int64,
            Time => Int64,
            #[cfg(feature = "dtype-decimal")]
            Decimal(_, _) => Int128,
            #[cfg(feature = "dtype-categorical")]
            Categorical(cats, _) => cats.physical().dtype(),
            #[cfg(feature = "dtype-categorical")]
            Enum(fcats, _) => fcats.physical().dtype(),
            #[cfg(feature = "dtype-array")]
            Array(dt, width) => Array(Box::new(dt.to_physical()), *width),
            List(dt) => List(Box::new(dt.to_physical())),
            #[cfg(feature = "dtype-struct")]
            Struct(fields) => {
                let first_changed = fields.iter_values().enumerate().find_map(|(i, dt)| {
                    let physical = dt.to_physical();
                    (physical != *dt).then_some((i, physical))
                });
                let Some((i, physical)) = first_changed else {
                    return self.clone();
                };
                let mut fields = fields.clone();
                let mut dtypes = Arc::make_mut(&mut fields).iter_values_mut().skip(i);
                *dtypes.next().unwrap() = physical;
                for dt in dtypes {
                    *dt = dt.to_physical();
                }
                Struct(fields)
            },
            #[cfg(feature = "dtype-map")]
            Map(_, _) => self.map_storage_dtype().unwrap().to_physical(),
            #[cfg(feature = "dtype-union")]
            // The physical dtype of a valid variant is a valid variant.
            Union(fields) => Union(fields.try_map_dtypes(|dt| Ok(dt.to_physical())).unwrap()),
            #[cfg(feature = "dtype-extension")]
            Extension(_, storage) => storage.to_physical(),
            _ => self.clone(),
        }
    }

    /// Bytes one value of this type takes, or `None` when that depends on the
    /// value.
    #[must_use]
    pub fn byte_width(&self) -> Option<f64> {
        use DataType::*;
        Some(match self {
            Null => 0.0,
            Boolean => 1.0 / 8.0,
            Int8 | UInt8 => 1.0,
            Int16 | UInt16 | Float16 => 2.0,
            Int32 | UInt32 | Float32 | Date => 4.0,
            Int64 | UInt64 | Float64 | Datetime(_, _) | Duration(_) | Time => 8.0,
            Int128 | UInt128 => 16.0,
            #[cfg(feature = "dtype-decimal")]
            Decimal(_, _) => 16.0,
            #[cfg(feature = "dtype-categorical")]
            Categorical(cats, _) => cats.physical().dtype().byte_width()?,
            #[cfg(feature = "dtype-categorical")]
            Enum(fcats, _) => fcats.physical().dtype().byte_width()?,
            #[cfg(feature = "dtype-array")]
            Array(inner, width) => inner.byte_width()? * (*width as f64),
            #[cfg(feature = "dtype-struct")]
            Struct(fields) => fields
                .iter_field_refs()
                .map(|f| f.dtype().byte_width())
                .sum::<Option<f64>>()?,
            #[cfg(feature = "dtype-extension")]
            Extension(_, storage) => storage.byte_width()?,
            _ => return None,
        })
    }

    #[must_use]
    pub fn to_storage(&self) -> DataType {
        use DataType::*;
        match self {
            #[cfg(feature = "dtype-extension")]
            Extension(_, storage) => storage.to_storage(),
            _ => self.clone(),
        }
    }

    pub fn is_supported_list_arithmetic_input(&self) -> bool {
        self.is_primitive_numeric() || self.is_bool() || self.is_null()
    }

    /// Whether `arr.dot` has a kernel for this inner dtype.
    pub fn is_supported_array_dot_input(&self) -> bool {
        use DataType::*;
        match self {
            Int8 | Int16 | Int32 | Int64 => true,
            #[cfg(feature = "dtype-i128")]
            Int128 => true,
            UInt8 | UInt16 | UInt32 | UInt64 => true,
            #[cfg(feature = "dtype-u128")]
            UInt128 => true,
            Float32 | Float64 => true,
            _ => false,
        }
    }

    /// Check if this [`DataType`] is a logical type
    pub fn is_logical(&self) -> bool {
        self != &self.to_physical()
    }

    /// Check if this [`DataType`] is a temporal type
    pub fn is_temporal(&self) -> bool {
        use DataType::*;
        matches!(self, Date | Datetime(_, _) | Duration(_) | Time)
    }

    /// Check if datatype is a primitive type. By that we mean that
    /// it is not a nested or logical type.
    pub fn is_primitive(&self) -> bool {
        self.is_primitive_numeric()
            | matches!(
                self,
                DataType::Boolean | DataType::String | DataType::Binary
            )
    }

    /// Check if this [`DataType`] is a primitive numeric type (excludes Decimal).
    pub fn is_primitive_numeric(&self) -> bool {
        self.is_float() || self.is_integer()
    }

    /// Check if this [`DataType`] is a boolean.
    #[inline]
    pub fn is_bool(&self) -> bool {
        matches!(self, DataType::Boolean)
    }

    /// Check if this [`DataType`] is a list.
    pub fn is_list(&self) -> bool {
        matches!(self, DataType::List(_))
    }

    /// Check if this [`DataType`] is an array.
    pub fn is_array(&self) -> bool {
        #[cfg(feature = "dtype-array")]
        {
            matches!(self, DataType::Array(_, _))
        }
        #[cfg(not(feature = "dtype-array"))]
        {
            false
        }
    }

    pub fn is_nested(&self) -> bool {
        match self {
            DataType::List(_) => true,
            #[cfg(feature = "dtype-array")]
            DataType::Array(_, _) => true,
            #[cfg(feature = "dtype-struct")]
            DataType::Struct(_) => true,
            #[cfg(feature = "dtype-map")]
            DataType::Map(_, _) => true,
            #[cfg(feature = "dtype-union")]
            DataType::Union(_) => true,
            #[cfg(feature = "dtype-extension")]
            DataType::Extension(_, storage) => storage.is_nested(),
            _ => false,
        }
    }

    /// Check if this [`DataType`] is a struct
    pub fn is_struct(&self) -> bool {
        #[cfg(feature = "dtype-struct")]
        {
            matches!(self, DataType::Struct(_))
        }
        #[cfg(not(feature = "dtype-struct"))]
        {
            false
        }
    }

    /// Check if this [`DataType`] is a map
    pub fn is_map(&self) -> bool {
        #[cfg(feature = "dtype-map")]
        {
            matches!(self, DataType::Map(_, _))
        }
        #[cfg(not(feature = "dtype-map"))]
        {
            false
        }
    }

    /// Check if this [`DataType`] is a union
    pub fn is_union(&self) -> bool {
        #[cfg(feature = "dtype-union")]
        {
            matches!(self, DataType::Union(_))
        }
        #[cfg(not(feature = "dtype-union"))]
        {
            false
        }
    }

    pub fn is_binary(&self) -> bool {
        matches!(self, DataType::Binary)
    }

    pub fn is_date(&self) -> bool {
        matches!(self, DataType::Date)
    }
    pub fn is_datetime(&self) -> bool {
        matches!(self, DataType::Datetime(..))
    }

    pub fn is_duration(&self) -> bool {
        matches!(self, DataType::Duration(..))
    }

    pub fn is_object(&self) -> bool {
        #[cfg(feature = "object")]
        {
            matches!(self, DataType::Object(_))
        }
        #[cfg(not(feature = "object"))]
        {
            false
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, DataType::Null)
    }

    pub fn contains_views(&self) -> bool {
        use DataType::*;
        match self {
            Binary | String => true,
            List(inner) => inner.contains_views(),
            #[cfg(feature = "dtype-array")]
            Array(inner, _) => inner.contains_views(),
            #[cfg(feature = "dtype-struct")]
            Struct(fields) => fields
                .iter_field_refs()
                .any(|field| field.dtype.contains_views()),
            #[cfg(feature = "dtype-map")]
            Map(key, value) => key.contains_views() || value.contains_views(),
            #[cfg(feature = "dtype-union")]
            Union(fields) => fields
                .iter_field_refs()
                .any(|field| field.dtype.contains_views()),
            #[cfg(feature = "dtype-extension")]
            Extension(_, storage) => storage.contains_views(),
            _ => false,
        }
    }

    pub fn contains_categoricals(&self) -> bool {
        use DataType::*;
        match self {
            #[cfg(feature = "dtype-categorical")]
            Categorical(_, _) => true,
            List(inner) => inner.contains_categoricals(),
            #[cfg(feature = "dtype-array")]
            Array(inner, _) => inner.contains_categoricals(),
            #[cfg(feature = "dtype-struct")]
            Struct(fields) => fields
                .iter_field_refs()
                .any(|field| field.dtype.contains_categoricals()),
            #[cfg(feature = "dtype-map")]
            Map(key, value) => key.contains_categoricals() || value.contains_categoricals(),
            #[cfg(feature = "dtype-union")]
            Union(fields) => fields
                .iter_field_refs()
                .any(|field| field.dtype.contains_categoricals()),
            #[cfg(feature = "dtype-extension")]
            Extension(_, storage) => storage.contains_categoricals(),
            _ => false,
        }
    }

    /// Check if this [`DataType`] is, or contains, a type with a [`TimeUnit`].
    pub fn contains_time_units(&self) -> bool {
        self.any_time_unit(|_| true)
    }

    /// Check if any (possibly nested) [`TimeUnit`] in this [`DataType`] satisfies `f`.
    fn any_time_unit(&self, f: impl Fn(TimeUnit) -> bool + Copy) -> bool {
        use DataType::*;
        match self {
            #[cfg(feature = "dtype-datetime")]
            Datetime(tu, _) => f(*tu),
            #[cfg(feature = "dtype-duration")]
            Duration(tu) => f(*tu),
            List(inner) => inner.any_time_unit(f),
            #[cfg(feature = "dtype-array")]
            Array(inner, _) => inner.any_time_unit(f),
            #[cfg(feature = "dtype-struct")]
            Struct(fields) => fields
                .iter_field_refs()
                .any(|field| field.dtype.any_time_unit(f)),
            #[cfg(feature = "dtype-map")]
            Map(key, value) => key.any_time_unit(f) || value.any_time_unit(f),
            _ => false,
        }
    }

    /// Adopt any finer [`TimeUnit`]s found at the same (possibly nested) positions in `others`,
    /// so that values of all these types can be represented without loss of precision.
    pub fn merge_finest_time_units_from(
        &mut self,
        others: impl IntoIterator<Item = impl Borrow<DataType>>,
    ) {
        let mut others = others.into_iter();
        while self.any_time_unit(|tu| tu != TimeUnit::Nanoseconds)
            && let Some(other) = others.next()
        {
            self.merge_time_units(other.borrow(), |tu, other_tu| tu.min(other_tu));
        }
    }

    /// Adopt the [`TimeUnit`]s found at the same (possibly nested) positions in `other`.
    pub fn adopt_time_units_from(&mut self, other: &DataType) {
        self.merge_time_units(other, |_, other_tu| other_tu);
    }

    /// Set each (possibly nested) [`TimeUnit`] that has a counterpart at the same position in
    /// `other` to `pick(time_unit, other_time_unit)`.
    fn merge_time_units(&mut self, other: &DataType, pick: fn(TimeUnit, TimeUnit) -> TimeUnit) {
        use DataType::*;
        match (self, other) {
            #[cfg(feature = "dtype-datetime")]
            (Datetime(tu, _), Datetime(other_tu, _)) => *tu = pick(*tu, *other_tu),
            #[cfg(feature = "dtype-duration")]
            (Duration(tu), Duration(other_tu)) => *tu = pick(*tu, *other_tu),
            (List(inner), List(other_inner)) => inner.merge_time_units(other_inner, pick),
            #[cfg(feature = "dtype-array")]
            (Array(inner, _), Array(other_inner, _)) => inner.merge_time_units(other_inner, pick),
            #[cfg(feature = "dtype-struct")]
            (Struct(fields), Struct(other_fields)) => {
                for (name, dtype) in Arc::make_mut(fields).iter_mut() {
                    if !dtype.contains_time_units() {
                        continue;
                    }
                    if let Some(other) = other_fields.get(name) {
                        dtype.merge_time_units(other, pick);
                    }
                }
            },
            #[cfg(feature = "dtype-map")]
            (Map(key, value), Map(other_key, other_value)) => {
                key.merge_time_units(other_key, pick);
                value.merge_time_units(other_value, pick);
            },
            _ => {},
        }
    }

    pub fn contains_enums(&self) -> bool {
        use DataType::*;
        match self {
            #[cfg(feature = "dtype-categorical")]
            Enum(_, _) => true,
            List(inner) => inner.contains_enums(),
            #[cfg(feature = "dtype-array")]
            Array(inner, _) => inner.contains_enums(),
            #[cfg(feature = "dtype-struct")]
            Struct(fields) => fields
                .iter_field_refs()
                .any(|field| field.dtype.contains_enums()),
            #[cfg(feature = "dtype-map")]
            Map(key, value) => key.contains_enums() || value.contains_enums(),
            #[cfg(feature = "dtype-union")]
            Union(fields) => fields
                .iter_field_refs()
                .any(|field| field.dtype.contains_enums()),
            #[cfg(feature = "dtype-extension")]
            Extension(_, storage) => storage.contains_enums(),
            _ => false,
        }
    }

    pub fn contains_objects(&self) -> bool {
        use DataType::*;
        match self {
            #[cfg(feature = "object")]
            Object(_) => true,
            List(inner) => inner.contains_objects(),
            #[cfg(feature = "dtype-array")]
            Array(inner, _) => inner.contains_objects(),
            #[cfg(feature = "dtype-struct")]
            Struct(fields) => fields
                .iter_field_refs()
                .any(|field| field.dtype.contains_objects()),
            #[cfg(feature = "dtype-map")]
            Map(key, value) => key.contains_objects() || value.contains_objects(),
            #[cfg(feature = "dtype-union")]
            Union(fields) => fields
                .iter_field_refs()
                .any(|field| field.dtype.contains_objects()),
            #[cfg(feature = "dtype-extension")]
            Extension(_, storage) => storage.contains_objects(),
            _ => false,
        }
    }

    pub fn contains_map(&self) -> bool {
        use DataType as D;
        match self {
            #[cfg(feature = "dtype-map")]
            D::Map(_, _) => true,
            D::List(inner) => inner.contains_map(),
            #[cfg(feature = "dtype-array")]
            D::Array(inner, _) => inner.contains_map(),
            #[cfg(feature = "dtype-struct")]
            D::Struct(fields) => fields
                .iter_field_refs()
                .any(|field| field.dtype.contains_map()),
            #[cfg(feature = "dtype-union")]
            D::Union(fields) => fields
                .iter_field_refs()
                .any(|field| field.dtype.contains_map()),
            #[cfg(feature = "dtype-extension")]
            D::Extension(_, storage) => storage.contains_map(),
            _ => false,
        }
    }

    pub fn contains_list_recursive(&self) -> bool {
        use DataType as D;
        match self {
            D::List(_) => true,
            #[cfg(feature = "dtype-array")]
            D::Array(inner, _) => inner.contains_list_recursive(),
            #[cfg(feature = "dtype-struct")]
            D::Struct(fields) => fields
                .iter_field_refs()
                .any(|field| field.dtype.contains_list_recursive()),
            // The storage of a Map is a list, so its offsets need the same
            // normalization a `List` needs.
            #[cfg(feature = "dtype-map")]
            D::Map(_, _) => true,
            #[cfg(feature = "dtype-union")]
            D::Union(fields) => fields
                .iter_field_refs()
                .any(|field| field.dtype.contains_list_recursive()),
            #[cfg(feature = "dtype-extension")]
            D::Extension(_, storage) => storage.contains_list_recursive(),
            _ => false,
        }
    }

    pub fn contains_unknown(&self) -> bool {
        use DataType as D;
        match self {
            D::Unknown(_) => true,
            D::List(inner) => inner.contains_unknown(),
            #[cfg(feature = "dtype-array")]
            D::Array(inner, _) => inner.contains_unknown(),
            #[cfg(feature = "dtype-struct")]
            D::Struct(fields) => fields
                .iter_field_refs()
                .any(|field| field.dtype.contains_unknown()),
            #[cfg(feature = "dtype-map")]
            D::Map(key, value) => key.contains_unknown() || value.contains_unknown(),
            #[cfg(feature = "dtype-union")]
            D::Union(fields) => fields
                .iter_field_refs()
                .any(|field| field.dtype.contains_unknown()),
            #[cfg(feature = "dtype-extension")]
            D::Extension(_, storage) => storage.contains_unknown(),
            _ => false,
        }
    }

    pub fn contains_dtype_recursive(&self, dtype: &DataType) -> bool {
        if self == dtype {
            return true;
        }
        use DataType as D;
        match self {
            D::List(inner) => inner.contains_dtype_recursive(dtype),
            #[cfg(feature = "dtype-array")]
            D::Array(inner, _) => inner.contains_dtype_recursive(dtype),
            #[cfg(feature = "dtype-struct")]
            D::Struct(fields) => fields
                .iter_field_refs()
                .any(|field| field.dtype.contains_dtype_recursive(dtype)),
            #[cfg(feature = "dtype-map")]
            D::Map(key, value) => {
                key.contains_dtype_recursive(dtype) || value.contains_dtype_recursive(dtype)
            },
            #[cfg(feature = "dtype-union")]
            D::Union(fields) => fields
                .iter_field_refs()
                .any(|field| field.dtype.contains_dtype_recursive(dtype)),
            #[cfg(feature = "dtype-extension")]
            D::Extension(_, storage) => storage.contains_dtype_recursive(dtype),
            _ => false,
        }
    }

    /// Check if type is sortable
    pub fn is_ord(&self) -> bool {
        let phys = self.to_physical();
        phys.is_primitive_numeric()
            || self.is_decimal()
            || matches!(
                phys,
                DataType::Binary | DataType::String | DataType::Boolean
            )
    }

    /// Check if this [`DataType`] is a Decimal type (of any scale/precision).
    pub fn is_decimal(&self) -> bool {
        match self {
            #[cfg(feature = "dtype-decimal")]
            DataType::Decimal(_, _) => true,
            _ => false,
        }
    }

    /// Check if this [`DataType`] is a basic floating point type (excludes Decimal).
    /// Note, this also includes `Unknown(UnknownKind::Float)`.
    #[inline]
    pub fn is_float(&self) -> bool {
        matches!(
            self,
            DataType::Float16
                | DataType::Float32
                | DataType::Float64
                | DataType::Unknown(UnknownKind::Float)
        )
    }

    /// Check if this [`DataType`] is an integer. Note, this also includes `Unknown(UnknownKind::Int)`.
    #[inline]
    pub fn is_integer(&self) -> bool {
        matches!(
            self,
            DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::Int128
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64
                | DataType::UInt128
                | DataType::Unknown(UnknownKind::Int(_))
        )
    }

    pub fn is_signed_integer(&self) -> bool {
        // allow because it cannot be replaced when object feature is activated
        matches!(
            self,
            DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 | DataType::Int128
        )
    }

    pub fn is_unsigned_integer(&self) -> bool {
        matches!(
            self,
            DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64
                | DataType::UInt128,
        )
    }

    pub fn is_string(&self) -> bool {
        matches!(self, DataType::String | DataType::Unknown(UnknownKind::Str))
    }

    pub fn is_categorical(&self) -> bool {
        #[cfg(feature = "dtype-categorical")]
        {
            matches!(self, DataType::Categorical(_, _))
        }
        #[cfg(not(feature = "dtype-categorical"))]
        {
            false
        }
    }

    pub fn is_enum(&self) -> bool {
        #[cfg(feature = "dtype-categorical")]
        {
            matches!(self, DataType::Enum(_, _))
        }
        #[cfg(not(feature = "dtype-categorical"))]
        {
            false
        }
    }

    /// Return the key and value dtypes of a `Map`, or `None` for any other dtype.
    #[cfg(feature = "dtype-map")]
    pub fn as_map(&self) -> Option<(&DataType, &DataType)> {
        match self {
            DataType::Map(key, value) => Some((key, value)),
            _ => None,
        }
    }

    /// The canonical struct dtype of a `Map` entry.
    #[cfg(feature = "dtype-map")]
    fn map_entries(key: DataType, value: DataType) -> DataType {
        DataType::new_struct([
            Field::new(MAP_KEY_NAME, key),
            Field::new(MAP_VALUE_NAME, value),
        ])
    }

    /// The `Struct {key, value}` entries dtype of this `Map`. Returns `None` for any
    /// other dtype.
    #[cfg(feature = "dtype-map")]
    pub fn map_entries_dtype(&self) -> Option<DataType> {
        self.as_map()
            .map(|(key, value)| DataType::map_entries(key.clone(), value.clone()))
    }

    /// Returns the dtype of the [`Series`] used internally to store this `Map`:
    /// `List(Struct {key, value})`. Returns `None` for any other dtype.
    ///
    /// This is intentionally separate from [`DataType::to_storage`]. Adding `Map`
    /// there would imply also unwrapping it in [`Series::to_storage`]. Python
    /// `map_elements` calls the latter, so each map row would reach the UDF as a
    /// `List(Struct)` value instead of a `dict`.
    #[cfg(feature = "dtype-map")]
    pub fn map_storage_dtype(&self) -> Option<DataType> {
        self.map_entries_dtype()
            .map(|entries| DataType::List(Box::new(entries)))
    }

    #[cfg(feature = "dtype-map")]
    pub(crate) fn map_from_key_value(key: &DataType, value: &DataType) -> PolarsResult<DataType> {
        key.ensure_valid_map_key()?;
        value.ensure_valid_map_value()?;
        Ok(DataType::Map(
            Box::new(key.clone()),
            Box::new(value.clone()),
        ))
    }

    /// The `Map` dtype whose entries are `self`, or `None` if `self` cannot be Map entries.
    ///
    /// Positional, should only be called by Arrow/Parquet readers.
    #[cfg(feature = "dtype-map")]
    pub(crate) fn map_from_positional_entries_dtype(&self) -> Option<DataType> {
        let DataType::Struct(fields) = self else {
            return None;
        };
        if fields.len() != 2 {
            return None;
        }
        let (key, value) = (fields.field_at(0)?, fields.field_at(1)?);
        DataType::map_from_key_value(key.dtype(), value.dtype()).ok()
    }

    /// The `Map` dtype whose entries are `self`, matching the `key` and `value` fields by name.
    #[cfg(feature = "dtype-map")]
    pub fn map_from_named_entries_dtype(&self) -> PolarsResult<DataType> {
        crate::chunked_array::logical::ensure_map_entries_dtype(self)?;
        let DataType::Struct(fields) = self else {
            unreachable!("map entries are a struct")
        };
        let dtype_of = |name: &PlSmallStr| fields.get(name).expect("entry fields checked above");

        DataType::map_from_key_value(dtype_of(&MAP_KEY_NAME), dtype_of(&MAP_VALUE_NAME))
    }

    /// Whether this dtype may be used as the key dtype of a `Map`.
    #[cfg(feature = "dtype-map")]
    pub fn is_valid_map_key(&self) -> bool {
        self.ensure_valid_map_key().is_ok()
    }

    #[cfg(feature = "dtype-map")]
    pub fn ensure_valid_map_key(&self) -> PolarsResult<()> {
        // A top-level Null cannot supply a non-null key; nested nulls are fine.
        polars_ensure!(
            !matches!(self, DataType::Null),
            InvalidOperation: "`{self}` cannot be used as a Map key dtype"
        );
        // Neither is supported by the row encoder.
        polars_ensure!(
            !self.contains_objects(),
            InvalidOperation: "`{self}` cannot be used as a Map key dtype: objects cannot be row-encoded"
        );
        polars_ensure!(
            !self.contains_unknown(),
            InvalidOperation: "`{self}` cannot be used as a Map key dtype: it is not materialized"
        );

        Ok(())
    }

    /// Whether this dtype may be used as the value dtype of a `Map`.
    #[cfg(feature = "dtype-map")]
    pub fn is_valid_map_value(&self) -> bool {
        self.ensure_valid_map_value().is_ok()
    }

    #[cfg(feature = "dtype-map")]
    pub fn ensure_valid_map_value(&self) -> PolarsResult<()> {
        // Map values are a `Struct` field, and a struct cannot hold objects.
        polars_ensure!(
            !self.contains_objects(),
            InvalidOperation: "`{self}` cannot be used as a Map value dtype: objects cannot be nested"
        );

        Ok(())
    }

    /// Validate the key and value dtypes of a `Map`. Errors for any other dtype.
    #[cfg(feature = "dtype-map")]
    pub fn ensure_valid_map_dtype(&self) -> PolarsResult<()> {
        let DataType::Map(key, value) = self else {
            polars_bail!(InvalidOperation: "`{self}` is not a Map dtype");
        };
        key.ensure_valid_map_key()?;
        value.ensure_valid_map_value()
    }

    /// Validate every `Map` nested in this dtype. Unlike [`Self::ensure_valid_map_dtype`],
    /// this accepts dtypes that are not a `Map` themselves.
    #[cfg(feature = "dtype-map")]
    pub fn ensure_valid_map_dtypes(&self) -> PolarsResult<()> {
        // Keep it cheap for non-Map dtypes.
        if !self.contains_map() {
            return Ok(());
        }

        self.try_visit_with(|dtype| {
            if dtype.is_map() {
                dtype.ensure_valid_map_dtype()?;
            }
            Ok(())
        })
    }

    /// Whether a cast to `to` only retypes nulls: `to` equals `self` except that `Null`s in `self`
    /// may be any dtype in `to`, and unions may reorder and add variants.
    pub fn widens_to(&self, to: &DataType) -> bool {
        use DataType as D;
        match (self, to) {
            _ if self == to => true,
            (D::Null, _) => true,
            (D::List(l), D::List(r)) => l.widens_to(r),
            #[cfg(feature = "dtype-array")]
            (D::Array(l, lw), D::Array(r, rw)) => lw == rw && l.widens_to(r),
            #[cfg(feature = "dtype-struct")]
            (D::Struct(l), D::Struct(r)) => {
                l.len() == r.len()
                    && l.iter_field_refs()
                        .zip(r.iter_field_refs())
                        .all(|(l, r)| l.name() == r.name() && l.dtype().widens_to(r.dtype()))
            },
            #[cfg(feature = "dtype-map")]
            (D::Map(lk, lv), D::Map(rk, rv)) => lk.widens_to(rk) && lv.widens_to(rv),
            #[cfg(feature = "dtype-union")]
            (D::Union(l), D::Union(r)) => l
                .iter_field_refs()
                .all(|l| r.get(l.name()).is_some_and(|r| l.dtype().widens_to(r))),
            _ => false,
        }
    }

    /// Errors if a cast from `self` to `to` involves a `Union` and is not allowed.
    ///
    /// A union casts to a union that has all its variants, by name: each variant's values are cast
    /// to its namesake's dtype, as struct fields are, unless that dtype holds a `Null`, which only
    /// takes nulls (see [`DataType::widens_to`]). `Null` casts to any dtype, and a union casts to
    /// `String` if all its variants do. Nested dtypes are checked the
    /// way `Series::cast` recurses into them, and any other cast that reaches a union is rejected,
    /// so the answer never depends on the data.
    pub fn ensure_union_cast(&self, to: &DataType) -> PolarsResult<()> {
        if !self.contains_union() && !to.contains_union() {
            return Ok(());
        }
        self.ensure_union_cast_rec(to)
    }

    fn ensure_union_cast_rec(&self, to: &DataType) -> PolarsResult<()> {
        use DataType as D;
        #[cfg(feature = "dtype-union")]
        let err = |msg: &str| polars_err!(InvalidOperation: "cannot cast `{self}` to `{to}`{msg}");
        let union_err = || {
            polars_err!(
                InvalidOperation: "cannot cast `{self}` to `{to}`: a union only casts to a union \
                with all its variants or to `String`; use `union.field`, \
                `union.match` or `pl.union_value` to convert values"
            )
        };
        match (self, to) {
            _ if self == to => Ok(()),
            (D::Null, _) => Ok(()),
            #[cfg(feature = "dtype-union")]
            (D::Union(l), D::Union(r)) => {
                for l in l.iter_field_refs() {
                    let Some(r) = r.get(l.name()) else {
                        return Err(err(&format!(
                            ": variant `{}` is not in the target; use `union.match` to drop it",
                            l.name()
                        )));
                    };
                    if l.dtype().widens_to(r) {
                        continue;
                    }
                    // `Series::cast` keeps the source's dtype where the target has a `Null`.
                    if r.contains_dtype_recursive(&D::Null) {
                        return Err(err(&format!(
                            ": variant `{}` has dtype `{}`, which only casts to a dtype without \
                             `null` or to one that equals it but for its nulls; use `union.match` \
                             to convert it",
                            l.name(),
                            l.dtype()
                        )));
                    }
                    l.dtype().ensure_union_cast_rec(r)?;
                }
                Ok(())
            },
            #[cfg(feature = "dtype-union")]
            (D::Union(fields), D::String) => {
                if let Some(f) = fields
                    .iter_field_refs()
                    .find(|f| !f.dtype().casts_to_string())
                {
                    return Err(err(&format!(
                        ": variant `{}` of dtype `{}` cannot be cast to `{to}`",
                        f.name(),
                        f.dtype()
                    )));
                }
                Ok(())
            },
            #[cfg(feature = "dtype-union")]
            (D::Union(_), _) | (_, D::Union(_)) => Err(union_err()),
            // `Series::cast` keeps the source's inner dtype for a `List(Null)` target.
            (D::List(_), D::List(r)) if r.is_null() => Ok(()),
            (D::List(l), D::List(r)) => l.ensure_union_cast_rec(r),
            #[cfg(feature = "dtype-array")]
            (D::Array(l, _), D::Array(r, _) | D::List(r)) | (D::List(l), D::Array(r, _)) => {
                l.ensure_union_cast_rec(r)
            },
            #[cfg(feature = "dtype-struct")]
            (D::Struct(l), D::Struct(r)) => {
                for r in r.iter_field_refs() {
                    if let Some(l) = l.get(r.name()) {
                        l.ensure_union_cast_rec(r.dtype())?;
                    }
                }
                Ok(())
            },
            // Formats each row.
            #[cfg(feature = "dtype-struct")]
            (D::Struct(_), D::String) => Ok(()),
            // Casts every field to `to`.
            #[cfg(feature = "dtype-struct")]
            (D::Struct(l), _) => l
                .iter_values()
                .try_for_each(|l| l.ensure_union_cast_rec(to)),
            // Map casts go through the `List(Struct {key, value})` storage, matching by name.
            #[cfg(feature = "dtype-map")]
            (D::Map(..), _) => self.map_storage_dtype().unwrap().ensure_union_cast_rec(to),
            #[cfg(feature = "dtype-map")]
            (_, D::Map(..)) => self.ensure_union_cast_rec(&to.map_storage_dtype().unwrap()),
            #[cfg(feature = "dtype-extension")]
            (_, D::Extension(_, storage)) => self.ensure_union_cast_rec(storage),
            _ if self.contains_union() || to.contains_union() => Err(union_err()),
            _ => Ok(()),
        }
    }

    /// Whether every value of this dtype can be cast to `String`.
    #[cfg(feature = "dtype-union")]
    fn casts_to_string(&self) -> bool {
        use DataType as D;
        match self {
            D::List(_) | D::Unknown(_) => false,
            #[cfg(feature = "dtype-array")]
            D::Array(..) => false,
            #[cfg(feature = "dtype-map")]
            D::Map(..) => false,
            #[cfg(feature = "object")]
            D::Object(_) => false,
            #[cfg(feature = "dtype-extension")]
            D::Extension(..) => false,
            D::Union(fields) => fields
                .iter_field_refs()
                .all(|f| f.dtype().casts_to_string()),
            _ => true,
        }
    }

    pub fn contains_union(&self) -> bool {
        use DataType as D;
        match self {
            #[cfg(feature = "dtype-union")]
            D::Union(_) => true,
            D::List(inner) => inner.contains_union(),
            #[cfg(feature = "dtype-array")]
            D::Array(inner, _) => inner.contains_union(),
            #[cfg(feature = "dtype-struct")]
            D::Struct(fields) => fields
                .iter_field_refs()
                .any(|field| field.dtype.contains_union()),
            #[cfg(feature = "dtype-map")]
            D::Map(key, value) => key.contains_union() || value.contains_union(),
            #[cfg(feature = "dtype-extension")]
            D::Extension(_, storage) => storage.contains_union(),
            _ => false,
        }
    }

    /// The Arrow dtype of the arrays Polars holds in memory for this dtype: like
    /// `self.to_physical().to_arrow(..)`, but every union is an [`ArrowDataType::LargeUnion`].
    pub fn to_physical_arrow(&self, compat_level: CompatLevel) -> ArrowDataType {
        let physical = self.to_physical();
        if !physical.contains_union() {
            return physical.to_arrow(compat_level);
        }

        fn convert(dtype: &DataType, compat_level: CompatLevel) -> ArrowDataType {
            let field = |name: PlSmallStr, dtype: &DataType| {
                ArrowField::new(name, convert(dtype, compat_level), true)
            };
            match dtype {
                #[cfg(feature = "dtype-union")]
                DataType::Union(fields) => ArrowDataType::LargeUnion(
                    fields
                        .iter_field_refs()
                        .map(|f| field(f.name().clone(), f.dtype()))
                        .collect(),
                ),
                DataType::List(inner) => {
                    ArrowDataType::LargeList(Box::new(field(LIST_VALUES_NAME, inner)))
                },
                #[cfg(feature = "dtype-array")]
                DataType::Array(inner, width) => {
                    ArrowDataType::FixedSizeList(Box::new(field(LIST_VALUES_NAME, inner)), *width)
                },
                #[cfg(feature = "dtype-struct")]
                DataType::Struct(fields) => ArrowDataType::Struct(
                    fields
                        .iter_field_refs()
                        .map(|f| field(f.name().clone(), f.dtype()))
                        .collect(),
                ),
                dt => dt.to_arrow(compat_level),
            }
        }
        convert(&physical, compat_level)
    }

    pub fn is_extension(&self) -> bool {
        #[cfg(feature = "dtype-extension")]
        {
            matches!(self, DataType::Extension(_, _))
        }
        #[cfg(not(feature = "dtype-extension"))]
        {
            false
        }
    }

    /// Convert to an Arrow Field.
    pub fn to_arrow_field(&self, name: PlSmallStr, compat_level: CompatLevel) -> ArrowField {
        let field = ArrowField::new(name, self.to_arrow(compat_level), true);

        if let Some(metadata) = self.to_arrow_field_metadata() {
            field.with_metadata(metadata)
        } else {
            field
        }
    }

    pub fn to_arrow_field_metadata(&self) -> Option<Metadata> {
        match self {
            #[cfg(feature = "dtype-categorical")]
            DataType::Enum(fcats, _map) => {
                let cats = fcats.categories();
                let strings_size: usize = cats
                    .values_iter()
                    .map(|s| (s.len() + 1).ilog10() as usize + 1 + s.len())
                    .sum();
                let mut encoded = String::with_capacity(strings_size);
                for cat in cats.values_iter() {
                    encoded.push_str(itoa::Buffer::new().format(cat.len()));
                    encoded.push(';');
                    encoded.push_str(cat);
                }
                Some(BTreeMap::from([(
                    PlSmallStr::from_static(DTYPE_ENUM_VALUES_NEW),
                    PlSmallStr::from_string(encoded),
                )]))
            },
            #[cfg(feature = "dtype-categorical")]
            DataType::Categorical(cats, _) => {
                let mut encoded = String::new();
                encoded.push_str(itoa::Buffer::new().format(cats.name().len()));
                encoded.push(';');
                encoded.push_str(cats.name());
                encoded.push_str(itoa::Buffer::new().format(cats.namespace().len()));
                encoded.push(';');
                encoded.push_str(cats.namespace());
                encoded.push_str(cats.physical().as_str());
                encoded.push(';');

                Some(BTreeMap::from([(
                    PlSmallStr::from_static(DTYPE_CATEGORICAL_NEW),
                    PlSmallStr::from_string(encoded),
                )]))
            },
            DataType::BinaryOffset => Some(BTreeMap::from([(
                PlSmallStr::from_static(PL_KEY),
                PlSmallStr::from_static(MAINTAIN_PL_TYPE),
            )])),
            #[cfg(feature = "dtype-extension")]
            DataType::Extension(_ext, storage) => storage.to_arrow_field_metadata(),
            _ => None,
        }
    }

    /// Try to get the maximum value for this datatype.
    pub fn max(&self) -> PolarsResult<Scalar> {
        use DataType::*;
        let v = match self {
            Int8 => Scalar::from(i8::MAX),
            Int16 => Scalar::from(i16::MAX),
            Int32 => Scalar::from(i32::MAX),
            Int64 => Scalar::from(i64::MAX),
            Int128 => Scalar::from(i128::MAX),
            UInt8 => Scalar::from(u8::MAX),
            UInt16 => Scalar::from(u16::MAX),
            UInt32 => Scalar::from(u32::MAX),
            UInt64 => Scalar::from(u64::MAX),
            UInt128 => Scalar::from(u128::MAX),
            Float16 => Scalar::from(pf16::INFINITY),
            Float32 => Scalar::from(f32::INFINITY),
            Float64 => Scalar::from(f64::INFINITY),
            #[cfg(feature = "dtype-time")]
            Time => Scalar::new(Time, AnyValue::Time(NS_IN_DAY - 1)),
            dt => polars_bail!(ComputeError: "cannot determine upper bound for dtype `{dt}`"),
        };
        Ok(v)
    }

    /// Try to get the minimum value for this datatype.
    pub fn min(&self) -> PolarsResult<Scalar> {
        use DataType::*;
        let v = match self {
            Int8 => Scalar::from(i8::MIN),
            Int16 => Scalar::from(i16::MIN),
            Int32 => Scalar::from(i32::MIN),
            Int64 => Scalar::from(i64::MIN),
            Int128 => Scalar::from(i128::MIN),
            UInt8 => Scalar::from(u8::MIN),
            UInt16 => Scalar::from(u16::MIN),
            UInt32 => Scalar::from(u32::MIN),
            UInt64 => Scalar::from(u64::MIN),
            UInt128 => Scalar::from(u128::MIN),
            Float16 => Scalar::from(pf16::NEG_INFINITY),
            Float32 => Scalar::from(f32::NEG_INFINITY),
            Float64 => Scalar::from(f64::NEG_INFINITY),
            #[cfg(feature = "dtype-time")]
            Time => Scalar::new(Time, AnyValue::Time(0)),
            dt => polars_bail!(ComputeError: "cannot determine lower bound for dtype `{}`", dt),
        };
        Ok(v)
    }

    /// Convert to an Arrow data type.
    #[inline]
    pub fn to_arrow(&self, compat_level: CompatLevel) -> ArrowDataType {
        self.try_to_arrow(compat_level).unwrap()
    }

    #[inline]
    pub fn try_to_arrow(&self, compat_level: CompatLevel) -> PolarsResult<ArrowDataType> {
        use DataType::*;
        match self {
            Boolean => Ok(ArrowDataType::Boolean),
            UInt8 => Ok(ArrowDataType::UInt8),
            UInt16 => Ok(ArrowDataType::UInt16),
            UInt32 => Ok(ArrowDataType::UInt32),
            UInt64 => Ok(ArrowDataType::UInt64),
            UInt128 => Ok(ArrowDataType::UInt128),
            Int8 => Ok(ArrowDataType::Int8),
            Int16 => Ok(ArrowDataType::Int16),
            Int32 => Ok(ArrowDataType::Int32),
            Int64 => Ok(ArrowDataType::Int64),
            Int128 => Ok(ArrowDataType::Int128),
            Float16 => Ok(ArrowDataType::Float16),
            Float32 => Ok(ArrowDataType::Float32),
            Float64 => Ok(ArrowDataType::Float64),
            #[cfg(feature = "dtype-decimal")]
            Decimal(precision, scale) => {
                assert!(*precision >= 1 && *precision <= 38);
                Ok(ArrowDataType::Decimal(*precision, *scale))
            },
            String => {
                let dt = if compat_level.0 >= 1 {
                    ArrowDataType::Utf8View
                } else {
                    ArrowDataType::LargeUtf8
                };
                Ok(dt)
            },
            Binary => {
                let dt = if compat_level.0 >= 1 {
                    ArrowDataType::BinaryView
                } else {
                    ArrowDataType::LargeBinary
                };
                Ok(dt)
            },
            Date => Ok(ArrowDataType::Date32),
            Datetime(unit, tz) => Ok(ArrowDataType::Timestamp(
                unit.to_arrow(),
                tz.as_deref().cloned(),
            )),
            Duration(unit) => Ok(ArrowDataType::Duration(unit.to_arrow())),
            Time => Ok(ArrowDataType::Time64(ArrowTimeUnit::Nanosecond)),
            #[cfg(feature = "dtype-array")]
            Array(dt, width) => Ok(ArrowDataType::FixedSizeList(
                Box::new(dt.to_arrow_field(LIST_VALUES_NAME, compat_level)),
                *width,
            )),
            List(dt) => Ok(ArrowDataType::LargeList(Box::new(
                dt.to_arrow_field(LIST_VALUES_NAME, compat_level),
            ))),
            Null => Ok(ArrowDataType::Null),
            #[cfg(feature = "object")]
            Object(_) => Ok(get_object_physical_type()),
            #[cfg(feature = "dtype-categorical")]
            Categorical(_, _) | Enum(_, _) => {
                let arrow_phys = match self.cat_physical().unwrap() {
                    CategoricalPhysical::U8 => IntegerType::UInt8,
                    CategoricalPhysical::U16 => IntegerType::UInt16,
                    CategoricalPhysical::U32 => IntegerType::UInt32,
                };

                let values = if compat_level.0 >= 1 {
                    ArrowDataType::Utf8View
                } else {
                    ArrowDataType::LargeUtf8
                };

                Ok(ArrowDataType::Dictionary(
                    arrow_phys,
                    Box::new(values),
                    matches!(self, Enum(_, _)),
                ))
            },
            #[cfg(feature = "dtype-struct")]
            Struct(fields) => {
                let fields = fields
                    .iter()
                    .map(|(name, dtype)| dtype.to_arrow_field(name.clone(), compat_level))
                    .collect();
                Ok(ArrowDataType::Struct(fields))
            },
            BinaryOffset => Ok(ArrowDataType::LargeBinary),
            #[cfg(feature = "dtype-union")]
            Union(fields) => {
                let fields = fields
                    .iter()
                    .map(|fld| fld.dtype().to_arrow_field(fld.name().clone(), compat_level))
                    .collect();
                Ok(ArrowDataType::Union(Box::new(
                    polars_arrow::datatypes::UnionType {
                        fields,
                        ids: None,
                        mode: polars_arrow::datatypes::UnionMode::Dense,
                    },
                )))
            },
            #[cfg(feature = "dtype-map")]
            Map(_, _) => {
                let entries = self.map_entries_dtype().unwrap();
                let mut field = entries.to_arrow_field(MAP_ENTRIES_NAME, compat_level);
                // Neither the entries field nor the key field may be nullable.
                field.is_nullable = false;
                if let ArrowDataType::Struct(fields) = &mut field.dtype {
                    fields[0].is_nullable = false;
                }
                Ok(ArrowDataType::Map(Box::new(field), false))
            },
            #[cfg(feature = "dtype-extension")]
            Extension(typ, inner) => Ok(ArrowDataType::Extension(Box::new(
                polars_arrow::datatypes::ExtensionType {
                    name: typ.name().into(),
                    inner: inner.try_to_arrow(compat_level)?,
                    metadata: typ.serialize_metadata().map(|m| m.into()),
                },
            ))),
            Unknown(kind) => {
                let dt = match kind {
                    UnknownKind::Any => ArrowDataType::Unknown,
                    UnknownKind::Float => ArrowDataType::Float64,
                    UnknownKind::Str => ArrowDataType::Utf8View,
                    UnknownKind::Int(v) => {
                        return materialize_dyn_int(*v).dtype().try_to_arrow(compat_level);
                    },
                };
                Ok(dt)
            },
        }
    }

    pub fn is_nested_null(&self) -> bool {
        use DataType::*;
        match self {
            Null => true,
            List(field) => field.is_nested_null(),
            #[cfg(feature = "dtype-array")]
            Array(field, _) => field.is_nested_null(),
            #[cfg(feature = "dtype-struct")]
            Struct(fields) => fields
                .iter_field_refs()
                .all(|fld| fld.dtype.is_nested_null()),
            #[cfg(feature = "dtype-map")]
            Map(key, value) => key.is_nested_null() && value.is_nested_null(),
            #[cfg(feature = "dtype-union")]
            Union(fields) => fields
                .iter_field_refs()
                .all(|fld| fld.dtype.is_nested_null()),
            #[cfg(feature = "dtype-extension")]
            Extension(_, storage) => storage.is_nested_null(),
            _ => false,
        }
    }

    /// Answers if this type matches the given type of a schema.
    ///
    /// Allows (nested) Null types in this type to match any type in the schema,
    /// but not vice versa. In such a case Ok(true) is returned, because a cast
    /// is necessary. If no cast is necessary Ok(false) is returned, and an
    /// error is returned if the types, container shapes, or Struct field names
    /// are incompatible.
    pub fn matches_schema_type(&self, schema_type: &DataType) -> PolarsResult<bool> {
        match (self, schema_type) {
            (DataType::List(l), DataType::List(r)) => l.matches_schema_type(r),
            #[cfg(feature = "dtype-array")]
            (DataType::Array(l, sl), DataType::Array(r, sr)) => {
                polars_ensure!(
                    sl == sr,
                    SchemaMismatch: "array widths differ: {sl} vs {sr}"
                );
                l.matches_schema_type(r)
            },
            #[cfg(feature = "dtype-struct")]
            (DataType::Struct(l), DataType::Struct(r)) => {
                if l.len() != r.len() {
                    polars_bail!(SchemaMismatch: "structs have different number of fields: {} vs {}", l.len(), r.len());
                }
                let mut must_cast = false;
                for (l, r) in l.iter_field_refs().zip(r.iter_field_refs()) {
                    polars_ensure!(
                        l.name() == r.name(),
                        SchemaMismatch: "struct field names differ: `{}` vs `{}`",
                        l.name(), r.name(),
                    );
                    must_cast |= l.dtype.matches_schema_type(r.dtype)?;
                }
                Ok(must_cast)
            },
            #[cfg(feature = "dtype-union")]
            // Not recursive: a union cast only retypes nulls, so variants must widen.
            (DataType::Union(_), DataType::Union(_)) => {
                polars_ensure!(
                    self.widens_to(schema_type),
                    SchemaMismatch: "union `{self}` does not widen to `{schema_type}`"
                );
                Ok(self != schema_type)
            },
            #[cfg(feature = "dtype-map")]
            (DataType::Map(lk, lv), DataType::Map(rk, rv)) => {
                let key_cast = lk.matches_schema_type(rk)?;
                let value_cast = lv.matches_schema_type(rv)?;
                Ok(key_cast || value_cast)
            },
            (DataType::Null, DataType::Null) => Ok(false),
            #[cfg(feature = "dtype-decimal")]
            (DataType::Decimal(p1, s1), DataType::Decimal(p2, s2)) => Ok((p1, s1) != (p2, s2)),
            // We don't allow the other way around, only if our current type is
            // null and the schema isn't we allow it.
            (DataType::Null, _) => Ok(true),
            #[cfg(feature = "dtype-categorical")]
            (DataType::Categorical(l, _), DataType::Categorical(r, _)) => {
                ensure_same_categories(l, r)?;
                Ok(false)
            },
            #[cfg(feature = "dtype-categorical")]
            (DataType::Enum(l, _), DataType::Enum(r, _)) => {
                ensure_same_frozen_categories(l, r)?;
                Ok(false)
            },

            (l, r) if l == r => Ok(false),
            (l, r) => {
                polars_bail!(SchemaMismatch: "type {:?} is incompatible with expected type {:?}", l, r)
            },
        }
    }

    #[inline]
    pub fn is_unknown(&self) -> bool {
        matches!(self, DataType::Unknown(_))
    }

    pub fn nesting_level(&self) -> usize {
        let mut level = 0;
        let mut slf = self;
        while let Some(inner_dtype) = slf.inner_dtype() {
            level += 1;
            slf = inner_dtype;
        }
        level
    }

    /// If this dtype is a Categorical or Enum, returns the physical backing type.
    #[cfg(feature = "dtype-categorical")]
    pub fn cat_physical(&self) -> PolarsResult<CategoricalPhysical> {
        match self {
            DataType::Categorical(cats, _) => Ok(cats.physical()),
            DataType::Enum(fcats, _) => Ok(fcats.physical()),
            _ => {
                polars_bail!(SchemaMismatch: "invalid dtype: expected an Enum or Categorical type, received '{:?}'", self)
            },
        }
    }

    /// If this dtype is a Categorical or Enum, returns the underlying mapping.
    #[cfg(feature = "dtype-categorical")]
    pub fn cat_mapping(&self) -> PolarsResult<&Arc<CategoricalMapping>> {
        match self {
            DataType::Categorical(_, mapping) | DataType::Enum(_, mapping) => Ok(mapping),
            _ => {
                polars_bail!(SchemaMismatch: "invalid dtype: expected an Enum or Categorical type, received '{:?}'", self)
            },
        }
    }

    #[cfg(feature = "dtype-categorical")]
    pub fn from_categories(cats: Arc<Categories>) -> Self {
        let mapping = cats.mapping();
        Self::Categorical(cats, mapping)
    }

    #[cfg(feature = "dtype-categorical")]
    pub fn from_frozen_categories(fcats: Arc<FrozenCategories>) -> Self {
        let mapping = fcats.mapping().clone();
        Self::Enum(fcats, mapping)
    }

    pub fn is_numeric(&self) -> bool {
        self.is_integer() || self.is_float() || self.is_decimal()
    }

    pub fn numeric_to_unsigned_bit_repr(&self) -> Option<DataType> {
        use DataType::*;

        Some(match self {
            Int8 | UInt8 => UInt8,
            Int16 | UInt16 | Float16 => UInt16,
            Int32 | UInt32 | Float32 => UInt32,
            Int64 | UInt64 | Float64 => UInt64,
            Int128 | UInt128 => UInt128,
            _ => return None,
        })
    }
}

impl Display for DataType {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            DataType::Null => "null",
            DataType::Boolean => "bool",
            DataType::UInt8 => "u8",
            DataType::UInt16 => "u16",
            DataType::UInt32 => "u32",
            DataType::UInt64 => "u64",
            DataType::UInt128 => "u128",
            DataType::Int8 => "i8",
            DataType::Int16 => "i16",
            DataType::Int32 => "i32",
            DataType::Int64 => "i64",
            DataType::Int128 => "i128",
            DataType::Float16 => "f16",
            DataType::Float32 => "f32",
            DataType::Float64 => "f64",
            #[cfg(feature = "dtype-decimal")]
            DataType::Decimal(p, s) => return write!(f, "decimal[{p},{s}]"),
            DataType::String => "str",
            DataType::Binary => "binary",
            DataType::BinaryOffset => "binary[offset]",
            DataType::Date => "date",
            DataType::Datetime(tu, None) => return write!(f, "datetime[{tu}]"),
            DataType::Datetime(tu, Some(tz)) => return write!(f, "datetime[{tu}, {tz}]"),
            DataType::Duration(tu) => return write!(f, "duration[{tu}]"),
            DataType::Time => "time",
            #[cfg(feature = "dtype-array")]
            DataType::Array(_, _) => {
                let tp = self.array_leaf_dtype().unwrap();

                let dims = self.get_shape().unwrap();
                let shape = if dims.len() == 1 {
                    format!("{}", dims[0])
                } else {
                    format_tuple!(dims)
                };
                return write!(f, "array[{tp}, {shape}]");
            },
            DataType::List(tp) => return write!(f, "list[{tp}]"),
            #[cfg(feature = "object")]
            DataType::Object(s) => s,
            #[cfg(feature = "dtype-categorical")]
            DataType::Categorical(_, _) => "cat",
            #[cfg(feature = "dtype-categorical")]
            DataType::Enum(_, _) => "enum",
            #[cfg(feature = "dtype-struct")]
            DataType::Struct(fields) => return write!(f, "struct[{}]", fields.len()),
            #[cfg(feature = "dtype-map")]
            DataType::Map(key, value) => return write!(f, "map[{key}, {value}]"),
            #[cfg(feature = "dtype-union")]
            DataType::Union(fields) => {
                f.write_str("union[")?;
                for (i, fld) in fields.iter_field_refs().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{}: {}", fld.name(), fld.dtype())?;
                }
                return f.write_str("]");
            },
            #[cfg(feature = "dtype-extension")]
            DataType::Extension(typ, _) => return write!(f, "ext[{}]", typ.0.dyn_display()),
            DataType::Unknown(kind) => match kind {
                UnknownKind::Any => "unknown",
                UnknownKind::Int(_) => "dyn int",
                UnknownKind::Float => "dyn float",
                UnknownKind::Str => "dyn str",
            },
        };
        f.write_str(s)
    }
}

impl std::fmt::Debug for DataType {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        use DataType::*;
        match self {
            Boolean => write!(f, "Boolean"),
            UInt8 => write!(f, "UInt8"),
            UInt16 => write!(f, "UInt16"),
            UInt32 => write!(f, "UInt32"),
            UInt64 => write!(f, "UInt64"),
            UInt128 => write!(f, "UInt128"),
            Int8 => write!(f, "Int8"),
            Int16 => write!(f, "Int16"),
            Int32 => write!(f, "Int32"),
            Int64 => write!(f, "Int64"),
            Int128 => write!(f, "Int128"),
            Float16 => write!(f, "Float16"),
            Float32 => write!(f, "Float32"),
            Float64 => write!(f, "Float64"),
            String => write!(f, "String"),
            Binary => write!(f, "Binary"),
            BinaryOffset => write!(f, "BinaryOffset"),
            Date => write!(f, "Date"),
            Time => write!(f, "Time"),
            Duration(unit) => write!(f, "Duration('{unit}')"),
            Datetime(unit, opt_tz) => {
                if let Some(tz) = opt_tz {
                    write!(f, "Datetime('{unit}', '{tz}')")
                } else {
                    write!(f, "Datetime('{unit}')")
                }
            },
            #[cfg(feature = "dtype-decimal")]
            Decimal(p, s) => write!(f, "Decimal({p}, {s})"),
            #[cfg(feature = "dtype-array")]
            Array(inner, size) => write!(f, "Array({inner:?}, {size})"),
            List(inner) => write!(f, "List({inner:?})"),
            #[cfg(feature = "dtype-struct")]
            Struct(fields) => {
                let mut first = true;
                write!(f, "Struct({{")?;
                for field in fields.iter_field_refs() {
                    if !first {
                        write!(f, ", ")?;
                    }
                    write!(f, "'{}': {:?}", field.name(), field.dtype())?;
                    first = false;
                }
                write!(f, "}})")
            },
            #[cfg(feature = "dtype-categorical")]
            Categorical(cats, _) => {
                if cats.is_global() {
                    write!(f, "Categorical")
                } else if cats.namespace().is_empty() && cats.physical() == CategoricalPhysical::U32
                {
                    write!(f, "Categorical('{}')", cats.name())
                } else {
                    write!(
                        f,
                        "Categorical('{}', '{}', {:?})",
                        cats.name(),
                        cats.namespace(),
                        cats.physical()
                    )
                }
            },
            #[cfg(feature = "dtype-categorical")]
            Enum(_, _) => write!(f, "Enum([...])"),
            #[cfg(feature = "object")]
            Object(_) => write!(f, "Object"),
            Null => write!(f, "Null"),
            #[cfg(feature = "dtype-map")]
            Map(key, value) => write!(f, "Map({key:?}, {value:?})"),
            #[cfg(feature = "dtype-union")]
            Union(fields) => {
                write!(f, "Union({{")?;
                for (i, field) in fields.iter_field_refs().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "'{}': {:?}", field.name(), field.dtype())?;
                }
                write!(f, "}})")
            },
            #[cfg(feature = "dtype-extension")]
            Extension(typ, inner) => write!(f, "Extension({}, {inner:?})", typ.0.dyn_debug()),
            Unknown(kind) => write!(f, "Unknown({kind:?})"),
        }
    }
}

pub fn merge_dtypes(left: &DataType, right: &DataType) -> PolarsResult<DataType> {
    use DataType::*;
    if left == right {
        return Ok(left.clone());
    }
    Ok(match (left, right) {
        #[cfg(feature = "dtype-categorical")]
        (Categorical(cats_l, map), Categorical(cats_r, _)) => {
            ensure_same_categories(cats_l, cats_r)?;
            Categorical(cats_l.clone(), map.clone())
        },
        #[cfg(feature = "dtype-categorical")]
        (Enum(fcats_l, map), Enum(fcats_r, _)) => {
            ensure_same_frozen_categories(fcats_l, fcats_r)?;
            Enum(fcats_l.clone(), map.clone())
        },
        (List(inner_l), List(inner_r)) => {
            let merged = merge_dtypes(inner_l, inner_r)?;
            List(Box::new(merged))
        },
        #[cfg(feature = "dtype-struct")]
        (Struct(inner_l), Struct(inner_r)) => {
            polars_ensure!(inner_l.len() == inner_r.len(), ComputeError: "cannot combine structs with differing amounts of fields ({} != {})", inner_l.len(), inner_r.len());
            let fields = inner_l.iter_field_refs().zip(inner_r.iter_field_refs()).map(|(l, r)| {
                polars_ensure!(l.name() == r.name(), ComputeError: "cannot combine structs with different fields ({} != {})", l.name(), r.name());
                let merged = merge_dtypes(l.dtype(), r.dtype())?;
                Ok(Field::new(l.name().clone(), merged))
            }).collect::<PolarsResult<Vec<_>>>()?;
            DataType::try_new_struct(fields)?
        },
        #[cfg(feature = "dtype-union")]
        (Union(inner_l), Union(inner_r)) => {
            polars_ensure!(inner_l.len() == inner_r.len(), ComputeError: "cannot combine unions with differing amounts of variants ({} != {})", inner_l.len(), inner_r.len());
            let fields = inner_l.iter_field_refs().zip(inner_r.iter_field_refs()).map(|(l, r)| {
                polars_ensure!(l.name() == r.name(), ComputeError: "cannot combine unions with different variants ({} != {})", l.name(), r.name());
                let merged = merge_dtypes(l.dtype(), r.dtype())?;
                Ok(Field::new(l.name().clone(), merged))
            }).collect::<PolarsResult<Vec<_>>>()?;
            DataType::try_new_union(fields)?
        },
        #[cfg(feature = "dtype-map")]
        (Map(key_l, value_l), Map(key_r, value_r)) => {
            polars_ensure!(key_l == key_r, ComputeError: "cannot combine maps with different key types ({key_l} != {key_r})");
            Map(key_l.clone(), Box::new(merge_dtypes(value_l, value_r)?))
        },
        #[cfg(feature = "dtype-array")]
        (Array(inner_l, width_l), Array(inner_r, width_r)) => {
            polars_ensure!(width_l == width_r, ComputeError: "widths of FixedSizeList Series are not equal");
            let merged = merge_dtypes(inner_l, inner_r)?;
            Array(Box::new(merged), *width_l)
        },
        _ => polars_bail!(ComputeError: "unable to merge datatypes"),
    })
}

fn collect_nested_types(
    dtype: &DataType,
    result: &mut PlHashSet<DataType>,
    include_compound_types: bool,
) {
    match dtype {
        DataType::List(inner) => {
            if include_compound_types {
                result.insert(dtype.clone());
            }
            collect_nested_types(inner, result, include_compound_types);
        },
        #[cfg(feature = "dtype-array")]
        DataType::Array(inner, _) => {
            if include_compound_types {
                result.insert(dtype.clone());
            }
            collect_nested_types(inner, result, include_compound_types);
        },
        #[cfg(feature = "dtype-struct")]
        DataType::Struct(fields) => {
            if include_compound_types {
                result.insert(dtype.clone());
            }
            for field in fields.iter_field_refs() {
                collect_nested_types(field.dtype(), result, include_compound_types);
            }
        },
        #[cfg(feature = "dtype-union")]
        DataType::Union(fields) => {
            if include_compound_types {
                result.insert(dtype.clone());
            }
            for dtype in fields.iter_values() {
                collect_nested_types(dtype, result, include_compound_types);
            }
        },
        #[cfg(feature = "dtype-map")]
        DataType::Map(key, value) => {
            if include_compound_types {
                result.insert(dtype.clone());
            }
            collect_nested_types(key, result, include_compound_types);
            collect_nested_types(value, result, include_compound_types);
        },
        _ => {
            result.insert(dtype.clone());
        },
    }
}

pub fn unpack_dtypes(dtype: &DataType, include_compound_types: bool) -> PlHashSet<DataType> {
    let mut result = PlHashSet::new();
    collect_nested_types(dtype, &mut result, include_compound_types);
    result
}

#[derive(Debug, Copy, Clone, Eq, PartialEq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct CompatLevel(pub(crate) u16);

impl CompatLevel {
    #[inline]
    pub const fn newest() -> CompatLevel {
        CompatLevel(1)
    }

    pub const fn oldest() -> CompatLevel {
        CompatLevel(0)
    }

    // The following methods are only used internally

    #[doc(hidden)]
    pub fn with_level(level: u16) -> PolarsResult<CompatLevel> {
        if level > CompatLevel::newest().0 {
            polars_bail!(InvalidOperation: "invalid compat level");
        }
        Ok(CompatLevel(level))
    }

    #[doc(hidden)]
    pub fn get_level(&self) -> u16 {
        self.0
    }

    /// Whether this compat level uses Utf8View/BinaryView types.
    pub fn uses_binview_types(&self) -> bool {
        *self != CompatLevel::oldest()
    }
}

impl DataType {
    pub fn visit_with(&self, mut visitor_fn: impl FnMut(&DataType)) {
        self.try_visit_with(|dtype| {
            visitor_fn(dtype);
            Ok(())
        })
        .unwrap();
    }

    pub fn try_visit_with(
        &self,
        mut visitor_fn: impl FnMut(&DataType) -> PolarsResult<()>,
    ) -> PolarsResult<()> {
        DataType::try_mutate_with(Cow::Borrowed(self), |dtype| {
            visitor_fn(dtype.as_ref()).map(|_| dtype)
        })
        .map(|_| ())
    }

    pub fn try_mutate_with<'d>(
        dtype: Cow<'d, DataType>,
        mut visitor_fn: impl FnMut(Cow<'d, DataType>) -> PolarsResult<Cow<'d, DataType>>,
    ) -> PolarsResult<Cow<'d, DataType>> {
        DtypeVisitor {
            visitor_fn: &mut visitor_fn,
        }
        .visit_rec(dtype)
    }
}

struct DtypeVisitor<'d, 'f> {
    visitor_fn: &'f mut dyn FnMut(Cow<'d, DataType>) -> PolarsResult<Cow<'d, DataType>>,
}

impl<'d, 'f> DtypeVisitor<'d, 'f> {
    fn visit_rec(&mut self, dtype: Cow<'d, DataType>) -> PolarsResult<Cow<'d, DataType>> {
        let dtype = match dtype.as_ref() {
            DataType::List(_) => match dtype {
                Cow::Owned(DataType::List(mut inner)) => {
                    self.visit_ref_mut(inner.as_mut())?;
                    Cow::Owned(DataType::List(inner))
                },
                Cow::Borrowed(DataType::List(inner)) => {
                    let ret = self.visit_rec(Cow::Borrowed(inner.as_ref()))?;

                    if std::ptr::eq(ret.as_ref(), inner.as_ref()) {
                        dtype
                    } else {
                        Cow::Owned(DataType::List(Box::new(ret.into_owned())))
                    }
                },
                _ => unreachable!(),
            },
            #[cfg(feature = "dtype-array")]
            DataType::Array(..) => match dtype {
                Cow::Owned(DataType::Array(mut inner, width)) => {
                    self.visit_ref_mut(inner.as_mut())?;
                    Cow::Owned(DataType::Array(inner, width))
                },
                Cow::Borrowed(DataType::Array(inner, width)) => {
                    let ret = self.visit_rec(Cow::Borrowed(inner.as_ref()))?;

                    if std::ptr::eq(ret.as_ref(), inner.as_ref()) {
                        dtype
                    } else {
                        Cow::Owned(DataType::Array(Box::new(ret.into_owned()), *width))
                    }
                },
                _ => unreachable!(),
            },
            #[cfg(feature = "dtype-struct")]
            DataType::Struct(_) => match dtype {
                Cow::Owned(DataType::Struct(mut fields)) => {
                    for dtype in Arc::make_mut(&mut fields).iter_values_mut() {
                        self.visit_ref_mut(dtype)?;
                    }

                    Cow::Owned(DataType::Struct(fields))
                },
                Cow::Borrowed(DataType::Struct(fields)) => match self.visit_schema(fields)? {
                    None => dtype,
                    Some(new_fields) => Cow::Owned(DataType::Struct(new_fields)),
                },
                _ => unreachable!(),
            },
            #[cfg(feature = "dtype-union")]
            DataType::Union(_) => match dtype {
                Cow::Owned(DataType::Union(fields)) => {
                    let mut fields = fields.into_schema();
                    for dtype in Arc::make_mut(&mut fields).iter_values_mut() {
                        self.visit_ref_mut(dtype)?;
                    }

                    Cow::Owned(DataType::Union(UnionFields::try_from_schema(fields)?))
                },
                Cow::Borrowed(DataType::Union(fields)) => {
                    match self.visit_schema(fields.schema())? {
                        None => dtype,
                        Some(new_fields) => {
                            Cow::Owned(DataType::Union(UnionFields::try_from_schema(new_fields)?))
                        },
                    }
                },
                _ => unreachable!(),
            },
            #[cfg(feature = "dtype-map")]
            DataType::Map(..) => match dtype {
                Cow::Owned(DataType::Map(mut key, mut value)) => {
                    self.visit_ref_mut(key.as_mut())?;
                    self.visit_ref_mut(value.as_mut())?;
                    Cow::Owned(DataType::Map(key, value))
                },
                Cow::Borrowed(DataType::Map(key, value)) => {
                    let new_key = self.visit_rec(Cow::Borrowed(key.as_ref()))?;
                    let new_value = self.visit_rec(Cow::Borrowed(value.as_ref()))?;

                    if std::ptr::eq(new_key.as_ref(), key.as_ref())
                        && std::ptr::eq(new_value.as_ref(), value.as_ref())
                    {
                        dtype
                    } else {
                        Cow::Owned(DataType::Map(
                            Box::new(new_key.into_owned()),
                            Box::new(new_value.into_owned()),
                        ))
                    }
                },
                _ => unreachable!(),
            },
            #[cfg(feature = "dtype-extension")]
            DataType::Extension(..) => match dtype {
                Cow::Owned(DataType::Extension(ext, mut storage)) => {
                    self.visit_ref_mut(storage.as_mut())?;
                    Cow::Owned(DataType::Extension(ext, storage))
                },
                Cow::Borrowed(DataType::Extension(ext, storage)) => {
                    let ret = self.visit_rec(Cow::Borrowed(storage.as_ref()))?;

                    if std::ptr::eq(ret.as_ref(), storage.as_ref()) {
                        dtype
                    } else {
                        Cow::Owned(DataType::Extension(ext.clone(), Box::new(ret.into_owned())))
                    }
                },
                _ => unreachable!(),
            },
            _ => {
                debug_assert!(!dtype.is_nested());
                dtype
            },
        };

        (self.visitor_fn)(dtype)
    }

    /// Visits borrowed fields; returns `None` if no field dtype changed.
    #[cfg(any(feature = "dtype-struct", feature = "dtype-union"))]
    fn visit_schema(&mut self, fields: &'d Arc<Schema>) -> PolarsResult<Option<Arc<Schema>>> {
        let mut first_changed = None;

        for (i, f) in fields.iter_field_refs().enumerate() {
            let ret = self.visit_rec(Cow::Borrowed(f.dtype()))?;

            if !std::ptr::eq(ret.as_ref(), f.dtype()) {
                first_changed = Some((i, ret.into_owned()));
                break;
            }
        }

        let Some((i, first)) = first_changed else {
            return Ok(None);
        };
        let mut new_fields = fields.clone();
        let mut dtypes = Arc::make_mut(&mut new_fields).iter_values_mut().skip(i);
        *dtypes.next().unwrap() = first;

        for (new_dtype, f) in dtypes.zip(fields.iter_field_refs().skip(i + 1)) {
            let ret = self.visit_rec(Cow::Borrowed(f.dtype()))?;

            if !std::ptr::eq(ret.as_ref(), f.dtype()) {
                *new_dtype = ret.into_owned();
            }
        }

        Ok(Some(new_fields))
    }

    /// `dtype` will be set to an unspecified value if this returns an error.
    fn visit_ref_mut(&mut self, dtype: &mut DataType) -> PolarsResult<()> {
        *dtype = self
            .visit_rec(Cow::Owned(std::mem::replace(dtype, DataType::Null)))?
            .into_owned();

        Ok(())
    }
}

#[cfg(feature = "dtype-categorical")]
impl From<CategoricalPhysical> for DataType {
    fn from(phys: CategoricalPhysical) -> DataType {
        match phys {
            CategoricalPhysical::U8 => DataType::UInt8,
            CategoricalPhysical::U16 => DataType::UInt16,
            CategoricalPhysical::U32 => DataType::UInt32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "dtype-array")]
    #[test]
    fn test_unpack_primitive_dtypes() {
        let inner_type = DataType::Float64;
        let array_type = DataType::Array(Box::new(inner_type), 10);
        let list_type = DataType::List(Box::new(array_type));

        let result = unpack_dtypes(&list_type, false);

        let mut expected = PlHashSet::new();
        expected.insert(DataType::Float64);

        assert_eq!(result, expected)
    }

    #[cfg(feature = "dtype-array")]
    #[test]
    fn test_unpack_compound_dtypes() {
        let inner_type = DataType::Float64;
        let array_type = DataType::Array(Box::new(inner_type), 10);
        let list_type = DataType::List(Box::new(array_type.clone()));

        let result = unpack_dtypes(&list_type, true);

        let mut expected = PlHashSet::new();
        expected.insert(list_type);
        expected.insert(array_type);
        expected.insert(DataType::Float64);

        assert_eq!(result, expected)
    }
}
