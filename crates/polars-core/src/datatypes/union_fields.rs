use std::ops::Deref;

use polars_arrow::array::MAX_UNION_VARIANTS;

use super::*;

/// The variants of a [`DataType::Union`].
///
/// The kernels rely on every value of this type having between 1 and [`MAX_UNION_VARIANTS`]
/// uniquely named variants, none of which is stored as `Null`, `Object` or `Unknown`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct UnionFields(Arc<Schema>);

impl UnionFields {
    pub fn try_new(fields: impl IntoIterator<Item = Field>) -> PolarsResult<Self> {
        let schema = Schema::try_from_iter_check_duplicates_with(
            fields.into_iter().map(Ok),
            |name| polars_err!(Duplicate: "Union variant name `{name}` is not unique"),
        )?;
        Self::try_from_schema(Arc::new(schema))
    }

    pub fn try_from_schema(schema: Arc<Schema>) -> PolarsResult<Self> {
        polars_ensure!(
            !schema.is_empty() && schema.len() <= MAX_UNION_VARIANTS,
            InvalidOperation: "a Union must have between 1 and {MAX_UNION_VARIANTS} variants, got {}",
            schema.len()
        );
        for dtype in schema.iter_values() {
            #[allow(unused_mut)]
            let mut storage = dtype;
            #[cfg(feature = "dtype-extension")]
            while let DataType::Extension(_, inner) = storage {
                storage = inner;
            }
            polars_ensure!(
                !(storage.is_null() || storage.is_object() || storage.is_unknown()),
                InvalidOperation: "`{dtype}` cannot be used as a Union variant dtype"
            );
        }
        Ok(Self(schema))
    }

    /// Replaces the dtype of every variant, keeping the names.
    pub fn try_map_dtypes(
        &self,
        mut f: impl FnMut(&DataType) -> PolarsResult<DataType>,
    ) -> PolarsResult<Self> {
        Self::try_from_schema(Arc::new(self.try_map_values(|fld| f(fld.dtype()))?))
    }

    /// The variants with their physical dtypes, which are valid variant dtypes.
    pub(crate) fn to_physical(&self) -> Self {
        Self(Arc::new(self.map_values(|fld| fld.dtype().to_physical())))
    }

    pub fn schema(&self) -> &Arc<Schema> {
        &self.0
    }

    pub fn into_schema(self) -> Arc<Schema> {
        self.0
    }

    /// The variant at `index`, which must be in bounds.
    pub fn variant(&self, index: usize) -> FieldRef<'_> {
        self.0.field_at(index).unwrap()
    }

    /// The variants, in order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = FieldRef<'_>> {
        self.0.iter_field_refs()
    }

    /// The dtype of [`UnionChunked::tag`]: an `Enum` of the variant names, in variant order.
    #[cfg(feature = "dtype-categorical")]
    pub fn tag_dtype(&self) -> DataType {
        let names = self.iter().map(|f| f.name().as_str());
        // Unique by construction, and at most `MAX_UNION_VARIANTS` fit in `u8`.
        DataType::from_frozen_categories(FrozenCategories::new(names).unwrap())
    }

    /// The index of the variant called `name`.
    pub fn try_index_of(&self, name: &str) -> PolarsResult<usize> {
        self.index_of(name).ok_or_else(|| {
            polars_err!(
                StructFieldNotFound: "union has no variant `{name}`; the variants are [{}]",
                self.iter().map(|f| format!("`{}`", f.name())).collect::<Vec<_>>().join(", ")
            )
        })
    }

    /// The static dtype of `ChunkedArray<UnionType>`, without variants. No union has it, so
    /// `UnionChunked::default()` is only a stand-in to replace before use.
    pub(crate) fn placeholder() -> Self {
        Self(Arc::default())
    }
}

type FieldRef<'a> = polars_schema::FieldRef<'a, DataType>;

impl Deref for UnionFields {
    type Target = Schema;

    fn deref(&self) -> &Schema {
        &self.0
    }
}

#[cfg(test)]
mod test {
    use super::*;

    fn fields(dtypes: &[(&str, DataType)]) -> Vec<Field> {
        dtypes
            .iter()
            .map(|(n, dt)| Field::new((*n).into(), dt.clone()))
            .collect()
    }

    #[test]
    fn rejects_invalid_variants() {
        assert!(UnionFields::try_new(fields(&[("a", DataType::Int64)])).is_ok());
        assert!(UnionFields::try_new(vec![]).is_err());
        let dup = fields(&[("a", DataType::Int64), ("a", DataType::String)]);
        assert!(UnionFields::try_new(dup).is_err());
        let null = fields(&[("a", DataType::Int64), ("b", DataType::Null)]);
        assert!(UnionFields::try_new(null).is_err());
        let many = (0..=MAX_UNION_VARIANTS)
            .map(|i| Field::new(format!("v{i}").into(), DataType::Int64))
            .collect::<Vec<_>>();
        assert!(UnionFields::try_new(many[1..].to_vec()).is_ok());
        assert!(UnionFields::try_new(many).is_err());
    }

    #[cfg(feature = "serde")]
    #[test]
    fn deserialize_validates() {
        let valid =
            DataType::Union(UnionFields::try_new(fields(&[("a", DataType::Int64)])).unwrap());
        let json = serde_json::to_string(&valid).unwrap();
        assert_eq!(serde_json::from_str::<DataType>(&json).unwrap(), valid);
        let dup = json.replace("]", r#",{"name":"a","dtype":"String"}]"#);
        assert!(dup != json);
        let err = serde_json::from_str::<DataType>(&dup).unwrap_err();
        assert!(err.to_string().contains("not unique"), "{err}");
    }
}
