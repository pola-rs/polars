use std::ops::Deref;
use std::sync::Arc;

use polars_error::{PolarsResult, polars_err};

use super::Field;
use crate::schema::{Schema, SchemaRef};

/// The uniquely named fields of a struct dtype.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct StructFields(SchemaRef);

impl StructFields {
    /// Panics on a repeated name; use [`Self::try_new`] for names from outside.
    pub fn new(fields: impl IntoIterator<Item = Field>) -> Self {
        Self(Arc::new(Schema::from_iter(fields)))
    }

    pub fn try_new(fields: impl IntoIterator<Item = Field>) -> PolarsResult<Self> {
        Schema::try_from_iter_check_duplicates_with(fields.into_iter().map(Ok), |name| {
            polars_err!(duplicate_field = name)
        })
        .map(Self::from)
    }

    pub fn as_schema(&self) -> &SchemaRef {
        &self.0
    }

    pub fn into_schema(self) -> SchemaRef {
        self.0
    }

    /// The fields to edit in place, cloned first if they are shared.
    pub fn make_mut(&mut self) -> &mut Schema {
        Arc::make_mut(&mut self.0)
    }
}

impl Deref for StructFields {
    type Target = Schema;

    fn deref(&self) -> &Schema {
        &self.0
    }
}

impl From<SchemaRef> for StructFields {
    fn from(schema: SchemaRef) -> Self {
        Self(schema)
    }
}

impl From<Schema> for StructFields {
    fn from(schema: Schema) -> Self {
        Self(Arc::new(schema))
    }
}
