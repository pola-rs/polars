//! Iceberg types, schemas and partition specs.
use polars_utils::aliases::PlHashMap;
use serde::de::value::MapAccessDeserializer;
use serde::de::{Error, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::Value as JsonValue;

use crate::iceberg::error::{IcebergResult, err_invalid_data, err_not_implemented};
use crate::iceberg::json::{self, non_null};
use crate::iceberg::resolve::type_name;
use crate::iceberg::values::initial_default_array;

pub struct PartitionSpec {
    pub fields: Vec<PartitionField>,
}

pub struct PartitionField {
    pub source_id: i32,
    pub field_id: i32,
    pub transform: Transform,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Transform {
    Identity,
    Bucket(u32),
    Truncate(u32),
    Year,
    Month,
    Day,
    Hour,
    Void,
    Other(String),
}

impl Transform {
    pub fn parse(s: &str) -> Self {
        let arg = |prefix: &str| {
            s.strip_prefix(prefix)?
                .strip_prefix('[')?
                .strip_suffix(']')?
                .trim()
                .parse()
                .ok()
        };
        match s {
            "identity" => Self::Identity,
            "year" => Self::Year,
            "month" => Self::Month,
            "day" => Self::Day,
            "hour" => Self::Hour,
            "void" => Self::Void,
            _ => {
                if let Some(n) = arg("bucket") {
                    Self::Bucket(n)
                } else if let Some(n) = arg("truncate") {
                    Self::Truncate(n)
                } else {
                    Self::Other(s.to_owned())
                }
            },
        }
    }
}

// Schema and types.

#[derive(Debug, Clone, PartialEq)]
pub enum PrimitiveType {
    Boolean,
    Int,
    Long,
    Float,
    Double,
    Decimal { precision: u32, scale: u32 },
    Date,
    Time,
    Timestamp,
    Timestamptz,
    TimestampNs,
    TimestamptzNs,
    String,
    Uuid,
    Fixed(u64),
    Binary,
    Unknown,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Type {
    Primitive(PrimitiveType),
    Struct(Vec<NestedField>),
    List {
        element_id: i32,
        element_required: bool,
        element: Box<Type>,
    },
    Map {
        key_id: i32,
        key: Box<Type>,
        value_id: i32,
        value_required: bool,
        value: Box<Type>,
    },
    /// A type the plugin does not support. [`Table::parse`] returns an error for it.
    Unsupported(String),
}

impl Type {
    fn added_in_v3(&self) -> bool {
        use PrimitiveType as P;
        matches!(
            self,
            Type::Primitive(P::TimestampNs | P::TimestamptzNs | P::Unknown) | Type::Unsupported(_)
        )
    }

    pub fn is_primitive(&self) -> bool {
        matches!(self, Type::Primitive(_))
    }

    pub fn as_primitive(&self) -> Option<&PrimitiveType> {
        match self {
            Type::Primitive(p) => Some(p),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(from = "NestedFieldJson")]
pub struct NestedField {
    pub id: i32,
    pub name: String,
    pub required: bool,
    pub field_type: Type,
    pub initial_default: Option<JsonValue>,
}

pub struct Schema {
    pub schema_id: i32,
    pub fields: Vec<NestedField>,
    /// Field ID → field, for all fields including nested ones (list elements and map keys /
    /// values are represented as fields named `element`, `key` and `value`).
    by_id: PlHashMap<i32, NestedField>,
    /// A field ID used more than once.
    duplicate_id: Option<i32>,
}

impl Schema {
    pub fn new(schema_id: i32, fields: Vec<NestedField>) -> Self {
        let mut by_id = PlHashMap::default();
        let mut duplicate_id = None;
        fn index(
            field: &NestedField,
            by_id: &mut PlHashMap<i32, NestedField>,
            duplicate_id: &mut Option<i32>,
        ) {
            if by_id.insert(field.id, field.clone()).is_some() {
                *duplicate_id = Some(field.id);
            }
            index_type(&field.field_type, by_id, duplicate_id);
        }
        fn index_type(
            ty: &Type,
            by_id: &mut PlHashMap<i32, NestedField>,
            duplicate_id: &mut Option<i32>,
        ) {
            match ty {
                Type::Primitive(_) | Type::Unsupported(_) => {},
                Type::Struct(fields) => fields.iter().for_each(|f| index(f, by_id, duplicate_id)),
                Type::List {
                    element_id,
                    element_required,
                    element,
                } => index(
                    &NestedField {
                        id: *element_id,
                        name: "element".into(),
                        required: *element_required,
                        field_type: (**element).clone(),
                        initial_default: None,
                    },
                    by_id,
                    duplicate_id,
                ),
                Type::Map {
                    key_id,
                    key,
                    value_id,
                    value_required,
                    value,
                } => {
                    index(
                        &NestedField {
                            id: *key_id,
                            name: "key".into(),
                            required: true,
                            field_type: (**key).clone(),
                            initial_default: None,
                        },
                        by_id,
                        duplicate_id,
                    );
                    index(
                        &NestedField {
                            id: *value_id,
                            name: "value".into(),
                            required: *value_required,
                            field_type: (**value).clone(),
                            initial_default: None,
                        },
                        by_id,
                        duplicate_id,
                    );
                },
            }
        }
        fields
            .iter()
            .for_each(|f| index(f, &mut by_id, &mut duplicate_id));

        Self {
            schema_id,
            fields,
            by_id,
            duplicate_id,
        }
    }

    /// Check field IDs, types, defaults and identifier fields.
    pub fn validate(&self, format_version: i64, identifier_field_ids: &[i32]) -> IcebergResult<()> {
        let invalid = |msg: String| {
            let id = self.schema_id;
            err_invalid_data(format!("invalid table metadata JSON: schema {id}: {msg}"))
        };
        if let Some(id) = self.duplicate_id {
            return Err(invalid(format!("duplicate field ID {id}")));
        }
        let mut unsupported = None;
        for field in self.by_id.values() {
            let (ty, name) = (&field.field_type, &field.name);
            if format_version < 3 && ty.added_in_v3() {
                let ty = type_name(ty);
                return Err(invalid(format!(
                    "field '{name}' (ID {}): type {ty} requires format version 3",
                    field.id,
                )));
            }
            if field.required && matches!(ty, Type::Primitive(PrimitiveType::Unknown)) {
                return Err(invalid(format!(
                    "field '{name}' (ID {}): type unknown must be optional",
                    field.id,
                )));
            }
            if let Type::Unsupported(name) = ty {
                unsupported = Some(name);
            }
            // Defaults of nested types are not supported; reading the column returns an error.
            if let Some(json) = &field.initial_default
                && (json.is_null() || ty.is_primitive() && initial_default_array(ty, json).is_err())
            {
                return Err(invalid(format!(
                    "field '{name}' (ID {}): invalid initial-default {json}",
                    field.id,
                )));
            }
        }
        if let Some(name) = unsupported {
            return Err(err_not_implemented(format!("type '{name}'")));
        }
        for id in identifier_field_ids {
            if !can_be_identifier(&self.fields, *id) {
                return Err(invalid(format!(
                    "identifier field ID {id} is not a required primitive field, or is a float or \
                     double, or is in a list, map or optional struct"
                )));
            }
        }
        Ok(())
    }

    pub fn field_by_id(&self, id: i32) -> Option<&NestedField> {
        self.by_id.get(&id)
    }

    /// All field IDs, including nested ones.
    pub fn field_ids(&self) -> impl Iterator<Item = i32> + '_ {
        self.by_id.keys().copied()
    }

    /// Top-level fields selected by name, in schema order. Unknown names are ignored.
    pub fn select(&self, names: &[String]) -> Vec<&NestedField> {
        self.fields
            .iter()
            .filter(|f| names.iter().any(|n| n == &f.name))
            .collect()
    }
}

fn can_be_identifier(fields: &[NestedField], id: i32) -> bool {
    use PrimitiveType as P;
    fields.iter().any(|f| {
        f.required
            && match &f.field_type {
                Type::Primitive(P::Float | P::Double) => false,
                Type::Primitive(_) => f.id == id,
                Type::Struct(fields) => can_be_identifier(fields, id),
                _ => false,
            }
    })
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case", remote = "Self")]
struct NestedFieldJson {
    id: i32,
    name: String,
    required: bool,
    #[serde(rename = "type")]
    field_type: Type,
    #[serde(default, deserialize_with = "non_null", rename = "doc")]
    _doc: Option<String>,
    #[serde(default, deserialize_with = "non_null")]
    initial_default: Option<JsonValue>,
}

json::deserialize_object!(NestedFieldJson);

impl From<NestedFieldJson> for NestedField {
    fn from(f: NestedFieldJson) -> Self {
        Self {
            id: f.id,
            name: f.name,
            required: f.required,
            field_type: f.field_type,
            initial_default: f.initial_default,
        }
    }
}

/// A struct, list or map, with the keys of all three.
#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
struct NestedTypeJson {
    #[serde(rename = "type")]
    nested_type: String,
    #[serde(default, deserialize_with = "non_null")]
    fields: Option<Vec<NestedField>>,
    #[serde(default, deserialize_with = "non_null")]
    element_id: Option<i32>,
    #[serde(default, deserialize_with = "non_null")]
    element_required: Option<bool>,
    #[serde(default, deserialize_with = "non_null")]
    element: Option<Box<Type>>,
    #[serde(default, deserialize_with = "non_null")]
    key_id: Option<i32>,
    #[serde(default, deserialize_with = "non_null")]
    key: Option<Box<Type>>,
    #[serde(default, deserialize_with = "non_null")]
    value_id: Option<i32>,
    #[serde(default, deserialize_with = "non_null")]
    value_required: Option<bool>,
    #[serde(default, deserialize_with = "non_null")]
    value: Option<Box<Type>>,
}

impl<'de> Deserialize<'de> for Type {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct TypeVisitor;

        impl<'de> Visitor<'de> for TypeVisitor {
            type Value = Type;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a type name or a nested type")
            }

            fn visit_str<E: Error>(self, s: &str) -> Result<Type, E> {
                parse_type_name(s).ok_or_else(|| E::custom(format_args!("invalid type '{s}'")))
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Type, A::Error> {
                fn get<T, E: Error>(field: Option<T>, name: &'static str) -> Result<T, E> {
                    field.ok_or_else(|| E::missing_field(name))
                }
                let t = NestedTypeJson::deserialize(MapAccessDeserializer::new(map))?;
                Ok(match t.nested_type.as_str() {
                    "struct" => Type::Struct(get(t.fields, "fields")?),
                    "list" => Type::List {
                        element_id: get(t.element_id, "element-id")?,
                        element_required: get(t.element_required, "element-required")?,
                        element: get(t.element, "element")?,
                    },
                    "map" => Type::Map {
                        key_id: get(t.key_id, "key-id")?,
                        key: get(t.key, "key")?,
                        value_id: get(t.value_id, "value-id")?,
                        value_required: get(t.value_required, "value-required")?,
                        value: get(t.value, "value")?,
                    },
                    other => return Err(Error::custom(format_args!("invalid type '{other}'"))),
                })
            }
        }

        d.deserialize_any(TypeVisitor)
    }
}

/// `None` for types that are not in the spec.
fn parse_type_name(s: &str) -> Option<Type> {
    use PrimitiveType as P;
    let args = |name: &str, open: char, close: char| {
        s.strip_prefix(name)?
            .strip_prefix(open)?
            .strip_suffix(close)
    };
    Some(Type::Primitive(match s {
        "boolean" => P::Boolean,
        "int" => P::Int,
        "long" => P::Long,
        "float" => P::Float,
        "double" => P::Double,
        "date" => P::Date,
        "time" => P::Time,
        "timestamp" => P::Timestamp,
        "timestamptz" => P::Timestamptz,
        "timestamp_ns" => P::TimestampNs,
        "timestamptz_ns" => P::TimestamptzNs,
        "string" => P::String,
        "uuid" => P::Uuid,
        "binary" => P::Binary,
        "unknown" => P::Unknown,
        "variant" | "geometry" | "geography" => return Some(Type::Unsupported(s.to_owned())),
        s if args("geometry", '(', ')').is_some() || args("geography", '(', ')').is_some() => {
            return Some(Type::Unsupported(s.to_owned()));
        },
        _ => {
            if let Some(args) = args("decimal", '(', ')') {
                let (precision, scale) = args.split_once(',')?;
                P::Decimal {
                    precision: precision.trim().parse().ok().filter(|p| *p <= 38)?,
                    scale: scale.trim().parse().ok()?,
                }
            } else {
                P::Fixed(args("fixed", '[', ']')?.trim().parse().ok()?)
            }
        },
    }))
}
