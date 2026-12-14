//! Testing only (`testing_fail` = `malformed:<case>`): an `iceberg.v2` output that breaks one rule
//! of the contract, or is a valid edge case of one, to test the host's checks.
use std::sync::Arc;

use polars_arrow::array::{
    Array, BooleanArray, ListArray, PrimitiveArray, StructArray, new_null_array,
};
use polars_arrow::bitmap::Bitmap;
use polars_arrow::datatypes::{ArrowDataType, ExtensionType, Field, Metadata};
use polars_io_ext_ffi::iceberg_v2::ICEBERG_TYPE_KEY;

use super::{DeleteKind, DeleteRef, GroupFile, OutputGroup, Resolved};
use crate::iceberg::arrow_types::FIELD_ID_KEY;
use crate::iceberg::error::err_invalid_data;
use crate::iceberg::host::PluginResult;
use crate::iceberg::spec::{PrimitiveType, Type};

/// Break the output as `case` names, before it is converted to arrays.
pub(super) fn malform(resolved: &mut Resolved, case: &str) {
    let files = &mut resolved.files;
    let with_groups = files.equality_groups.iter().position(|g| !g.is_empty());
    let group = resolved.equality_groups.first_mut();
    let delete = |kind, path: &str| DeleteRef {
        kind,
        path: path.to_owned(),
        content_offset: None,
        size: 1,
        record_count: None,
        content_size_in_bytes: None,
    };
    match (case, with_groups, group) {
        ("group_ref_out_of_range", Some(i), Some(_)) => {
            let n = resolved.equality_groups.len() as u32;
            files.equality_groups[i].push(n);
        },
        ("group_ref_repeated", Some(i), Some(_)) => {
            let first = files.equality_groups[i][0];
            files.equality_groups[i].push(first);
        },
        ("missing_sequence_number", Some(i), Some(_)) => files.sequence_numbers[i] = None,
        ("empty_group", _, Some(group)) => group.files.clear(),
        ("empty_equality_ids", _, Some(group)) => group.equality_ids.clear(),
        ("ids_not_ascending", _, Some(group)) => {
            let first = group.equality_ids[0];
            group.equality_ids.push(first);
        },
        ("id_not_in_keys", _, Some(group)) => group.equality_ids.push(u32::MAX),
        ("path_twice_in_group", _, Some(group)) => {
            let first = group.files[0].clone();
            group.files.push(first);
        },
        // Valid: `file://C:/x` and `file:///C:/x` are distinct paths as written (rule 12).
        ("group_paths_in_two_spellings", _, Some(group)) => {
            let first = group.files[0].clone();
            group.files = ["file://C:/x.parquet", "file:///C:/x.parquet"]
                .map(|path| GroupFile {
                    path: path.into(),
                    ..first.clone()
                })
                .into();
        },
        ("unreferenced_group", _, Some(group)) => {
            let copy = OutputGroup {
                equality_ids: group.equality_ids.clone(),
                files: group.files.clone(),
            };
            resolved.equality_groups.push(copy);
        },
        ("row_count_with_equality", Some(_), _) => resolved.row_count = Some((0, 0)),
        // A struct field with a child of a type without an Arrow form.
        ("foreign_type", _, _) => {
            let with = |field: Field, metadata: &[(&str, &str)]| {
                field.with_metadata(
                    metadata
                        .iter()
                        .map(|(k, v)| ((*k).into(), (*v).into()))
                        .collect(),
                )
            };
            let child = with(
                Field::new("v".into(), ArrowDataType::Null, true),
                &[(FIELD_ID_KEY, "2147482001"), (ICEBERG_TYPE_KEY, "variant")],
            );
            let parent = with(
                Field::new("foreign".into(), ArrowDataType::Struct(vec![child]), true),
                &[(FIELD_ID_KEY, "2147482000")],
            );
            resolved.schema.push(parent);
        },
        // An extension type over binary that `iceberg.v2` does not use, without `ICEBERG:type`.
        ("unlisted_type", _, _) => {
            let dtype = ArrowDataType::Extension(Box::new(ExtensionType {
                name: "geoarrow.wkb".into(),
                inner: ArrowDataType::LargeBinary,
                metadata: None,
            }));
            let metadata = [(FIELD_ID_KEY.into(), "2147482002".into())]
                .into_iter()
                .collect();
            let field = Field::new("ext".into(), dtype, true).with_metadata(metadata);
            resolved.schema.push(field);
        },
        ("float_key", _, Some(_)) => {
            resolved.equality_keys[0].1 = Type::Primitive(PrimitiveType::Double)
        },
        // A key field of no group, with or without groups.
        ("unused_key", _, _) => resolved
            .equality_keys
            .push((i32::MAX, Type::Primitive(PrimitiveType::Long))),
        // Two rows, with a default of field `i32::MAX` if there is none.
        ("table_values_two_rows", _, _) => {
            if resolved.initial_defaults.is_empty() {
                let value = new_null_array(ArrowDataType::Int64, 1);
                resolved.initial_defaults.push((i32::MAX, value));
            }
            for (_, value) in &mut resolved.initial_defaults {
                *value = new_null_array(value.dtype().clone(), 2);
            }
        },
        ("constants_present_without_constants", _, _) if !files.paths.is_empty() => {
            files.constants_present.push((
                i32::MAX,
                BooleanArray::from_slice(vec![true; files.paths.len()]).boxed(),
            ))
        },
        ("unknown_kind", _, _) if !files.paths.is_empty() => {
            files.deletes[0].push(delete(DeleteKind::Unknown, "x"))
        },
        ("row_count_with_shared", _, _) if !files.paths.is_empty() => {
            files.deletes[0] = vec![delete(DeleteKind::PositionShared, "x")];
            resolved.row_count = Some((0, 0));
        },
        ("vector_beside_position", _, _) if !files.paths.is_empty() => {
            files.deletes[0] = vec![
                delete(DeleteKind::Position, "x"),
                delete(DeleteKind::DeletionVector, "y"),
            ]
        },
        ("two_vectors", _, _) if !files.paths.is_empty() => {
            files.deletes[0] = vec![
                delete(DeleteKind::DeletionVector, "x"),
                delete(DeleteKind::DeletionVector, "y"),
            ]
        },
        // A delete to null in `malform_arrays`.
        ("null_delete" | "null_delete_size", _, _) if !files.paths.is_empty() => {
            files.deletes[0].insert(0, delete(DeleteKind::Position, "x"))
        },
        _ => {},
    }
}

/// Give the first key field another field ID in its metadata (`key_field_id_differs`).
pub(super) fn malform_keys(case: &str, keys: &mut [Field]) {
    if case == "key_field_id_differs"
        && let Some(key) = keys.first_mut()
    {
        let mut metadata = Metadata::new();
        metadata.insert(FIELD_ID_KEY.into(), format!("{}0", key.name).into());
        key.metadata = Some(Arc::new(metadata));
    }
}

/// Null, retype or drop one value or column of the arrays as `case` names. Errors if the output
/// has no such value.
pub(super) fn malform_arrays(
    case: &str,
    files: StructArray,
    groups: StructArray,
) -> PluginResult<(StructArray, StructArray)> {
    let first_ref = |files: &StructArray| {
        let refs = child(files, "equality_groups");
        let refs = refs.as_any().downcast_ref::<ListArray<i64>>().unwrap();
        (0..refs.len())
            .map(|i| refs.offsets().start_end(i))
            .find(|(start, end)| start < end)
            .map(|(start, _)| start)
    };
    let out = match case {
        "null_deletes_list" if !files.is_empty() => {
            (map_child(&files, "deletes", |a| null_at(a, 0)), groups)
        },
        "null_delete" if !files.is_empty() => (
            map_child(&files, "deletes", |a| map_list_values(a, |v| null_at(v, 0))),
            groups,
        ),
        "null_delete_size" if !files.is_empty() => (
            map_child(&files, "deletes", |a| {
                map_list_values(a, |v| {
                    let v = v.as_any().downcast_ref::<StructArray>().unwrap();
                    map_child(v, "size", |c| null_at(c, 0)).boxed()
                })
            }),
            groups,
        ),
        "null_equality_groups_list" if !files.is_empty() => (
            map_child(&files, "equality_groups", |a| null_at(a, 0)),
            groups,
        ),
        "null_group_ref" => match first_ref(&files) {
            Some(i) => (
                map_child(&files, "equality_groups", |a| {
                    map_list_values(a, |v| null_at(v, i))
                }),
                groups,
            ),
            None => {
                return Err(err_invalid_data(format!(
                    "no value for testing case {case}"
                )));
            },
        },
        "float_group_ref" if first_ref(&files).is_some() => (
            map_child(&files, "equality_groups", |a| map_list_values(a, plus_half)),
            groups,
        ),
        "float_sequence_number" if !files.is_empty() => {
            (map_child(&files, "data_sequence_number", plus_half), groups)
        },
        "missing_deletes" => (drop_child(&files, "deletes"), groups),
        "null_group" if !groups.is_empty() => {
            let validity = null_bitmap(&groups, 0);
            (files, groups.with_validity(Some(validity)))
        },
        "null_equality_ids" if !groups.is_empty() => {
            (files, map_child(&groups, "equality_ids", |a| null_at(a, 0)))
        },
        "null_equality_id" if !groups.is_empty() => (
            files,
            map_child(&groups, "equality_ids", |a| {
                map_list_values(a, |v| null_at(v, 0))
            }),
        ),
        "float_equality_id" if !groups.is_empty() => (
            files,
            map_child(&groups, "equality_ids", |a| map_list_values(a, plus_half)),
        ),
        "null_group_files" if !groups.is_empty() => {
            (files, map_child(&groups, "files", |a| null_at(a, 0)))
        },
        "null_group_file" if !groups.is_empty() => (
            files,
            map_child(&groups, "files", |a| map_list_values(a, |v| null_at(v, 0))),
        ),
        "null_group_file_path" | "null_group_file_sequence_number" | "null_group_file_size"
            if !groups.is_empty() =>
        {
            let name = match case {
                "null_group_file_path" => "path",
                "null_group_file_sequence_number" => "data_sequence_number",
                _ => "size",
            };
            let groups = map_child(&groups, "files", |a| {
                map_list_values(a, |v| {
                    let v = v.as_any().downcast_ref::<StructArray>().unwrap();
                    map_child(v, name, |c| null_at(c, 0)).boxed()
                })
            });
            (files, groups)
        },
        // Changed before the conversion to arrays.
        "group_ref_out_of_range"
        | "group_ref_repeated"
        | "missing_sequence_number"
        | "empty_group"
        | "empty_equality_ids"
        | "ids_not_ascending"
        | "id_not_in_keys"
        | "path_twice_in_group"
        | "group_paths_in_two_spellings"
        | "unreferenced_group"
        | "row_count_with_equality"
        | "constants_present_without_constants"
        | "unknown_kind"
        | "row_count_with_shared"
        | "vector_beside_position"
        | "two_vectors"
        | "foreign_type"
        | "unlisted_type"
        | "float_key"
        | "unused_key"
        | "table_values_two_rows"
        | "key_field_id_differs" => (files, groups),
        _ => {
            return Err(err_invalid_data(format!(
                "unknown or inapplicable testing case {case:?}"
            )));
        },
    };
    Ok(out)
}

fn child<'a>(array: &'a StructArray, name: &str) -> &'a dyn Array {
    let i = array.fields().iter().position(|f| f.name == name).unwrap();
    array.values()[i].as_ref()
}

/// `array` with child `name` replaced by `f` of it, and its field typed as the new child.
fn map_child(
    array: &StructArray,
    name: &str,
    f: impl FnOnce(&dyn Array) -> Box<dyn Array>,
) -> StructArray {
    let mut fields = array.fields().to_vec();
    let mut values = array.values().to_vec();
    let i = fields.iter().position(|f| f.name == name).unwrap();
    values[i] = f(values[i].as_ref());
    fields[i] = Field::new(fields[i].name.clone(), values[i].dtype().clone(), true);
    StructArray::new(
        ArrowDataType::Struct(fields),
        array.len(),
        values,
        array.validity().cloned(),
    )
}

fn drop_child(array: &StructArray, name: &str) -> StructArray {
    let (fields, values): (Vec<Field>, Vec<Box<dyn Array>>) = array
        .fields()
        .iter()
        .cloned()
        .zip(array.values().iter().cloned())
        .filter(|(f, _)| f.name != name)
        .unzip();
    StructArray::new(
        ArrowDataType::Struct(fields),
        array.len(),
        values,
        array.validity().cloned(),
    )
}

fn map_list_values(
    array: &dyn Array,
    f: impl FnOnce(&dyn Array) -> Box<dyn Array>,
) -> Box<dyn Array> {
    let list = array.as_any().downcast_ref::<ListArray<i64>>().unwrap();
    let values = f(list.values().as_ref());
    ListArray::new(
        ListArray::<i64>::default_datatype(values.dtype().clone()),
        list.offsets().clone(),
        values,
        list.validity().cloned(),
    )
    .boxed()
}

/// Integer values as doubles, plus 0.5.
fn plus_half(array: &dyn Array) -> Box<dyn Array> {
    let values: Vec<Option<f64>> =
        if let Some(a) = array.as_any().downcast_ref::<PrimitiveArray<u32>>() {
            a.iter().map(|v| v.map(|v| f64::from(*v) + 0.5)).collect()
        } else {
            let a = array
                .as_any()
                .downcast_ref::<PrimitiveArray<i64>>()
                .unwrap();
            a.iter().map(|v| v.map(|v| *v as f64 + 0.5)).collect()
        };
    PrimitiveArray::<f64>::from(values).boxed()
}

fn null_bitmap(array: &dyn Array, i: usize) -> Bitmap {
    Bitmap::from_iter((0..array.len()).map(|j| j != i && array.is_valid(j)))
}

fn null_at(array: &dyn Array, i: usize) -> Box<dyn Array> {
    array.with_validity(Some(null_bitmap(array, i)))
}
