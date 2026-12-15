use std::borrow::Cow;
use std::ops::Deref;
use std::sync::Mutex;

use either::Either;
use polars_arrow::datatypes::ArrowSchemaRef;
use polars_core::prelude::*;
use polars_error::feature_gated;
use polars_utils::idx_vec::UnitVec;
use polars_utils::{format_pl_smallstr, unitvec};
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::prelude::*;

impl DslPlan {
    // Warning! This should not be used on the DSL internally.
    // All schema resolving should be done during conversion to [`IR`].

    /// Compute the schema. This requires conversion to [`IR`] and type-resolving.
    pub fn compute_schema(&self) -> PolarsResult<Arc<Schema>> {
        let mut lp_arena = Default::default();
        let mut expr_arena = Default::default();
        let node = to_alp(
            self.clone(),
            &mut expr_arena,
            &mut lp_arena,
            &mut OptFlags::schema_only(),
        )?;

        Ok(lp_arena.get(node).schema(&lp_arena).into_owned())
    }
}

#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct FileInfo {
    /// Schema of the physical file.
    ///
    /// Notes:
    /// - Does not include logical columns like `include_file_path` and row index.
    /// - Always includes all hive columns.
    pub schema: Arc<Schema>,
    /// Stores the schema used for the reader, as the main schema can contain
    /// extra hive columns.
    pub reader_schema: Option<Either<ArrowSchemaRef, Arc<Schema>>>,
    /// Plan-time statistics of the source.
    #[cfg_attr(feature = "serde", serde(default))]
    pub stats: ScanStats,
}

impl FileInfo {
    /// Constructs a new [`FileInfo`].
    pub fn new(
        schema: Arc<Schema>,
        reader_schema: Option<Either<ArrowSchemaRef, Arc<Schema>>>,
        stats: ScanStats,
    ) -> Self {
        Self {
            schema,
            reader_schema,
            stats,
        }
    }

    /// Merge the [`Schema`] of a [`HivePartitions`] with the schema of this [`FileInfo`].
    pub fn update_schema_with_hive_schema(&mut self, hive_schema: Arc<Schema>) {
        let schema = Arc::make_mut(&mut self.schema);

        for field in hive_schema.iter_fields() {
            if let Some(existing) = schema.get_mut(&field.name) {
                *existing = field.dtype().clone();
            } else {
                schema
                    .insert_at_index(schema.len(), field.name, field.dtype.clone())
                    .unwrap();
            }
        }
    }

    pub fn iter_reader_schema_names(
        &self,
    ) -> Option<impl '_ + ExactSizeIterator<Item = &PlSmallStr>> {
        let reader_schema = self.reader_schema.as_ref()?;

        let len = match reader_schema {
            Either::Left(v) => v.len(),
            Either::Right(v) => v.len(),
        };

        Some((0..len).map(move |i| match reader_schema {
            Either::Left(v) => v.get_at_index(i).unwrap().0,
            Either::Right(v) => v.get_at_index(i).unwrap().0,
        }))
    }
}

pub(crate) fn det_join_schema(
    schema_left: &Arc<Schema>,
    schema_right: &Arc<Schema>,
    options: &JoinOptionsIR,
) -> PolarsResult<Arc<Schema>> {
    let condition = &options.options;

    match &options.args.how {
        // semi and anti joins are just filtering operations
        // the schema will never change.
        #[cfg(feature = "semi_anti_join")]
        JoinType::Semi | JoinType::Anti => Ok(schema_left.clone()),
        // Right-join with coalesce enabled will coalesce LHS columns into RHS columns (i.e. LHS columns
        // are removed). This is the opposite of what a left join does so it has its own codepath.
        //
        // E.g. df(cols=[A, B]).right_join(df(cols=[A, B]), on=A, coalesce=True)
        //
        // will result in
        //
        // df(cols=[B, A, B_right])
        JoinType::Right if options.args.should_coalesce() => {
            let left_output_names = join_left_output_names(schema_left, schema_right, options)?;
            let right_output_names = join_right_output_names(schema_left, schema_right, options)?;

            let mut new_schema = Schema::with_capacity(schema_left.len() + schema_right.len());

            // Columns from left, excluding those used as join keys.
            for ((name, dtype), output_name) in schema_left.iter().zip(left_output_names) {
                let Some(output_name) = output_name else {
                    continue;
                };
                let suffixed = output_name != *name;
                new_schema
                    .try_insert(output_name.clone(), dtype.clone())
                    .map_err(|e| {
                        if suffixed {
                            join_suffix_duplicate_help_msg(&output_name)
                        } else {
                            e
                        }
                    })?;
            }

            // Columns from right.
            for ((name, dtype), output_name) in schema_right.iter().zip(right_output_names) {
                let output_name = output_name.unwrap();
                let suffixed = output_name != *name;
                new_schema
                    .try_insert(output_name.clone(), dtype.clone())
                    .map_err(|e| {
                        if suffixed {
                            join_suffix_duplicate_help_msg(&output_name)
                        } else {
                            e
                        }
                    })?;
            }

            Ok(Arc::new(new_schema))
        },
        _ => {
            let left_output_names = join_left_output_names(schema_left, schema_right, options)?;
            let right_output_names = join_right_output_names(schema_left, schema_right, options)?;

            let mut new_schema = Schema::with_capacity(schema_left.len() + schema_right.len());
            for ((name, dtype), output_name) in schema_left.iter().zip(left_output_names) {
                let Some(output_name) = output_name else {
                    continue;
                };
                let suffixed = output_name != *name;
                new_schema
                    .try_insert(output_name.clone(), dtype.clone())
                    .map_err(|e| {
                        if suffixed {
                            join_suffix_duplicate_help_msg(&output_name)
                        } else {
                            e
                        }
                    })?;
            }

            for ((name, dtype), output_name) in schema_right.iter().zip(right_output_names) {
                let Some(output_name) = output_name else {
                    continue;
                };
                let suffixed = output_name != *name;
                new_schema
                    .try_insert(output_name.clone(), dtype.clone())
                    .map_err(|e| {
                        if suffixed {
                            join_suffix_duplicate_help_msg(&output_name)
                        } else {
                            e
                        }
                    })?;
            }

            Ok(Arc::new(new_schema))
        },
    }
}

/// The name each left column of a join comes out under, in the left schema's
/// order; `None` for one coalesced into the right key column (in a coalescing right join).
pub(crate) fn join_left_output_names(
    schema_left: &Schema,
    schema_right: &Schema,
    options: &JoinOptionsIR,
) -> PolarsResult<Vec<Option<PlSmallStr>>> {
    if options.args.how.is_semi_anti() {
        return Ok(schema_left
            .iter_names()
            .map(|name| Some(name.clone()))
            .collect());
    }

    let lsuffix = options.args.lsuffix();
    if options.args.should_coalesce() && matches!(options.args.how, JoinType::Right) {
        let join_on_left: PlIndexSet<_> =
            options.options.left_on().map(|e| e.output_name()).collect();
        return Ok(schema_left
            .iter_names()
            .map(|name| {
                if join_on_left.contains(name) {
                    None
                } else if let Some(ls) = lsuffix
                    && schema_right.contains(name)
                {
                    Some(format_pl_smallstr!("{name}{ls}"))
                } else {
                    Some(name.clone())
                }
            })
            .collect());
    }

    let Some(ls) = lsuffix else {
        return Ok(schema_left
            .iter_names()
            .map(|name| Some(name.clone()))
            .collect());
    };

    let right_output_names = join_right_output_names(schema_left, schema_right, options)?;
    let kept_right_inputs: PlHashSet<&str> = schema_right
        .iter_names()
        .zip(right_output_names.iter())
        .filter_map(|(name, out)| out.as_ref().map(|_| name.as_str()))
        .collect();

    Ok(schema_left
        .iter_names()
        .map(|name| {
            Some(if kept_right_inputs.contains(name.as_str()) {
                format_pl_smallstr!("{name}{ls}")
            } else {
                name.clone()
            })
        })
        .collect())
}

/// The name each right column of a join comes out under, in the right schema's
/// order; `None` for one coalesced into the left key column.
pub(crate) fn join_right_output_names(
    schema_left: &Schema,
    schema_right: &Schema,
    options: &JoinOptionsIR,
) -> PolarsResult<Vec<Option<PlSmallStr>>> {
    let condition = &options.options;
    let is_coalesced = options.args.should_coalesce();
    let rsuffix = options.args.rsuffix();

    if is_coalesced && matches!(options.args.how, JoinType::Right) {
        let join_on_left: PlIndexSet<_> = condition.left_on().map(|e| e.output_name()).collect();
        return Ok(schema_right
            .iter_names()
            .map(|name| {
                Some(
                    if let Some(rs) = rsuffix
                        && schema_left.contains(name)
                        && !join_on_left.contains(name)
                    {
                        format_pl_smallstr!("{name}{rs}")
                    } else {
                        name.clone()
                    },
                )
            })
            .collect());
    }

    let mut join_on_right: PlIndexSet<_> = PlIndexSet::with_capacity(condition.right_on_len());
    for e in condition.right_on() {
        join_on_right.insert(e.output_name().clone());
    }

    let mut right_by: PlIndexSet<&PlSmallStr> = PlIndexSet::default();
    #[cfg(feature = "asof_join")]
    if let JoinType::AsOf(asof_options) = &options.args.how {
        if let Some(v) = &asof_options.right_by {
            right_by.extend(v.iter());
        }
    }

    let mut output_names = Vec::with_capacity(schema_right.len());
    for name in schema_right.iter_names() {
        // Asof join by columns are coalesced
        if right_by.contains(name) {
            // Do not add suffix. The column of the left table will be used
            output_names.push(None);
            continue;
        }

        if is_coalesced
            && let Some(idx) = join_on_right.get_index_of(name)
            && {
                let mut need_to_include_column = false;

                // Handles coalescing of asof-joins.
                // Asof joins are not equi-joins
                // so the columns that are joined on, may have different
                // values so if the right has a different name, it is added to the schema
                #[cfg(feature = "asof_join")]
                if matches!(&options.args.how, JoinType::AsOf(_)) {
                    need_to_include_column =
                        condition.left_on().nth(idx).unwrap().output_name() != name;
                }

                !need_to_include_column
            }
        {
            // Column will be coalesced into an already added LHS column.
            output_names.push(None);
            continue;
        }

        output_names.push(Some(
            if let Some(rs) = rsuffix
                && schema_left.contains(name)
            {
                format_pl_smallstr!("{name}{rs}")
            } else {
                name.clone()
            },
        ));
    }
    Ok(output_names)
}

/// Returns a new `ArrowSchema` that will have Polars-specific metadata attached for e.g. Categorical
/// and Enum types.
pub(crate) fn validate_arrow_schema_conversion(
    input_schema: &Schema,
    expected_arrow_schema: &ArrowSchema,
) -> PolarsResult<ArrowSchema> {
    polars_ensure!(
        input_schema.len() == expected_arrow_schema.len()
        && input_schema
            .iter_names()
            .zip(expected_arrow_schema.iter_names())
            .all(|(l, r)| l == r),
        SchemaMismatch:
        "schema names in arrow_schema differ: {:?} != arrow schema names: {:?}",
        input_schema.names_display(),
        expected_arrow_schema.values_display(),
    );

    // Put everything into a struct column and convert that to arrow. This way
    // top-level columns become `ArrowField`s and the metadata is set properly.
    feature_gated!("dtype-struct", {
        let pl_struct_series = Series::full_null(
            PlSmallStr::EMPTY,
            0,
            &DataType::Struct(input_schema.clone().into()),
        );

        let arrow_array = pl_struct_series.to_arrow_with_field(
            0,
            Cow::Owned(ArrowField::new(
                PlSmallStr::EMPTY,
                ArrowDataType::Struct(expected_arrow_schema.iter_values().cloned().collect()),
                false,
            )),
            false,
        )?;

        let ArrowDataType::Struct(fields) = arrow_array.dtype() else {
            unreachable!()
        };

        let mut out = ArrowSchema::from_iter(fields.iter().cloned());
        *out.metadata_mut() = expected_arrow_schema.metadata().clone();

        Ok(out)
    })
}

fn join_suffix_duplicate_help_msg(column_name: &str) -> PolarsError {
    polars_err!(
        Duplicate:
        "\
column with name '{column_name}' already exists

You may want to try:
- renaming the column prior to joining
- using the `suffix` parameter to specify a suffix different to the default one ('_right')"
    )
}

// We don't use an `Arc<Mutex>` because caches should live in different query plans.
// For that reason we have a specialized deep clone.
#[derive(Default)]
pub struct CachedSchema(Mutex<Option<Arc<Schema>>>);

impl AsRef<Mutex<Option<Arc<Schema>>>> for CachedSchema {
    fn as_ref(&self) -> &Mutex<Option<Arc<Schema>>> {
        &self.0
    }
}

impl Deref for CachedSchema {
    type Target = Mutex<Option<Arc<Schema>>>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Clone for CachedSchema {
    fn clone(&self) -> Self {
        let inner = self.0.lock().unwrap();
        Self(Mutex::new(inner.clone()))
    }
}

impl CachedSchema {
    pub fn get(&self) -> Option<Arc<Schema>> {
        self.0.lock().unwrap().clone()
    }
}

pub fn get_input(lp_arena: &Arena<IR>, lp_node: Node) -> UnitVec<Node> {
    let plan = lp_arena.get(lp_node);
    let mut inputs: UnitVec<Node> = unitvec!();

    // Used to get the schema of the input.
    if is_scan(plan) {
        inputs.push(lp_node);
    } else {
        plan.copy_inputs(&mut inputs);
    };
    inputs
}

/// Retrieves the schema of the first LP input, or that of the `lp_node` if there
/// are no inputs.
///
/// # Panics
/// Panics if this `lp_node` does not have inputs and is not a `Scan` or `PythonScan`.
pub fn get_input_schema(lp_arena: &Arena<IR>, lp_node: Node) -> Cow<'_, Arc<Schema>> {
    let inputs = get_input(lp_arena, lp_node);
    if inputs.is_empty() {
        Cow::Borrowed(
            if let IR::Resolver {
                resolver_schema, ..
            } = lp_arena.get(lp_node)
            {
                resolver_schema
            } else {
                // Files don't have an input, so we must take their schema.
                lp_arena.get(lp_node).scan_schema()
            },
        )
    } else {
        let input = inputs[0];
        lp_arena.get(input).schema(lp_arena)
    }
}
