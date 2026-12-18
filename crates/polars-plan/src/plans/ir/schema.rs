use polars_utils::itertools::Itertools;
use recursive::recursive;

use super::*;

impl IR {
    /// Get the schema of the logical plan node but don't take projections into account at the scan
    /// level. This ensures we can apply the predicate
    pub(crate) fn scan_schema(&self) -> &Arc<Schema> {
        use IR::*;
        match self {
            Scan { file_info, .. } => &file_info.schema,
            #[cfg(feature = "python")]
            PythonScan { options, .. } => &options.schema,
            _ => unreachable!(),
        }
    }

    pub fn name(&self) -> &'static str {
        use IR::*;
        match self {
            Scan { scan_type, .. } => (&**scan_type).into(),
            #[cfg(feature = "python")]
            PythonScan { .. } => "python_scan",
            Slice { .. } => "slice",
            Filter { .. } => "filter",
            DataFrameScan { .. } => "df",
            Select { .. } => "projection",
            Sort { .. } => "sort",
            Cache { .. } => "cache",
            GroupBy { .. } => "aggregate",
            Join { .. } => "join",
            Gather { .. } => "gather",
            HStack { .. } => "hstack",
            Window { .. } => "window",
            Distinct { .. } => "distinct",
            MapFunction { .. } => "map_function",
            Union { .. } => "union",
            HConcat { .. } => "hconcat",
            Sink { payload, .. } => match payload {
                SinkTypeIR::Memory => "sink (memory)",
                SinkTypeIR::Callback(..) => "sink (callback)",
                SinkTypeIR::File { .. } => "sink (file)",
                SinkTypeIR::Partitioned { .. } => "sink (partition)",
            },
            SinkMultiple { .. } => "sink multiple",
            SimpleProjection { .. } => "simple_projection",
            #[cfg(feature = "merge_sorted")]
            MergeSorted { .. } => "merge_sorted",
            Recursive { .. } => "recursive",
            WorkingTableScan { .. } => "working_table_scan",
            UnoptimizedDispatch { .. } => "unoptimized_dispatch",
            Resolver { .. } => "resolver",
            Invalid => "invalid",
        }
    }

    pub fn input_schema<'a>(&'a self, arena: &'a Arena<IR>) -> Option<Cow<'a, Arc<Schema>>> {
        use IR::*;
        let schema = match self {
            #[cfg(feature = "python")]
            PythonScan { options } => &options.schema,
            DataFrameScan { schema, .. } | WorkingTableScan { schema, .. } => schema,
            Scan { file_info, .. } => &file_info.schema,
            node => {
                let input = node.get_input()?;
                return Some(arena.get(input).schema(arena));
            },
        };
        Some(Cow::Borrowed(schema))
    }

    /// Get the schema of the logical plan node.
    #[recursive]
    pub fn schema<'a>(&'a self, arena: &'a Arena<IR>) -> Cow<'a, Arc<Schema>> {
        use IR::*;
        let schema = match self {
            #[cfg(feature = "python")]
            PythonScan { options } => options.output_schema.as_ref().unwrap_or(&options.schema),
            Union { inputs, .. } => return arena.get(inputs[0]).schema(arena),
            HConcat { schema, .. } => schema,
            Cache { input, .. } => return arena.get(*input).schema(arena),
            Sort { input, .. } => return arena.get(*input).schema(arena),
            Gather { input, .. } => return arena.get(*input).schema(arena),
            Scan {
                output_schema,
                file_info,
                ..
            } => output_schema.as_ref().unwrap_or(&file_info.schema),
            DataFrameScan {
                schema,
                output_schema,
                ..
            } => output_schema.as_ref().unwrap_or(schema),
            Filter { input, .. } => return arena.get(*input).schema(arena),
            Select { schema, .. } => schema,
            SimpleProjection { columns, .. } => columns,
            GroupBy { schema, .. } => schema,
            Join { schema, .. } => schema,
            HStack { schema, .. } => schema,
            Window { schema, .. } => schema,
            Distinct { input, .. }
            | Sink {
                input,
                payload: SinkTypeIR::Memory,
            } => return arena.get(*input).schema(arena),
            Sink { .. } | SinkMultiple { .. } => return Cow::Owned(Arc::new(Schema::default())),
            Slice { input, .. } => return arena.get(*input).schema(arena),
            MapFunction { input, function } => {
                let input_schema = arena.get(*input).schema(arena);

                return match input_schema {
                    Cow::Owned(schema) => match function.schema(&schema) {
                        Ok(schema) => Cow::Owned(schema.into_owned()),
                        // Schema resolution failed (e.g. unpivot without a
                        // supertype); fall back to the input schema so the
                        // error can surface at execution instead of panicking
                        // here while building the plan.
                        Err(_) => Cow::Owned(schema),
                    },
                    Cow::Borrowed(schema) => function.schema(schema).unwrap_or(input_schema),
                };
            },
            #[cfg(feature = "merge_sorted")]
            MergeSorted { input_left, .. } => return arena.get(*input_left).schema(arena),
            Recursive { anchor, .. } => return arena.get(*anchor).schema(arena),
            WorkingTableScan { schema, .. } => schema,
            UnoptimizedDispatch {
                inputs,
                arg_map,
                operation,
            } => {
                let input_schemas = inputs
                    .iter()
                    .map(|input| arena.get(*input).schema(arena).into_owned())
                    .collect_vec();
                return Cow::Owned(operation.schema(&input_schemas, arg_map));
            },
            Resolver {
                resolver_schema,
                resolved_ir,
                projection,
                filter_drop_columns_idx,
                ..
            } => {
                if let Some(node) = *resolved_ir {
                    return arena.get(node).schema(arena);
                }

                // The resolved plan outputs the projected columns in projection order (see
                // `call_dsl_resolvers`), so nodes above that cache a schema must see that.
                if let Some(projection) = projection.as_deref() {
                    let projection = match filter_drop_columns_idx {
                        Some(i) => &projection[..*i],
                        None => projection,
                    };
                    if let Ok(schema) = resolver_schema.try_project(projection) {
                        return Cow::Owned(Arc::new(schema));
                    }
                }

                resolver_schema
            },
            Invalid => unreachable!(),
        };
        Cow::Borrowed(schema)
    }

    /// Get the schema of the logical plan node, using caching.
    #[recursive]
    #[allow(clippy::disallowed_types)] // We don't iterate over cache.
    pub fn schema_with_cache<'a>(
        node: Node,
        arena: &'a Arena<IR>,
        cache: &mut PlHashMap<Node, Arc<Schema>>,
    ) -> Arc<Schema> {
        use IR::*;
        if let Some(schema) = cache.get(&node) {
            return schema.clone();
        }

        let schema = match arena.get(node) {
            #[cfg(feature = "python")]
            PythonScan { options } => options
                .output_schema
                .as_ref()
                .unwrap_or(&options.schema)
                .clone(),
            Union { inputs, .. } => IR::schema_with_cache(inputs[0], arena, cache),
            HConcat { schema, .. } => schema.clone(),
            Cache { input, .. }
            | Sort { input, .. }
            | Filter { input, .. }
            | Distinct { input, .. }
            | Sink {
                input,
                payload: SinkTypeIR::Memory,
            }
            | Slice { input, .. }
            | Gather { input, .. } => IR::schema_with_cache(*input, arena, cache),
            Sink { .. } | SinkMultiple { .. } => Arc::new(Schema::default()),
            Scan {
                output_schema,
                file_info,
                ..
            } => output_schema.as_ref().unwrap_or(&file_info.schema).clone(),
            DataFrameScan {
                schema,
                output_schema,
                ..
            } => output_schema.as_ref().unwrap_or(schema).clone(),
            Select { schema, .. }
            | GroupBy { schema, .. }
            | Join { schema, .. }
            | HStack { schema, .. }
            | Window { schema, .. }
            | SimpleProjection {
                columns: schema, ..
            } => schema.clone(),
            MapFunction { input, function } => {
                let input_schema = IR::schema_with_cache(*input, arena, cache);
                let fallback = input_schema.clone();
                function
                    .schema(&input_schema)
                    .map(|schema| schema.into_owned())
                    .unwrap_or(fallback)
            },
            #[cfg(feature = "merge_sorted")]
            MergeSorted { input_left, .. } => IR::schema_with_cache(*input_left, arena, cache),
            Recursive { anchor, .. } => IR::schema_with_cache(*anchor, arena, cache),
            WorkingTableScan { schema, .. } => schema.clone(),
            UnoptimizedDispatch {
                inputs,
                arg_map,
                operation,
            } => {
                let input_schemas = inputs
                    .iter()
                    .map(|input| IR::schema_with_cache(*input, arena, cache))
                    .collect_vec();
                operation.schema(&input_schemas, arg_map)
            },
            Resolver {
                resolver_schema,
                resolved_ir,
                ..
            } => {
                return if let Some(node) = *resolved_ir {
                    return IR::schema_with_cache(node, arena, cache);
                } else {
                    resolver_schema.clone()
                };
            },
            Invalid => unreachable!(),
        };
        cache.insert(node, schema.clone());
        schema
    }
}
