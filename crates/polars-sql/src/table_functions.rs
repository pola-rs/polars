use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(feature = "csv")]
use polars_core::prelude::PlSmallStr;
use polars_core::prelude::{DataFrame, PolarsError, PolarsResult, polars_bail, polars_ensure};
use polars_io::cloud::{CloudOptions, CloudType, DefaultCredentialProvider};
use polars_io::path_utils::decode_file_uri_paths;
#[cfg(feature = "csv")]
use polars_lazy::prelude::LazyCsvReader;
use polars_lazy::prelude::{IntoLazy, LazyFrame};
use polars_plan::dsl::{DslBuilder, TableFormat, TableVersion};
use polars_plan::utils::expr_to_leaf_column_names_iter;
use polars_utils::pl_path::{CloudScheme, PlRefPath};
use sqlparser::ast::{
    Array as SQLArray, Expr as SQLExpr, FunctionArg as SQLFunctionArg,
    FunctionArgExpr as SQLFunctionArgExpr, Value as SQLValue, ValueWithSpan as SQLValueWithSpan,
};

use crate::SQLContext;
use crate::context::SubqueryShape;
use crate::functions::{UNNEST_OPTIONS, series_expr};
use crate::sql_expr::parse_sql_expr;
use crate::subquery::strip_nested;
use crate::table_function_args::TableFunctionOptions;
#[cfg(feature = "csv")]
use crate::table_function_args::{DtypeOverrides, StringValues};

/// Table functions that are supported by Polars
#[allow(clippy::enum_variant_names)]
pub(crate) enum PolarsTableFunctions {
    /// SQL 'read_csv' function, with optional named options as in Python's `scan_csv`.
    /// ```sql
    /// SELECT * FROM read_csv('path/to/file.csv')
    /// SELECT * FROM read_csv('path/to/file.csv', has_header => false, separator => ';')
    /// ```
    #[cfg(feature = "csv")]
    ReadCsv,
    /// SQL 'read_parquet' function, with optional named options as in Python's `scan_parquet`.
    /// ```sql
    /// SELECT * FROM read_parquet('path/to/file.parquet')
    /// SELECT * FROM read_parquet('path/to/*.parquet', hive_partitioning => false)
    /// ```
    #[cfg(feature = "parquet")]
    ReadParquet,
    /// SQL 'read_ipc' function, with optional named options as in Python's `scan_ipc`.
    /// ```sql
    /// SELECT * FROM read_ipc('path/to/file.ipc')
    /// SELECT * FROM read_ipc('path/to/*.ipc', hive_partitioning => false)
    /// ```
    #[cfg(feature = "ipc")]
    ReadIpc,
    /// SQL 'read_json' function: reads newline-delimited JSON from a path only; for named options,
    /// use `read_ndjson`. It stays path-only so that it can later read JSON documents, as Python's
    /// `read_json` does, without a change of meaning for its options.
    /// ```sql
    /// SELECT * FROM read_json('path/to/file.ndjson')
    /// ```
    #[cfg(feature = "json")]
    ReadJson,
    /// SQL 'read_ndjson' function, with optional named options as in Python's `scan_ndjson`.
    /// ```sql
    /// SELECT * FROM read_ndjson('path/to/file.ndjson')
    /// SELECT * FROM read_ndjson('path/to/file.ndjson', infer_schema_length => NULL)
    /// ```
    #[cfg(feature = "json")]
    ReadNdjson,
    /// SQL 'read_iceberg' function (also known as `iceberg_scan`): reads an Iceberg table, given
    /// the path of its metadata file. The current snapshot, or one chosen with `snapshot_id`,
    /// `ref` (a branch or tag) or `as_of` (a time on the main branch).
    /// ```sql
    /// SELECT * FROM read_iceberg('path/to/table/metadata/00002-<uuid>.metadata.json')
    /// SELECT * FROM read_iceberg('path/to/table/metadata/00002-<uuid>.metadata.json', ref => 'audit')
    /// SELECT * FROM read_iceberg('path/...', as_of => TIMESTAMP '2026-01-01 00:00:00')
    /// SELECT * FROM read_iceberg('path/...', snapshot_id => 4348393417211393838)
    /// ```
    /// Available if the process can open Iceberg tables.
    ReadIceberg {
        /// The name that the query uses.
        name: &'static str,
    },
    /// SQL 'generate_series' function (stop included).
    /// ```sql
    /// SELECT * FROM generate_series(1, 10, 2)
    /// SELECT * FROM generate_series(DATE '2026-01-01', DATE '2026-01-31', INTERVAL '1 day')
    /// ```
    GenerateSeries,
    /// SQL 'range' function (stop not included).
    /// ```sql
    /// SELECT * FROM range(0, 10, 2)
    /// ```
    Range,
}

impl FromStr for PolarsTableFunctions {
    type Err = PolarsError;

    #[allow(unreachable_code)]
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if read_iceberg_enabled() {
            let function = |name| Ok(Self::ReadIceberg { name });
            match s.to_lowercase().as_str() {
                "read_iceberg" => return function("read_iceberg"),
                "iceberg_scan" => return function("iceberg_scan"),
                "scan_iceberg" => polars_bail!(
                    SQLInterface: "'{}' is not supported; read Iceberg tables with \
                    `read_iceberg('<path of the metadata file>')`", s
                ),
                _ => {},
            }
        }
        Ok(match s.to_lowercase().as_str() {
            #[cfg(feature = "csv")]
            "read_csv" => PolarsTableFunctions::ReadCsv,
            #[cfg(feature = "parquet")]
            "read_parquet" => PolarsTableFunctions::ReadParquet,
            #[cfg(feature = "ipc")]
            "read_ipc" => PolarsTableFunctions::ReadIpc,
            #[cfg(feature = "json")]
            "read_json" => PolarsTableFunctions::ReadJson,
            #[cfg(feature = "json")]
            "read_ndjson" => PolarsTableFunctions::ReadNdjson,
            "generate_series" => PolarsTableFunctions::GenerateSeries,
            "range" => PolarsTableFunctions::Range,
            "read_delta" | "delta_scan" | "scan_delta" => polars_bail!(
                SQLInterface: "'{}' is not supported; read Delta Lake tables with \
                `pl.scan_delta` in Python Polars", s
            ),
            "read_iceberg" | "iceberg_scan" | "scan_iceberg" => polars_bail!(
                SQLInterface: "'{}' is not supported; read Iceberg tables with \
                `pl.scan_iceberg` in Python Polars", s
            ),
            _ => polars_bail!(SQLInterface: "'{}' is not a supported table function", s),
        })
    }
}

/// A file format that SQL reads and writes by name: a file extension, or `FORMAT` in `COPY`.
pub(crate) enum FileFormat {
    #[cfg(feature = "csv")]
    Csv,
    #[cfg(feature = "parquet")]
    Parquet,
    #[cfg(feature = "ipc")]
    Ipc,
    #[cfg(feature = "json")]
    Ndjson,
}

impl FileFormat {
    /// The names of the formats, as extensions.
    pub(crate) const NAMES: &[&str] = &[
        #[cfg(feature = "csv")]
        "csv",
        #[cfg(feature = "parquet")]
        "parquet",
        #[cfg(feature = "ipc")]
        "ipc",
        #[cfg(feature = "ipc")]
        "arrow",
        #[cfg(feature = "ipc")]
        "feather",
        #[cfg(feature = "json")]
        "ndjson",
        #[cfg(feature = "json")]
        "jsonl",
    ];

    /// The format that `name` gives, in any case.
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            #[cfg(feature = "csv")]
            "csv" => Some(FileFormat::Csv),
            #[cfg(feature = "parquet")]
            "parquet" => Some(FileFormat::Parquet),
            #[cfg(feature = "ipc")]
            "ipc" | "arrow" | "feather" => Some(FileFormat::Ipc),
            // Not `json`: `read_json` reads newline-delimited JSON only.
            #[cfg(feature = "json")]
            "ndjson" | "jsonl" => Some(FileFormat::Ndjson),
            _ => None,
        }
    }

    /// The format of `path`, by its extension as written.
    pub(crate) fn of_path(path: &str) -> Option<Self> {
        let file_name = path.rsplit('/').next()?;
        let (_, extension) = file_name.rsplit_once('.')?;
        Self::from_name(extension)
    }
}

impl PolarsTableFunctions {
    /// The function that reads `path`, by its extension as written.
    #[allow(unreachable_code)]
    fn for_path(path: &str) -> Option<Self> {
        FileFormat::of_path(path).map(Self::for_format)
    }

    /// The table function that reads `format`.
    fn for_format(format: FileFormat) -> Self {
        match format {
            #[cfg(feature = "csv")]
            FileFormat::Csv => PolarsTableFunctions::ReadCsv,
            #[cfg(feature = "parquet")]
            FileFormat::Parquet => PolarsTableFunctions::ReadParquet,
            #[cfg(feature = "ipc")]
            FileFormat::Ipc => PolarsTableFunctions::ReadIpc,
            #[cfg(feature = "json")]
            FileFormat::Ndjson => PolarsTableFunctions::ReadNdjson,
        }
    }

    /// Whether `path` has the extension of a file format.
    pub(crate) fn reads_path(path: &str) -> bool {
        Self::for_path(path).is_some()
    }

    /// The file at `path`, read with defaults. `None` when its extension names no reader.
    pub(crate) fn read_path(
        path: &str,
        ctx: &mut SQLContext,
    ) -> PolarsResult<Option<(String, LazyFrame)>> {
        let Some(read_fn) = Self::for_path(path) else {
            return Ok(None);
        };
        read_fn.read_with_defaults(path, ctx).map(Some)
    }

    /// The file at `path`, read with defaults as `format`, whatever its extension.
    pub(crate) fn read_as(
        format: FileFormat,
        path: &str,
        ctx: &mut SQLContext,
    ) -> PolarsResult<LazyFrame> {
        Ok(Self::for_format(format).read_with_defaults(path, ctx)?.1)
    }

    fn read_with_defaults(
        &self,
        path: &str,
        ctx: &mut SQLContext,
    ) -> PolarsResult<(String, LazyFrame)> {
        let path = SQLValue::SingleQuotedString(path.to_string()).with_empty_span();
        let arg = SQLFunctionArg::Unnamed(SQLFunctionArgExpr::Expr(SQLExpr::Value(path)));
        self.execute(&[arg], ctx)
    }

    #[allow(unreachable_code)]
    pub(crate) fn execute(
        &self,
        args: &[SQLFunctionArg],
        ctx: &mut SQLContext,
    ) -> PolarsResult<(String, LazyFrame)> {
        let reads_file = !matches!(
            self,
            PolarsTableFunctions::GenerateSeries | PolarsTableFunctions::Range
        );
        polars_ensure!(
            !reads_file || ctx.allow_file_reads,
            SQLInterface: "reading files is disabled in this SQLContext"
        );
        let (name, lf): (String, LazyFrame) = match self {
            #[cfg(feature = "csv")]
            PolarsTableFunctions::ReadCsv => {
                self.read_csv(args, &ctx.default_credential_provider)?
            },
            #[cfg(feature = "parquet")]
            PolarsTableFunctions::ReadParquet => {
                self.read_parquet(args, &ctx.default_credential_provider)?
            },
            #[cfg(feature = "ipc")]
            PolarsTableFunctions::ReadIpc => {
                self.read_ipc(args, &ctx.default_credential_provider)?
            },
            #[cfg(feature = "json")]
            PolarsTableFunctions::ReadJson => {
                self.read_json(args, &ctx.default_credential_provider)?
            },
            #[cfg(feature = "json")]
            PolarsTableFunctions::ReadNdjson => {
                self.read_ndjson(args, &ctx.default_credential_provider)?
            },
            PolarsTableFunctions::ReadIceberg { name } => read_iceberg(name, args, ctx)?,
            PolarsTableFunctions::GenerateSeries => return self.series(args, ctx, true),
            PolarsTableFunctions::Range => return self.series(args, ctx, false),
        };
        Ok((name, lf))
    }

    fn series(
        &self,
        args: &[SQLFunctionArg],
        ctx: &mut SQLContext,
        include_end: bool,
    ) -> PolarsResult<(String, LazyFrame)> {
        let fname = if include_end {
            "generate_series"
        } else {
            "range"
        };
        let args = args
            .iter()
            .map(|arg| match arg {
                SQLFunctionArg::Unnamed(SQLFunctionArgExpr::Expr(e)) => Ok(e),
                _ => polars_bail!(SQLSyntax: "`{}` expects positional arguments; found {}", fname, arg),
            })
            .collect::<PolarsResult<Vec<_>>>()?;
        let mut expr = series_expr(fname, &args, include_end, |e| {
            let expr = parse_sql_expr(e, ctx, None)?;
            polars_ensure!(
                expr_to_leaf_column_names_iter(&expr).next().is_none(),
                SQLInterface: "`{}` in FROM takes only constant arguments; use UNNEST({}(...)) in the SELECT list for a series per row", fname, fname
            );
            let typed = ctx.with_typed_subqueries(&expr)?;
            let dtype = ctx.expr_dtype(&typed, None);
            Ok((expr, dtype))
        })?;
        let (lf, _) = ctx.process_subqueries(
            DataFrame::empty_with_height(1).lazy(),
            vec![&mut expr],
            SubqueryShape::Scalar,
        )?;
        let lf = lf.select([expr.explode(UNNEST_OPTIONS).alias(fname)]);
        Ok((fname.to_string(), lf))
    }

    #[cfg(feature = "csv")]
    fn read_csv(
        &self,
        args: &[SQLFunctionArg],
        default_credential_provider: &Option<DefaultCredentialProvider>,
    ) -> PolarsResult<(String, LazyFrame)> {
        use std::sync::Arc;

        use polars_io::csv::read::{CsvEncoding, NullValues};
        use polars_lazy::frame::LazyFileListReader;
        use polars_plan::dsl::{ExtraColumnsPolicy, MissingColumnsPolicy};

        let (path_arg, options) = TableFunctionOptions::parse(
            "read_csv",
            args,
            READ_CSV_OPTIONS,
            READ_CSV_EXCLUDED_OPTIONS,
        )?;
        let (name, paths) = self.get_file_paths_from_arg("read_csv", path_arg)?;

        let has_header = options.bool("has_header")?.unwrap_or(true);
        let schema = options.schema("schema")?;
        let cloud_options = scan_cloud_options(default_credential_provider, &paths)?;
        let mut reader = LazyCsvReader::new_paths(paths.into())
            .with_cloud_options(cloud_options)
            .with_has_header(has_header)
            .with_try_parse_dates(options.bool("try_parse_dates")?.unwrap_or(true))
            // As in Python: an empty file only errors when there is no schema to return.
            .with_raise_if_empty(schema.is_none() || has_header)
            .with_schema(schema.map(Arc::new));

        if let Some(separator) = options.byte("separator")? {
            reader = reader.with_separator(separator);
        }
        if let Some(quote_char) = options.nullable_byte("quote_char")? {
            reader = reader.with_quote_char(quote_char);
        }
        if let Some(prefix) = options.nullable_string("comment_prefix")? {
            reader = reader.with_comment_prefix(prefix.map(PlSmallStr::from));
        }
        if let Some(n) = options.usize("skip_rows")? {
            reader = reader.with_skip_rows(n);
        }
        if let Some(n) = options.usize("skip_rows_after_header")? {
            reader = reader.with_skip_rows_after_header(n);
        }
        if let Some(n) = options.usize("skip_lines")? {
            reader = reader.with_skip_lines(n);
        }
        if let Some(encoding) = options.one_of(
            "encoding",
            &[
                ("utf8", CsvEncoding::Utf8),
                ("utf8-lossy", CsvEncoding::LossyUtf8),
            ],
        )? {
            reader = reader.with_encoding(encoding);
        }
        if let Some(names) = options.strings("new_columns")? {
            let names: Vec<PlSmallStr> = names.into_iter().map(PlSmallStr::from).collect();
            reader = reader.with_column_names_overwrite(names.into());
        }
        match options.dtype_overrides("schema_overrides")? {
            Some(DtypeOverrides::ByName(schema)) => {
                reader = reader.with_dtype_overwrite(Some(Arc::new(schema)));
            },
            Some(DtypeOverrides::ByPosition(dtypes)) => {
                reader = reader.with_dtype_overwrite_by_position(Some(Arc::new(dtypes)));
            },
            None => {},
        }
        if let Some(n) = options.nullable_usize("infer_schema_length")? {
            reader = reader.with_infer_schema_length(n);
        }
        if let Some(n) = options.positive_usize("infer_schema_files")? {
            reader = reader.with_infer_schema_files(n);
        }
        // As in Python: `infer_schema => false` reads every column as a string.
        if options.bool("infer_schema")? == Some(false) {
            reader = reader.with_infer_schema_length(Some(0));
        }
        if let Some(decimal_comma) = options.bool("decimal_comma")? {
            reader = reader.with_decimal_comma(decimal_comma);
        }
        let null_values = options
            .string_values("null_values")?
            .map(|values| match values {
                StringValues::One(value) => NullValues::AllColumnsSingle(value.into()),
                StringValues::List(values) => {
                    NullValues::AllColumns(values.into_iter().map(Into::into).collect())
                },
                StringValues::Dict(pairs) => NullValues::Named(
                    pairs
                        .into_iter()
                        .map(|(k, v)| (k.into(), v.into()))
                        .collect(),
                ),
            });
        reader = reader.with_null_values(null_values);
        if let Some(empty_string_is_null) = options.bool("empty_string_is_null")? {
            reader = reader.with_missing_is_null(empty_string_is_null);
        }
        if let Some(ignore_errors) = options.bool("ignore_errors")? {
            reader = reader.with_ignore_errors(ignore_errors);
        }
        if let Some(policy) = options.one_of(
            "missing_columns",
            &[
                ("insert", MissingColumnsPolicy::Insert),
                ("raise", MissingColumnsPolicy::Raise),
            ],
        )? {
            reader = reader.with_missing_columns_policy(Some(policy));
        }
        let extra_columns = options.one_of(
            "extra_columns",
            &[
                ("ignore", ExtraColumnsPolicy::Ignore),
                ("raise", ExtraColumnsPolicy::Raise),
            ],
        )?;
        // As in Python: ignoring extra columns also truncates rows with extra fields, unless
        // `truncate_ragged_lines` is given. The reader doesn't apply this rule itself, so `scan_csv`
        // and `read_csv` each do, as for `raise_if_empty` above.
        let ignore_extra_columns = extra_columns == Some(ExtraColumnsPolicy::Ignore);
        let truncate = options.bool("truncate_ragged_lines")?;
        polars_ensure!(
            !(ignore_extra_columns && truncate == Some(false)),
            SQLSyntax: "`read_csv` cannot set truncate_ragged_lines => false with extra_columns => 'ignore'"
        );
        if let Some(truncate) = truncate.or(ignore_extra_columns.then_some(true)) {
            reader = reader.with_truncate_ragged_lines(truncate);
        }
        if let Some(policy) = extra_columns {
            reader = reader.with_extra_columns_policy(policy);
        }
        if let Some(column) = options.string("include_file_paths")? {
            reader = reader.with_include_file_paths(Some(column.into()));
        }

        let lf = reader.finish()?;
        Ok((name, lf))
    }

    #[cfg(feature = "parquet")]
    fn read_parquet(
        &self,
        args: &[SQLFunctionArg],
        default_credential_provider: &Option<DefaultCredentialProvider>,
    ) -> PolarsResult<(String, LazyFrame)> {
        use std::sync::Arc;

        use polars_io::HiveOptions;
        use polars_io::prelude::ParquetOptions;
        use polars_plan::dsl::{
            DslBuilder, ExtraColumnsPolicy, MissingColumnsPolicy, ScanSources, UnifiedScanArgs,
        };

        let (path_arg, options) = TableFunctionOptions::parse(
            "read_parquet",
            args,
            READ_PARQUET_OPTIONS,
            READ_PARQUET_EXCLUDED_OPTIONS,
        )?;
        let (name, paths) = self.get_file_paths_from_arg("read_parquet", path_arg)?;

        let parquet_options = ParquetOptions {
            schema: options.schema("schema")?.map(Arc::new),
            ..Default::default()
        };
        // `ScanArgsParquet` has no `extra_columns`, so the scan is built as in Python.
        let scan_args = UnifiedScanArgs {
            hive_options: HiveOptions {
                // Unlike `scan_parquet`, SQL reads the hive partitions of one path unless told not
                // to. A list of paths gets the automatic choice, as `hive_options` says.
                enabled: options
                    .bool("hive_partitioning")?
                    .or(hive_options(path_arg).enabled),
                hive_start_idx: 0,
                schema: options.schema("hive_schema")?.map(Arc::new),
                try_parse_dates: options.bool("try_parse_hive_dates")?.unwrap_or(true),
            },
            missing_columns_policy: options
                .one_of(
                    "missing_columns",
                    &[
                        ("insert", MissingColumnsPolicy::Insert),
                        ("raise", MissingColumnsPolicy::Raise),
                    ],
                )?
                .unwrap_or_default(),
            extra_columns_policy: options
                .one_of(
                    "extra_columns",
                    &[
                        ("ignore", ExtraColumnsPolicy::Ignore),
                        ("raise", ExtraColumnsPolicy::Raise),
                    ],
                )?
                .unwrap_or_default(),
            include_file_paths: options.string("include_file_paths")?.map(Into::into),
            cache: true,
            cloud_options: scan_cloud_options(default_credential_provider, &paths)?,
            ..Default::default()
        };
        let sources = ScanSources::Paths(paths.into());
        let lf: LazyFrame = DslBuilder::scan_parquet(sources, parquet_options, scan_args)?
            .build()
            .into();
        Ok((name, lf))
    }

    #[cfg(feature = "ipc")]
    fn read_ipc(
        &self,
        args: &[SQLFunctionArg],
        default_credential_provider: &Option<DefaultCredentialProvider>,
    ) -> PolarsResult<(String, LazyFrame)> {
        use std::sync::Arc;

        use polars_io::HiveOptions;
        use polars_plan::dsl::{ScanSources, UnifiedScanArgs};

        let (path_arg, options) = TableFunctionOptions::parse(
            "read_ipc",
            args,
            READ_IPC_OPTIONS,
            READ_IPC_EXCLUDED_OPTIONS,
        )?;
        let (name, paths) = self.get_file_paths_from_arg("read_ipc", path_arg)?;

        let scan_args = UnifiedScanArgs {
            hive_options: HiveOptions {
                // Unlike `scan_ipc`, SQL reads the hive partitions of one path unless told not to.
                // A list of paths gets the automatic choice, as `hive_options` says.
                enabled: options
                    .bool("hive_partitioning")?
                    .or(hive_options(path_arg).enabled),
                hive_start_idx: 0,
                schema: options.schema("hive_schema")?.map(Arc::new),
                try_parse_dates: options.bool("try_parse_hive_dates")?.unwrap_or(true),
            },
            include_file_paths: options.string("include_file_paths")?.map(Into::into),
            cloud_options: scan_cloud_options(default_credential_provider, &paths)?,
            ..Default::default()
        };
        let lf = LazyFrame::scan_ipc_sources(
            ScanSources::Paths(paths.into()),
            Default::default(),
            scan_args,
        )?;
        Ok((name, lf))
    }
    #[cfg(feature = "json")]
    fn read_json(
        &self,
        args: &[SQLFunctionArg],
        default_credential_provider: &Option<DefaultCredentialProvider>,
    ) -> PolarsResult<(String, LazyFrame)> {
        use polars_lazy::frame::LazyFileListReader;
        use polars_lazy::prelude::LazyJsonLineReader;

        polars_ensure!(
            args.len() == 1,
            SQLSyntax: "`read_json` expects one file path or a list of file paths; found {} arguments{}",
            args.len(),
            if args.len() > 1 { " (for options, use `read_ndjson`)" } else { "" }
        );
        let (name, paths) = self.get_file_paths_from_arg("read_json", &args[0])?;
        let cloud_options = scan_cloud_options(default_credential_provider, &paths)?;
        let lf = LazyJsonLineReader::new_paths(paths.into())
            .with_cloud_options(cloud_options)
            .finish()?;
        Ok((name, lf))
    }

    #[cfg(feature = "json")]
    fn read_ndjson(
        &self,
        args: &[SQLFunctionArg],
        default_credential_provider: &Option<DefaultCredentialProvider>,
    ) -> PolarsResult<(String, LazyFrame)> {
        use std::sync::Arc;

        use polars_lazy::frame::LazyFileListReader;
        use polars_lazy::prelude::LazyJsonLineReader;

        let (path_arg, options) = TableFunctionOptions::parse(
            "read_ndjson",
            args,
            READ_NDJSON_OPTIONS,
            READ_NDJSON_EXCLUDED_OPTIONS,
        )?;
        let (name, paths) = self.get_file_paths_from_arg("read_ndjson", path_arg)?;

        let cloud_options = scan_cloud_options(default_credential_provider, &paths)?;
        let mut reader = LazyJsonLineReader::new_paths(paths.into())
            .with_cloud_options(cloud_options)
            .with_schema(options.schema("schema")?.map(Arc::new))
            .with_schema_overwrite(options.schema("schema_overrides")?.map(Arc::new));
        if let Some(n) = options.nullable_positive_usize("infer_schema_length")? {
            reader = reader.with_infer_schema_length(n);
        }
        if let Some(ignore_errors) = options.bool("ignore_errors")? {
            reader = reader.with_ignore_errors(ignore_errors);
        }
        if let Some(column) = options.string("include_file_paths")? {
            reader = reader.with_include_file_paths(Some(column.into()));
        }

        let lf = reader.finish()?;
        Ok((name, lf))
    }

    /// The paths given as one string or as a list of strings, with the name of the table they
    /// form: the path itself, or the function name for a list.
    #[allow(dead_code)]
    fn get_file_paths_from_arg(
        &self,
        function: &str,
        arg: &SQLFunctionArg,
    ) -> PolarsResult<(String, Vec<PlRefPath>)> {
        let SQLFunctionArg::Unnamed(SQLFunctionArgExpr::Expr(expr)) = arg else {
            polars_bail!(
                SQLSyntax:
                "expected a valid file path as a single-quoted string; found: {}", arg,
            );
        };
        if let Some(path) = path_literal(expr) {
            return Ok((path.to_string(), vec![expand_home_dir(path)?]));
        }
        if let SQLExpr::Array(SQLArray { elem, .. }) = strip_nested(expr) {
            if let Some(paths) = elem.iter().map(path_literal).collect::<Option<Vec<_>>>() {
                let paths = paths
                    .into_iter()
                    .map(expand_home_dir)
                    .collect::<PolarsResult<_>>()?;
                return Ok((function.to_string(), paths));
            }
        }
        polars_bail!(
            SQLSyntax:
            "expected a valid file path as a single-quoted string, or a list of them; found: {}", arg,
        )
    }
}

/// The cloud options of a scan of `paths`.
#[cfg_attr(
    not(any(
        feature = "csv",
        feature = "parquet",
        feature = "ipc",
        feature = "json"
    )),
    allow(dead_code)
)]
pub(crate) fn scan_cloud_options(
    default_credential_provider: &Option<DefaultCredentialProvider>,
    paths: &[PlRefPath],
) -> PolarsResult<Option<CloudOptions>> {
    // Paths of different clouds get no options, as one set cannot fit them all. A local path or
    // a plain web address fits any set, as it takes no credentials.
    let cloud_of = |path: &PlRefPath| {
        CloudType::from_path(path).filter(|t| !matches!(t, CloudType::File | CloudType::Http))
    };
    let mut clouds = paths.iter().filter_map(cloud_of);
    let first = clouds.next();
    if clouds.any(|cloud| Some(cloud) != first) {
        return Ok(None);
    }
    // The `https://` form of an S3 path gives the region of all.
    let has_region = |path: &&PlRefPath| {
        matches!(path.scheme(), Some(CloudScheme::Http | CloudScheme::Https))
            && cloud_of(path).is_some()
    };
    let path = (paths.iter().find(has_region))
        .or_else(|| paths.iter().find(|path| cloud_of(path).is_some()))
        .or(paths.first());
    match path {
        Some(path) => path_cloud_options(default_credential_provider, path),
        None => Ok(None),
    }
}

/// The cloud options of `path`: none if the caller set no default provider.
pub(crate) fn path_cloud_options(
    default_credential_provider: &Option<DefaultCredentialProvider>,
    path: &PlRefPath,
) -> PolarsResult<Option<CloudOptions>> {
    match default_credential_provider {
        Some(provider) => provider.cloud_options(path),
        None => Ok(None),
    }
}

/// The path that a string literal gives.
fn path_literal(expr: &SQLExpr) -> Option<PlRefPath> {
    match strip_nested(expr) {
        SQLExpr::Value(SQLValueWithSpan {
            value: SQLValue::SingleQuotedString(s) | SQLValue::EscapedStringLiteral(s),
            ..
        }) => Some(PlRefPath::new(s)),
        _ => None,
    }
}

static READ_ICEBERG: AtomicBool = AtomicBool::new(false);

/// Enable `read_iceberg`, which needs [`TableFormat::set_fns`].
pub fn enable_read_iceberg() {
    READ_ICEBERG.store(true, Ordering::Relaxed);
}

fn read_iceberg_enabled() -> bool {
    READ_ICEBERG.load(Ordering::Relaxed) && TableFormat::Iceberg.can_open()
}

fn read_iceberg(
    function: &'static str,
    args: &[SQLFunctionArg],
    ctx: &SQLContext,
) -> PolarsResult<(String, LazyFrame)> {
    let (arg, options) = TableFunctionOptions::parse(
        function,
        args,
        READ_ICEBERG_OPTIONS,
        READ_ICEBERG_EXCLUDED_OPTIONS,
    )?;
    let path = match arg {
        SQLFunctionArg::Unnamed(SQLFunctionArgExpr::Expr(expr)) => path_literal(expr),
        _ => None,
    };
    let Some(path) = path else {
        polars_bail!(
            SQLSyntax:
            "`{}` expects the path of a table metadata file (*.metadata.json) as a \
            single-quoted string; found: {}", function, arg
        );
    };
    polars_ensure!(
        path.scheme() != Some(CloudScheme::Hf),
        SQLInterface: "`{}` does not read Hugging Face locations: '{}'", function, path
    );
    let name = path.to_string();
    // Decoding drops the hostname of a `file://` URI, which the scan refuses.
    let has_hostname = path
        .strip_scheme_split_authority()
        .is_some_and(|(authority, _)| !authority.is_empty());
    let path = if has_hostname {
        path
    } else {
        decode_file_uri_paths(&[path], false)[0].clone()
    };
    let path = expand_home_dir(path)?.to_absolute_path()?.into_owned();
    let version = iceberg_version(&options)?;
    let scan = DslBuilder::scan_table(ctx.iceberg_table(path, version)).build();
    Ok((name, scan.into()))
}

/// The version that the options of `read_iceberg` select, as `scan_iceberg` in Python.
fn iceberg_version(options: &TableFunctionOptions) -> PolarsResult<Option<TableVersion>> {
    let snapshot_id = options.i64("snapshot_id")?;
    let as_of = options.timestamp("as_of")?;
    // A time is read on the main branch.
    let r#ref = (options.string("ref")?).filter(|name| as_of.is_none() || name != "main");
    Ok(match (snapshot_id, r#ref, as_of) {
        (None, None, None) => None,
        (Some(id), None, None) => Some(TableVersion::Snapshot(id)),
        (None, Some(name), None) => Some(TableVersion::Ref(name)),
        (None, None, Some(micros)) => Some(TableVersion::Timestamp(micros)),
        (None, Some(_), Some(_)) => polars_bail!(
            SQLInterface: "cannot combine `ref` with `as_of`: a time is read on the main branch only"
        ),
        (Some(_), r#ref, _) => polars_bail!(
            SQLInterface: "cannot combine `snapshot_id` with `{}`",
            if r#ref.is_some() { "ref" } else { "as_of" }
        ),
    })
}

/// The path with a leading `~` replaced by the home directory. The Python API does this before
/// a path reaches Rust; a path in SQL text does not pass through there.
pub(crate) fn expand_home_dir(path: PlRefPath) -> PolarsResult<PlRefPath> {
    match polars_io::resolve_homedir(path.as_str()) {
        std::borrow::Cow::Owned(expanded) => PlRefPath::try_from_path(&expanded),
        std::borrow::Cow::Borrowed(_) => Ok(path),
    }
}

/// As in Python: a list of paths only reads Hive partitions when it is a single directory. One path
/// always reads them.
#[cfg(any(feature = "parquet", feature = "ipc"))]
fn hive_options(path_arg: &SQLFunctionArg) -> polars_io::HiveOptions {
    let is_list = matches!(
        path_arg,
        SQLFunctionArg::Unnamed(SQLFunctionArgExpr::Expr(SQLExpr::Array(_)))
    );
    polars_io::HiveOptions {
        enabled: if is_list { None } else { Some(true) },
        ..Default::default()
    }
}

/// Named options of `read_csv`: the options of Python's `scan_csv` that SQL can express.
#[cfg(feature = "csv")]
const READ_CSV_OPTIONS: &[&str] = &[
    "has_header",
    "separator",
    "quote_char",
    "comment_prefix",
    "skip_rows",
    "skip_rows_after_header",
    "skip_lines",
    "encoding",
    "new_columns",
    "schema",
    "schema_overrides",
    "infer_schema",
    "infer_schema_length",
    "infer_schema_files",
    "try_parse_dates",
    "decimal_comma",
    "null_values",
    "empty_string_is_null",
    "ignore_errors",
    "truncate_ragged_lines",
    "missing_columns",
    "extra_columns",
    "include_file_paths",
];

/// Options of Python's `scan_csv` and `read_csv` that `read_csv` does not accept, with what to do
/// instead.
#[cfg(feature = "csv")]
const READ_CSV_EXCLUDED_OPTIONS: &[(&str, &str)] = &[
    (
        "credential_provider",
        "cloud credentials are read from the environment",
    ),
    (
        "storage_options",
        "cloud credentials are read from the environment",
    ),
    ("with_column_names", "use new_columns"),
    ("n_rows", "use LIMIT, which is pushed down into the scan"),
    (
        "columns",
        "select the columns in the SELECT list; to set their types, use schema",
    ),
    ("low_memory", ""),
    ("eol_char", ""),
    ("raise_if_empty", ""),
    ("glob", ""),
    ("row_index_name", ""),
    ("row_index_offset", ""),
];

/// Named options of `read_ndjson`: the stable options of Python's `scan_ndjson` that SQL can express.
#[cfg(feature = "json")]
const READ_NDJSON_OPTIONS: &[&str] = &[
    "schema",
    "schema_overrides",
    "infer_schema_length",
    "ignore_errors",
    "include_file_paths",
];

/// Options of Python's `scan_ndjson` that `read_ndjson` does not accept, with what to do instead.
#[cfg(feature = "json")]
const READ_NDJSON_EXCLUDED_OPTIONS: &[(&str, &str)] = &[
    (
        "credential_provider",
        "cloud credentials are read from the environment",
    ),
    (
        "storage_options",
        "cloud credentials are read from the environment",
    ),
    ("n_rows", "use LIMIT, which is pushed down into the scan"),
    ("batch_size", ""),
    ("low_memory", ""),
    ("row_index_name", ""),
    ("row_index_offset", ""),
];

/// Named options of `read_parquet`: the options of Python's `scan_parquet` that SQL can express.
#[cfg(feature = "parquet")]
const READ_PARQUET_OPTIONS: &[&str] = &[
    "schema",
    "missing_columns",
    "extra_columns",
    "hive_partitioning",
    "hive_schema",
    "try_parse_hive_dates",
    "include_file_paths",
];

/// Options of Python's `scan_parquet` and `read_parquet` that `read_parquet` does not accept, with
/// what to do instead.
#[cfg(feature = "parquet")]
const READ_PARQUET_EXCLUDED_OPTIONS: &[(&str, &str)] = &[
    (
        "credential_provider",
        "cloud credentials are read from the environment",
    ),
    (
        "storage_options",
        "cloud credentials are read from the environment",
    ),
    ("n_rows", "use LIMIT, which is pushed down into the scan"),
    (
        "columns",
        "select the columns in the SELECT list, which is pushed down into the scan",
    ),
    ("cast_options", ""),
    ("decryption", ""),
    ("hidden_file_prefix", ""),
    ("row_index_name", ""),
    ("row_index_offset", ""),
    ("glob", ""),
    ("low_memory", ""),
    ("cache", ""),
    ("parallel", ""),
    ("use_statistics", ""),
    ("use_pyarrow", ""),
    ("pyarrow_options", ""),
    ("memory_map", ""),
];

/// Named options of `read_ipc`: the options of Python's `scan_ipc` that SQL can express.
#[cfg(feature = "ipc")]
const READ_IPC_OPTIONS: &[&str] = &[
    "hive_partitioning",
    "hive_schema",
    "try_parse_hive_dates",
    "include_file_paths",
];

/// Options of Python's `scan_ipc` and `read_ipc` that `read_ipc` does not accept, with what to do
/// instead.
#[cfg(feature = "ipc")]
const READ_IPC_EXCLUDED_OPTIONS: &[(&str, &str)] = &[
    (
        "credential_provider",
        "cloud credentials are read from the environment",
    ),
    (
        "storage_options",
        "cloud credentials are read from the environment",
    ),
    ("n_rows", "use LIMIT, which is pushed down into the scan"),
    (
        "columns",
        "select the columns in the SELECT list, which is pushed down into the scan",
    ),
    ("row_index_name", ""),
    ("row_index_offset", ""),
    ("glob", ""),
    ("use_pyarrow", ""),
];

/// Named options of `read_iceberg`: the version to read, as in Python's `scan_iceberg`.
const READ_ICEBERG_OPTIONS: &[&str] = &["snapshot_id", "ref", "as_of"];

/// Options of Python's `scan_iceberg` that `read_iceberg` does not accept, with what to do instead.
const READ_ICEBERG_EXCLUDED_OPTIONS: &[(&str, &str)] = &[
    (
        "storage_options",
        "cloud credentials are read from the environment",
    ),
    (
        "from_snapshot_id_exclusive",
        "incremental scans are not supported in SQL",
    ),
    (
        "to_snapshot_id_inclusive",
        "incremental scans are not supported in SQL",
    ),
    (
        "catalog",
        "give the path of the table's metadata file instead of its name",
    ),
];

impl PolarsTableFunctions {
    /// The named options the function accepts; `None` when it takes none.
    pub(crate) fn named_options(&self) -> Option<&'static [&'static str]> {
        match self {
            #[cfg(feature = "csv")]
            PolarsTableFunctions::ReadCsv => Some(READ_CSV_OPTIONS),
            #[cfg(feature = "parquet")]
            PolarsTableFunctions::ReadParquet => Some(READ_PARQUET_OPTIONS),
            #[cfg(feature = "ipc")]
            PolarsTableFunctions::ReadIpc => Some(READ_IPC_OPTIONS),
            #[cfg(feature = "json")]
            PolarsTableFunctions::ReadNdjson => Some(READ_NDJSON_OPTIONS),
            #[cfg(feature = "json")]
            PolarsTableFunctions::ReadJson => None,
            PolarsTableFunctions::ReadIceberg { .. } => Some(READ_ICEBERG_OPTIONS),
            PolarsTableFunctions::GenerateSeries | PolarsTableFunctions::Range => None,
        }
    }

    // list sql names of all table functions
    pub(crate) fn keywords() -> Vec<&'static str> {
        let mut keywords = vec![
            #[cfg(feature = "csv")]
            "read_csv",
            #[cfg(feature = "parquet")]
            "read_parquet",
            #[cfg(feature = "ipc")]
            "read_ipc",
            #[cfg(feature = "json")]
            "read_json",
            #[cfg(feature = "json")]
            "read_ndjson",
            "generate_series",
            "range",
        ];
        if read_iceberg_enabled() {
            keywords.extend(["read_iceberg", "iceberg_scan"]);
        }
        keywords
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn string(path: &str) -> SQLExpr {
        SQLExpr::Value(SQLValue::SingleQuotedString(path.to_string()).with_empty_span())
    }

    fn paths(expr: SQLExpr) -> (String, Vec<PlRefPath>) {
        let arg = SQLFunctionArg::Unnamed(SQLFunctionArgExpr::Expr(expr));
        PolarsTableFunctions::Range
            .get_file_paths_from_arg("read_csv", &arg)
            .unwrap()
    }

    #[test]
    fn home_dir_is_expanded_in_file_paths() {
        let Some(home) = std::env::home_dir() else {
            return;
        };
        let in_home = |path: &str| PlRefPath::try_from_path(&home.join(path)).unwrap();

        // The table keeps the name it was given.
        assert_eq!(
            paths(string("~/data/x.csv")),
            ("~/data/x.csv".to_string(), vec![in_home("data/x.csv")])
        );

        let list = SQLExpr::Array(SQLArray {
            elem: vec![string("~/a.csv"), string("~/data/*.csv")],
            named: false,
        });
        assert_eq!(paths(list).1, [in_home("a.csv"), in_home("data/*.csv")]);

        for path in [
            "data/x.csv",
            "/data/~/x.csv",
            "~user/x.csv",
            "s3://bucket/~/x.csv",
        ] {
            assert_eq!(paths(string(path)).1, [PlRefPath::new(path)]);
        }
    }
}
