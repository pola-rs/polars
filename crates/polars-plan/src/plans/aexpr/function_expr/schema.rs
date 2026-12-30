#[cfg(feature = "dtype-decimal")]
use polars_compute::decimal::DEC128_MAX_PREC;
use polars_core::chunked_array::ops::row_encode::rows_dtype;
use polars_core::utils::materialize_dyn_int;

use super::*;
use crate::plans::conversion::type_coercion::fill_supertype;

impl IRFunctionExpr {
    pub(crate) fn get_field(&self, fields: &[Field]) -> PolarsResult<Field> {
        use IRFunctionExpr::*;

        let mapper = FieldsMapper { fields };
        match self {
            // Namespaces
            #[cfg(feature = "dtype-array")]
            ArrayExpr(func) => func.get_field(mapper),
            BinaryExpr(s) => s.get_field(mapper),
            #[cfg(feature = "dtype-categorical")]
            Categorical(func) => func.get_field(mapper),
            #[cfg(feature = "dtype-extension")]
            Extension(func) => func.get_field(mapper),
            ListExpr(func) => func.get_field(mapper),
            #[cfg(feature = "dtype-map")]
            MapExpr(func) => func.get_field(mapper),
            #[cfg(feature = "dtype-union")]
            UnionExpr(func) => func.get_field(mapper),
            #[cfg(feature = "strings")]
            StringExpr(s) => s.get_field(mapper),
            #[cfg(feature = "dtype-struct")]
            StructExpr(s) => s.get_field(mapper),
            #[cfg(feature = "temporal")]
            TemporalExpr(fun) => fun.get_field(mapper),
            #[cfg(feature = "bitwise")]
            Bitwise(fun) => fun.get_field(mapper),

            // Other expressions
            Boolean(func) => func.get_field(mapper),
            #[cfg(feature = "business")]
            Business(func) => func.get_field(mapper),
            #[cfg(feature = "abs")]
            Abs => mapper
                .ensure_satisfies(
                    |_, dtype| dtype.is_numeric() || matches!(dtype, DataType::Duration(_)),
                    "abs",
                )?
                .with_same_dtype(),
            Negate => mapper
                .ensure_satisfies(
                    |_, dtype| {
                        (dtype.is_numeric()
                            && !dtype.is_unsigned_integer()
                            && !matches!(dtype, DataType::Int128))
                            || matches!(dtype, DataType::Duration(_))
                    },
                    "neg",
                )?
                .with_same_dtype(),
            NullCount => mapper.with_dtype(IDX_DTYPE),
            Pow(pow_function) => match pow_function {
                IRPowFunction::Generic => {
                    let dtype = fields[0].dtype();
                    polars_ensure!(
                        dtype.is_primitive_numeric(),
                        InvalidOperation: "`pow` operation not supported for dtype `{}` as base", dtype
                    );
                    let dtype = fields[1].dtype();
                    polars_ensure!(
                        dtype.is_primitive_numeric(),
                        InvalidOperation: "`pow` operation not supported for dtype `{}` as exponent", dtype
                    );
                    mapper.pow_dtype()
                },
                IRPowFunction::Sqrt => mapper
                    .ensure_satisfies(
                        |_, dtype| {
                            dtype.is_numeric()
                                || dtype.is_bool()
                                || dtype.is_string()
                                || dtype.is_null()
                                || dtype.is_temporal()
                        },
                        "sqrt",
                    )?
                    .map_to_float_dtype(),
                IRPowFunction::Cbrt => mapper
                    .ensure_satisfies(
                        |_, dtype| {
                            dtype.is_numeric()
                                || dtype.is_bool()
                                || dtype.is_string()
                                || dtype.is_null()
                                || dtype.is_temporal()
                        },
                        "cbrt",
                    )?
                    .map_to_float_dtype(),
            },
            Coalesce => mapper.map_to_supertype(),
            #[cfg(feature = "row_hash")]
            Hash(..) => mapper.with_dtype(DataType::UInt64),
            Mm3Hash => mapper
                .ensure_satisfies(
                    |_, dt| {
                        dt.is_null()
                            || dt.is_integer()
                            || dt.is_decimal()
                            || (dt.is_temporal() && !dt.is_duration())
                            || matches!(dt, DataType::String | DataType::Binary)
                    },
                    "mm3_hash",
                )?
                .with_dtype(DataType::Int32),
            #[cfg(feature = "arg_where")]
            ArgWhere => mapper.with_dtype(IDX_DTYPE),
            #[cfg(feature = "index_of")]
            IndexOf => mapper.with_dtype(IDX_DTYPE),
            #[cfg(feature = "search_sorted")]
            SearchSorted { .. } => mapper.with_dtype(IDX_DTYPE),
            #[cfg(feature = "range")]
            Range(func) => func.get_field(mapper),
            #[cfg(feature = "trigonometry")]
            Trigonometry(_) => mapper
                .ensure_satisfies(|_, dtype| dtype.is_primitive_numeric(), "trigonometry")?
                .map_to_float_dtype(),
            #[cfg(feature = "trigonometry")]
            Atan2 => mapper.map_to_float_dtype(),
            #[cfg(feature = "sign")]
            Sign => mapper
                .ensure_satisfies(|_, dtype| dtype.is_numeric(), "sign")?
                .map_dtype(|dt| match dt {
                    // The result 1 needs an integer digit.
                    #[cfg(feature = "dtype-decimal")]
                    DataType::Decimal(p, s) => {
                        DataType::Decimal((*p).max(s + 1).min(DEC128_MAX_PREC), *s)
                    },
                    dt => dt.clone(),
                }),
            FillNull => mapper.map_to_fill_supertype(1),
            #[cfg(feature = "rolling_window")]
            RollingExpr { function, options } => {
                use IRRollingFunction::*;
                let op = function;
                match function {
                    // Weighted windows compute in floats.
                    Min | Max | Sum if options.weights.is_some() => {
                        mapper.ensure_input(op, |dt| dt.is_numeric() || dt.is_bool())?;
                        mapper.map_to_float_dtype()
                    },
                    Min | Max => {
                        mapper.ensure_input(op, |dt| {
                            dt.is_primitive_numeric() || dt.is_bool() || dt.is_temporal()
                        })?;
                        mapper.with_same_dtype()
                    },
                    Sum => {
                        mapper.ensure_input(op, |dt| dt.is_primitive_numeric() || dt.is_bool())?;
                        mapper.sum_dtype()
                    },
                    Mean | Quantile => {
                        mapper.ensure_moment_input(op, true)?;
                        mapper.moment_dtype()
                    },
                    Std | Var => {
                        mapper.ensure_moment_input(op, false)?;
                        mapper.moment_dtype()
                    },
                    Rank => match options.fn_params {
                        Some(RollingFnParams::Rank {
                            method: RollingRankMethod::Average,
                            ..
                        }) => mapper.with_dtype(DataType::Float64),
                        Some(RollingFnParams::Rank { .. }) => mapper.with_dtype(IDX_DTYPE),
                        _ => unreachable!("should be Some(RollingFnParams::Rank)"),
                    },
                    #[cfg(feature = "cov")]
                    CorrCov { .. } => mapper.try_map_dtypes(|dtypes| {
                        Ok(match try_get_supertype(dtypes[0], dtypes[1])? {
                            dt if dt.is_float() => dt,
                            _ => DataType::Float64,
                        })
                    }),
                    #[cfg(feature = "moment")]
                    Skew | Kurtosis => {
                        mapper.ensure_input(op, |dt| dt.is_primitive_numeric())?;
                        mapper.map_to_float_dtype()
                    },
                    Map(_) if options.weights.is_some() => mapper.map_to_float_dtype(),
                    Map(_) => mapper.with_same_dtype(),
                }
            },
            #[cfg(feature = "rolling_window_by")]
            RollingExprBy {
                function_by,
                options,
                ..
            } => {
                use IRRollingFunctionBy::*;
                let op = function_by;
                match function_by {
                    MinBy | MaxBy => {
                        mapper.ensure_input(op, |dt| {
                            dt.is_primitive_numeric() || dt.is_bool() || dt.is_temporal()
                        })?;
                        mapper.with_same_dtype()
                    },
                    MeanBy | QuantileBy => {
                        mapper.ensure_moment_input(op, true)?;
                        mapper.moment_dtype()
                    },
                    StdBy | VarBy => {
                        mapper.ensure_moment_input(op, false)?;
                        mapper.moment_dtype()
                    },
                    SumBy => {
                        mapper.ensure_input(op, |dt| dt.is_primitive_numeric() || dt.is_bool())?;
                        mapper.sum_dtype()
                    },
                    RankBy => match options.fn_params {
                        Some(RollingFnParams::Rank {
                            method: RollingRankMethod::Average,
                            ..
                        }) => mapper.with_dtype(DataType::Float64),
                        Some(RollingFnParams::Rank { .. }) => mapper.with_dtype(IDX_DTYPE),
                        _ => unreachable!("should be Some(RollingFnParams::Rank)"),
                    },
                }
            },
            ShiftAndFill => mapper.map_to_fill_supertype(2),
            DropNans => mapper.with_same_dtype(),
            DropNulls => mapper.with_same_dtype(),
            #[cfg(feature = "round_series")]
            Clip {
                has_min: _,
                has_max: _,
            } => mapper.with_same_dtype(),
            Quantile { method: _ } => {
                // Unions have no order, and grouped kernels would give nulls instead of raising.
                polars_ensure!(
                    !mapper.fields[0].dtype().is_union(),
                    InvalidOperation: "`quantile` operation not supported for dtype `{}`",
                    mapper.fields[0].dtype()
                );
                mapper.quantile_dtype()
            },
            #[cfg(feature = "mode")]
            Mode { maintain_order: _ } => mapper.with_same_dtype(),
            #[cfg(feature = "moment")]
            Skew(_) => mapper.with_dtype(DataType::Float64),
            #[cfg(feature = "moment")]
            Kurtosis(..) => mapper.with_dtype(DataType::Float64),
            ArgMin | ArgMax => {
                let dtype = mapper.args()[0].dtype();
                polars_ensure!(
                    !dtype.is_object(),
                    InvalidOperation: "`{self}` operation not supported for dtype `{dtype}`"
                );
                mapper.with_dtype(IDX_DTYPE)
            },
            ArgUnique | ArgSort { .. } => mapper.with_dtype(IDX_DTYPE),
            MinBy { .. } | MaxBy { .. } => {
                let by_dtype = mapper.args()[1].dtype();
                polars_ensure!(
                    !by_dtype.is_object(),
                    InvalidOperation: "`{self}` operation not supported for by dtype `{by_dtype}`"
                );
                mapper.with_same_dtype()
            },
            Product => mapper.map_dtype(|dtype| {
                use DataType as T;
                match dtype {
                    T::Unknown(UnknownKind::Int(v)) => match materialize_dyn_int(*v).dtype() {
                        T::UInt64 => T::UInt64,
                        #[cfg(feature = "dtype-i128")]
                        T::Int128 => T::Int128,
                        _ => T::Int64,
                    },
                    T::Unknown(UnknownKind::Float) => T::Float64,
                    #[cfg(feature = "dtype-f16")]
                    T::Float16 => T::Float16,
                    T::Float32 => T::Float32,
                    T::Float64 => T::Float64,
                    T::UInt64 => T::UInt64,
                    #[cfg(feature = "dtype-i128")]
                    T::Int128 => T::Int128,
                    #[cfg(feature = "dtype-u128")]
                    T::UInt128 => T::UInt128,
                    #[cfg(feature = "dtype-decimal")]
                    T::Decimal(_p, s) => T::Decimal(DEC128_MAX_PREC, *s),
                    _ => T::Int64,
                }
            }),
            Repeat => {
                let n_dtype = mapper.args()[1].dtype();
                polars_ensure!(
                    n_dtype.is_integer(),
                    SchemaMismatch: "expected expression of dtype 'integer', got '{n_dtype}'"
                );
                mapper.with_same_dtype()
            },
            #[cfg(feature = "rank")]
            Rank { options, .. } => mapper.with_dtype(match options.method {
                RankMethod::Average => DataType::Float64,
                _ => IDX_DTYPE,
            }),
            AsList => mapper.map_to_list_of_dtypes(),
            #[cfg(feature = "dtype-struct")]
            AsStruct => Ok(Field::new(
                fields[0].name().clone(),
                DataType::try_new_struct(fields.to_vec())?,
            )),
            #[cfg(feature = "top_k")]
            TopK { .. } => mapper.with_same_dtype(),
            #[cfg(feature = "top_k")]
            TopKBy { .. } => mapper.with_same_dtype(),
            #[cfg(feature = "dtype-struct")]
            ValueCounts {
                sort: _,
                parallel: _,
                name,
                normalize,
            } => mapper.try_map_dtype(|dt| {
                let count_dt = if *normalize {
                    DataType::Float64
                } else {
                    IDX_DTYPE
                };
                DataType::try_new_struct(vec![
                    Field::new(fields[0].name().clone(), dt.clone()),
                    Field::new(name.clone(), count_dt),
                ])
            }),
            #[cfg(feature = "unique_counts")]
            UniqueCounts => mapper.with_dtype(IDX_DTYPE),
            Shift | Reverse => mapper.with_same_dtype(),
            #[cfg(feature = "cum_agg")]
            CumCount { .. } => mapper.with_dtype(IDX_DTYPE),
            #[cfg(feature = "cum_agg")]
            CumSum { .. } => mapper.map_dtype(cum::dtypes::cum_sum),
            #[cfg(feature = "cum_agg")]
            CumProd { .. } => mapper.map_dtype(cum::dtypes::cum_prod),
            #[cfg(feature = "cum_agg")]
            CumMin { .. } => mapper.with_same_dtype(),
            #[cfg(feature = "cum_agg")]
            CumMax { .. } => mapper.with_same_dtype(),
            #[cfg(feature = "approx_unique")]
            ApproxNUnique => mapper.with_dtype(IDX_DTYPE),
            #[cfg(feature = "approx_quantile")]
            ApproxQuantileSketch { .. } => mapper.with_dtype(DataType::Binary),
            #[cfg(feature = "approx_quantile")]
            ApproxQuantileEstimate { values_dtype } => {
                if mapper.args()[1].dtype().is_list() {
                    mapper.with_dtype(DataType::List(Box::new(values_dtype.clone())))
                } else {
                    mapper.with_dtype(values_dtype.clone())
                }
            },
            #[cfg(feature = "hist")]
            Hist {
                include_category,
                include_breakpoint,
                ..
            } => {
                if *include_breakpoint || *include_category {
                    let mut fields = Vec::with_capacity(3);
                    if *include_breakpoint {
                        fields.push(Field::new(
                            PlSmallStr::from_static("breakpoint"),
                            DataType::Float64,
                        ));
                    }
                    if *include_category {
                        fields.push(Field::new(
                            PlSmallStr::from_static("category"),
                            DataType::from_categories(Categories::global()),
                        ));
                    }
                    fields.push(Field::new(PlSmallStr::from_static("count"), IDX_DTYPE));
                    mapper.with_dtype(DataType::new_struct(fields))
                } else {
                    mapper.with_dtype(IDX_DTYPE)
                }
            },
            #[cfg(feature = "diff")]
            Diff(_) => mapper.map_dtype(|dt| match dt {
                #[cfg(feature = "dtype-datetime")]
                DataType::Datetime(tu, _) => DataType::Duration(*tu),
                #[cfg(feature = "dtype-date")]
                DataType::Date => DataType::Duration(TimeUnit::Microseconds),
                #[cfg(feature = "dtype-time")]
                DataType::Time => DataType::Duration(TimeUnit::Nanoseconds),
                DataType::UInt64 | DataType::UInt32 => DataType::Int64,
                DataType::UInt16 => DataType::Int32,
                DataType::UInt8 => DataType::Int16,
                #[cfg(feature = "dtype-decimal")]
                DataType::Decimal(_, scale) => DataType::Decimal(DEC128_MAX_PREC, *scale),
                dt => dt.clone(),
            }),
            #[cfg(feature = "pct_change")]
            PctChange => mapper.map_dtype(|dt| match dt {
                #[cfg(feature = "dtype-f16")]
                DataType::Float16 => dt.clone(),
                DataType::Float32 => dt.clone(),
                _ => DataType::Float64,
            }),
            #[cfg(feature = "interpolate")]
            Interpolate(method) => match method {
                InterpolationMethod::Linear => mapper.map_numeric_to_float_dtype(false),
                InterpolationMethod::Nearest => mapper.with_same_dtype(),
            },
            #[cfg(feature = "interpolate_by")]
            InterpolateBy => mapper.map_numeric_to_float_dtype(true),
            #[cfg(feature = "log")]
            Entropy { .. } => mapper
                .ensure_satisfies(|_, dtype| dtype.is_numeric() || dtype.is_bool(), "entropy")?
                .map_to_float_dtype(),
            #[cfg(feature = "log")]
            XLogY { .. } => {
                let mut field = mapper
                    .ensure_satisfies(|_, dtype| dtype.is_numeric() || dtype.is_bool(), "x_log_y")?
                    .map_to_supertype()?;
                if !field.dtype().is_float() {
                    field.set_dtype(DataType::Float64);
                }
                Ok(field)
            },
            #[cfg(feature = "log")]
            Ln => mapper
                .ensure_satisfies(|_, dtype| dtype.is_numeric() || dtype.is_bool(), "ln")?
                .map_to_float_dtype(),
            #[cfg(feature = "log")]
            Log2 => mapper
                .ensure_satisfies(|_, dtype| dtype.is_numeric() || dtype.is_bool(), "log2")?
                .map_to_float_dtype(),
            #[cfg(feature = "log")]
            Log10 => mapper
                .ensure_satisfies(|_, dtype| dtype.is_numeric() || dtype.is_bool(), "log10")?
                .map_to_float_dtype(),
            #[cfg(feature = "log")]
            Log1p => mapper
                .ensure_satisfies(|_, dtype| dtype.is_numeric() || dtype.is_bool(), "log1p")?
                .map_to_float_dtype(),
            #[cfg(feature = "log")]
            Exp => mapper
                .ensure_satisfies(|_, dtype| dtype.is_numeric() || dtype.is_bool(), "exp")?
                .map_to_float_dtype(),
            #[cfg(feature = "log")]
            Erf => mapper
                .ensure_satisfies(|_, dtype| dtype.is_numeric() || dtype.is_bool(), "erf")?
                .map_to_float_dtype(),
            #[cfg(feature = "log")]
            Erfc => mapper
                .ensure_satisfies(|_, dtype| dtype.is_numeric() || dtype.is_bool(), "erfc")?
                .map_to_float_dtype(),
            #[cfg(feature = "log")]
            Log => mapper
                .ensure_satisfies(|_, dtype| dtype.is_numeric() || dtype.is_bool(), "log")?
                .log_dtype(),
            Unique(_) => mapper.with_same_dtype(),
            // Rounding a decimal away from zero can carry into one more integer digit.
            #[cfg(feature = "round_series")]
            Round { decimals, mode } => mapper.map_dtype(|dt| match dt {
                #[cfg(feature = "dtype-decimal")]
                DataType::Decimal(p, s)
                    if *s > *decimals as usize && *mode != RoundMode::ToZero =>
                {
                    DataType::Decimal((p + 1).min(DEC128_MAX_PREC), *s)
                },
                dt => dt.clone(),
            }),
            #[cfg(feature = "round_series")]
            RoundSF { .. } => mapper.map_dtype(|dt| match dt {
                #[cfg(feature = "dtype-decimal")]
                DataType::Decimal(p, s) => DataType::Decimal((p + 1).min(DEC128_MAX_PREC), *s),
                dt => dt.clone(),
            }),
            #[cfg(feature = "round_series")]
            Floor | Ceil => mapper.map_dtype(|dt| match dt {
                #[cfg(feature = "dtype-decimal")]
                DataType::Decimal(p, s) if *s > 0 => {
                    DataType::Decimal((p + 1).min(DEC128_MAX_PREC), *s)
                },
                dt => dt.clone(),
            }),
            #[cfg(feature = "round_series")]
            Truncate { .. } => mapper.with_same_dtype(),
            #[cfg(feature = "dtype-decimal")]
            DecimalArith { op, scale } => mapper
                .ensure_satisfies(
                    |_, dtype| dtype.is_decimal() || dtype.is_integer(),
                    op.name(),
                )?
                .with_dtype(DataType::Decimal(DEC128_MAX_PREC, *scale)),
            // With a decimal, the remainder keeps the larger scale (integers are scale 0)
            // and the quotient is an integer; other numerics keep their supertype.
            TruncArith(op) => {
                let args = mapper.args();
                match (args[0].dtype(), args[1].dtype()) {
                    #[cfg(feature = "dtype-decimal")]
                    (l, r) if l.is_decimal() || r.is_decimal() => {
                        let scale = |dt: &DataType| match dt {
                            DataType::Decimal(_, s) => *s,
                            _ => 0,
                        };
                        let scale = match op {
                            TruncArithOp::Rem => scale(l).max(scale(r)),
                            TruncArithOp::IntDiv => 0,
                        };
                        mapper.with_dtype(DataType::Decimal(DEC128_MAX_PREC, scale))
                    },
                    _ => mapper.map_to_supertype(),
                }
            },
            RaiseError => mapper.with_dtype(DataType::Null),
            #[cfg(feature = "fused")]
            Fused(_) => mapper.map_to_supertype(),
            ConcatExpr { .. } => mapper.map_to_supertype(),
            #[cfg(feature = "cov")]
            Correlation { .. } => mapper.try_map_dtypes(|dtypes| {
                Ok(match try_get_supertype(dtypes[0], dtypes[1])? {
                    dt if dt.is_float() => dt,
                    _ => DataType::Float64,
                })
            }),
            #[cfg(feature = "peaks")]
            PeakMin | PeakMax => mapper.with_dtype(DataType::Boolean),
            #[cfg(feature = "cutqcut")]
            Cut {
                breaks,
                labels,
                left_closed,
                include_breaks,
            } => {
                let cut_labels: Vec<PlSmallStr> = if let Some(l) = labels {
                    polars_ensure!(
                        l.len() == breaks.len() + 1,
                        ShapeMismatch: "expected {} labels (len(breaks) + 1), got {}",
                        breaks.len() + 1, l.len()
                    );
                    l.clone()
                } else {
                    use polars_core::utils::cut::compute_cut_labels;

                    compute_cut_labels(breaks, *left_closed)?
                };
                let enum_dtype = DataType::from_frozen_categories(FrozenCategories::new(
                    cut_labels.iter().map(|s| s.as_str()),
                )?);
                if *include_breaks {
                    let struct_dt = DataType::new_struct(vec![
                        Field::new(PlSmallStr::from_static("breakpoint"), DataType::Float64),
                        Field::new(PlSmallStr::from_static("category"), enum_dtype),
                    ]);
                    mapper.with_dtype(struct_dt)
                } else {
                    mapper.with_dtype(enum_dtype)
                }
            },
            #[cfg(feature = "repeat_by")]
            RepeatBy => mapper.map_dtype(|dt| DataType::List(dt.clone().into())),
            #[cfg(feature = "dtype-array")]
            Reshape(dims) => mapper.try_map_dtype(|dt: &DataType| {
                let mut wrapped_dtype = dt.leaf_dtype().clone();
                for dim in dims[1..].iter().rev() {
                    let Some(array_size) = dim.get() else {
                        polars_bail!(InvalidOperation: "can only infer the first dimension");
                    };
                    wrapped_dtype = DataType::Array(Box::new(wrapped_dtype), array_size as usize);
                }
                Ok(wrapped_dtype)
            }),
            #[cfg(feature = "cutqcut")]
            QCut {
                include_breaks: false,
                ..
            } => mapper.with_dtype(DataType::from_categories(Categories::global())),
            #[cfg(feature = "cutqcut")]
            QCut {
                include_breaks: true,
                ..
            } => {
                let struct_dt = DataType::new_struct(vec![
                    Field::new(PlSmallStr::from_static("breakpoint"), DataType::Float64),
                    Field::new(
                        PlSmallStr::from_static("category"),
                        DataType::from_categories(Categories::global()),
                    ),
                ]);
                mapper.with_dtype(struct_dt)
            },
            #[cfg(feature = "cutqcut")]
            Bin(options) => {
                let n_bins = options.method.n_bins();
                let bin_dtype = match &options.labels {
                    None => DataType::UInt32,
                    Some(labels) => {
                        polars_ensure!(
                            labels.len() == n_bins,
                            ShapeMismatch: "`{}` produces {} bins but got {} labels",
                            options.method.name(), n_bins, labels.len()
                        );
                        DataType::from_frozen_categories(FrozenCategories::new(
                            labels.iter().map(|s| s.as_str()),
                        )?)
                    },
                };
                if !options.include_intervals {
                    return mapper.with_dtype(bin_dtype);
                }
                // The input has been converted to the correct type during DSL -> IR conversion.
                let bound = mapper.args()[0].dtype().clone();
                mapper.with_dtype(DataType::new_struct(vec![
                    Field::new(PlSmallStr::from_static("bin"), bin_dtype),
                    Field::new(PlSmallStr::from_static("left"), bound.clone()),
                    Field::new(PlSmallStr::from_static("right"), bound),
                ]))
            },
            #[cfg(feature = "rle")]
            RLE => mapper.map_dtype(|dt| {
                DataType::new_struct(vec![
                    Field::new(PlSmallStr::from_static("len"), IDX_DTYPE),
                    Field::new(PlSmallStr::from_static("value"), dt.clone()),
                ])
            }),
            #[cfg(feature = "rle")]
            RLEID => mapper.with_dtype(IDX_DTYPE),
            ToPhysical => mapper.to_physical_type(),
            #[cfg(feature = "random")]
            Random { .. } => mapper.with_same_dtype(),
            SetSortedFlag(_) => mapper.with_same_dtype(),
            #[cfg(feature = "ffi_plugin")]
            FfiPlugin {
                flags: _,
                is_deterministic: _,
                lib,
                symbol,
                kwargs,
            } => unsafe { plugin::plugin_field(fields, lib, symbol.as_ref(), kwargs) },

            FoldHorizontal { return_dtype, .. } => match return_dtype {
                None => mapper.with_same_dtype(),
                Some(dtype) => mapper.with_dtype(dtype.clone()),
            },
            ReduceHorizontal { return_dtype, .. } => match return_dtype {
                None => mapper.map_to_supertype(),
                Some(dtype) => mapper.with_dtype(dtype.clone()),
            },
            #[cfg(feature = "dtype-struct")]
            CumReduceHorizontal { return_dtype, .. } => match return_dtype {
                None => mapper.with_dtype(DataType::try_new_struct(fields.to_vec())?),
                Some(dtype) => mapper.with_dtype(DataType::try_new_struct(
                    fields
                        .iter()
                        .map(|f| Field::new(f.name().clone(), dtype.clone())),
                )?),
            },
            #[cfg(feature = "dtype-struct")]
            CumFoldHorizontal {
                return_dtype,
                include_init,
                ..
            } => match return_dtype {
                None => mapper.with_dtype(DataType::try_new_struct(
                    fields
                        .iter()
                        .skip(usize::from(!include_init))
                        .map(|f| Field::new(f.name().clone(), fields[0].dtype().clone())),
                )?),
                Some(dtype) => mapper.with_dtype(DataType::try_new_struct(
                    fields
                        .iter()
                        .skip(usize::from(!include_init))
                        .map(|f| Field::new(f.name().clone(), dtype.clone())),
                )?),
            },

            MaxHorizontal => mapper.map_to_supertype(),
            MinHorizontal => mapper.map_to_supertype(),
            SumHorizontal { .. } => mapper.map_to_supertype().map(|mut f| {
                f.dtype = sum_output_dtype(&f.dtype);
                f
            }),
            MeanHorizontal { .. } => mapper.map_to_supertype().map(|mut f| {
                match f.dtype {
                    #[cfg(feature = "dtype-f16")]
                    DataType::Float16 => {},
                    DataType::Float32 => {},
                    _ => {
                        f.dtype = DataType::Float64;
                    },
                }
                f
            }),
            #[cfg(feature = "ewma")]
            EwmMean { .. } => mapper.map_numeric_to_float_dtype(true),
            #[cfg(feature = "ewma_by")]
            EwmMeanBy { .. } => mapper.map_numeric_to_float_dtype(true),
            #[cfg(feature = "ewma")]
            EwmSum { .. } => mapper.map_numeric_to_float_dtype(true),
            #[cfg(feature = "ewma_by")]
            EwmSumBy { .. } => mapper.map_numeric_to_float_dtype(true),
            #[cfg(feature = "ewma")]
            EwmStd { .. } => mapper.ewm_var_dtype("ewm_std", true),
            #[cfg(feature = "ewma")]
            EwmVar { .. } => mapper.ewm_var_dtype("ewm_var", true),
            #[cfg(feature = "replace")]
            Replace => mapper.with_same_dtype(),
            #[cfg(feature = "replace")]
            ReplaceStrict { return_dtype } => mapper.replace_dtype(return_dtype.clone()),
            FillNullWithStrategy(_) => mapper.with_same_dtype(),
            GatherEvery { .. } => mapper.with_same_dtype(),
            #[cfg(feature = "reinterpret")]
            Reinterpret(dtype) => mapper.with_dtype(dtype.clone()),
            ExtendConstant => mapper.with_same_dtype(),

            RowEncode {
                dtypes,
                variant,
                output,
                encode_nulls,
                propagate_nulls: _,
            } => mapper.try_map_field(|_| {
                let dtype = rows_dtype(&output.layout(dtypes, variant, encode_nulls.as_deref())?);
                Ok(Field::new(PlSmallStr::from_static("row_encoded"), dtype))
            }),
            #[cfg(feature = "dtype-struct")]
            RowDecode { fields, .. } => {
                mapper.with_dtype(DataType::try_new_struct(fields.to_vec())?)
            },
            DynamicPred { .. } | DynamicSkipBatch { .. } => mapper.with_dtype(DataType::Boolean),
        }
    }

    pub(crate) fn output_name(&self) -> Option<OutputName> {
        match self {
            #[cfg(feature = "dtype-struct")]
            IRFunctionExpr::StructExpr(IRStructFunction::FieldByName(name)) => {
                Some(OutputName::Field(name.clone()))
            },
            _ => None,
        }
    }

    // For these functions, the output dtype depends on the input names
    pub(crate) fn output_depends_on_input_names(&self) -> bool {
        match self {
            #[cfg(feature = "dtype-struct")]
            IRFunctionExpr::AsStruct
            | IRFunctionExpr::ValueCounts { .. }
            | IRFunctionExpr::CumReduceHorizontal { .. }
            | IRFunctionExpr::CumFoldHorizontal { .. } => true,
            _ => false,
        }
    }
}

pub struct FieldsMapper<'a> {
    fields: &'a [Field],
}

impl<'a> FieldsMapper<'a> {
    pub fn new(fields: &'a [Field]) -> Self {
        Self { fields }
    }

    pub fn args(&self) -> &[Field] {
        self.fields
    }

    /// Field with the same dtype.
    pub fn with_same_dtype(&self) -> PolarsResult<Field> {
        self.map_dtype(|dtype| dtype.clone())
    }

    /// Set a dtype.
    pub fn with_dtype(&self, dtype: DataType) -> PolarsResult<Field> {
        Ok(Field::new(self.fields[0].name().clone(), dtype))
    }

    /// Map a single dtype.
    pub fn map_dtype(&self, func: impl FnOnce(&DataType) -> DataType) -> PolarsResult<Field> {
        let dtype = func(self.fields[0].dtype());
        Ok(Field::new(self.fields[0].name().clone(), dtype))
    }

    pub fn get_fields_lens(&self) -> usize {
        self.fields.len()
    }

    /// Map a single field with a potentially failing mapper function.
    pub fn try_map_field(
        &self,
        func: impl FnOnce(&Field) -> PolarsResult<Field>,
    ) -> PolarsResult<Field> {
        func(&self.fields[0])
    }

    pub fn var_dtype(&self, op: &'static str) -> PolarsResult<Field> {
        let leaf_dtype = self.fields[0].dtype().leaf_dtype();
        if leaf_dtype.is_duration() {
            polars_bail!(InvalidOperation: "operation `{op}` is not supported for `{leaf_dtype}`");
        }
        self.moment_dtype()
    }

    /// Returns an error if the operation `op` (e.g. "median") doesn't support the input dtype.
    /// It supports null, Boolean, numeric and Decimal input, and temporal input if
    /// `allow_temporal`. An unknown dtype passes, since it can't be checked yet.
    pub fn ensure_moment_input(&self, op: impl Display, allow_temporal: bool) -> PolarsResult<()> {
        self.ensure_input(op, |dt| {
            dt.is_null() || dt.is_bool() || dt.is_numeric() || (allow_temporal && dt.is_temporal())
        })
    }

    /// Returns an error if the operation `op` doesn't support the input dtype according to
    /// `supported`. An unknown dtype passes, since it can't be checked yet.
    pub fn ensure_input(
        &self,
        op: impl Display,
        supported: impl FnOnce(&DataType) -> bool,
    ) -> PolarsResult<()> {
        let dt = self.fields[0].dtype();
        polars_ensure!(
            dt.is_unknown() || supported(dt),
            InvalidOperation: "`{op}` operation not supported for dtype `{dt}`"
        );
        Ok(())
    }

    pub fn moment_dtype(&self) -> PolarsResult<Field> {
        let map_inner = |dt: &DataType| match dt {
            DataType::Boolean => DataType::Float64,
            #[cfg(feature = "dtype-f16")]
            DataType::Float16 => DataType::Float16,
            DataType::Float32 => DataType::Float32,
            DataType::Float64 => DataType::Float64,
            dt if dt.is_primitive_numeric() => DataType::Float64,
            #[cfg(feature = "dtype-date")]
            DataType::Date => DataType::Datetime(TimeUnit::Microseconds, None),
            #[cfg(feature = "dtype-datetime")]
            dt @ DataType::Datetime(_, _) => dt.clone(),
            #[cfg(feature = "dtype-duration")]
            dt @ DataType::Duration(_) => dt.clone(),
            #[cfg(feature = "dtype-time")]
            dt @ DataType::Time => dt.clone(),
            #[cfg(feature = "dtype-decimal")]
            DataType::Decimal(..) => DataType::Float64,

            // All other types get mapped to a single `null` of the same type.
            dt => dt.clone(),
        };

        self.map_dtype(|dt| match dt {
            #[cfg(feature = "dtype-array")]
            DataType::Array(inner, _) => map_inner(inner),
            DataType::List(inner) => map_inner(inner),
            _ => map_inner(dt),
        })
    }

    /// Map to a float supertype.
    pub fn map_to_float_dtype(&self) -> PolarsResult<Field> {
        self.map_dtype(|dtype| match dtype {
            #[cfg(feature = "dtype-f16")]
            DataType::Float16 => DataType::Float16,
            DataType::Float32 => DataType::Float32,
            _ => DataType::Float64,
        })
    }

    pub fn ewm_var_dtype(&self, op: &'static str, coerce_decimal: bool) -> PolarsResult<Field> {
        let leaf_dtype = self.fields[0].dtype().leaf_dtype();
        if leaf_dtype.is_duration() {
            polars_bail!(InvalidOperation: "operation `{op}` is not supported for `{leaf_dtype}`");
        }
        self.map_numeric_to_float_dtype(coerce_decimal)
    }

    /// Map to a float supertype if numeric, else preserve
    pub fn map_numeric_to_float_dtype(&self, coerce_decimal: bool) -> PolarsResult<Field> {
        self.map_dtype(|dt| {
            let should_coerce = match dt {
                #[cfg(feature = "dtype-f16")]
                DataType::Float16 => false,
                DataType::Float32 => false,
                #[cfg(feature = "dtype-decimal")]
                DataType::Decimal(..) => coerce_decimal,
                DataType::Boolean => true,
                dt => dt.is_primitive_numeric(),
            };

            if should_coerce {
                DataType::Float64
            } else {
                dt.clone()
            }
        })
    }

    /// Map to a physical type.
    pub fn to_physical_type(&self) -> PolarsResult<Field> {
        self.map_dtype(|dtype| dtype.to_physical())
    }

    /// Map a single dtype with a potentially failing mapper function.
    pub fn try_map_dtype(
        &self,
        func: impl FnOnce(&DataType) -> PolarsResult<DataType>,
    ) -> PolarsResult<Field> {
        let dtype = func(self.fields[0].dtype())?;
        Ok(Field::new(self.fields[0].name().clone(), dtype))
    }

    /// Map all dtypes with a potentially failing mapper function.
    pub fn try_map_dtypes(
        &self,
        func: impl FnOnce(&[&DataType]) -> PolarsResult<DataType>,
    ) -> PolarsResult<Field> {
        let mut fld = self.fields[0].clone();
        let dtypes = self
            .fields
            .iter()
            .map(|fld| fld.dtype())
            .collect::<Vec<_>>();
        let new_type = func(&dtypes)?;
        fld.set_dtype(new_type);
        Ok(fld)
    }

    /// Map the dtype to the "supertype" of all fields.
    pub fn map_to_supertype(&self) -> PolarsResult<Field> {
        let st = args_to_supertype(self.fields)?;
        let mut first = self.fields[0].clone();
        first.set_dtype(st);
        Ok(first)
    }

    /// Map to the dtype that the input and the fill value at `fill_idx` are cast to.
    pub fn map_to_fill_supertype(&self, fill_idx: usize) -> PolarsResult<Field> {
        let dtype = self.fields[0].dtype();
        let fill_dtype = self.fields[fill_idx].dtype();
        let st = fill_supertype(dtype, fill_dtype, None).ok_or_else(
            || polars_err!(SchemaMismatch: "failed to determine supertype of {} and {}", dtype, fill_dtype),
        )?;
        self.with_dtype(st)
    }

    /// Map the dtype to the dtype of the list/array elements.
    pub fn map_to_list_and_array_inner_dtype(&self) -> PolarsResult<Field> {
        let mut first = self.fields[0].clone();
        let dt = first
            .dtype()
            .inner_dtype()
            .cloned()
            .unwrap_or_else(|| DataType::Unknown(Default::default()));
        first.set_dtype(dt);
        Ok(first)
    }

    #[cfg(feature = "dtype-array")]
    /// Map the dtype to the dtype of the array elements, with type validation.
    pub fn try_map_to_array_inner_dtype(&self) -> PolarsResult<Field> {
        let dt = self.fields[0].dtype();
        match dt {
            DataType::Array(_, _) => self.map_to_list_and_array_inner_dtype(),
            _ => polars_bail!(InvalidOperation: "expected Array type, got: {}", dt),
        }
    }

    /// Map the dtypes to a list whose element type is the supertype of all input dtypes.
    /// Unlike `map_to_list_supertype`, List inputs are NOT unwrapped — each input dtype
    /// is treated as an element type, so `List(T)` inputs produce `List(List(T))` output.
    pub fn map_to_list_of_dtypes(&self) -> PolarsResult<Field> {
        self.try_map_dtypes(|dts| {
            let mut super_type = dts[0].clone();
            for dt in &dts[1..] {
                super_type = try_get_supertype(&super_type, dt)?;
            }
            Ok(DataType::List(Box::new(super_type)))
        })
    }

    /// Map the dtypes to the "supertype" of a list of lists.
    pub fn map_to_list_supertype(&self) -> PolarsResult<Field> {
        self.try_map_dtypes(|dts| {
            let mut super_type_inner = None;

            for dt in dts {
                match dt {
                    DataType::List(inner) => match super_type_inner {
                        None => super_type_inner = Some(*inner.clone()),
                        Some(st_inner) => {
                            super_type_inner = Some(try_get_supertype(&st_inner, inner)?)
                        },
                    },
                    dt => match super_type_inner {
                        None => super_type_inner = Some((*dt).clone()),
                        Some(st_inner) => {
                            super_type_inner = Some(try_get_supertype(&st_inner, dt)?)
                        },
                    },
                }
            }
            Ok(DataType::List(Box::new(super_type_inner.unwrap())))
        })
    }

    /// Set the timezone of a datetime dtype.
    #[cfg(feature = "timezones")]
    pub fn map_datetime_dtype_timezone(&self, tz: Option<&TimeZone>) -> PolarsResult<Field> {
        self.try_map_dtype(|dt| {
            if let DataType::Datetime(tu, _) = dt {
                Ok(DataType::Datetime(*tu, tz.cloned()))
            } else {
                polars_bail!(op = "replace-time-zone", got = dt, expected = "Datetime");
            }
        })
    }

    pub fn sum_dtype(&self) -> PolarsResult<Field> {
        self.map_dtype(sum_output_dtype)
    }

    pub fn nested_sum_type(&self) -> PolarsResult<Field> {
        let mut first = self.fields[0].clone();
        let dt = first.dtype().inner_dtype().cloned().ok_or_else(|| {
            polars_err!(
                InvalidOperation:"expected List or Array type, got dtype: {}",
                first.dtype()
            )
        })?;

        first.set_dtype(sum_output_dtype(&dt));
        Ok(first)
    }

    pub fn nested_mean_median_type(&self) -> PolarsResult<Field> {
        let mut first = self.fields[0].clone();
        use DataType::*;
        let dt = first.dtype().inner_dtype().cloned().ok_or_else(|| {
            polars_err!(
                InvalidOperation:"expected List or Array type, got dtype: {}",
                first.dtype()
            )
        })?;

        let new_dt = match dt {
            #[cfg(feature = "dtype-datetime")]
            Date => Datetime(TimeUnit::Microseconds, None),
            dt if dt.is_temporal() => dt,
            #[cfg(feature = "dtype-f16")]
            Float16 => Float16,
            Float32 => Float32,
            _ => Float64,
        };
        first.set_dtype(new_dt);
        Ok(first)
    }

    pub(super) fn pow_dtype(&self) -> PolarsResult<Field> {
        let dtype1 = self.fields[0].dtype();
        let dtype2 = self.fields[1].dtype();
        let out_dtype = if dtype1.is_integer() {
            if dtype2.is_float() { dtype2 } else { dtype1 }
        } else {
            dtype1
        };
        Ok(Field::new(self.fields[0].name().clone(), out_dtype.clone()))
    }

    pub(super) fn log_dtype(&self) -> PolarsResult<Field> {
        let dtype1 = self.fields[0].dtype();
        let dtype2 = self.fields[1].dtype();
        let out_dtype = if dtype1.is_float() {
            dtype1
        } else if dtype2.is_float() {
            dtype2
        } else {
            &DataType::Float64
        };
        Ok(Field::new(self.fields[0].name().clone(), out_dtype.clone()))
    }

    pub fn quantile_dtype(&self) -> PolarsResult<Field> {
        self.ensure_moment_input("quantile", true)?;
        let mut out = self.moment_dtype()?;
        if matches!(self.fields[1].dtype(), DataType::List(_)) {
            out.set_dtype(DataType::List(Box::new(out.dtype().clone())));
        }
        Ok(out)
    }

    #[cfg(feature = "extract_jsonpath")]
    pub fn with_opt_dtype(&self, dtype: Option<DataType>) -> PolarsResult<Field> {
        let dtype = dtype.unwrap_or_else(|| DataType::Unknown(Default::default()));
        self.with_dtype(dtype)
    }

    #[cfg(feature = "replace")]
    pub fn replace_dtype(&self, return_dtype: Option<DataType>) -> PolarsResult<Field> {
        let dtype = match return_dtype {
            Some(dtype) => dtype,
            None => {
                let new = &self.fields[2];
                let default = self.fields.get(3);

                // @3.0: Related to implicit implode see #22149.
                let inner_dtype = new.dtype().inner_dtype().unwrap_or(new.dtype());

                match default {
                    Some(default) => try_get_supertype(default.dtype(), inner_dtype)?,
                    None => inner_dtype.clone(),
                }
            },
        };
        self.with_dtype(dtype)
    }

    fn ensure_satisfies(
        self,
        mut f: impl FnMut(usize, &DataType) -> bool,
        op: &'static str,
    ) -> PolarsResult<Self> {
        for (i, field) in self.fields.iter().enumerate() {
            polars_ensure!(
                f(i, field.dtype()),
                opidx = op,
                idx = i,
                self.fields[i].dtype()
            );
        }

        Ok(self)
    }
}

pub(crate) fn args_to_supertype<D: AsRef<DataType>>(dtypes: &[D]) -> PolarsResult<DataType> {
    let mut st = dtypes[0].as_ref().clone();
    for dt in &dtypes[1..] {
        st = try_get_supertype(&st, dt.as_ref())?
    }

    match (dtypes[0].as_ref(), &st) {
        #[cfg(feature = "dtype-categorical")]
        (cat @ DataType::Categorical(_, _), DataType::String) => st = cat.clone(),
        _ => {
            if let DataType::Unknown(kind) = st {
                match kind {
                    UnknownKind::Float => st = DataType::Float64,
                    UnknownKind::Int(v) => {
                        st = materialize_dyn_int(v).dtype();
                    },
                    UnknownKind::Str => st = DataType::String,
                    _ => {},
                }
            }
        },
    }

    Ok(st)
}
