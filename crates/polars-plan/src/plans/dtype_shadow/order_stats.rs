use polars_compute::decimal::DEC128_MAX_PREC;
use polars_core::prelude::{DataType, IDX_DTYPE, PlSmallStr, TimeUnit};
use polars_core::utils::materialize_dyn_int;
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed, unsupported, validate_concrete};
use serde_json::{Value, json};

use crate::prelude::FunctionExpr;

pub(super) fn describe(f: &FunctionExpr) -> Option<(&'static str, Value)> {
    use FunctionExpr::*;

    let (name, params) = match f {
        NullCount => ("null_count", json!({})),
        ArgUnique => ("arg_unique", json!({})),
        ArgMin => ("arg_min", json!({})),
        ArgMax => ("arg_max", json!({})),
        ArgSort {
            descending,
            nulls_last,
        } => (
            "arg_sort",
            json!({"descending": descending, "nulls_last": nulls_last}),
        ),
        MinBy => ("min_by", json!({})),
        MaxBy => ("max_by", json!({})),
        Product => ("product", json!({})),
        Quantile { method } => ("quantile", json!({"method": <&'static str>::from(*method)})),
        #[cfg(feature = "approx_unique")]
        ApproxNUnique => ("approx_n_unique", json!({})),
        #[cfg(feature = "approx_quantile")]
        ApproxQuantile {
            method,
            error,
            use_formal_bound,
        } => {
            use polars_compute::approx_quantile::ApproxQuantileMethod as M;

            let method = match method {
                M::Auto => "auto",
                M::KLL => "kll",
                M::ReqSketch { hra: true } => "req_hi",
                M::ReqSketch { hra: false } => "req_lo",
                M::DoubleReqSketch => "req_both",
            };
            (
                "approx_quantile",
                json!({"method": method, "error": error, "use_formal_bound": use_formal_bound}),
            )
        },
        #[cfg(feature = "moment")]
        Skew(bias) => ("skew", json!({"bias": bias})),
        #[cfg(feature = "moment")]
        Kurtosis(fisher, bias) => ("kurtosis", json!({"fisher": fisher, "bias": bias})),
        #[cfg(feature = "rank")]
        Rank { options, seed } => (
            "rank",
            json!({
                "method": format!("{:?}", options.method).to_ascii_lowercase(),
                "descending": options.descending,
                "seed": seed,
            }),
        ),
        #[cfg(feature = "mode")]
        Mode { maintain_order } => ("mode", json!({"maintain_order": maintain_order})),
        Unique(maintain_order) => ("unique", json!({"maintain_order": maintain_order})),
        #[cfg(feature = "unique_counts")]
        UniqueCounts => ("unique_counts", json!({})),
        #[cfg(feature = "dtype-struct")]
        ValueCounts {
            sort,
            parallel,
            name,
            normalize,
        } => (
            "value_counts",
            json!({"sort": sort, "parallel": parallel, "name": name.as_str(), "normalize": normalize}),
        ),
        #[cfg(feature = "top_k")]
        TopK { descending } => ("top_k", json!({"descending": descending})),
        #[cfg(feature = "top_k")]
        TopKBy { descending } => ("top_k_by", json!({"descending": descending})),
        #[cfg(feature = "arg_where")]
        ArgWhere => ("arg_where", json!({})),
        #[cfg(feature = "index_of")]
        IndexOf => ("index_of", json!({})),
        #[cfg(feature = "search_sorted")]
        SearchSorted { side, descending } => (
            "search_sorted",
            json!({"side": format!("{side:?}").to_ascii_lowercase(), "descending": descending}),
        ),
        _ => return None,
    };
    Some((name, params))
}

pub(super) fn infer(
    f: &FunctionExpr,
    inputs: &[Operand],
    first_name: Option<&PlSmallStr>,
) -> Result<DataType, Diagnostic> {
    use DataType::{Boolean as Bool, *};
    use FunctionExpr::*;

    #[cfg(not(feature = "dtype-struct"))]
    let _ = first_name;
    for (i, operand) in inputs.iter().enumerate() {
        if let Operand::Typed(dt) = operand {
            validate_concrete(dt).map_err(|e| e.operand(i))?;
        }
    }

    match (f, inputs) {
        (NullCount, [_]) => Ok(IDX_DTYPE),
        (ArgMin | ArgMax | ArgSort { .. } | ArgUnique, [input]) => {
            ordered(input, 0)?;
            Ok(IDX_DTYPE)
        },
        (MinBy | MaxBy, [input, by]) => {
            ordered(by, 1)?;
            Ok(typed(input, 0)?.clone())
        },
        (Product, [input]) => {
            let literal_dtype;
            let dt = match input {
                Operand::Typed(dt) => dt,
                Operand::IntLiteral(v) => {
                    literal_dtype = materialize_dyn_int(*v).dtype();
                    &literal_dtype
                },
            };
            match dt {
                Bool | Int8 | UInt8 | Int16 | UInt16 | Int32 | UInt32 | Int64 => Ok(Int64),
                Float16 | Float32 | Float64 | Int128 | UInt64 | UInt128 => Ok(dt.clone()),
                Decimal(_, s) => Ok(Decimal(DEC128_MAX_PREC, *s)),
                _ => Err(invalid("product requires numeric or boolean input").operand(0)),
            }
        },
        (Quantile { .. }, [input, fraction]) => {
            let list = quantile_fraction_is_list(fraction)?;
            let dt = typed(input, 0)?;
            let value = match dt {
                Float16 | Float32 | Float64 | Null | Datetime(..) | Duration(_) | Time => {
                    dt.clone()
                },
                Date => Datetime(TimeUnit::Microseconds, None),
                Bool | Decimal(..) => Float64,
                _ if dt.is_integer() => Float64,
                _ => {
                    return Err(invalid(
                        "quantile requires numeric, boolean, temporal or null input",
                    )
                    .operand(0));
                },
            };
            Ok(if list { List(Box::new(value)) } else { value })
        },
        #[cfg(feature = "approx_unique")]
        (ApproxNUnique, [input]) => {
            let dt = ordered(input, 0)?;
            if dt.is_nested() || matches!(dt, BinaryOffset) {
                return Err(
                    unsupported("approximate distinct count of this dtype is not covered")
                        .operand(0),
                );
            }
            Ok(IDX_DTYPE)
        },
        #[cfg(feature = "approx_quantile")]
        (ApproxQuantile { error, .. }, [input, fraction]) => {
            if !(polars_compute::approx_quantile::MIN_ERROR..1.0).contains(error) {
                return Err(invalid("approximate quantile error is outside [2^-32, 1)").at("error"));
            }
            let list = quantile_fraction_is_list(fraction)?;
            let value = ordered(input, 0)?.clone();
            Ok(if list { List(Box::new(value)) } else { value })
        },
        #[cfg(feature = "moment")]
        (Skew(_) | Kurtosis(..), [input]) => {
            let dt = typed(input, 0)?;
            if !dt.is_numeric() && !matches!(dt, Bool | Null) {
                return Err(unsupported("moment cast of this dtype is not covered").operand(0));
            }
            Ok(Float64)
        },
        #[cfg(feature = "rank")]
        (Rank { options, .. }, [input]) => {
            let dt = ordered(input, 0)?;
            if dt.is_nested() {
                return Err(
                    unsupported("rank tie comparison for nested input is not covered").operand(0),
                );
            }
            if matches!(options.method, polars_defs::expr::RankMethod::Average) {
                Ok(Float64)
            } else {
                Ok(IDX_DTYPE)
            }
        },
        #[cfg(feature = "mode")]
        (Mode { .. }, [input]) => Ok(ordered(input, 0)?.clone()),
        (Unique(_), [input]) => Ok(ordered(input, 0)?.clone()),
        #[cfg(feature = "unique_counts")]
        (UniqueCounts, [input]) => {
            ordered(input, 0)?;
            Ok(IDX_DTYPE)
        },
        #[cfg(feature = "dtype-struct")]
        (
            ValueCounts {
                name, normalize, ..
            },
            [input],
        ) => {
            use polars_core::prelude::Field;

            let dt = ordered(input, 0)?;
            let field = first_name.ok_or_else(|| unsupported("input field name is not known"))?;
            if field == name {
                return Err(invalid("value and count fields must have distinct names").at("name"));
            }
            let count = if *normalize { Float64 } else { IDX_DTYPE };
            Ok(Struct(vec![
                Field::new(field.clone(), dt.clone()),
                Field::new(name.clone(), count),
            ]))
        },
        #[cfg(feature = "top_k")]
        (TopK { .. }, [_]) => Err(invalid("top_k requires a count operand").operand(1)),
        #[cfg(feature = "top_k")]
        (TopK { .. }, [input, k]) => {
            check_k(k)?;
            Ok(ordered(input, 0)?.clone())
        },
        #[cfg(feature = "top_k")]
        (TopKBy { descending }, [input, k, keys @ ..]) if !keys.is_empty() => {
            if descending.len() != 1 && descending.len() != keys.len() {
                return Err(invalid("top-k order flags must match the key count").at("descending"));
            }
            check_k(k)?;
            for (i, key) in keys.iter().enumerate() {
                ordered(key, i + 2)?;
            }
            Ok(typed(input, 0)?.clone())
        },
        #[cfg(feature = "arg_where")]
        (ArgWhere, [Operand::Typed(Bool)]) => Ok(IDX_DTYPE),
        #[cfg(feature = "arg_where")]
        (ArgWhere, [_]) => Err(invalid("arg_where requires boolean input").operand(0)),
        #[cfg(feature = "index_of")]
        (IndexOf, [input, needle]) => {
            let dt = ordered(input, 0)?;
            let needle_dt = typed(needle, 1)?;
            if dt != needle_dt && !needle_dt.is_null() {
                return Err(
                    unsupported("index_of comparison requires unmodeled coercion").operand(1),
                );
            }
            Ok(IDX_DTYPE)
        },
        #[cfg(feature = "search_sorted")]
        (SearchSorted { .. }, [input, needle]) => {
            let dt = ordered(input, 0)?;
            if dt.is_null() || dt != typed(needle, 1)? {
                return Err(
                    unsupported("search_sorted comparison is outside covered pairs").operand(1),
                );
            }
            Ok(IDX_DTYPE)
        },
        _ => Err(malformed(
            "unexpected order/statistics function or operand count",
        )),
    }
}

fn typed(arg: &Operand, index: usize) -> Result<&DataType, Diagnostic> {
    match arg {
        Operand::Typed(dt) => Ok(dt),
        Operand::IntLiteral(_) => Err(unsupported("operand needs a concrete dtype").operand(index)),
    }
}

fn ordered(arg: &Operand, index: usize) -> Result<&DataType, Diagnostic> {
    use DataType::*;

    let dt = typed(arg, index)?;
    if dt.is_numeric()
        || dt.is_temporal()
        || dt.is_nested()
        || dt.is_categorical()
        || dt.is_enum()
        || matches!(dt, Boolean | Binary | BinaryOffset | String | Null)
    {
        Ok(dt)
    } else {
        Err(unsupported("no covered ordering/distinctness contract").operand(index))
    }
}

fn quantile_fraction_is_list(fraction: &Operand) -> Result<bool, Diagnostic> {
    match fraction {
        Operand::IntLiteral(0 | 1) => Ok(false),
        Operand::IntLiteral(_) => Err(invalid("quantile fraction must be in [0, 1]").operand(1)),
        Operand::Typed(DataType::List(inner)) if inner.is_numeric() || inner.is_null() => Ok(true),
        Operand::Typed(dt) if dt.is_numeric() || dt.is_null() => Ok(false),
        _ => Err(invalid("quantile fraction must be a number or list of numbers").operand(1)),
    }
}

#[cfg(feature = "top_k")]
fn check_k(k: &Operand) -> Result<(), Diagnostic> {
    match k {
        Operand::IntLiteral(_) => Ok(()),
        Operand::Typed(dt) if dt.is_integer() => Ok(()),
        _ => Err(unsupported("top-k count requires unmodeled coercion").operand(1)),
    }
}
