#[cfg(any(feature = "hist", feature = "cutqcut"))]
use polars_core::prelude::Categories;
use polars_core::prelude::DataType;
#[cfg(any(feature = "hist", feature = "cutqcut", feature = "rle"))]
use polars_core::prelude::Field;
#[cfg(any(feature = "hist", feature = "rle"))]
use polars_core::prelude::IDX_DTYPE;
#[cfg(feature = "cutqcut")]
use polars_core::prelude::{FrozenCategories, PlSmallStr};
#[cfg(any(
    feature = "interpolate_by",
    feature = "ewma",
    feature = "ewma_by",
    feature = "hist",
    feature = "cutqcut",
))]
use polars_dtype_spec::invalid;
use polars_dtype_spec::{Diagnostic, Operand, malformed, unsupported, validate_concrete};
use serde_json::{Value, json};

#[cfg(feature = "ewma")]
use crate::prelude::EWMOptions;
use crate::prelude::FunctionExpr;
#[cfg(feature = "interpolate")]
use crate::prelude::InterpolationMethod;
#[cfg(feature = "cutqcut")]
use crate::prelude::{BinMethod, BinOptions, DslIntervalSpec, FractionSpec};

pub(super) fn describe(f: &FunctionExpr) -> Option<(&'static str, Value)> {
    use FunctionExpr::*;

    Some(match f {
        #[cfg(feature = "interpolate")]
        Interpolate(method) => (
            "interpolate",
            json!({"method": format!("{method:?}").to_ascii_lowercase()}),
        ),
        #[cfg(feature = "interpolate_by")]
        InterpolateBy => ("interpolate_by", json!({})),
        #[cfg(feature = "ewma")]
        EwmMean { options } => ("ewm_mean", ewm_parameters(options)),
        #[cfg(feature = "ewma")]
        EwmSum { options } => ("ewm_sum", ewm_parameters(options)),
        #[cfg(feature = "ewma")]
        EwmStd { options } => ("ewm_std", ewm_parameters(options)),
        #[cfg(feature = "ewma")]
        EwmVar { options } => ("ewm_var", ewm_parameters(options)),
        #[cfg(feature = "ewma_by")]
        EwmMeanBy { half_life } | EwmSumBy { half_life } => (
            if matches!(f, EwmMeanBy { .. }) {
                "ewm_mean_by"
            } else {
                "ewm_sum_by"
            },
            json!({"half_life": {
                "months": half_life.months(),
                "weeks": half_life.weeks(),
                "days": half_life.days(),
                "nanoseconds": half_life.nanoseconds(),
                "negative": half_life.negative(),
                "parsed_int": half_life.parsed_int,
            }}),
        ),
        #[cfg(feature = "hist")]
        Hist {
            bin_count,
            include_category,
            include_breakpoint,
        } => (
            "hist",
            json!({
                "bin_count": bin_count,
                "include_category": include_category,
                "include_breakpoint": include_breakpoint,
            }),
        ),
        #[cfg(feature = "cutqcut")]
        Cut {
            breaks,
            labels,
            left_closed,
            include_breaks,
        } => (
            "cut",
            json!({
                "breaks": breaks, "labels": labels_json(labels),
                "left_closed": left_closed, "include_breaks": include_breaks,
            }),
        ),
        #[cfg(feature = "cutqcut")]
        QCut {
            probs,
            labels,
            left_closed,
            allow_duplicates,
            include_breaks,
        } => (
            "qcut",
            json!({
                "probs": probs, "labels": labels_json(labels),
                "left_closed": left_closed, "allow_duplicates": allow_duplicates,
                "include_breaks": include_breaks,
            }),
        ),
        #[cfg(feature = "cutqcut")]
        Bin(options) => describe_bin(options),
        #[cfg(feature = "rle")]
        RLE => ("rle", json!({})),
        #[cfg(feature = "rle")]
        RLEID => ("rle_id", json!({})),
        _ => return None,
    })
}

#[cfg(feature = "ewma")]
fn ewm_parameters(options: &EWMOptions) -> Value {
    json!({
        "alpha": options.alpha, "adjust": options.adjust, "bias": options.bias,
        "min_samples": options.min_samples, "ignore_nulls": options.ignore_nulls,
    })
}

#[cfg(feature = "cutqcut")]
fn labels_json(labels: &Option<Vec<PlSmallStr>>) -> Value {
    json!(
        labels
            .as_ref()
            .map(|labels| labels.iter().map(|s| s.as_str()).collect::<Vec<_>>())
    )
}

#[cfg(feature = "cutqcut")]
fn describe_bin(options: &BinOptions) -> (&'static str, Value) {
    let (name, spec, right_closed) = match &options.method {
        BinMethod::Intervals { spec, right_closed } => {
            let (name, spec) = match spec {
                DslIntervalSpec::Breaks(breaks) => (
                    "bin_intervals.breaks",
                    json!({"kind": "breaks", "len": breaks.len(), "dtype": super::describe(breaks.dtype())}),
                ),
                DslIntervalSpec::Count(count) => (
                    "bin_intervals.count",
                    json!({"kind": "count", "count": count.get()}),
                ),
            };
            (name, spec, Some(*right_closed))
        },
        BinMethod::Quantiles { spec, right_closed } => (
            "bin_quantiles",
            fraction_parameters(spec),
            Some(*right_closed),
        ),
        BinMethod::Ranks { spec } => ("bin_ranks", fraction_parameters(spec), None),
    };
    (
        name,
        json!({
            "spec": spec, "right_closed": right_closed, "labels": labels_json(&options.labels),
            "include_intervals": options.include_intervals,
        }),
    )
}

#[cfg(feature = "cutqcut")]
fn fraction_parameters(spec: &FractionSpec) -> Value {
    match spec {
        FractionSpec::Explicit(fractions) => json!({"kind": "explicit", "fractions": &**fractions}),
        FractionSpec::Count(count) => json!({"kind": "count", "count": count.get()}),
    }
}

pub(super) fn infer(f: &FunctionExpr, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    #[cfg(any(
        feature = "interpolate",
        feature = "interpolate_by",
        feature = "ewma",
        feature = "ewma_by",
        feature = "hist",
        feature = "rle",
    ))]
    use DataType::*;
    use FunctionExpr::*;

    let Some((input, args)) = inputs.split_first() else {
        return Err(malformed("expected a statistical transform input"));
    };
    let dt = typed(input, 0)?;
    match (f, args) {
        #[cfg(feature = "interpolate")]
        (Interpolate(method), []) if dt.is_numeric() || dt.is_temporal() => Ok(
            if matches!(method, InterpolationMethod::Linear) && dt.is_integer() {
                Float64
            } else {
                dt.clone()
            },
        ),
        #[cfg(feature = "interpolate")]
        (Interpolate(_), []) => Err(unsupported("interpolation domain not covered").operand(0)),
        #[cfg(feature = "interpolate_by")]
        (InterpolateBy, [by]) => {
            let by = typed(by, 1)?;
            if !matches!(
                by,
                Date | Datetime(..) | Int32 | Int64 | UInt32 | UInt64 | Float32 | Float64
            ) {
                return Err(invalid("unsupported interpolation coordinate dtype").operand(1));
            }
            match dt {
                Float32 | Float64 => Ok(dt.clone()),
                Int32 | Int64 | UInt32 | UInt64 => Ok(Float64),
                _ => Err(invalid("unsupported interpolate_by value dtype").operand(0)),
            }
        },
        #[cfg(feature = "ewma")]
        (
            EwmMean { options } | EwmSum { options } | EwmVar { options } | EwmStd { options },
            [],
        ) => {
            if !(0.0..=1.0).contains(&options.alpha) {
                return Err(invalid("ewm alpha must be between zero and one").at("alpha"));
            }
            match dt {
                Float16 | Float32 | Float64 => Ok(dt.clone()),
                dt if dt.is_numeric() || dt.is_bool() => Ok(Float64),
                _ => Err(unsupported("ewm cast of this dtype is not covered").operand(0)),
            }
        },
        #[cfg(feature = "ewma_by")]
        (EwmMeanBy { half_life } | EwmSumBy { half_life }, [times]) => {
            let zone = match typed(times, 1)? {
                Datetime(_, zone) => zone.as_ref(),
                Date | Int32 | Int64 | UInt32 | UInt64 => None,
                _ => return Err(invalid("unsupported ewm time dtype").operand(1)),
            };
            if half_life.negative() || !half_life.is_constant_duration(zone) {
                return Err(
                    invalid("ewm requires a nonnegative constant half-life").at("half_life")
                );
            }
            if half_life.is_zero() {
                return Err(unsupported("zero ewm half-life is not covered").at("half_life"));
            }
            match dt {
                Float16 | Float32 | Float64 => Ok(dt.clone()),
                Int32 | Int64 | UInt32 | UInt64 => Ok(Float64),
                _ => Err(invalid("unsupported ewm-by value dtype").operand(0)),
            }
        },
        #[cfg(feature = "hist")]
        (
            Hist {
                bin_count,
                include_category,
                include_breakpoint,
            },
            [] | [_],
        ) => {
            if !dt.is_primitive_numeric() {
                return Err(invalid("hist requires integer or float input").operand(0));
            }
            if let [bins] = args {
                if bin_count.is_some() {
                    return Err(invalid("hist accepts either bin_count or bins, not both"));
                }
                let bins = typed(bins, 1)?;
                if !bins.is_numeric() && !bins.is_null() {
                    return Err(invalid("hist bin edges must be numeric").operand(1));
                }
            }
            if !*include_breakpoint && !*include_category {
                return Ok(IDX_DTYPE);
            }
            let mut fields = Vec::new();
            if *include_breakpoint {
                fields.push(Field::new("breakpoint".into(), Float64));
            }
            if *include_category {
                fields.push(Field::new(
                    "category".into(),
                    DataType::from_categories(Categories::global()),
                ));
            }
            fields.push(Field::new("count".into(), IDX_DTYPE));
            Ok(DataType::new_struct(fields))
        },
        #[cfg(feature = "cutqcut")]
        (
            Cut {
                breaks,
                labels,
                left_closed,
                include_breaks,
            },
            [],
        ) => {
            check_cut_input(dt)?;
            if breaks.iter().any(|b| !b.is_finite()) {
                return Err(invalid("cut breakpoints must be finite").at("breaks"));
            }
            let mut breaks = breaks.clone();
            breaks.sort_unstable_by(f64::total_cmp);
            if breaks.windows(2).any(|p| p[0] == p[1]) {
                return Err(invalid("cut breakpoints must be distinct").at("breaks"));
            }
            let auto;
            let labels = if let Some(labels) = labels {
                labels
            } else {
                auto = polars_core::utils::cut::compute_cut_labels(&breaks, *left_closed)
                    .map_err(|_| invalid("could not form cut labels").at("labels"))?;
                &auto
            };
            Ok(cut_dtype(
                enum_labels(labels, breaks.len() + 1)?,
                *include_breaks,
            ))
        },
        #[cfg(feature = "cutqcut")]
        (
            QCut {
                probs,
                labels,
                include_breaks,
                ..
            },
            [],
        ) => {
            check_cut_input(dt)?;
            if probs.iter().any(|p| !(0.0..=1.0).contains(p)) {
                return Err(invalid("qcut probabilities must be in [0, 1]").at("probs"));
            }
            if let Some(labels) = labels
                && labels.len() != probs.len() + 1
            {
                return Err(invalid("expected one qcut label per bin").at("labels"));
            }
            Ok(cut_dtype(
                DataType::from_categories(Categories::global()),
                *include_breaks,
            ))
        },
        #[cfg(feature = "cutqcut")]
        (Bin(options), []) => infer_bin(dt, options),
        #[cfg(feature = "rle")]
        (RLE | RLEID, []) => {
            if !dt.is_ord() && !matches!(dt, Null | BinaryOffset) {
                return Err(unsupported("run equality of this dtype is not covered").operand(0));
            }
            if matches!(f, RLE) {
                Ok(DataType::new_struct([
                    Field::new("len".into(), IDX_DTYPE),
                    Field::new("value".into(), dt.clone()),
                ]))
            } else {
                Ok(IDX_DTYPE)
            }
        },
        _ => Err(malformed(
            "unexpected statistical transform or operand count",
        )),
    }
}

fn typed(arg: &Operand, index: usize) -> Result<&DataType, Diagnostic> {
    let Operand::Typed(dt) = arg else {
        return Err(unsupported("operand needs a concrete dtype").operand(index));
    };
    validate_concrete(dt).map_err(|e| e.operand(index))?;
    Ok(dt)
}

#[cfg(feature = "cutqcut")]
fn check_cut_input(dt: &DataType) -> Result<(), Diagnostic> {
    if dt.is_numeric() || dt.is_null() {
        Ok(())
    } else {
        Err(unsupported("cut cast of this dtype is not covered").operand(0))
    }
}

#[cfg(feature = "cutqcut")]
fn enum_labels(labels: &[PlSmallStr], n_bins: usize) -> Result<DataType, Diagnostic> {
    if labels.len() != n_bins {
        return Err(invalid("expected one label per bin").at("labels"));
    }
    let domain = FrozenCategories::new(labels.iter().map(|s| s.as_str()))
        .map_err(|_| invalid("bin labels cannot form an enum").at("labels"))?;
    Ok(DataType::from_frozen_categories(domain))
}

#[cfg(feature = "cutqcut")]
fn cut_dtype(category: DataType, include_breaks: bool) -> DataType {
    if include_breaks {
        DataType::new_struct([
            Field::new("breakpoint".into(), DataType::Float64),
            Field::new("category".into(), category),
        ])
    } else {
        category
    }
}

#[cfg(feature = "cutqcut")]
fn infer_bin(dt: &DataType, options: &BinOptions) -> Result<DataType, Diagnostic> {
    if options.method.requires_numeric_input() {
        if !dt.is_numeric() {
            return Err(invalid("this binning method requires numeric input").operand(0));
        }
    } else if !dt.is_ord() {
        return Err(invalid("this binning method requires orderable input").operand(0));
    }
    let n_bins = match &options.method {
        BinMethod::Intervals { spec, .. } => match spec {
            DslIntervalSpec::Breaks(breaks) => {
                validate_concrete(breaks.dtype()).map_err(|e| e.at("breaks"))?;
                if dt != breaks.dtype() {
                    return Err(unsupported("bin endpoint coercion is not covered").at("breaks"));
                }
                breaks.len() + 1
            },
            DslIntervalSpec::Count(count) => count.get(),
        },
        BinMethod::Quantiles { spec, .. } | BinMethod::Ranks { spec } => spec.n_bins(),
    };
    let bin = match &options.labels {
        None => DataType::UInt32,
        Some(labels) => enum_labels(labels, n_bins)?,
    };
    Ok(if options.include_intervals {
        DataType::new_struct([
            Field::new("bin".into(), bin),
            Field::new("left".into(), dt.clone()),
            Field::new("right".into(), dt.clone()),
        ])
    } else {
        bin
    })
}
