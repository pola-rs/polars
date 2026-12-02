#[cfg(feature = "array_to_struct")]
use polars_buffer::Buffer;
use polars_core::utils::try_get_supertype;
use polars_utils::format_list;
use polars_utils::slice_enum::Slice;

use super::schema::concat_inner_supertype;
use super::*;

#[derive(Clone, Eq, PartialEq, Hash, Debug)]
#[cfg_attr(feature = "ir_serde", derive(serde::Serialize, serde::Deserialize))]
pub enum IRArrayFunction {
    Length,
    Min,
    Max,
    Sum,
    Dot,
    ToList,
    Std(u8),
    Var(u8),
    Mean,
    Median,
    Sort(SortOptions),
    ArgMin,
    ArgMax,
    Get(bool),
    Join(bool),
    #[cfg(feature = "is_in")]
    Contains {
        nulls_equal: bool,
        /// Runtime cast chosen by type coercion; inexact needles match nothing.
        needle_cast: Option<DataType>,
    },
    #[cfg(feature = "array_count")]
    CountMatches,
    Shift,
    Explode(ExplodeOptions),
    Concat,
    Slice(i64, i64),
    #[cfg(feature = "array_to_struct")]
    ToStruct {
        fields: Buffer<PlSmallStr>,
    },
}

impl<'a> FieldsMapper<'a> {
    /// Validate that the dtype is an array.
    pub fn ensure_is_array(self) -> PolarsResult<Self> {
        let dt = self.args()[0].dtype();
        polars_ensure!(
            dt.is_array(),
            InvalidOperation:
            "expected Array datatype for array operation, got: {dt:?}"
        );
        Ok(self)
    }
}

impl IRArrayFunction {
    pub(super) fn get_field(&self, mapper: FieldsMapper) -> PolarsResult<Field> {
        use IRArrayFunction::*;

        match self {
            Concat => Ok(Field::new(
                mapper
                    .args()
                    .first()
                    .map_or(PlSmallStr::EMPTY, |x| x.name.clone()),
                concat_arr_output_dtype(
                    &mut mapper.args().iter().map(|x| (x.name.as_str(), &x.dtype)),
                )?,
            )),
            Length => mapper.ensure_is_array()?.with_dtype(IDX_DTYPE),
            Min | Max => mapper
                .ensure_is_array()?
                .map_to_list_and_array_inner_dtype(),
            Sum => mapper.ensure_is_array()?.nested_sum_type(),
            Dot => {
                let args = mapper.args();
                polars_ensure!(
                    args.len() == 2,
                    InvalidOperation: "arr.dot expects two arguments, got {}", args.len()
                );

                let (lhs_inner, lhs_width) = match args[0].dtype() {
                    DataType::Array(inner, width) => (inner.as_ref(), *width),
                    dtype => polars_bail!(
                        InvalidOperation:
                        "expected Array datatype for array operation, got: {dtype:?}"
                    ),
                };
                let (rhs_inner, rhs_width) = match args[1].dtype() {
                    DataType::Array(inner, width) => (inner.as_ref(), *width),
                    dtype => polars_bail!(
                        InvalidOperation:
                        "arr.dot expects Array inputs, got {dtype}"
                    ),
                };

                polars_ensure!(
                    lhs_width == rhs_width,
                    ShapeMismatch:
                    "arr.dot requires equal array widths, got {lhs_width} and {rhs_width}"
                );
                let inner_dtype = try_get_supertype(lhs_inner, rhs_inner)?;
                polars_ensure!(
                    inner_dtype.is_supported_array_dot_input(),
                    InvalidOperation:
                    "arr.dot does not support input dtypes {} and {} with supertype {inner_dtype}",
                    args[0].dtype(), args[1].dtype()
                );

                mapper.with_dtype(sum_output_dtype(&inner_dtype))
            },
            ToList => mapper
                .ensure_is_array()?
                .try_map_dtype(map_array_dtype_to_list_dtype),
            Std(_) => mapper.ensure_is_array()?.var_dtype("std"),
            Var(_) => mapper.ensure_is_array()?.var_dtype("var"),
            Mean => mapper.ensure_is_array()?.moment_dtype(),
            Median => mapper.ensure_is_array()?.moment_dtype(),
            Sort(_) => mapper.ensure_is_array()?.with_same_dtype(),
            ArgMin | ArgMax => mapper.ensure_is_array()?.with_dtype(IDX_DTYPE),
            Get(_) => mapper
                .ensure_is_array()?
                .map_to_list_and_array_inner_dtype(),
            Join(_) => mapper.ensure_is_array()?.with_dtype(DataType::String),
            #[cfg(feature = "is_in")]
            Contains { .. } => mapper.ensure_is_array()?.with_dtype(DataType::Boolean),
            #[cfg(feature = "array_count")]
            CountMatches => mapper.ensure_is_array()?.with_dtype(IDX_DTYPE),
            Shift => mapper.ensure_is_array()?.with_same_dtype(),
            Explode { .. } => mapper.ensure_is_array()?.try_map_to_array_inner_dtype(),
            Slice(offset, length) => mapper
                .ensure_is_array()?
                .try_map_dtype(map_to_array_fixed_length(offset, length)),
            #[cfg(feature = "array_to_struct")]
            ToStruct { fields } => mapper.ensure_is_array()?.try_map_dtype(|dtype| {
                let DataType::Array(inner, _) = dtype else {
                    polars_bail!(InvalidOperation: "expected Array type, got: {dtype}")
                };

                Ok(DataType::Struct(
                    fields
                        .iter()
                        .map(|name| Field::new(name.clone(), inner.as_ref().clone()))
                        .collect(),
                ))
            }),
        }
    }

    pub fn function_options(&self) -> FunctionOptions {
        use IRArrayFunction as A;
        match self {
            #[cfg(feature = "is_in")]
            A::Contains { .. } => FunctionOptions::elementwise(),
            #[cfg(feature = "array_count")]
            A::CountMatches => FunctionOptions::elementwise(),
            A::Concat => FunctionOptions::elementwise()
                .with_flags(|f| f | FunctionFlags::INPUT_WILDCARD_EXPANSION),
            A::Dot => FunctionOptions::elementwise()
                .with_casting_rules(CastingRules::cast_to_supertypes()),
            A::Length
            | A::Min
            | A::Max
            | A::Sum
            | A::ToList
            | A::Std(_)
            | A::Var(_)
            | A::Mean
            | A::Median
            | A::Sort(_)
            | A::ArgMin
            | A::ArgMax
            | A::Get(_)
            | A::Join(_)
            | A::Shift
            | A::Slice(_, _) => FunctionOptions::elementwise(),
            A::Explode { .. } => FunctionOptions::row_separable(),
            #[cfg(feature = "array_to_struct")]
            A::ToStruct { fields: _ } => FunctionOptions::elementwise(),
        }
    }
}

fn map_array_dtype_to_list_dtype(datatype: &DataType) -> PolarsResult<DataType> {
    if let DataType::Array(inner, _) = datatype {
        Ok(DataType::List(inner.clone()))
    } else {
        polars_bail!(ComputeError: "expected array dtype, got {}", datatype)
    }
}

fn map_to_array_fixed_length(
    offset: &i64,
    length: &i64,
) -> impl FnOnce(&DataType) -> PolarsResult<DataType> {
    move |datatype: &DataType| {
        if let DataType::Array(inner, array_len) = datatype {
            let length: usize = if *length < 0 {
                (*array_len as i64 + *length).max(0)
            } else {
                *length
            }.try_into().map_err(|_| {
                polars_err!(OutOfBounds: "length must be a non-negative integer, got: {}", length)
            })?;
            let width = Slice::from((*offset, length)).resolve(*array_len).len();
            Ok(DataType::Array(inner.clone(), width))
        } else {
            polars_bail!(ComputeError: "expected array dtype, got {}", datatype);
        }
    }
}

impl Display for IRArrayFunction {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        use IRArrayFunction::*;
        let name = match self {
            Concat => "concat",
            Length => "length",
            Min => "min",
            Max => "max",
            Sum => "sum",
            Dot => "dot",
            ToList => "to_list",
            Std(_) => "std",
            Var(_) => "var",
            Mean => "mean",
            Median => "median",
            Sort(_) => "sort",
            ArgMin => "arg_min",
            ArgMax => "arg_max",
            Get(_) => "get",
            Join(_) => "join",
            #[cfg(feature = "is_in")]
            Contains { .. } => "contains",
            #[cfg(feature = "array_count")]
            CountMatches => "count_matches",
            Shift => "shift",
            Slice(_, _) => "slice",
            Explode { .. } => "explode",
            #[cfg(feature = "array_to_struct")]
            ToStruct { fields: _ } => "to_struct",
        };
        write!(f, "arr.{name}")
    }
}

/// Determine the output dtype of a `concat_arr` operation. Also performs validation to ensure input
/// dtypes are compatible.
fn concat_arr_output_dtype(
    inputs: &mut dyn ExactSizeIterator<Item = (&str, &DataType)>,
) -> PolarsResult<DataType> {
    #[allow(clippy::len_zero)]
    if inputs.len() == 0 {
        // should not be reachable - we did not set ALLOW_EMPTY_INPUTS
        panic!();
    }

    let inputs: Vec<_> = inputs
        .map(|(name, dtype)| {
            let (inner_dtype, width) = match dtype {
                DataType::Array(inner, width) => (inner.as_ref(), *width),
                dt => (dt, 1),
            };
            (name, dtype, inner_dtype, width)
        })
        .collect();

    let is_dyn = |dt: &DataType| matches!(dt, DataType::Unknown(kind) if *kind != UnknownKind::Any);
    let &(first_name, first_dtype, first_inner_dtype, _) = inputs
        .iter()
        .find(|(_, _, inner_dtype, _)| !is_dyn(inner_dtype))
        .unwrap_or(&inputs[0]);

    let mut out_width = 0;
    for &(col_name, dtype, inner_dtype, width) in &inputs {
        out_width += width;

        if !is_dyn(inner_dtype) && inner_dtype != first_inner_dtype {
            polars_bail!(
                SchemaMismatch:
                "concat_arr dtype mismatch: expected {} or array[{}] dtype to match dtype of first \
                input column (name: {}, dtype: {}), got {} instead for column {}",
                first_inner_dtype, first_inner_dtype, first_name, first_dtype, dtype, col_name,
            )
        }
    }

    // Dynamic literals widen the inner dtype as they do in `concat_list`.
    let out_inner_dtype = concat_inner_supertype(inputs.iter().map(|(_, _, inner, _)| *inner))
        .ok()
        .filter(|dt| {
            !matches!(dt, DataType::Unknown(UnknownKind::Any))
                || matches!(first_inner_dtype, DataType::Unknown(UnknownKind::Any))
        })
        .ok_or_else(|| {
            let dtypes: Vec<_> = inputs.iter().map(|(_, dtype, _, _)| *dtype).collect();
            polars_err!(
                SchemaMismatch:
                "concat_arr dtype mismatch: failed to determine supertype of {}",
                format_list!(&dtypes),
            )
        })?;

    Ok(DataType::Array(Box::new(out_inner_dtype), out_width))
}
