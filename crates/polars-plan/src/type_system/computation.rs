//! A resolved arithmetic call describes conversions, not intermediate buffers.

use polars_core::chunked_array::cast::CastOptions;
use polars_core::prelude::*;

#[cfg(feature = "dtype-decimal")]
use crate::dsl::DecimalArithOp;
use crate::dsl::{Operator, TruncArithOp};
use crate::plans::ArithmeticPolicy;
use crate::utils::lossless_primitive_cast;

pub enum Conversion {
    Identity,
    Widen(DataType),
    Cast(DataType, CastOptions),
}

impl Conversion {
    pub(super) fn numeric(from: &DataType, to: &DataType) -> Self {
        if from == to {
            Self::Identity
        } else if from.is_primitive_numeric()
            && to.is_primitive_numeric()
            && lossless_primitive_cast(from, to)
        {
            Self::Widen(to.clone())
        } else {
            // Strict controls invalid values, not rounding (e.g. Int64 to Float64).
            Self::Cast(to.clone(), CastOptions::Strict)
        }
    }
}

#[derive(Clone, Copy)]
pub enum Arithmetic {
    Binary(Operator),
    WithPolicy(Operator, ArithmeticPolicy),
    Trunc(TruncArithOp),
    #[cfg(feature = "dtype-decimal")]
    Decimal {
        op: DecimalArithOp,
        guard_errors: bool,
    },
}

pub struct Computation {
    pub(super) inputs: [Conversion; 2],
    pub(super) operation: Arithmetic,
    pub(super) computed: DataType,
    pub(super) output: Conversion,
}

impl Computation {
    pub(super) fn aligned(
        inputs: [&DataType; 2],
        operation: Arithmetic,
        computed: DataType,
    ) -> Self {
        Self {
            inputs: inputs.map(|dt| Conversion::numeric(dt, &computed)),
            operation,
            computed,
            output: Conversion::Identity,
        }
    }

    pub(super) fn cast_output(mut self, to: &DataType) -> Self {
        self.output = Conversion::numeric(&self.computed, to);
        self
    }

    pub fn dtype(&self) -> &DataType {
        match &self.output {
            Conversion::Identity => &self.computed,
            Conversion::Widen(dt) | Conversion::Cast(dt, _) => dt,
        }
    }

    pub fn into_parts(self) -> ([Conversion; 2], Arithmetic, DataType, Conversion) {
        (self.inputs, self.operation, self.computed, self.output)
    }
}
