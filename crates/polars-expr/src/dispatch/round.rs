use polars_core::error::PolarsResult;
use polars_core::prelude::{Column, DataType};
use polars_core::series::Series;
use polars_defs::expr::RoundMode;
use polars_ops::series::{RoundSeries, round_to as round_series_to};

pub(super) fn round(c: &Column, decimals: u32, mode: RoundMode) -> PolarsResult<Column> {
    c.try_apply_unary_elementwise(|s| s.round(decimals, mode))
}

pub(super) fn round_for_cast(c: &Column, dtype: &DataType, strict: bool) -> PolarsResult<Column> {
    c.try_apply_unary_elementwise(|s| polars_ops::series::round_for_cast(s, dtype, strict))
}

pub(super) fn round_to(c: &mut [Column], mode: RoundMode) -> PolarsResult<Column> {
    c[0].try_apply_broadcasting_binary_elementwise(&c[1], |s, decimals| {
        round_series_to(s, decimals.i64()?, mode)
    })
}

pub(super) fn round_sig_figs(c: &Column, digits: i32) -> PolarsResult<Column> {
    c.try_apply_unary_elementwise(|s| s.round_sig_figs(digits))
}

pub(super) fn truncate(c: &Column, decimals: u32) -> PolarsResult<Column> {
    c.try_apply_unary_elementwise(|s| s.truncate(decimals))
}

pub(super) fn floor(c: &Column) -> PolarsResult<Column> {
    c.try_apply_unary_elementwise(Series::floor)
}

pub(super) fn ceil(c: &Column) -> PolarsResult<Column> {
    c.try_apply_unary_elementwise(Series::ceil)
}
