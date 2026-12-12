use polars_core::prelude::*;
use polars_core::series::ops::NullBehavior;

pub fn diff(s: &Series, n: i64, null_behavior: NullBehavior) -> PolarsResult<Series> {
    use DataType::*;
    let s = match s.dtype() {
        UInt8 => s.cast(&Int16)?,
        UInt16 => s.cast(&Int32)?,
        UInt32 | UInt64 => s.cast(&Int64)?,
        _ => s.clone(),
    };

    match null_behavior {
        NullBehavior::Ignore => &s - &s.shift(n),
        NullBehavior::Drop => {
            let offset = usize::try_from(n.unsigned_abs()).unwrap_or(usize::MAX);
            let Some(len) = s.len().checked_sub(offset) else {
                return Ok(s.slice(Slice::head(0)));
            };
            if n < 0 {
                &s.slice(Slice::head(len)) - &s.slice((offset, len))
            } else {
                &s.slice((offset, len)) - &s.slice(Slice::head(len))
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drop_diff_longer_than_series_is_empty() {
        let s = Series::new("a".into(), &[1.0f64, 2.0]);

        let dropped = diff(&s, 3, NullBehavior::Drop).unwrap();
        assert_eq!(dropped.len(), 0);
        assert_eq!(dropped.dtype(), s.dtype());

        let dropped_neg = diff(&s, -3, NullBehavior::Drop).unwrap();
        assert_eq!(dropped_neg.len(), 0);
        assert_eq!(dropped_neg.dtype(), s.dtype());

        let dropped_min = diff(&s, i64::MIN, NullBehavior::Drop).unwrap();
        assert_eq!(dropped_min.len(), 0);
        assert_eq!(dropped_min.dtype(), s.dtype());

        // |n| == len already produced an empty series; keep that.
        let exact = diff(&s, 2, NullBehavior::Drop).unwrap();
        assert_eq!(exact.len(), 0);

        let empty = Series::new("a".into(), &[] as &[f64]);
        let dropped_empty = diff(&empty, 1, NullBehavior::Drop).unwrap();
        assert_eq!(dropped_empty.len(), 0);
        assert_eq!(dropped_empty.dtype(), empty.dtype());
    }
}
