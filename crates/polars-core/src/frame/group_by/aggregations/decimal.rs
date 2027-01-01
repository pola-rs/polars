use polars_compute::decimal::{DEC128_MAX_PREC, Dec128Sum};

use super::*;

impl DecimalChunked {
    /// Calls `finish` with the sum of every group.
    ///
    /// # Safety
    /// The groups must be in bounds.
    unsafe fn agg_sum_with<T, F>(&self, groups: &GroupsType, finish: F) -> ChunkedArray<T>
    where
        T: PolarsNumericType,
        F: Fn(Dec128Sum) -> Option<T::Native> + Send + Sync,
    {
        let use_rolling = match groups {
            GroupsType::Slice {
                groups,
                overlapping,
                monotonic,
            } => _use_rolling_kernels(groups, *overlapping, *monotonic, self.physical().chunks()),
            GroupsType::Idx(_) => false,
        };
        let ca = self.physical().rechunk();
        let arr = ca.downcast_as_array();
        let values = arr.values().as_slice();
        let validity = arr.validity().filter(|_| arr.has_nulls());
        let get = |i: usize| unsafe {
            debug_assert!(i < values.len());
            match validity {
                Some(validity) if !validity.get_bit_unchecked(i) => None,
                _ => Some(*values.get_unchecked(i)),
            }
        };

        match groups {
            GroupsType::Idx(groups) => {
                let all = groups.all();
                RAYON.install(|| {
                    collect_primitive_opt_par(groups.len(), |g| {
                        finish(sum_valid(all[g].iter().filter_map(|i| get(*i as usize))))
                    })
                })
            },
            GroupsType::Slice { groups, .. } => {
                if use_rolling {
                    let mut sum = Dec128Sum::default();
                    let (mut start, mut end) = (0, 0);
                    let out = groups.iter().map(|[first, len]| {
                        let new_start = *first as usize;
                        let new_end = new_start + *len as usize;
                        if new_start >= end {
                            sum = Dec128Sum::default();
                            (start, end) = (new_start, new_start);
                        }
                        for x in (start..new_start).filter_map(get) {
                            sum.sub(x);
                        }
                        for x in (end..new_end).filter_map(get) {
                            sum.add(x);
                        }
                        (start, end) = (new_start, new_end);
                        finish(sum)
                    });
                    ChunkedArray::from_iter_options(PlSmallStr::EMPTY, out)
                } else {
                    RAYON.install(|| {
                        collect_primitive_opt_par(groups.len(), |g| {
                            let [first, len] = groups[g];
                            let first = first as usize;
                            finish(sum_valid((first..first + len as usize).filter_map(get)))
                        })
                    })
                }
            },
        }
    }

    pub(crate) unsafe fn agg_sum(&self, groups: &GroupsType) -> PolarsResult<Series> {
        let ca: Int128Chunked = unsafe { self.agg_sum_with(groups, |sum| sum.sum()) };
        polars_ensure!(
            !ca.has_nulls(),
            ComputeError: "overflow in decimal addition in sum"
        );
        Ok(ca
            .into_decimal_unchecked(DEC128_MAX_PREC, self.scale())
            .into_series())
    }

    pub(crate) unsafe fn agg_mean(&self, groups: &GroupsType) -> Series {
        let scale = self.scale();
        let ca: Float64Chunked = unsafe { self.agg_sum_with(groups, |sum| sum.mean(scale)) };
        ca.into_series()
    }
}

fn sum_valid(values: impl Iterator<Item = i128>) -> Dec128Sum {
    let mut sum = Dec128Sum::default();
    values.for_each(|x| sum.add(x));
    sum
}
