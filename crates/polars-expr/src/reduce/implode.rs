#![allow(unsafe_op_in_unsafe_fn)]
use std::marker::PhantomData;

use polars_arrow::array::{
    ArrayRef, BinaryViewArray, ListArray, MutableBinaryViewArray, MutableBooleanArray,
    MutablePrimitiveArray,
};
use polars_arrow::offset::Offsets;
use polars_arrow::pushable::Pushable;
use polars_core::series::IsSorted;
use polars_core::with_match_physical_numeric_polars_type;
use polars_ops::chunked_array::TakeChunked;
use polars_utils::UnitVec;
use polars_utils::index::ChunkId;

use super::*;

pub fn new_unordered_implode_reduction(dtype: DataType) -> Box<dyn GroupedReduction> {
    use DataType::*;
    use VecGroupedReduction as VGR;
    match dtype {
        Boolean => Box::new(VGR::new(dtype, BoolUnorderedImplodeReducer)),
        _ if dtype.is_primitive_numeric()
            || dtype.is_temporal()
            || dtype.is_decimal()
            || dtype.is_categorical()
            || dtype.is_enum() =>
        {
            with_match_physical_numeric_polars_type!(dtype.to_physical(), |$T| {
                Box::new(VGR::new(dtype, NumUnorderedImplodeReducer::<$T>(PhantomData)))
            })
        },
        String | Binary => Box::new(VGR::new(dtype, BinaryUnorderedImplodeReducer)),
        _ => new_ordered_implode_reduction(dtype),
    }
}

/// The values of each group in input order, as a list per group.
pub fn new_ordered_implode_reduction(dtype: DataType) -> Box<dyn GroupedReduction> {
    Box::new(OrderedImplodeGroupedReduction::new(dtype))
}

struct NumUnorderedImplodeReducer<T>(PhantomData<T>);

#[derive(Clone, Default)]
struct UnorderedList<T> {
    values: UnitVec<T>,
    null_count: usize,
}

impl<T> Clone for NumUnorderedImplodeReducer<T> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<T: PolarsNumericType> Reducer for NumUnorderedImplodeReducer<T> {
    type Dtype = T;
    type Value = UnorderedList<T::Native>;

    fn init(&self) -> Self::Value {
        UnorderedList::default()
    }

    fn cast_series<'a>(&self, s: &'a Series) -> Cow<'a, Series> {
        s.to_physical_repr()
    }

    fn combine(&self, a: &mut Self::Value, b: &Self::Value) {
        a.values.extend(b.values.iter().copied());
        a.null_count += b.null_count;
    }

    fn reduce_one(&self, a: &mut Self::Value, b: Option<T::Native>, _seq_id: u64) {
        if let Some(x) = b {
            a.values.push(x);
        } else {
            a.null_count += 1;
        }
    }

    fn reduce_ca(&self, v: &mut Self::Value, ca: &ChunkedArray<Self::Dtype>, _seq_id: u64) {
        v.values.extend(
            ca.downcast_iter()
                .flat_map(|arr| arr.non_null_values_iter()),
        );
        v.null_count += ca.null_count();
    }

    fn finish(
        &self,
        v: Vec<Self::Value>,
        m: Option<Bitmap>,
        dtype: &DataType,
    ) -> PolarsResult<Series> {
        assert!(m.is_none()); // This should only be used with VecGroupedReduction.
        let total_len = v.iter().map(|l| l.values.len() + l.null_count).sum();
        let mut out = MutablePrimitiveArray::with_capacity(total_len);
        let mut offsets = Offsets::<i64>::with_capacity(v.len());
        for list in v.into_iter() {
            offsets
                .try_push(list.values.len() + list.null_count)
                .unwrap();
            out.extend_values(list.values.into_iter());
            out.extend_null(list.null_count);
        }

        let values = out.freeze();
        let list_dtype = DataType::List(Box::new(dtype.clone()));
        let phys_list_dtype = DataType::List(Box::new(dtype.to_physical()));
        let arr = ListArray::new(
            phys_list_dtype.to_physical_arrow(CompatLevel::newest()),
            offsets.freeze(),
            values.boxed(),
            None,
        );
        let ca = ListChunked::with_chunk(PlSmallStr::EMPTY, arr);
        let s = ca.into_series();
        unsafe { s.from_physical_unchecked(&list_dtype) }
    }
}

#[derive(Clone)]
struct BinaryUnorderedImplodeReducer;

impl Reducer for BinaryUnorderedImplodeReducer {
    type Dtype = BinaryType;
    type Value = UnorderedList<Vec<u8>>;

    fn init(&self) -> Self::Value {
        UnorderedList::default()
    }

    fn cast_series<'a>(&self, s: &'a Series) -> Cow<'a, Series> {
        Cow::Owned(s.cast(&DataType::Binary).unwrap())
    }

    fn combine(&self, a: &mut Self::Value, b: &Self::Value) {
        a.values.extend(b.values.iter().cloned());
        a.null_count += b.null_count;
    }

    fn reduce_one(&self, a: &mut Self::Value, b: Option<&[u8]>, _seq_id: u64) {
        if let Some(x) = b {
            a.values.push(x.to_vec());
        } else {
            a.null_count += 1;
        }
    }

    fn reduce_ca(&self, v: &mut Self::Value, ca: &ChunkedArray<Self::Dtype>, _seq_id: u64) {
        v.values.extend(
            ca.downcast_iter()
                .flat_map(|arr| arr.non_null_values_iter())
                .map(|x| x.to_vec()),
        );
        v.null_count += ca.null_count();
    }

    fn finish(
        &self,
        v: Vec<Self::Value>,
        m: Option<Bitmap>,
        dtype: &DataType,
    ) -> PolarsResult<Series> {
        assert!(m.is_none()); // This should only be used with VecGroupedReduction.
        let total_len = v.iter().map(|l| l.values.len() + l.null_count).sum();
        let mut out = MutableBinaryViewArray::with_capacity(total_len);
        let mut offsets = Offsets::<i64>::with_capacity(v.len());
        for list in v.into_iter() {
            offsets
                .try_push(list.values.len() + list.null_count)
                .unwrap();
            out.extend_values(list.values.into_iter());
            out.extend_null(list.null_count);
        }

        let values: BinaryViewArray = out.freeze();
        let arrow_dtype = ArrowDataType::LargeList(Box::new(ArrowField::new(
            PlSmallStr::EMPTY,
            ArrowDataType::BinaryView,
            true,
        )));
        let arr = ListArray::new(arrow_dtype, offsets.freeze(), values.boxed(), None);
        let ca = ListChunked::with_chunk(PlSmallStr::EMPTY, arr);
        let list_dtype = DataType::List(Box::new(dtype.clone()));
        ca.into_series().cast(&list_dtype)
    }
}

#[derive(Clone, Default)]
struct UnorderedBoolList {
    true_count: usize,
    false_count: usize,
    null_count: usize,
}

#[derive(Clone)]
struct BoolUnorderedImplodeReducer;

impl Reducer for BoolUnorderedImplodeReducer {
    type Dtype = BooleanType;
    type Value = UnorderedBoolList;

    fn init(&self) -> Self::Value {
        UnorderedBoolList::default()
    }

    fn combine(&self, a: &mut Self::Value, b: &Self::Value) {
        a.true_count += b.true_count;
        a.false_count += b.false_count;
        a.null_count += b.null_count;
    }

    fn reduce_one(&self, a: &mut Self::Value, b: Option<bool>, _seq_id: u64) {
        match b {
            Some(true) => a.true_count += 1,
            Some(false) => a.false_count += 1,
            None => a.null_count += 1,
        }
    }

    fn reduce_ca(&self, v: &mut Self::Value, ca: &ChunkedArray<Self::Dtype>, _seq_id: u64) {
        v.true_count += ca.num_trues();
        v.false_count += ca.num_falses();
        v.null_count += ca.null_count();
    }

    fn finish(
        &self,
        v: Vec<Self::Value>,
        m: Option<Bitmap>,
        dtype: &DataType,
    ) -> PolarsResult<Series> {
        assert!(m.is_none()); // This should only be used with VecGroupedReduction.

        let total_len = v
            .iter()
            .map(|l| l.true_count + l.false_count + l.null_count)
            .sum();
        let mut out = MutableBooleanArray::with_capacity(total_len);
        let mut offsets = Offsets::<i64>::with_capacity(v.len());
        for list in v.into_iter() {
            offsets
                .try_push(list.true_count + list.false_count + list.null_count)
                .unwrap();
            out.extend_constant(list.true_count, Some(true));
            out.extend_constant(list.false_count, Some(false));
            out.extend_null(list.null_count);
        }

        let values = out.freeze();
        let list_dtype = DataType::List(Box::new(dtype.clone()));
        let arr = ListArray::new(
            list_dtype.to_arrow(CompatLevel::newest()),
            offsets.freeze(),
            values.boxed(),
            None,
        );
        let ca = ListChunked::with_chunk(PlSmallStr::EMPTY, arr);
        Ok(ca.into_series())
    }
}

const CHUNK_BITS: u64 = 24;
type RowId = ChunkId<CHUNK_BITS>;

const NO_RUN: IdxSize = IdxSize::MAX;

/// Adjacent rows of a chunk that belong to one group, in input order.
#[derive(Clone, Copy, Default)]
struct Run {
    seq_id: u64,
    chunk: IdxSize,
    start: IdxSize,
    len: IdxSize,
    /// The previously added run of the same group, or `NO_RUN`.
    prev: IdxSize,
}

/// Collects the values of each group in order of `seq_id`, and in the order they were added within
/// a `seq_id`.
struct OrderedImplodeGroupedReduction {
    in_dtype: DataType,
    /// Arrays of the physical dtype, in which the rows of each run are adjacent.
    chunks: Vec<ArrayRef>,
    chunk_bytes: usize,
    runs: Vec<Run>,
    /// The last run of each group, or `NO_RUN`.
    last_runs: Vec<IdxSize>,
    evicted_last_runs: Vec<IdxSize>,
    num_rows: usize,
    /// The rows in `chunks` that belong to a group.
    num_live_rows: usize,
}

impl OrderedImplodeGroupedReduction {
    fn new(in_dtype: DataType) -> Self {
        Self {
            in_dtype,
            chunks: Vec::new(),
            chunk_bytes: 0,
            runs: Vec::new(),
            last_runs: Vec::new(),
            evicted_last_runs: Vec::new(),
            num_rows: 0,
            num_live_rows: 0,
        }
    }

    fn next_chunk_idx(&self) -> IdxSize {
        assert!(self.chunks.len() < (1 << CHUNK_BITS) - 1);
        self.chunks.len() as IdxSize
    }

    fn push_chunk(&mut self, values: Series) {
        let values = values.rechunk().to_physical_repr().into_owned();
        self.num_rows += values.len();
        self.num_live_rows += values.len();
        self.chunk_bytes += values.estimated_size();
        self.chunks.push(values.array_ref(0).clone());
    }

    /// Adds a run and returns its index.
    #[inline(always)]
    fn push_run(runs: &mut Vec<Run>, run: Run) -> IdxSize {
        let idx = runs.len() as IdxSize;
        assert!(idx < NO_RUN);
        runs.push(run);
        idx
    }

    /// The runs of a group, last added first.
    fn iter_runs(&self, last_run: IdxSize) -> impl Iterator<Item = &Run> {
        let get = |idx: IdxSize| (idx != NO_RUN).then(|| &self.runs[idx as usize]);
        core::iter::successors(get(last_run), move |run| get(run.prev))
    }

    /// The runs of all groups, group by group, and the offsets of the groups.
    fn runs_by_group(&self) -> (Vec<Run>, Vec<usize>) {
        const NO_GROUP: IdxSize = IdxSize::MAX;

        // Runs link to earlier runs, so in reverse order the group of each run is known in time.
        let mut group_per_run = vec![NO_GROUP; self.runs.len()];
        for (g, last_run) in self.last_runs.iter().enumerate() {
            if *last_run != NO_RUN {
                group_per_run[*last_run as usize] = g as IdxSize;
            }
        }
        let mut offsets = vec![0; self.last_runs.len() + 1];
        for (i, run) in self.runs.iter().enumerate().rev() {
            let g = group_per_run[i];
            if g != NO_GROUP {
                offsets[g as usize] += 1;
                if run.prev != NO_RUN {
                    group_per_run[run.prev as usize] = g;
                }
            }
        }

        // Filling each group from its end leaves its offset at its start.
        let mut end = 0;
        for offset in &mut offsets {
            end += *offset;
            *offset = end;
        }
        let mut out = vec![Run::default(); end];
        for (run, g) in self.runs.iter().zip(group_per_run).rev() {
            if g != NO_GROUP {
                offsets[g as usize] -= 1;
                out[offsets[g as usize]] = *run;
            }
        }
        (out, offsets)
    }

    fn gather(&self, rows: &[RowId]) -> Series {
        let phys_dtype = self.in_dtype.to_physical();
        if rows.is_empty() {
            return Series::new_empty(PlSmallStr::EMPTY, &phys_dtype);
        }
        // SAFETY: the chunks are of `phys_dtype`, and the rows are from runs in the chunks.
        unsafe {
            Series::from_chunks_and_dtype_unchecked(
                PlSmallStr::EMPTY,
                self.chunks.clone(),
                &phys_dtype,
            )
            .take_chunked_unchecked(rows, IsSorted::Not, false)
        }
        .rechunk()
    }

    /// Copies groups of `other`, given as their last run and their group index in `self`.
    fn copy_groups(&mut self, other: &Self, groups: impl Iterator<Item = (IdxSize, IdxSize)>) {
        let chunk = self.next_chunk_idx();
        let mut rows = Vec::with_capacity(groups.size_hint().0);
        let mut group_runs: Vec<&Run> = Vec::new();
        for (last_run, group_idx) in groups {
            group_runs.extend(other.iter_runs(last_run));
            for run in group_runs.drain(..).rev() {
                let last_run = &mut self.last_runs[group_idx as usize];
                let new_run = Run {
                    chunk,
                    start: rows.len().try_into().unwrap(),
                    prev: *last_run,
                    ..*run
                };
                *last_run = Self::push_run(&mut self.runs, new_run);
                rows.extend(run_rows(run));
            }
        }
        if !rows.is_empty() {
            self.push_chunk(other.gather(&rows));
        }
    }

    /// A new reduction with copies of only the given groups.
    fn with_groups(&self, last_runs: &[IdxSize]) -> Self {
        let mut out = Self::new(self.in_dtype.clone());
        out.resize(last_runs.len() as IdxSize);
        out.copy_groups(self, last_runs.iter().copied().zip(0..));
        out
    }
}

fn run_rows(run: &Run) -> impl Iterator<Item = RowId> + use<> {
    let chunk = run.chunk;
    (run.start..run.start + run.len).map(move |row| RowId::store(chunk, row))
}

impl GroupedReduction for OrderedImplodeGroupedReduction {
    fn new_empty(&self) -> Box<dyn GroupedReduction> {
        Box::new(Self::new(self.in_dtype.clone()))
    }

    fn reserve(&mut self, additional: usize) {
        self.last_runs.reserve(additional);
        self.runs.reserve(additional);
    }

    fn resize(&mut self, num_groups: IdxSize) {
        self.last_runs.resize(num_groups as usize, NO_RUN);
    }

    fn update_group(
        &mut self,
        values: &[&Column],
        group_idx: IdxSize,
        seq_id: u64,
    ) -> PolarsResult<()> {
        let &[values] = values else { unreachable!() };
        assert!(values.dtype() == &self.in_dtype);
        if values.is_empty() {
            return Ok(());
        }
        let run = Run {
            seq_id,
            chunk: self.next_chunk_idx(),
            start: 0,
            len: values.len() as IdxSize,
            prev: self.last_runs[group_idx as usize],
        };
        self.last_runs[group_idx as usize] = Self::push_run(&mut self.runs, run);
        self.push_chunk(values.as_materialized_series().clone());
        Ok(())
    }

    unsafe fn update_groups_while_evicting(
        &mut self,
        values: &[&Column],
        subset: &[IdxSize],
        group_idxs: &[EvictIdx],
        seq_id: u64,
    ) -> PolarsResult<()> {
        let &[values] = values else { unreachable!() };
        assert!(values.dtype() == &self.in_dtype);
        assert!(subset.len() == group_idxs.len());
        if subset.is_empty() {
            return Ok(());
        }

        let chunk = self.next_chunk_idx();
        let first_run = self.runs.len();
        let mut run_per_row = Vec::with_capacity(subset.len());
        for g in group_idxs {
            // SAFETY: indices are in-bounds guaranteed by trait.
            let last_run = unsafe { self.last_runs.get_unchecked_mut(g.idx()) };
            if g.should_evict() {
                self.evicted_last_runs
                    .push(core::mem::replace(last_run, NO_RUN));
            }
            if *last_run == NO_RUN || (*last_run as usize) < first_run {
                let run = Run {
                    seq_id,
                    chunk,
                    start: 0,
                    len: 0,
                    prev: *last_run,
                };
                *last_run = Self::push_run(&mut self.runs, run);
            }
            self.runs[*last_run as usize].len += 1;
            run_per_row.push(*last_run - first_run as IdxSize);
        }

        // Order the rows by run. Filling each run from its end leaves `start` at its start.
        let new_runs = &mut self.runs[first_run..];
        let mut end = 0;
        for run in &mut *new_runs {
            end += run.len;
            run.start = end;
        }
        let mut order = vec![0; subset.len()];
        for (idx, run) in subset.iter().zip(run_per_row).rev() {
            let run = &mut new_runs[run as usize];
            run.start -= 1;
            order[run.start as usize] = *idx;
        }

        let is_all_in_order =
            order.len() == values.len() && order.iter().enumerate().all(|(i, x)| i == *x as usize);
        let values = values.as_materialized_series();
        self.push_chunk(if is_all_in_order {
            values.clone()
        } else {
            // SAFETY: indices are in-bounds guaranteed by trait.
            unsafe { values.take_slice_unchecked(&order) }
        });
        Ok(())
    }

    unsafe fn combine_subset(
        &mut self,
        other: &dyn GroupedReduction,
        subset: &[IdxSize],
        group_idxs: &[IdxSize],
    ) -> PolarsResult<()> {
        let other = other.as_any().downcast_ref::<Self>().unwrap();
        assert!(self.in_dtype == other.in_dtype);
        assert!(subset.len() == group_idxs.len());
        let last_runs = subset.iter().map(|i| other.last_runs[*i as usize]);
        self.copy_groups(other, last_runs.zip(group_idxs.iter().copied()));
        Ok(())
    }

    fn take_evictions(&mut self) -> Box<dyn GroupedReduction> {
        let evicted_last_runs = core::mem::take(&mut self.evicted_last_runs);
        let evicted_runs = evicted_last_runs.iter().flat_map(|r| self.iter_runs(*r));
        let num_evicted = evicted_runs.map(|run| run.len as usize).sum::<usize>();
        self.num_live_rows -= num_evicted;

        // Copy only the smaller part, and leave the existing storage to the other.
        if self.num_live_rows < self.num_rows / 2 {
            let live = self.with_groups(&self.last_runs);
            let mut evicted = core::mem::replace(self, live);
            evicted.last_runs = evicted_last_runs;
            evicted.num_live_rows = num_evicted;
            Box::new(evicted)
        } else {
            Box::new(self.with_groups(&evicted_last_runs))
        }
    }

    fn finalize(&mut self) -> PolarsResult<Series> {
        assert!(self.evicted_last_runs.is_empty());
        let this = core::mem::replace(self, Self::new(self.in_dtype.clone()));

        let (mut runs, group_offsets) = this.runs_by_group();
        let mut offsets = Offsets::<i64>::with_capacity(this.last_runs.len());
        let mut rows = Vec::with_capacity(this.num_live_rows);
        let mut has_empty = false;
        for w in group_offsets.windows(2) {
            let group_runs = &mut runs[w[0]..w[1]];
            group_runs.sort_by_key(|run| run.seq_id);
            let start = rows.len();
            for run in group_runs {
                rows.extend(run_rows(run));
            }
            has_empty |= rows.len() == start;
            offsets.try_push(rows.len() - start)?;
        }

        let values = this.gather(&rows).array_ref(0).clone();
        let arr = ListArray::new(
            ListArray::<i64>::default_datatype(values.dtype().clone()),
            offsets.freeze(),
            values,
            None,
        );
        // SAFETY: the list values are values of `in_dtype` in their physical representation.
        let mut ca = unsafe {
            ListChunked::from_chunks_and_dtype(
                PlSmallStr::EMPTY,
                vec![arr.boxed()],
                DataType::List(Box::new(this.in_dtype)),
            )
        };
        if !has_empty {
            ca.set_fast_explode();
        }
        Ok(ca.into_series())
    }

    fn state_size(&self) -> Option<StateSize> {
        Some(StateSize {
            num_values: self.num_live_rows,
            bytes: self.chunk_bytes + self.runs.len() * size_of::<Run>(),
        })
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
