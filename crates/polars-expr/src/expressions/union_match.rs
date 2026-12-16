use std::sync::Arc;

use polars_arrow::array::ChildPositions;
use polars_arrow::bitmap::iterator::ExactTrueIdxIter;
use polars_compute::gather::gather_child;
use polars_core::prelude::*;
use polars_core::runtime::RAYON;
use polars_plan::constants::get_pl_element_name;
#[cfg(feature = "dtype-struct")]
use polars_plan::constants::get_pl_structfields_name;
use polars_plan::plans::UnionMatchCapture;
use rayon::prelude::*;

use crate::expressions::PhysicalExpr;
use crate::state::ExecutionState;

/// An arm or the default of `union.match`, evaluated on a frame of the rows it covers.
pub struct MatchBranch {
    pub expr: Arc<dyn PhysicalExpr>,
    /// The tag of the arm's variant if the arm reads its values.
    pub element: Option<usize>,
    pub inputs: Vec<usize>,
}

pub struct UnionMatchKernel {
    pub branches: Vec<MatchBranch>,
    /// Every tag has a branch; only the default can cover several tags.
    pub branch_of: Vec<u8>,
    /// What each input after the union is in the scope of the match.
    pub inputs: Vec<UnionMatchCapture>,
    pub dtype: DataType,
    pub allow_threading: bool,
}

struct BranchWork<'a> {
    branch: &'a MatchBranch,
    rows: Vec<IdxSize>,
    element: Option<ElementChunks>,
}

#[derive(Default)]
struct ElementChunks {
    tag: usize,
    chunks: Vec<ArrayRef>,
    // Child offsets start over in each chunk, unlike the row indices.
    prefix: usize,
    positions: Option<ChildPositions>,
}

impl UnionMatchKernel {
    fn split(&self, ca: &UnionChunked) -> Vec<BranchWork<'_>> {
        let mut work: Vec<_> = self
            .branches
            .iter()
            .map(|branch| BranchWork {
                branch,
                rows: Vec::new(),
                element: branch.element.map(|tag| ElementChunks {
                    tag,
                    ..Default::default()
                }),
            })
            .collect();
        let mut base: IdxSize = 0;
        for arr in ca.downcast_iter() {
            ExactTrueIdxIter::from_validity(arr.len(), arr.validity()).for_each(|i| {
                let tag = arr.types()[i] as usize;
                let w = &mut work[self.branch_of[tag] as usize];
                w.rows.push(base + i as IdxSize);
                let Some(e) = &mut w.element else { return };
                debug_assert_eq!(tag, e.tag);
                let offset = arr.offsets()[i] as usize;
                // Offsets increase strictly, so after the first gap none can extend the prefix.
                if offset == e.prefix {
                    e.prefix += 1;
                } else {
                    let positions = e.positions.get_or_insert_with(|| {
                        let mut p = ChildPositions::new(arr.fields()[tag].len());
                        (0..e.prefix).for_each(|j| p.push(Some(j)));
                        p
                    });
                    positions.push(Some(offset));
                }
            });
            for e in work.iter_mut().filter_map(|w| w.element.as_mut()) {
                let child = arr.fields()[e.tag].as_ref();
                let prefix = std::mem::take(&mut e.prefix);
                e.chunks.push(match e.positions.take() {
                    // SAFETY: only this child's tag routes here, with in-bounds union offsets.
                    Some(p) => unsafe { gather_child(child, p) },
                    None if prefix == 0 => continue,
                    None if prefix == child.len() => child.to_boxed(),
                    None => child.sliced(0, prefix),
                });
            }
            base += arr.len() as IdxSize;
        }
        work.retain(|w| !w.rows.is_empty());
        work
    }

    fn evaluate_branch(
        &self,
        work: BranchWork<'_>,
        union_fields: &UnionFields,
        inputs: &[Column],
        state: &ExecutionState,
    ) -> PolarsResult<(Vec<IdxSize>, Column)> {
        state.should_stop()?;
        let BranchWork {
            branch,
            rows,
            element,
        } = work;
        let height = rows.len();
        let gather = |c: &Column| {
            if c.len() == 1 {
                Ok(c.new_from_index(0, height))
            } else {
                c.take_slice(&rows)
            }
        };
        let mut columns = Vec::with_capacity(branch.inputs.len() + 1);
        let mut fields = Vec::new();
        for &i in &branch.inputs {
            let column = gather(&inputs[i])?;
            match &self.inputs[i] {
                UnionMatchCapture::Field(name) => fields.push(column.with_name(name.clone())),
                capture => columns.push(column.with_name(capture.local_name())),
            }
        }
        #[cfg(feature = "dtype-struct")]
        if !fields.is_empty() {
            let fields = StructChunked::from_columns(get_pl_structfields_name(), height, &fields)?;
            columns.push(fields.into_column());
        }
        if let Some(e) = element {
            let field = union_fields.variant(e.tag);
            // SAFETY: the chunks contain only values of this variant, in its physical dtype.
            let values = unsafe {
                Series::from_chunks_and_dtype_unchecked(
                    get_pl_element_name(),
                    e.chunks,
                    field.dtype(),
                )
            };
            columns.push(values.into_column());
        }
        let frame = DataFrame::new_with_broadcast(height, columns)?;

        let mut out = branch.expr.evaluate(&frame, state)?;
        polars_ensure!(
            out.len() == height || out.len() == 1,
            ShapeMismatch: "an arm of `union.match` returned {} rows for {} rows of its variant",
            out.len(), height
        );
        if out.dtype() != &self.dtype {
            out = out.strict_cast(&self.dtype)?;
        }
        Ok((rows, out))
    }

    pub(super) fn call(&self, inputs: &[Column], state: &ExecutionState) -> PolarsResult<Column> {
        let len = polars_utils::broadcast::broadcast_len(inputs.iter())?;
        let union = inputs[0].broadcast_to(len)?;
        let ca = union.as_materialized_series().union()?;
        let work = self.split(ca);
        let evaluate = |w| self.evaluate_branch(w, ca.union_fields(), &inputs[1..], state);
        let outputs: PolarsResult<Vec<_>> = if self.allow_threading && work.len() > 1 {
            RAYON.install(|| work.into_par_iter().map(evaluate).collect())
        } else {
            work.into_iter().map(evaluate).collect()
        };

        let name = ca.name().clone();
        let mut outputs = outputs?.into_iter();
        let Some((rows, mut concatenated)) = outputs.next() else {
            return Ok(Column::full_null(name, len, &self.dtype));
        };
        if rows.len() == len {
            return concatenated.with_name(name).broadcast_owned_to(len);
        }

        let mut idx = vec![0; len];
        let mut scatter = |rows: Vec<IdxSize>, base: usize, n: usize| {
            for (rank, row) in rows.into_iter().enumerate() {
                idx[row as usize] = (base + if n == 1 { 0 } else { rank }) as IdxSize;
            }
        };
        scatter(rows, 0, concatenated.len());
        for (rows, out) in outputs {
            scatter(rows, concatenated.len(), out.len());
            concatenated.append_owned(out)?;
        }
        // Every valid input has a branch. Its output can still be null.
        let idx = IdxCa::from_vec_validity(PlSmallStr::EMPTY, idx, ca.rechunk_validity());
        Ok(concatenated.take(&idx)?.with_name(name))
    }
}
