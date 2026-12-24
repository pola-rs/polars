# CAST-001 — Resolve arithmetic conversions in order

**Provisional for 1D.5. Proposed by dancsi; working policy by the agent.** Numeric arithmetic only.
The experiment does not change the default planner or define a new public cast API.

Bind literals first. For concrete arguments, resolve the two input conversions, operation and its
options, computed dtype, and an optional result conversion. Publish the type after the last step. An
explicit cast around an expression is a separate operation, not a request to compute its child at
another precision. An accumulator, where applicable, belongs to the operation.

Omit identity conversions. A proven lossless primitive widening needs no runtime failure check.
Otherwise implicit conversions in this experiment are strict. Strictness is not a guarantee of
exactness: `Int64` to `Float64` can round. An operation must choose that target deliberately. Keep
explicit non-strict and overflowing casts distinct from arithmetic overflow policy.

The alternative of choosing conversions from the output dtype fails for SQL integer division.
Choosing cast options from the IR shape can even turn an error into null. See the
[comparisons](../progress/01d5-computation.md#compatibility) for differences requiring
[TYPE-002](TYPE-002.md) review before wider adoption.

Lower to existing casts and operations as a reference. A specialized kernel may avoid intermediate
buffers, including by converting the result while writing it. For example, an operation with a
`Float64` accumulator could store `Float16` without materializing a `Float64` column. This is not a
decision to implement such a kernel or to change the accumulator of any reduction.

**Open:** whether a fused implementation may skip a fallible conversion when a peer is null. Do not
infer a guarantee from the current unfused execution order. Revisit at the first such optimization,
separately from the existing conditional masking policies.
