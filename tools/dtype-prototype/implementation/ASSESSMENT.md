# Does the prototype implement the design?

**It validates the operation-local dtype model, not yet a type system that the planner can
consume.** Keep the nine rules and their independent tests. The highest-value missing evidence is
that a real expression can supply the same operation, original operands and static parameters as the
hand-built test call. Adding more hand-built cases alone will not establish that.

Baseline: prototype `9c4a04ab5e`; [design](../polars-type-system-design.md) as supplied on
2026-12-07. The design is exploratory: its examples test expressiveness, not agreed Polars
semantics.

| Design requirement                                        | Evidence on this branch                                                                                                                                                                                                                                                                              | Assessment                                                                                                                                                                                                                                             |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Logical, concrete dtypes (§§3, 8)                         | [`covered` and `resolve`][baseline-resolver] use `DataType`, reject unresolved inputs, recurse into containers, check decimal metadata and field-name uniqueness. `Null` is not unknown.                                                                                                             | Sound starting boundary, not the whole universe. The whitelist omits even some concrete results of other rules. Zoned timestamps, domain-bearing dtypes, maps and extensions need explicit policies, not inference from physical storage.              |
| Forward, partial functions (§§4–5)                        | `Operation` carries field, width or cast options. There is no parent-expected dtype. Array dot enforces equal widths; concat checks element equality and adds widths with overflow checking.                                                                                                         | **Demonstrated.** Rust destructuring already implements variable binding for these rules. There is no reusable signature catalog or separate ambiguity diagnostic. Neither a string DSL nor a solver follows from this gap.                            |
| Eligibility versus implementation coverage (§§1, 4, 8)    | The resolver separates typed, invalid and unsupported; the [bridge](../src/lib.rs) separately rejects malformed requests. `ArrayDot` currently diagnoses two Boolean elements as invalid with reason `"no dot kernel"`.                                                                              | Partial. Missing coverage, malformed metadata, an implementation limitation and a proved language error need distinguishable evidence. An absent kernel alone cannot decide legality.                                                                  |
| Indexed and recursive results (§§5.2–5.6)                 | `list.to_array`, width summation, decimal division and [field lookup/recursive casts][baseline-structural] exercise four different metadata computations.                                                                                                                                            | Strong evidence for Rust type functions. Not yet evidence for reusable _arithmetic_ on recursively nested types, time units/zones, or enum domains. No rule takes an enclosing cast as an instruction about accumulation.                              |
| Compatibility is not coercion (§6)                        | `concat_list` chooses a common **result** covering two integer ranges; numeric `list.contains` instead checks compatible domains and returns Boolean. [Membership tests](../check_membership.py) assert misses that a rounded comparison would turn into hits. Cast knows its target and strictness. | Demonstrated on a subset. Non-strict struct casts match by name, strict casts check order; neither establishes a universal equality or cast relation. Value correctness still needs its own tests.                                                     |
| Literals (§7)                                             | `Operand::IntLiteral(i128)` distinguishes `700` from `Typed(Int32)`. The latter carries its full domain.                                                                                                                                                                                             | A working instance of the design's descriptor option. No production `LiteralValue` adapter, float/string literal policy, or observation of a folded subtree. A bare integer supplied by a test is not evidence that the planner retained that integer. |
| Independent observation and eventual consumption (§§9–10) | [`observe`](../harness.py) runs the oracle, `collect_schema()` and collection on a clone. The oracle does not call legacy inference. The caller supplies operand order, literal descriptors and the query separately. The crate builds a private Python `cdylib`.                                    | Good independent oracle; **not** planner shadow checking yet. No native consumer interface, automatic operation mapping, per-node observation before coercion, or authoritative integration. Collection still goes through the planner.                |
| Shape, effects and extension contracts (§§2, 8, 11)       | Covariance is tested in select/group/window contexts; nested field projection checks list packaging. There is no shape or property in `Resolution`.                                                                                                                                                  | Correctly deferred, not implemented. A passing window test is not scalar/sequence inference. There is no reproducibility or optimizer contract, UDF probing, extensible registry, or new runtime dtype. None is needed to validate layer 1.            |

[baseline-resolver]: https://github.com/pola-rs/polars/blob/9c4a04ab5e329262950e49caa30d67317a1d3940/tools/dtype-prototype/src/resolver.rs
[baseline-structural]: https://github.com/pola-rs/polars/blob/9c4a04ab5e329262950e49caa30d67317a1d3940/tools/dtype-prototype/src/resolver/structural.rs

## What actually ran

The [documented tests](../README.md#run-it) on each engine returned **55 passed and 5 expected
failures**. Passes include explicit coverage-gap tests; they are not 55 proved signatures. The five
known cases are:

- **One output mismatch:** `concat_list(UInt8 column, untyped 700)` → oracle and plan
  `List(UInt16)`; both engines return `List(Int32)` with the expected values
  ([#31298](https://github.com/pola-rs/polars/issues/31298)).
- **Four validity mismatches:** two populated strict nested struct casts with changed field
  order/names plan the target but fail during collection; one rename on zero rows and on one outer
  null both plans and **succeeds**. The oracle rejects all four based on metadata. See the
  [exact fixtures and outcomes](../milestones/M6.md#reproducible-discrepancies); this is not four
  independent bugs.

Direct probes of the bridge make the difference between “can express” and “implements” concrete:

| Call (dtype notation)                                                               | Observed outcome                                                                                                                                                                                                          |
| ----------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `add(Decimal(10,2), Int64)`; `add(Array(Int32,4), Array(Int64,8))`                  | Both `Unsupported`: no `add` operation. The unequal widths were **not** diagnosed.                                                                                                                                        |
| `struct.field(Struct{a:Int32,b:String}; field="b")`                                 | `Typed(String)` for the design's third motivating example.                                                                                                                                                                |
| `list.to_array(concat_list(Int64, UInt64); width=2)` as two calls                   | Concat yields `List(Int128)`; passing precisely that result to `list.to_array` yields `Unsupported`. It is concrete but outside the accepted input universe. Composition must propagate that gap, not relabel it invalid. |
| `list.contains(List(UInt8), Int64)` versus `list.contains(List(UInt8), untyped -1)` | The typed needle gives Boolean, the literal is `Unsupported`. Literal support is per operation, not a global conversion.                                                                                                  |

**Consequence:** carry forward M0–M6 as evidence, not as the specification of all functions. First
capture original calls; then generalize only where two real rules need the same mechanism. See the
[implementation plan](PLAN.md) for the decisions that need review before any behavior change.
