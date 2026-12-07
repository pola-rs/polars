# Implementing the Polars type system

**Proposed plan, not an accepted RFC or authorization to switch inference.** Read the
[design](../polars-type-system-design.md), [gap assessment](ASSESSMENT.md), and
[live tracker](PROGRESS.md) in that order. The earlier M0–M6 are completed prototype milestones. T1
onward are new work. Once agreed, keep this plan fixed; record evidence, decisions and deviations in
the milestone files.

## What ships first

Deliver a Rust-callable, operation-local dtype specification and a test-only consumer that checks
real expressions **before** coercion. Preserve the private Python adapter and the existing fixtures
as an independent test surface. The first handoff is a **shadow checker**, not a new planner: a
valid program must still execute the same way with observation disabled or enabled.

| Order                  | Work and review boundary                                                                          | Depends on                                |
| ---------------------- | ------------------------------------------------------------------------------------------------- | ----------------------------------------- |
| [T1](milestones/T1.md) | Capture original calls and literal rewrites; reproduce the mismatch without prescribing a fix     | Current prototype                         |
| [T2](milestones/T2.md) | Factor the Rust resolver interface, concrete dtype validation, operation identity and diagnostics | T1 establishes what the caller can supply |
| [T3](milestones/T3.md) | Express and compose signatures, typed bindings, predicates and recursive result computations      | T2                                        |
| [T4](milestones/T4.md) | Resolve original literals under operation-specific policies; settle materialization boundaries    | T1–T3                                     |
| [T5](milestones/T5.md) | Extend coverage by semantic family and publish a reviewed coverage/decision ledger                | T2–T3; use T4 for literal cases           |
| [T6](milestones/T6.md) | Run the resolver as a real opt-in shadow consumer and evaluate discrepancies and cost             | T1–T5                                     |
| [T7](milestones/T7.md) | Decision gate: at most one authoritative rule, only after approval                                | T6 and a signed-off rule contract         |

T1 is deliberately small. A full typed IR, an exhaustive dtype grammar, and a stand-alone parser are
all more expensive ways to discover that a literal has already been materialized. Start with Rust
enums, structural matches and named type functions. Introduce a reusable pattern/overload
representation only where it simplifies multiple signatures; compare it with keeping those rules as
functions before adopting it. A common-result helper is permissible; a universal promotion step
before matching is not.

**Cost envelope:** T1–T6 may allocate trace records and traverse nested metadata in opted-in runs.
There must be no new per-row work, trace allocations or extra expression pass on the ordinary
execution path. A production consumer would add work at planning time: measure that separately
before T7. Keep schema derivation independent of physical kernels and value scans.

## Decisions not settled by the design

| Decision                                                                                   | Who needs the evidence, and when                                                                                                                                                         |
| ------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Exact literal materialization point; whether a folded literal changes the contract         | T1 captures both forms. T4 presents competing outputs for the same query; a semantic review chooses, not the most frequent engine result.                                                |
| Equality of domains, temporal compatibility, numeric result formulas, strict cast validity | T5 records a policy per operation and frontend, with counterexamples. Unsettled families stay `Unsupported`. An oracle disagreement alone does not authorize changing an existing query. |
| Authority, fallback and migration compatibility                                            | T6 recommends a rule, or recommends no migration. T7 requires a separate decision on user-visible behavior and rollback.                                                                 |
| Shape model, trust in user declarations, guarantees across execution environments          | [T8](milestones/T8.md), [T9](milestones/T9.md) and [T10](milestones/T10.md) are separately gated follow-ons, **not** prerequisites for dtype coverage or promises of a public API.       |

Never infer an accumulator or algorithm from a parent cast. Never call a UDF, inspect ordinary
operand values, or assume a one-row column is a constant to obtain a dtype. No new runtime Variant,
unknown/bottom dtype, symbolic length solver, exception type or global subtype lattice is on this
delivery path.

## Validation and handoff

Each milestone follows the
[typing suite → full unit suite → minimized regression loop](VALIDATION.md). Enable shadow
observation across the existing unit suite as soon as the first native path works; T6 is the
enforcement gate, not the first full-suite run.

Use the [checkout build and two engine commands](../README.md#run-it). Keep explicit expectations
for the oracle, planning and successful execution. Report invalidity disagreements, value-dependent
errors, unsupported cases, and harness/environment failures separately. Add a value regression where
identical dtypes could hide a lossy conversion. For grouped/window/nested operations compare the
local result **before** packaging, or describe the packaging explicitly.

For each Rust change, run the workspace check
`cargo check --workspace --all-targets --all-features --target-dir target/rust-analyzer`, plus
affected package/feature combinations and relevant Python tests. Show that a regression test
actually detects the missing mechanism. In the milestone recap record exact commands, versions,
counts, unresolved decisions and the next dependency; do not silently broaden an expected failure.

## Code search used to select the starting points

`pcx` index `polars@bb50785ef0`; the relevant symbols were checked against this checkout:

- “Observe original expression operands and exact dynamic literal values before type coercion
  inserts casts or constant folding materializes a literal in DSL to IR lowering.” → `materialize`
  in `type_coercion/mod.rs` and `LiteralValue::materialize`; these are conversion points, not
  sources of original arguments after the fact.
- “Infer the output field for an operation from already resolved expression operand fields and
  function options in AExpr.” → `AExpr::to_field_impl_inner` and `get_arithmetic_field`; observe
  them, do not call them to compute the oracle.
- “Distinguish statically scalar expression results from sequence results and package grouped or
  window expression outputs.” → streaming `is_scalar_window` and optimizer
  `is_scalar_window_reduction`; text search also found `is_scalar_ae` and group output construction.
- “Track per-operation determinism and fallibility for optimizer passes and declared return dtypes
  for opaque Polars functions.” → no useful direct hit. “Describe the determinism of plugin
  functions and reject unsafe optimizations for potentially non-deterministic expressions.” →
  `aexpr/determinism.rs`; text search identified `FunctionFlags` and `try_infer_udf_output_dtype`.
- “Compare metadata of categorical and enum types for logical equality without comparing their
  physical codes.” → categorical encoding guide; verified Rust domain identity in
  `DataType::eq_params`. Representation equality does not settle operation-level compatibility.
