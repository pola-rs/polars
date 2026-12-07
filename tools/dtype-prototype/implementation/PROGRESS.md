# Type system implementation tracker

**Status:** Built-in expression dtype coverage is active, **shadow-only**. The
[source inventory](milestones/C0.md) counts 456 DSL and 434 IR operation paths, **not** 890 distinct
operations. The original T6 baseline has fixture evidence for parts of 15 DSL paths and three-way
observations on 10. The next batch matches the original [boolean](milestones/C1.md),
[string](milestones/C2-string.md), [temporal](milestones/C4.md), [aggregation](milestones/C5.md) and
[binary operator](milestones/C6.md) enums directly. The
[column replacement and literal observations](milestones/C3.md) are shared across families. No
percentage of fully covered domains is established. Track rule domains and real-query observation
separately; gaps and known discrepancies are not agreements. SQL-specific rules, eager Series paths
bypassing expressions, extension contracts, shape and effects are separate targets. T1–T6 remain the
validated baseline; [T7](milestones/T7.md) remains a **no-go for a production switch**. The
[prototype tracker](../PROGRESS.md) is historical.

**Next integrated batch (validation in progress):** [List](milestones/C7.md),
[Array](milestones/C8.md), [Binary](milestones/C9.md), [Map and Struct](milestones/C10.md), and
[attribution to DSL variant paths](milestones/C11.md). Only records from the original DSL are joined
to the inventory. Different output aliases for the same operation are not different paths.

On the C7–C11 feature build, the focused suite recorded at least one complete comparison on 180 DSL
paths per engine (375 passed, 14 expected failures). The first full streaming run recorded such
comparisons on 220 paths; its two checker errors were the same duplicate-field diagnosis in schema
and collect. These are counts of paths exercised, **not** fully covered type domains.

**C12–C16 in integration:** [rolling](milestones/C12.md), [bitwise](milestones/C13.md),
[trigonometry and powers](milestones/C14.md), [categorical and business dates](milestones/C15.md),
and [ranges](milestones/C16.md). Input schemas can now be traced through row-only filter, sort,
slice, distinct and cache nodes to the original scan, but not through a replacement or callback. The
duplicate-name regression from the previous batch and its original unit test now pass on the rebuilt
runtime. The first strict focused streaming run passed (464 passed, 14 expected failures).

**In parallel:** selection expressions, numeric functions, conditionals, order statistics, casts,
row/cumulative transforms, window roots, horizontal constructors/reductions, statistical transforms,
and scoped evaluation. These work items are not counted as integrated coverage.

**T6 baseline result:** the strict focused suite passed on both affinities (181 passed, 10
documented xfails each). Every full T6 lane met all five family gates, with 16 exact known findings,
zero unexpected disagreements and zero lost-coverage errors. The ordinary suites did not pass
overall: all failing node IDs reproduced with observation off. See the
[final integration results](milestones/T6.md#final-integration-strict-gate-on-existing-unit-tests),
[coverage ledger](COVERAGE-v1.md),
[planning benchmark](T6-validation-tooling.md#integrated-t6-release-measurement) and
[run instructions](VALIDATION.md#t6-activate-gate-and-reproduce).

| ID / milestone file                            | State    | Exit evidence to record                                         |
| ---------------------------------------------- | -------- | --------------------------------------------------------------- |
| [T1 — Original calls](milestones/T1.md)        | Complete | Four traced cases; full-suite failures reproduced trace-off     |
| [T2 — Rust contract](milestones/T2.md)         | Complete | Native/Python parity; faulty rule detected by ordinary test     |
| [T3 — Signatures](milestones/T3.md)            | Complete | Disjoint signatures, two array-width regressions, full runs     |
| [T4 — Literals](milestones/T4.md)              | Complete | Six focused discrepancies; 49 broad comparisons per engine      |
| [T5 — Semantic coverage](milestones/T5.md)     | Complete | Experimental domain ledger, malformed input controls, full runs |
| [T6 — Shadow validation](milestones/T6.md)     | Complete | Strict full runs, five-family CI gate, measured planning cost   |
| [T7 — Authority pilot](milestones/T7.md)       | No-go    | No migration; exact named-field projection for possible review  |
| [T8 — Shape/context](milestones/T8.md)         | Deferred | Separate proposal and scope-aware shape evidence                |
| [T9 — Properties/effects](milestones/T9.md)    | Deferred | A conditional property with a tested consumer                   |
| [T10 — Extension contracts](milestones/T10.md) | Deferred | Explicit trust boundary and validation tests                    |

**Working convention:** on starting a milestone, mark it Active here and name its next action. Keep
notes in its linked file. At a logical boundary commit the implementation, tests, recap and tracker
update together. Mark Complete only against the exit checks. If blocked, record the specific
counterexample, decision needed and remaining safe work. Do not mark deferred tracks active without
approval.

For every milestone, record the [validation loop](VALIDATION.md): the focused case that first
failed, the focused and full-suite results, and any original unit-test node IDs promoted to typing
regressions. Say explicitly if the big suite ran without shadow observation.

Append these headings to the milestone file when reporting work: **Implemented** (paths and scope),
**Evidence** (baseline, commands, results including mismatches), **Decisions/deviations**, and
**Still unsupported / next action**. Record checkpoint SHAs in later handoffs if useful; do not
amend a commit merely to put its own hash into the tracker.
