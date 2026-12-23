# Type system implementation tracker

**Status after merging `main` at `33fcde1d2b`: 437/441 built-in expression paths witnessed on both
engine affinities.** All 437 previous paths still have a query where the independent rule, planner
field and returned dtype agree. The four new Union operations (`Field`, `Tag`, `Value` and
`UnionMatch`) are in scope but unobserved. Union metadata is not yet admitted by the 29-constructor
slice. The [original DSL inventory](milestones/C0.md) had 456 paths; the current 460 include 16
SQL-only expressions, one rolling callback and two extension contracts tracked separately. The IR
inventory is not added to this denominator. Production inference is unchanged.

| Same-build validation                                               |                   Streaming affinity |                   In-memory affinity |
| ------------------------------------------------------------------- | -----------------------------------: | -----------------------------------: |
| Strict focused suite                                                | 1,456 passed, 14 skipped, 17 xfailed | 1,457 passed, 14 skipped, 16 xfailed |
| Strict replay of `unit-witnesses.txt` with all markers              |                            36 passed |                            36 passed |
| Distinct paths witnessed in the union                               |                                  437 |                                  437 |
| Separate observer-off/on execution controls                         |                             3 passed |                             3 passed |
| Verified direct-column constructor cells ([D37](milestones/D37.md)) |                              203/203 |                              203/203 |

[C42](milestones/C42.md) defines the count; [C44](milestones/C44.md), [C45](milestones/C45.md),
[C43](milestones/C43.md) and [C46](milestones/C46.md) close the final missing statistics, list,
logical, struct expansion and cumulative-eval paths. Group output packaging is checked
[separately](milestones/C41.md) and does not count as a standalone rule witness. The manual CI
workflow checks for missing paths independently on each affinity.

**Still open:** the [null-mask domain ledger](milestones/C37.md) illustrates the stronger exit
criterion for dtype families, literal provenance, metadata, contexts, feature gates and rejection
cases. A passing fixture is not a proof over all these dimensions. In particular,
[strict struct casts](milestones/C47.md) and [late operand rejection](milestones/C50.md) still make
the broad strict gate fail. [Dynamic arithmetic literals](milestones/C33.md) are not explicitly
typed scalars; [materialized unary results](milestones/C48.md) cannot always be fed back as typed
operands. Keep such gaps visible. Do not switch production inference at [T7](milestones/T7.md).

**Domain work after path closure:** the [event-provenance audit](milestones/C49.md) separates a rule
declining known operands from a parent blocked on an unknown child. The first batch covers
[integer-needle `index_of`](milestones/D1.md), [labeled comparisons](milestones/D2.md),
[Decimal/integer comparisons](milestones/D3.md),
[floor division and modulus with a typed peer and integer literal](milestones/D4.md), and
[explicit primitive casts](milestones/D5.md). The rebuilt strict focused suite passed on both
affinities (975/976 passed respectively, 2 skipped, 15/14 expected failures), including 1,272
standalone three-way agreements per lane. Replaying the 36 unchanged tests preserved 437/437 path
witnesses per affinity. These are bounded domain extensions, not a percentage of complete type
signatures.

The [before/after audit](milestones/D12.md) pairs unchanged queries and original operand metadata,
not random test run totals. The D1–D5 full streaming lane had 375,937 three-way agreements, 154,775
unsupported root records, no observer errors, and the same 65 unexpected observations as the path
checkpoint. Both the strict shadow gate and ordinary pytest still report failures.

The next integrated batch covers [direct float predicates](milestones/D6.md),
[mixed integer/float comparisons](milestones/D7.md),
[default integer literal pairs](milestones/D8.md), [temporal casts](milestones/D9.md) and
[label casts](milestones/D10.md). Strict focused validation: 1,013/1,014 passed on
streaming/in-memory, 5 skipped, 17/16 expected failures, zero unexpected disagreements. A focused
plus unchanged-test replay still witnesses 437/437 paths on both affinities. Agreement on Boolean
**does not** prove a value comparison is right: typed `Int64(2**53 + 1)` and `Float64(2**53)`
incorrectly compare equal in a real query. This is a loss of precision in execution, not a reason to
require a shared storage dtype for comparison.

**First bounded constructor slice verified:** [D15](milestones/D15.md) covers both direct-column
null masks for all 29 admitted logical constructors on the full-feature rt32 profile. Its combined
56 tests passed on each affinity. This does not certify every operation, placement or feature build.

The [list set rule](milestones/D11.md) now uses the resolved element domain in either operand order,
including when the left list has Null element dtype. The [temporal](milestones/D13.md) and
[literal integer](milestones/D14.md) comparison rules return Boolean for their documented domains.
[Scoped skew and kurtosis](milestones/D16.md) compare a `list.agg` result to the scalar body's
independently computed dtype, not to an implicitly packed list. This batch's strict focused runs
passed (1,085 streaming; 1,086 in-memory), with zero unexpected disagreements and all 437 path
witnesses retained after unit-test replay.

[D17](milestones/D17.md) is the family-level domain exit ledger. The next batch binds
[selected list aggregation payloads](milestones/D18.md) only after proving output names cannot
collide, and adds [casts to String](milestones/D19.md),
[Decimal/Decimal comparisons](milestones/D20.md) and
[numeric comparisons with an original float literal](milestones/D21.md). A float literal need not
acquire a fixed width just to prove a Boolean result. The strict focused suite passed on each
affinity (1,142 streaming; 1,143 in-memory). A deterministic rolling-by fixture replaces reliance on
the random unit test selecting a quantile case in the fast path-witness replay.

**D22–D26:** scalar [window Join](milestones/D22.md) keeps the payload dtype, including scalar List
values; a legal [`replace_strict` with an explicit target](milestones/D23.md) keeps that target.
Neither rule depends on whether the frame is empty. A separate report-only run on both affinities
found empty-window sums returning `List(Int64)` instead of `Int64`, empty-window `implode` adding a
second list layer, and all-null `Int32` replacement ignoring the declared `UInt8` target. These are
three actual dtype disagreements per affinity, not three agreements or authority to change
production. [Window row transforms](milestones/D24.md) reuse grouped row-count evidence;
[scoped aggregates](milestones/D25.md) reuse the original aggregation dtype rule.

[D26](milestones/D26.md) verifies direct-column `reverse` and unfilled `shift` over the same 29
admitted constructors as the null masks, with the offset and build bounds stated there. The strict
typing suite passed 1,230/1,231 cases on streaming/in-memory, with 8 diagnostic probes run
separately, 17/16 expected failures, and **437/437** paths after unit-test replay. The most recent
completed full **D16** streaming run had 388,247 three-way agreements, 131,572 unsupported root
events, 65 unexpected findings and no observer errors. Full-suite status is distinct from the
focused validation.

**D27–D31:** the [scoped-operation audit](milestones/D27.md) distinguished missing selector binding
from missing proofs about the number of values returned.
[List and array evaluation](milestones/D29.md) can reuse row-count proofs for direct element
transforms. Where the output is always a variable-length [List](milestones/D30.md), only the dtype
of a single body output is needed. A [window fill](milestones/D31.md) can broadcast a scalar group
reduction across a column without losing its row shape. Separately,
[conditional alignment](milestones/D28.md) admits weak integer literals that fit the aligned typed
integer domain. It does not choose an order-dependent wider dtype.

The strict focused suite passed **1,263/1,264** tests on streaming/in-memory, with 36 unchanged
replay tests and 437/437 path witnesses per affinity. Ten additional unchanged Polars cases passed
per affinity. They yielded 2,745/2,912 three-way window-fill records and 191/185 three-way
`list.eval` records for a `unique` body. These are counts from generated inputs, not numbers of
newly covered domains. The preceding full D25 streaming run still had 65 unexpected observations,
126,680 unsupported root records, 49 failed tests and 32 teardown errors; it was not green.

**D32–D34:** [First/Last windows over sorted or filtered columns](milestones/D32.md) retain a scalar
result even when a group has no rows left.
[Unfiltered Datetime and Duration classification](milestones/D34.md) returns Boolean without running
the native selector in the checker. The 41 unchanged replay cases on each affinity yielded **881
three-way window comparisons** (plus 880 schema-only matches) and **78 three-way classification
comparisons**. The [shared name binder](milestones/D33.md) adds no new domain: its 48 parity tests
produced the same 82 observation records on each affinity before and after the extraction, ignoring
query IDs. The strict focused suite passed 1,305/1,306 cases, and the 36 unchanged path witnesses
preserved 437/437 per affinity. The completed full D25 in-memory run also had 65 unexpected
observations, 128,959 unsupported root records, 21 failed tests and 32 teardown errors.

[D37](milestones/D37.md) adds three separate scalar-count contracts to the constructor gate: count
present values, count rows including nulls, and count nulls. On the full-dtype rt32 profile each
produces a single `UInt32`. A null outer List and a present List containing only nulls do not
contribute the same count. The four direct-column fixture files passed 147 tests on each affinity;
each lane independently produced all 203 required cells. These are seven bounded contracts, not
seven completely typed operations in arbitrary contexts.

[D36](milestones/D36.md) binds a sole wildcard List receiver without rewriting `element()` or
attributing partial results. The unchanged `test_list_eval_selector_23667` now has a standalone
`List(Int64)` agreement instead of an opaque record. That eager test executes in-memory in both
affinity runs; the lazy fixtures exercise both engines separately.

[D38](milestones/D38.md) types nested List and Array eval receivers, inner element bindings, and
per-row frame captures. The same 274 unchanged List/Array eval tests yielded **293** three-way eval
comparisons per affinity versus **206** in D34, with 177 eval records still unsupported.

[D39](milestones/D39.md) distinguishes frame columns from same-named struct fields. On 46 unchanged
struct/conditional cases, returned three-way struct-eval comparisons increased from 8 to 70 on each
affinity. The remaining 16 unsupported records have a child dtype gap, not a missing struct-field
binding.

**D40–D42:** The 325 unchanged tests covering eval, struct fields, float lookups, and three legacy
list-filter regressions passed per affinity, with no unexpected comparisons. Within those tests,
[integer literal typing](milestones/D40.md) converted the 16 remaining struct refusals into 16
returned three-way comparisons. [Float lookup needles](milestones/D41.md) gained 128 returned
comparisons and 64 schema-only matches. In the six unchanged rank/null-count parameter cases,
[scoped shape proofs](milestones/D42.md) converted all 36 returned observations. Across the 274
List/Array eval tests, there are now 391 returned three-way comparisons and 55 unsupported eval
records per affinity. These are counts of observations, not distinct signatures.

The pre-fix D39 full run reported three new disagreements on each affinity, all due to an empty
column name being misinterpreted as a frame capture in an element body. All three now have three-way
agreement on replay. A separate review probe found that a wrapper around a weak integer could pass
its standalone `Int32` dtype to its parent, incorrectly predicting `Int32` instead of `UInt8`. The
checker now declines that composition rather than guessing the contextual width.

[D43](milestones/D43.md) covers typed float widening in `index_of`: the remaining 26 refusals in the
two unchanged float lookup cases became 18 returned agreements and eight schema-only agreements per
affinity. Typed narrowing is rejected even for a value that would fit. [D44](milestones/D44.md) uses
scoped row or scalar shape for `fill_null` without assuming that two variable-length operands align.
On the 274 unchanged List/Array eval tests, the joined build now has 405 returned three-way eval
records and 37 unsupported per affinity (vs 206 and 320 in D34).

**Earlier full suite (D34, before D36):** 400,413/401,555 three-way agreements and 123,532/122,361
unsupported observations on streaming/in-memory affinities. Both still have 65 unexpected findings:
49 strict Struct casts and 16 calls with a planned dtype but rejected operands. Full pytest reported
48/20 failures plus 32 teardown errors per affinity. These runs had no observer errors. No exception
was added and production inference remains unchanged.

**Full suite after the D39 corrections and D40–D42:** 394,730/396,148 three-way agreements and
116,965/115,390 unsupported root records (streaming/in-memory affinity). The three list-filter
regressions are gone. All 65 remaining unexpected records per lane match D34 when compared without
worker, query and engine labels; there were no observer errors or coverage-gate gaps. Full pytest
was not green: 49/19 failed tests and 32 teardown errors per lane. Generated-input totals are not a
before/after count of newly supported type signatures.

The D44 full run again had 65 unexpected observations, no observer errors, and 32 teardown errors
per affinity; pytest had 48/20 failed tests. The largest remaining child gap included successful
queries with no attributable output field. [D45](milestones/D45.md) binds the strict first-column
selector in a single frame binary projection. [D46](milestones/D46.md) binds a wildcard to the
ordered inputs of one row encoder. With seed 9346, the two selected upstream tests generated the
same 3,680 row-encode collects per affinity before and after the change: 2,800 now have a three-way
comparison, 880 still do not. In the pinned first-column/`Int8` floor-divide signature, two returned
and two schema-only records now agree. No output was matched just by its position.

[D47](milestones/D47.md) types an immediate direct-key `Over` operand of `First` or `Last` in a
single frame projection, without opening general nested windows. Of 555 previously opaque `over_`
verification records in the fixed-seed replay, 551 gained three-way agreement per affinity; four
still had unsupported nested Extension metadata. All 555 computed `rolling_` records stayed opaque.

**D47 full suite:** 416,442/409,665 three-way agreements and 111,718/109,795 unsupported roots
(streaming/in-memory affinity). Both had 67 unexpected observations, no observer errors, and no
coverage-gate gaps. The prior 65 were unchanged; the two additions are newly attributed calls from
the same unequal-width Array addition test, with coercion enabled and disabled. The checker rejects
the widths, while native planning publishes the left width and collection rejects the populated
input. An observer-off probe with an explicit column reproduced the disagreement. Full pytest was
not green: 48/19 failures and 34 teardown errors per affinity.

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
