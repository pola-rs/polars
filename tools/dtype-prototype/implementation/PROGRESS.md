# Type system implementation tracker

**Status:** T1–T6 shadow implementation and validation complete. [T7](milestones/T7.md) is a **no-go
for a production switch**. No production inference rule, public Python API or default CI lane has
been changed. T8–T10 remain separate proposals; no further implementation is queued. The
[prototype tracker](../PROGRESS.md) is historical.

**Final result:** the strict focused suite passed on both affinities (181 passed, 10 documented
xfails each). Every full T6 lane met all five family gates, with 16 exact known findings, zero
unexpected disagreements and zero lost-coverage errors. The ordinary suites did not pass overall:
all failing node IDs reproduced with observation off. See the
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
