# Type system implementation tracker

**Current integration gate:** T6 strict full-suite validation. T3 (`117234a8ec`), T4 (`20deecabb9`)
and T5 (`3833b6c1d5`) completed their two-engine validation loops. T6's observer (`30c5e578fe`),
manual workflow (`88538f0673`) and five-family gates (`7eb12762f3`) are published. Its strict
focused suite and release planning benchmark are complete. The [prototype tracker](../PROGRESS.md)
is historical.

**Validation queue:** serialize full runs on the shared machine. The final T6 lanes use strict
gates, not report-only. T3's and T4's first streaming runs were stopped under host contention; they
are not counted. Use the bounded settings in [VALIDATION.md](VALIDATION.md). Keep uncontrolled
timing observations separate from measured release-build planning overhead.

| ID / milestone file                            | State    | Exit evidence to record                                         |
| ---------------------------------------------- | -------- | --------------------------------------------------------------- |
| [T1 — Original calls](milestones/T1.md)        | Complete | Four traced cases; full-suite failures reproduced trace-off     |
| [T2 — Rust contract](milestones/T2.md)         | Complete | Native/Python parity; faulty rule detected by ordinary test     |
| [T3 — Signatures](milestones/T3.md)            | Complete | Disjoint signatures, two array-width regressions, full runs     |
| [T4 — Literals](milestones/T4.md)              | Complete | Six focused discrepancies; 49 broad comparisons per engine      |
| [T5 — Semantic coverage](milestones/T5.md)     | Complete | Experimental domain ledger, malformed input controls, full runs |
| [T6 — Shadow validation](milestones/T6.md)     | Active   | Coverage, mismatch and overhead report                          |
| [T7 — Authority pilot](milestones/T7.md)       | Gated    | Explicit go/no-go and, only if approved, pilot results          |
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
