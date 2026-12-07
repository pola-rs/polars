# Type system implementation tracker

**Current integration gate:** T3 full-suite validation. T2 completed with nine real covariance
comparisons per all-marker run and no shadow mismatches. T3 signatures (`117234a8ec`) and T4 literal
capture (`20deecabb9`) are published implementation checkpoints, not completed validation gates. T5
domain rules are in review. T6's streaming discovery run found 1,010 agreeing root results across
ten operations and 16 timing mismatches for duration minus datetime; final exception review and
strict validation are outstanding. The [prototype tracker](../PROGRESS.md) is historical.

**Validation queue:** serialize full runs on the shared machine: T3, T4 and T5 checkpoints, then the
integrated T6 strict lane. T3's and T4's first streaming runs were stopped under host contention;
they are not counted. Use the bounded settings in [VALIDATION.md](VALIDATION.md). Keep uncontrolled
timing observations separate from measured release-build planning overhead.

| ID / milestone file                            | State    | Exit evidence to record                                     |
| ---------------------------------------------- | -------- | ----------------------------------------------------------- |
| [T1 — Original calls](milestones/T1.md)        | Complete | Four traced cases; full-suite failures reproduced trace-off |
| [T2 — Rust contract](milestones/T2.md)         | Complete | Native/Python parity; faulty rule detected by ordinary test |
| [T3 — Signatures](milestones/T3.md)            | Active   | Independent signature fixtures and overlap check            |
| [T4 — Literals](milestones/T4.md)              | Active   | Isolated call-mapping work; integrates after T3             |
| [T5 — Semantic coverage](milestones/T5.md)     | Active   | Reviewed operation/domain ledger                            |
| [T6 — Shadow validation](milestones/T6.md)     | Active   | Coverage, mismatch and overhead report                      |
| [T7 — Authority pilot](milestones/T7.md)       | Gated    | Explicit go/no-go and, only if approved, pilot results      |
| [T8 — Shape/context](milestones/T8.md)         | Deferred | Separate proposal and scope-aware shape evidence            |
| [T9 — Properties/effects](milestones/T9.md)    | Deferred | A conditional property with a tested consumer               |
| [T10 — Extension contracts](milestones/T10.md) | Deferred | Explicit trust boundary and validation tests                |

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
