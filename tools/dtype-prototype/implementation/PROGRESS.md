# Type system implementation tracker

**Current:** T2 active. The native contract and private adapter are being implemented alongside the
query observer for the unchanged covariance test. Integration requires the same build to demonstrate
both the passing comparison and the faulty-rule control. The [prototype tracker](../PROGRESS.md) and
its M0–M6 results are historical; they do not count as completion of the
[implementation plan](PLAN.md).

| ID / milestone file                            | State    | Exit evidence to record                                     |
| ---------------------------------------------- | -------- | ----------------------------------------------------------- |
| [T1 — Original calls](milestones/T1.md)        | Complete | Four traced cases; full-suite failures reproduced trace-off |
| [T2 — Rust contract](milestones/T2.md)         | Active   | Native and Python agreement; explicit diagnostic boundaries |
| [T3 — Signatures](milestones/T3.md)            | Pending  | Independent signature fixtures and overlap check            |
| [T4 — Literals](milestones/T4.md)              | Pending  | Typed/untyped and folded/unfolded comparison                |
| [T5 — Semantic coverage](milestones/T5.md)     | Pending  | Reviewed operation/domain ledger                            |
| [T6 — Shadow validation](milestones/T6.md)     | Pending  | Coverage, mismatch and overhead report                      |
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
