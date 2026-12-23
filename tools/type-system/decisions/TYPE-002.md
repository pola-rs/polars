# TYPE-002 — Review compatibility per rule

**Accepted by dancsi. Proposed by dancsi. Scope: changes to observable Polars behavior.**

For each difference, record a minimal query, old and proposed outcomes, and evidence of intent from
prior decisions, documentation or tests. Include values, warnings and error timing where relevant.
Distinguish:

- **Bug fix now.** A correction may break existing queries. Explain which contract was violated, get
  the individual change reviewed and add a regression. For example,
  [#30765](https://github.com/pola-rs/polars/pull/30765) corrected the planned dtype for arithmetic
  with a literal on the left.
- **Preserve for 2.x.** Reimplement the established rule once in the new system. Test today's
  behavior, including deprecations. Record any proposed replacement and revisit it for Polars 3.0.
  For example, [#31110](https://github.com/pola-rs/polars/pull/31110) deprecated widening for
  `fill_null` and `shift` fills rather than removing it immediately.

If intent is unclear, keep the difference open for review. A simpler rule, an optimizer discrepancy
or a majority of passing cases does not by itself establish which behavior is correct.
