# Recording type system decisions

Record a decision when another implementer would need to know **which rule to follow and why**. Give
it a stable ID and write one file named `<ID>.md` here. Add a link, status and title to the
[decision index](../DECISIONS.md). Keep the index in sync when the status changes.

Include the scope, proposer, status, rule, rationale, alternatives, compatibility impact and what
would prompt a review. Link to evidence in [milestone notes](../progress/PROGRESS.md) rather than
copying run logs. Reference the ID from the relevant milestone and tests when an expectation depends
on the decision.

- **Proposed:** a choice to evaluate, not a test expectation.
- **Provisional:** a working choice for a bounded experiment. Record who chose it and when to
  revisit it. Agents can document their own choices without implying maintainer approval.
- **Accepted:** record who approved the rule and for which scope. Acceptance of a design principle
  does not authorize a particular user-visible change.
- **Superseded:** retain the old reasoning and link the old and new files to each other. Do not
  silently rewrite an earlier decision when the policy changes.
