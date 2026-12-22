use std::borrow::Cow;
use std::fmt::Write;

use crate::{PolarsError, SqlLocation};

/// Data about where an error happened or what to do about it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ErrorAttachment {
    /// The expression that failed, or a larger one it is part of.
    Expression(Cow<'static, str>),
    /// The name of the plan node that was being processed.
    PlanNode(Cow<'static, str>),
    /// The plan as far as it was resolved when the error happened.
    ResolvedPlan {
        node: String,
        plan: String,
    },
    SqlLocation(SqlLocation),
    Hint(Cow<'static, str>),
}

impl PolarsError {
    /// The attachments and the backtrace as text for users, one entry per subject.
    pub fn notes(&self) -> Vec<String> {
        self.notes_where(|_| true)
    }

    /// As [`Self::notes`], for the attachments for which `keep` returns true.
    pub fn notes_where(&self, keep: impl Fn(&ErrorAttachment) -> bool) -> Vec<String> {
        let mut location = None;
        let mut hints: Vec<&str> = Vec::new();
        let mut plans = Vec::new();
        let mut expressions: Vec<&str> = Vec::new();
        let mut nodes = String::new();
        let mut n_nodes = 0;
        for attachment in self.select_attachments(|a| keep(a).then_some(a)) {
            match attachment {
                ErrorAttachment::SqlLocation(value) => {
                    location.get_or_insert(value);
                },
                ErrorAttachment::Hint(hint) if hints.contains(&hint.as_ref()) => {},
                ErrorAttachment::Hint(hint) => hints.push(hint),
                ErrorAttachment::ResolvedPlan { node, plan } => plans.push(format!(
                    "Resolved plan until failure:\n\n\t---> FAILED HERE RESOLVING {node} <---\n{plan}"
                )),
                ErrorAttachment::Expression(expr) => expressions.push(expr),
                ErrorAttachment::PlanNode(node) => {
                    n_nodes += 1;
                    write!(nodes, "\n\t[{n_nodes}] {node}").unwrap();
                },
            }
        }

        let mut notes = Vec::new();
        notes.extend(location.and_then(|location| location.note()));
        notes.extend(hints.iter().map(|hint| format!("Hint: {hint}")));
        notes.extend(plans);
        if let [inner, ..] = expressions[..] {
            let mut note = format!("This error occurred in the following expression:\n\t{inner}");
            let outer = expressions[expressions.len() - 1];
            if outer != inner {
                note.push_str("\nwhile evaluating this larger expression:\n\t");
                note.push_str(outer);
            }
            notes.push(note);
        }
        if !nodes.is_empty() {
            notes.push(format!(
                "This error occurred with the following context stack:{nodes}"
            ));
        }
        if let Some(backtrace) = self.backtrace() {
            notes.push(format!("Rust backtrace:\n{backtrace}"));
        }
        notes
    }
}
