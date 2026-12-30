use std::borrow::Cow;
use std::fmt::Write;

use crate::{PolarsError, SqlLocation};

/// Data about where an error happened or what to do about it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ErrorAttachment {
    /// The expression that failed, or a larger one it is part of.
    Expression(Cow<'static, str>),
    /// The function or plan node that was running.
    Operation(Cow<'static, str>),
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
        let mut notes = Vec::new();
        notes.extend(self.sql_location().and_then(|location| location.note()));
        notes.extend(self.hints().iter().map(|hint| format!("Hint: {hint}")));
        notes.extend(self.details());
        notes
    }

    /// [`Self::notes`] without the SQL location and the hints.
    pub fn details(&self) -> Vec<String> {
        let mut notes = self.select_attachments(|attachment| match attachment {
            ErrorAttachment::ResolvedPlan { node, plan } => Some(format!(
                "Resolved plan until failure:\n\n\t---> FAILED HERE RESOLVING {node} <---\n{plan}"
            )),
            _ => None,
        });

        if let [inner, larger @ ..] = &self.expressions()[..] {
            let mut note = format!("This error occurred in the following expression:\n\t{inner}");
            if let Some(outer) = larger.last().filter(|outer| *outer != inner) {
                write!(
                    note,
                    "\nwhile evaluating this larger expression:\n\t{outer}"
                )
                .unwrap();
            }
            notes.push(note);
        }

        let operations = self.operations();
        if !operations.is_empty() {
            let mut note = "This error occurred with the following context stack:".to_string();
            for (i, operation) in operations.iter().enumerate() {
                write!(note, "\n\t[{}] {operation}", i + 1).unwrap();
            }
            notes.push(note);
        }

        if let Some(backtrace) = self.backtrace() {
            notes.push(format!("Rust backtrace:\n{backtrace}"));
        }
        notes
    }
}
