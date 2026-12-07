use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiagnosticKind {
    /// There is no specification for this combination yet.
    Unsupported,
    /// The rule positively rejects these operands.
    Invalid,
    /// The caller supplied a malformed call or malformed dtype metadata.
    Malformed,
    /// The resolver broke its own contract.
    Internal,
}

#[derive(Debug)]
pub struct Diagnostic {
    pub kind: DiagnosticKind,
    reason: &'static str,
    // Collect context while unwinding so successful resolutions need no path storage.
    path: Vec<String>,
}

impl Diagnostic {
    fn new(kind: DiagnosticKind, reason: &'static str) -> Self {
        Self {
            kind,
            reason,
            path: Vec::new(),
        }
    }

    pub(super) fn at(mut self, segment: impl Into<String>) -> Self {
        self.path.push(segment.into());
        self
    }

    pub(super) fn field(self, name: &str) -> Self {
        self.at(format!("field[{name:?}]"))
    }

    pub(super) fn operand(self, index: usize) -> Self {
        self.at(format!("operand[{index}]"))
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut path = self.path.iter().rev();
        if let Some(root) = path.next() {
            write!(f, "{root}")?;
            for part in path {
                write!(f, ".{part}")?;
            }
            f.write_str(": ")?;
        }
        f.write_str(self.reason)
    }
}

impl std::error::Error for Diagnostic {}

pub(super) fn unsupported(reason: &'static str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::Unsupported, reason)
}

pub(super) fn invalid(reason: &'static str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::Invalid, reason)
}

pub(super) fn malformed(reason: &'static str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::Malformed, reason)
}

pub(super) fn internal(reason: &'static str) -> Diagnostic {
    Diagnostic::new(DiagnosticKind::Internal, reason)
}
