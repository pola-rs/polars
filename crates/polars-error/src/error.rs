use std::backtrace::Backtrace;
use std::borrow::Cow;
use std::error::Error;
use std::fmt::{self, Debug, Display, Formatter};
use std::sync::{Arc, LazyLock};
use std::{env, io};

use crate::{ErrorAttachment, SqlLocation};

pub type PolarsResult<T> = Result<T, PolarsError>;

enum ErrorStrategy {
    Panic,
    WithBacktrace,
    Normal,
}

static ERROR_STRATEGY: LazyLock<ErrorStrategy> = LazyLock::new(|| {
    if env::var("POLARS_PANIC_ON_ERR").as_deref() == Ok("1") {
        ErrorStrategy::Panic
    } else if env::var("POLARS_BACKTRACE_IN_ERR").as_deref() == Ok("1") {
        ErrorStrategy::WithBacktrace
    } else {
        ErrorStrategy::Normal
    }
});

/// What went wrong, as a category that callers can act on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PolarsErrorKind {
    AssertionError,
    ColumnNotFound,
    ComputeError,
    Duplicate,
    InvalidOperation,
    IO(io::ErrorKind),
    NoData,
    OutOfBounds,
    SchemaFieldNotFound,
    SchemaMismatch,
    ShapeMismatch,
    SQLInterface,
    SQLSyntax,
    StringCacheMismatch,
    StructFieldNotFound,
}

/// The error of a Polars operation.
///
/// It has a [kind](PolarsErrorKind), a message, an optional cause, and
/// [attachments](ErrorAttachment) such as hints. In Python, the kind decides the exception class,
/// causes from other libraries become `__cause__`, and attachments become notes.
///
/// # Creating an error
///
/// Use [`polars_err!`], or [`polars_bail!`] and [`polars_ensure!`] to return it. The message says
/// what went wrong. Advice goes in a hint.
///
/// ```
/// use polars_error::{PolarsResult, polars_ensure, polars_err};
///
/// fn check_quantile(q: f64) -> PolarsResult<()> {
///     polars_ensure!((0.0..=1.0).contains(&q), ComputeError: "quantile {q} is not in [0, 1]");
///     Ok(())
/// }
/// assert_eq!(check_quantile(2.0).unwrap_err().to_string(), "quantile 2 is not in [0, 1]");
///
/// let error = polars_err!(InvalidOperation: "`sum` is not supported for strings")
///     .with_hint("use `str.join`");
/// assert_eq!(error.hints(), ["use `str.join`"]);
/// ```
///
/// # Passing an error on
///
/// Use `?`, and add what was being done with [`PolarsContext`](crate::PolarsContext). Don't format
/// an error into the message of a new one: that loses its kind, its cause and its attachments.
///
/// ```
/// use polars_error::{PolarsContext, PolarsErrorKind, PolarsResult};
///
/// fn read(path: &str) -> PolarsResult<Vec<u8>> {
///     let bytes = std::fs::read(path)?;
///     Ok(bytes)
/// }
///
/// let error = read("missing.bin").context("reading the index").unwrap_err();
/// assert_eq!(error.kind(), PolarsErrorKind::IO(std::io::ErrorKind::NotFound));
/// assert!(error.find_cause::<std::io::Error>().is_some());
/// ```
///
/// Wrap an error of another library with [`to_compute_err`](crate::to_compute_err), or with
/// [`Self::from_error`] for another kind.
///
/// ```
/// use polars_error::{PolarsResult, to_compute_err};
///
/// fn parse(s: &str) -> PolarsResult<i64> {
///     s.parse().map_err(|e| to_compute_err(e).context(format!("invalid offset {s:?}")))
/// }
/// assert_eq!(
///     format!("{:#}", parse("x").unwrap_err()),
///     "invalid offset \"x\": invalid digit found in string",
/// );
/// ```
///
/// # Handling an error
///
/// Match on [`Self::kind`] or use [`Self::find_cause`], not the text of the message.
///
/// # Printing an error
///
/// Only format an error where it stops being passed on, e.g. in a log.
///
/// | Format | Prints |
/// |---|---|
/// | `{}` | The message of this error, without its causes. Rarely enough by itself. |
/// | `{:#}` | The messages of this error and its causes, outermost first. For logs. |
/// | [`Self::report`] | As `{:#}`, followed by the hints and other attachments. For users. |
///
/// ```
/// use polars_error::polars_err;
///
/// let error = polars_err!(ShapeMismatch: "2 != 3")
///     .with_hint("use `how='diagonal'`")
///     .context("could not concat");
/// assert_eq!(format!("{error}"), "could not concat");
/// assert_eq!(format!("{error:#}"), "could not concat: 2 != 3");
/// assert_eq!(error.report(), "could not concat: 2 != 3\n\nHint: use `how='diagonal'`");
/// ```
///
/// [`polars_err!`]: crate::polars_err
/// [`polars_bail!`]: crate::polars_bail
/// [`polars_ensure!`]: crate::polars_ensure
#[derive(Clone)]
pub struct PolarsError {
    kind: PolarsErrorKind,
    /// Provides the message and the source.
    error: Arc<dyn Error + Send + Sync>,
    extra: Option<Box<Extra>>,
}

/// An error that is only a message.
#[derive(Debug)]
struct Text(Cow<'static, str>);

impl Display for Text {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for Text {}

/// What was being done when `source` happened.
#[derive(Debug, Clone)]
struct Context {
    message: Cow<'static, str>,
    source: PolarsError,
}

impl Display for Context {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl Error for Context {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(&self.source)
    }
}

#[derive(Clone, Default)]
struct Extra {
    /// Innermost first.
    attachments: Vec<ErrorAttachment>,
    backtrace: Option<Arc<Backtrace>>,
}

impl PolarsError {
    #[cold]
    #[track_caller]
    pub fn new(kind: PolarsErrorKind, message: impl Into<Cow<'static, str>>) -> Self {
        Self::from_error(kind, Text(message.into()))
    }

    /// As [`Self::new`], with the message as the result of `format_args!`.
    #[cold]
    #[track_caller]
    pub fn from_args(kind: PolarsErrorKind, message: fmt::Arguments<'_>) -> Self {
        match message.as_str() {
            Some(message) => Self::new(kind, message),
            None => Self::new(kind, message.to_string()),
        }
    }

    /// Wraps an error of another library that needs no message of its own.
    ///
    /// `error` is available through [`Self::find_cause`]. [`Error::source`] returns the
    /// source of `error`, as its message is already the message of this error.
    #[cold]
    #[track_caller]
    pub fn from_error(kind: PolarsErrorKind, error: impl Error + Send + Sync + 'static) -> Self {
        let mut error = Self {
            kind,
            error: Arc::new(error),
            extra: None,
        };
        match &*ERROR_STRATEGY {
            ErrorStrategy::Panic => panic!("{error:#}"),
            ErrorStrategy::WithBacktrace => {
                error.extra_mut().backtrace = Some(Arc::new(Backtrace::force_capture()));
            },
            ErrorStrategy::Normal => {},
        }
        error
    }

    /// Wraps this error in one of the same kind that says what was being done.
    #[cold]
    pub fn context(self, message: impl Into<Cow<'static, str>>) -> Self {
        Self {
            kind: self.kind,
            error: Arc::new(Context {
                message: message.into(),
                source: self,
            }),
            extra: None,
        }
    }

    pub fn kind(&self) -> PolarsErrorKind {
        self.kind
    }

    pub fn with_kind(mut self, kind: PolarsErrorKind) -> Self {
        self.kind = kind;
        self
    }

    /// This error and the Polars errors that directly caused it, outermost first.
    pub fn layers(&self) -> impl Iterator<Item = &PolarsError> {
        std::iter::successors(Some(self), |error| {
            let context: &Context = error.error.downcast_ref()?;
            Some(&context.source)
        })
    }

    /// The innermost of [`Self::layers`].
    pub fn innermost_layer(&self) -> &PolarsError {
        self.layers().last().unwrap()
    }

    /// The messages of [`Self::layers`], outermost first, separated by `: `.
    pub fn layers_message(&self) -> String {
        let messages: Vec<_> = self.layers().map(|error| error.to_string()).collect();
        messages.join(": ")
    }

    /// The causes below [`Self::layers`], outermost first.
    ///
    /// Many libraries repeat the message of a cause in their own. Such a cause is left out.
    pub fn foreign_causes(&self) -> Vec<&(dyn Error + 'static)> {
        let innermost = self.innermost_layer();
        let mut previous = innermost.to_string();
        let mut causes = Vec::new();
        let mut next = innermost.source();
        while let Some(cause) = next {
            next = cause.source();
            let message = cause.to_string();
            if !previous.contains(&message) {
                previous = message;
                causes.push(cause);
            }
        }
        causes
    }

    /// The messages of this error and all its causes, followed by [`Self::notes`].
    pub fn report(&self) -> String {
        let mut report = format!("{self:#}");
        for note in self.notes() {
            report.push_str("\n\n");
            report.push_str(&note);
        }
        report
    }

    /// The outermost `PolarsError` inside an error of another library that this error wraps,
    /// e.g. an error of a credential provider inside one of the object store.
    pub fn nested(&self) -> Option<&PolarsError> {
        self.innermost_layer().find_cause()
    }

    /// The kind to show to users: that of the innermost [`Self::nested`] error, if there is one.
    pub fn reported_kind(&self) -> PolarsErrorKind {
        self.nested()
            .map_or(self.kind, |nested| nested.reported_kind())
    }

    /// [`Self::layers`], followed by those of the [`Self::nested`] errors.
    fn all_layers(&self) -> impl Iterator<Item = &PolarsError> {
        std::iter::successors(Some(self), |error| error.nested()).flat_map(|error| error.layers())
    }

    /// The outermost error of type `T` that this error wraps, directly or through other errors.
    pub fn find_cause<T: Error + 'static>(&self) -> Option<&T> {
        let mut next: Option<&(dyn Error + 'static)> = Some(self.error.as_ref());
        while let Some(error) = next {
            if let Some(found) = error.downcast_ref() {
                return Some(found);
            }
            next = if let Some(error) = error.downcast_ref::<PolarsError>() {
                Some(error.error.as_ref())
            } else if let Some(inner) = error.downcast_ref::<io::Error>().and_then(|e| e.get_ref())
            {
                // `io::Error::source` skips the error that it wraps.
                Some(inner)
            } else {
                error.source()
            };
        }
        None
    }

    #[cold]
    pub fn with_attachment(mut self, attachment: ErrorAttachment) -> Self {
        self.extra_mut().attachments.push(attachment);
        self
    }

    pub fn with_hint(self, hint: impl Into<Cow<'static, str>>) -> Self {
        self.with_attachment(ErrorAttachment::Hint(hint.into()))
    }

    /// Attaches the expression that failed, or a larger one it is part of.
    pub fn with_expression(self, expr: impl Into<Cow<'static, str>>) -> Self {
        self.with_attachment(ErrorAttachment::Expression(expr.into()))
    }

    /// Attaches the name of the plan node that was being processed.
    pub fn with_plan_node(self, node: impl Into<Cow<'static, str>>) -> Self {
        self.with_attachment(ErrorAttachment::PlanNode(node.into()))
    }

    /// The attachments of all [`Self::layers`] and of [`Self::nested`] errors, outermost first.
    pub fn attachments(&self) -> impl Iterator<Item = &ErrorAttachment> {
        self.all_layers()
            .filter_map(|error| error.extra.as_ref())
            .flat_map(|extra| extra.attachments.iter().rev())
    }

    /// The attachments that `select` returns a value for, innermost first.
    pub(crate) fn select_attachments<'a, T>(
        &'a self,
        select: impl Fn(&'a ErrorAttachment) -> Option<T>,
    ) -> Vec<T> {
        let mut selected: Vec<_> = self.attachments().filter_map(select).collect();
        selected.reverse();
        selected
    }

    /// The hints, innermost first, without duplicates.
    pub fn hints(&self) -> Vec<&str> {
        let mut hints = Vec::new();
        for hint in self.select_attachments(|attachment| match attachment {
            ErrorAttachment::Hint(hint) => Some(hint.as_ref()),
            _ => None,
        }) {
            if !hints.contains(&hint) {
                hints.push(hint);
            }
        }
        hints
    }

    /// The expression that failed, followed by the larger ones it is part of.
    pub fn expressions(&self) -> Vec<&str> {
        self.select_attachments(|attachment| match attachment {
            ErrorAttachment::Expression(expr) => Some(expr.as_ref()),
            _ => None,
        })
    }

    /// The names of the plan nodes that were being processed, innermost first.
    pub fn plan_nodes(&self) -> Vec<&str> {
        self.select_attachments(|attachment| match attachment {
            ErrorAttachment::PlanNode(node) => Some(node.as_ref()),
            _ => None,
        })
    }

    /// The innermost SQL location.
    pub fn sql_location(&self) -> Option<&SqlLocation> {
        self.attachments()
            .filter_map(|attachment| match attachment {
                ErrorAttachment::SqlLocation(location) => Some(location),
                _ => None,
            })
            .last()
    }

    /// Keeps the attachments for which `keep` returns true. It is called for the outermost first.
    ///
    /// [`Self::nested`] errors keep all their attachments.
    pub fn retain_attachments<F: FnMut(&ErrorAttachment) -> bool>(mut self, mut keep: F) -> Self {
        self.retain_attachments_impl(&mut keep);
        self
    }

    fn retain_attachments_impl(&mut self, keep: &mut dyn FnMut(&ErrorAttachment) -> bool) {
        if let Some(extra) = &mut self.extra {
            extra.attachments.reverse();
            extra.attachments.retain(|attachment| keep(attachment));
            extra.attachments.reverse();
        }
        if let Some(context) =
            Arc::get_mut(&mut self.error).and_then(|error| error.downcast_mut::<Context>())
        {
            context.source.retain_attachments_impl(keep);
        } else if let Some(context) = self.error.downcast_ref::<Context>() {
            // Another clone of this error shares the context.
            let mut context = context.clone();
            context.source.retain_attachments_impl(keep);
            self.error = Arc::new(context);
        }
    }

    /// The Rust backtrace of the innermost error, captured if `POLARS_BACKTRACE_IN_ERR` is set.
    pub fn backtrace(&self) -> Option<&Backtrace> {
        self.all_layers()
            .filter_map(|error| error.extra.as_ref()?.backtrace.as_deref())
            .last()
    }

    fn extra_mut(&mut self) -> &mut Extra {
        self.extra.get_or_insert_default()
    }
}

impl Error for PolarsError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        self.error.source()
    }
}

impl Display for PolarsError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        if !f.alternate() {
            return Display::fmt(&self.error, f);
        }
        f.write_str(&self.layers_message())?;
        for cause in self.foreign_causes() {
            write!(f, ": {cause}")?;
        }
        Ok(())
    }
}

impl Debug for PolarsError {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let mut out = f.debug_struct("PolarsError");
        out.field("kind", &self.kind);
        out.field("message", &self.to_string());
        if let Some(source) = self.source() {
            out.field("source", &source);
        }
        if let Some(extra) = &self.extra {
            if !extra.attachments.is_empty() {
                out.field("attachments", &extra.attachments);
            }
            if let Some(backtrace) = &extra.backtrace {
                out.field("backtrace", backtrace);
            }
        }
        out.finish()
    }
}

impl From<io::Error> for PolarsError {
    #[track_caller]
    fn from(value: io::Error) -> Self {
        let kind = PolarsErrorKind::IO(value.kind());
        // `downcast` gives back an error that isn't a `PolarsError`.
        match value.downcast::<PolarsError>() {
            Ok(error) => error,
            Err(error) => Self::from_error(kind, error),
        }
    }
}

impl From<PolarsError> for io::Error {
    fn from(value: PolarsError) -> Self {
        // The kind is not passed on: `std` silently retries reads and writes that fail with
        // `ErrorKind::Interrupted`.
        io::Error::other(value)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn root() -> PolarsError {
        PolarsError::new(PolarsErrorKind::ShapeMismatch, "2 != 3")
    }

    #[test]
    fn display_without_causes() {
        let error = root().context("max_horizontal");
        assert_eq!(error.to_string(), "max_horizontal");
        assert_eq!(format!("{error:#}"), "max_horizontal: 2 != 3");
    }

    #[test]
    fn context_keeps_kind_and_source() {
        let error = root().context("max_horizontal");
        assert_eq!(error.kind(), PolarsErrorKind::ShapeMismatch);
        assert_eq!(error.source().unwrap().to_string(), "2 != 3");
        assert_eq!(error.innermost_layer().to_string(), "2 != 3");
    }

    #[test]
    fn io_error_found_through_context() {
        let io_error = io::Error::new(io::ErrorKind::NotFound, "no such file");
        let error = PolarsError::from(io_error).context("reading a.parquet");
        assert_eq!(error.kind(), PolarsErrorKind::IO(io::ErrorKind::NotFound));
        assert_eq!(
            error.find_cause::<io::Error>().unwrap().kind(),
            io::ErrorKind::NotFound
        );
        assert_eq!(format!("{error:#}"), "reading a.parquet: no such file");
    }

    #[test]
    fn repeated_cause_printed_once() {
        #[derive(Debug)]
        struct Repeats(io::Error);
        impl Display for Repeats {
            fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
                write!(f, "request failed: {}", self.0)
            }
        }
        impl Error for Repeats {
            fn source(&self) -> Option<&(dyn Error + 'static)> {
                Some(&self.0)
            }
        }

        let error = PolarsError::from_error(
            PolarsErrorKind::ComputeError,
            Repeats(io::Error::other("timeout")),
        );
        assert_eq!(format!("{error:#}"), "request failed: timeout");
    }

    #[test]
    fn io_error_roundtrip_keeps_error() {
        let error = PolarsError::from(io::Error::from(root().with_hint("cast it")));
        assert_eq!(error.kind(), PolarsErrorKind::ShapeMismatch);
        assert_eq!(error.hints(), ["cast it"]);
    }

    #[test]
    fn nested_in_foreign_error() {
        let inner = PolarsError::from(io::Error::from(io::ErrorKind::TimedOut))
            .context("token")
            .with_hint("log in");
        let error = PolarsError::from_error(
            PolarsErrorKind::ComputeError,
            io::Error::other(io::Error::other(inner)),
        )
        .context("reading a.parquet");
        let nested = error.nested().unwrap();
        assert_eq!(nested.to_string(), "token");
        let io_error: &io::Error = nested.find_cause().unwrap();
        assert_eq!(io_error.kind(), io::ErrorKind::TimedOut);
        assert_eq!(error.kind(), PolarsErrorKind::ComputeError);
        assert_eq!(error.reported_kind(), nested.kind());
        assert_eq!(error.hints(), ["log in"]);
    }

    #[test]
    fn retain_on_shared_error() {
        let error = root().with_hint("cast it").context("outer");
        let copy = error.clone();
        assert!(error.retain_attachments(|_| false).hints().is_empty());
        assert_eq!(copy.hints(), ["cast it"]);
    }

    #[test]
    fn interrupted_io_error_not_retried() {
        struct FailsOnce(Option<PolarsError>);
        impl io::Read for FailsOnce {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                self.0.take().map_or(Ok(0), |error| Err(error.into()))
            }
        }
        let error = PolarsError::from(io::Error::from(io::ErrorKind::Interrupted));
        let mut reader = FailsOnce(Some(error));
        let error = io::Read::read_to_end(&mut reader, &mut vec![]).unwrap_err();
        let kind = PolarsError::from(error).kind();
        assert_eq!(kind, PolarsErrorKind::IO(io::ErrorKind::Interrupted));
    }

    #[test]
    fn attachments_of_all_layers() {
        let error = root()
            .with_expression("a")
            .context("outer")
            .with_expression("a + b");
        let attachments: Vec<_> = error.attachments().cloned().collect();
        assert_eq!(
            attachments,
            [
                ErrorAttachment::Expression("a + b".into()),
                ErrorAttachment::Expression("a".into()),
            ]
        );
        let error = error.retain_attachments(|_| false);
        assert_eq!(error.attachments().count(), 0);
        assert_eq!(format!("{error:#}"), "outer: 2 != 3");
    }

    #[test]
    fn notes_order() {
        let error = root()
            .with_plan_node("'select'")
            .with_expression("a")
            .with_hint("cast it")
            .context("outer")
            .with_hint("cast it")
            .with_expression("a + b");
        assert_eq!(
            error.notes(),
            [
                "Hint: cast it",
                "This error occurred in the following expression:\n\ta\n\
                 while evaluating this larger expression:\n\ta + b",
                "This error occurred with the following context stack:\n\t[1] 'select'",
            ]
        );
        let without_hints = error.notes_where(|a| !matches!(a, ErrorAttachment::Hint(_)));
        assert_eq!(without_hints, error.notes()[1..]);
    }

    #[test]
    fn error_stays_small() {
        assert!(size_of::<PolarsError>() <= 32);
    }
}
