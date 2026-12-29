use std::io::{self, BufWriter, IsTerminal, Read};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use clap::error::{ContextKind, ContextValue, ErrorKind};
use clap::{CommandFactory, FromArgMatches};
use polars::polars_utils::version::{
    set_polars_lib_build_commit, set_polars_lib_name, set_polars_lib_version,
};
use polars_cli::{Args, Input, Printer, STACK_SIZE, Script, exit_code, run, set_table_display};

// The allocator of the Python runtime, so that both perform alike.
#[global_allocator]
static ALLOC: polars_ooc::Allocator = polars_ooc::Allocator;

// The Python package's jemalloc settings (py-polars/src/polars/__init__.py). jemalloc reads this C
// string (`const char *malloc_conf`) when it starts, before `main`; `_RJEM_MALLOC_CONF` overrides
// any of its options.
#[cfg(all(target_family = "unix", not(target_os = "emscripten")))]
#[unsafe(export_name = "_rjem_malloc_conf")]
static mut MALLOC_CONF: *const std::ffi::c_char =
    if cfg!(all(target_os = "macos", target_arch = "x86_64")) {
        // MADV_FREE can discard live pages under Rosetta, a zero muzzy decay avoids it.
        // See https://github.com/pola-rs/polars/issues/31797.
        c"dirty_decay_ms:500,muzzy_decay_ms:0".as_ptr()
    } else {
        c"dirty_decay_ms:500,muzzy_decay_ms:1000".as_ptr()
    };

// `POLARS_THP=1` adds transparent huge pages, which jemalloc supports only on Linux. An
// `.init_array` entry with a priority runs before jemalloc's own, which has none.
#[cfg(target_os = "linux")]
#[used]
#[unsafe(link_section = ".init_array.00100")]
static WITH_THP: extern "C" fn() = with_thp;

#[cfg(target_os = "linux")]
extern "C" fn with_thp() {
    // SAFETY: only jemalloc reads MALLOC_CONF, and it does so later in start-up.
    unsafe {
        let thp = libc::getenv(c"POLARS_THP".as_ptr());
        if !thp.is_null() && std::ffi::CStr::from_ptr(thp) == c"1" {
            MALLOC_CONF =
                c"dirty_decay_ms:500,muzzy_decay_ms:1000,thp:always,metadata_thp:always".as_ptr();
        }
    }
}

fn main() -> ExitCode {
    // For SQL `version()` and file metadata.
    set_polars_lib_name("Polars (cli)");
    set_polars_lib_version(env!("CARGO_PKG_VERSION"));
    if let Some(commit) = option_env!("POLARS_BUILD_COMMIT") {
        set_polars_lib_build_commit(commit);
    }
    // Debug frames are large, as in the Python package.
    #[cfg(debug_assertions)]
    {
        recursive::set_minimum_stack_size(1024 * 1024);
        recursive::set_stack_allocation_size(1024 * 1024 * 16);
    }
    let command = std::thread::Builder::new()
        .name("polars-cli".to_string())
        .stack_size(STACK_SIZE)
        .spawn(run_command);
    let code = match command.map(|command| command.join()) {
        Ok(Ok(code)) => code,
        // The panic hook has reported it.
        Ok(Err(_)) => exit_code::INTERNAL_ERROR,
        Err(error) => {
            eprintln!("error: cannot start a thread: {error}");
            exit_code::FAILURE
        },
    };
    if code == exit_code::OUTPUT_CLOSED {
        end_by_sigpipe();
    }
    ExitCode::from(code)
}

/// Dies of SIGPIPE, as `cat` does. Returns off Unix or when the signal is blocked.
fn end_by_sigpipe() {
    // SAFETY: the run is over; this restores the default action that Rust replaced.
    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
        libc::raise(libc::SIGPIPE);
    }
}

fn run_command() -> u8 {
    let parsed = Args::command()
        .version(version())
        .try_get_matches()
        .and_then(|matches| Args::from_arg_matches(&matches));
    let args = match parsed {
        Ok(args) => args,
        // Help and version requests arrive here too, with exit code 0.
        Err(error) => return report(error),
    };
    let format = args.format();
    // SAFETY: `main` only waits for this thread, and Polars starts its threads later.
    unsafe { set_table_display(format) };
    let read_only = args.read_only_origin();
    let verbose = args.verbose();
    let on_terminal = io::stdout().is_terminal();
    // Checked before the script is read, which can wait for standard input.
    if format.is_one_file() && on_terminal {
        return report(usage_error(
            ErrorKind::InvalidValue,
            format!("format '{format}' is binary; send the output to a file or a pipe"),
        ));
    }
    let input = args.input();
    let source = input.name();
    let script = match read_script(input) {
        Ok(script) => script,
        Err(error) => return report(error),
    };
    // A script that cannot be split is reported as such when it runs.
    if format.is_one_file() && script.can_be_split() && !script.ends_in_its_only_result() {
        return report(usage_error(
            ErrorKind::InvalidValue,
            format!(
                "format '{format}' writes one file, so the last statement must be the only one \
                 that returns rows"
            ),
        ));
    }

    let interrupted = handle_interrupts();
    // Not locked: Polars and the panic hook write to these streams from other threads.
    let stdout = BufWriter::new(io::stdout());
    let mut printer = Printer::new(stdout, io::stderr(), format)
        .on_terminal(on_terminal)
        .source(source)
        .verbose(verbose);
    let code = run(&script, read_only, &mut printer);
    // An interrupt that arrived while the last result was printed stopped nothing.
    if code == exit_code::OK && interrupted.load(Ordering::SeqCst) {
        exit_code::INTERRUPTED
    } else {
        code
    }
}

fn read_script(input: Input) -> Result<Script, clap::Error> {
    match input {
        Input::Command(sql) => Ok(Script::new(sql)),
        Input::File(path) => match std::fs::read_to_string(&path) {
            Ok(text) => Ok(Script::new(text)),
            Err(error) => Err(usage_error(
                ErrorKind::Io,
                format!("cannot read '{}': {error}", shown(&path.to_string_lossy())),
            )),
        },
        Input::Stdin => {
            let no_sql = || {
                usage_error(
                    ErrorKind::MissingRequiredArgument,
                    "no SQL was given: pass it with -c, -f or on standard input \
                    (polars has no interactive shell)",
                )
            };
            let mut stdin = io::stdin();
            if stdin.is_terminal() {
                return Err(no_sql());
            }
            let mut text = String::new();
            stdin.read_to_string(&mut text).map_err(|error| {
                usage_error(
                    ErrorKind::Io,
                    format!("cannot read standard input: {error}"),
                )
            })?;
            let script = Script::new(text);
            // Running `polars` with nothing on standard input is a mistake, not an empty script.
            if script.is_empty() {
                return Err(no_sql());
            }
            Ok(script)
        },
    }
}

/// The version `--version` prints: the CLI's, with the commit it was built from when known.
fn version() -> &'static str {
    match option_env!("POLARS_BUILD_COMMIT") {
        Some(commit) => {
            let commit = commit.get(..10).unwrap_or(commit);
            Box::leak(format!("{} ({commit})", env!("CARGO_PKG_VERSION")).into_boxed_str())
        },
        None => env!("CARGO_PKG_VERSION"),
    }
}

/// A usage error found after the arguments were parsed, reported as clap reports its own.
fn usage_error(kind: ErrorKind, message: impl std::fmt::Display) -> clap::Error {
    Args::command().error(kind, message)
}

/// `arg`, unless it is SQL that may hold a secret.
fn shown(arg: &str) -> &str {
    match polars::sql::may_hold_secret(arg) {
        true => "<SQL>",
        false => arg,
    }
}

fn report(mut error: clap::Error) -> u8 {
    for kind in [ContextKind::InvalidArg, ContextKind::InvalidValue] {
        if let Some(ContextValue::String(arg)) = error.get(kind) {
            let arg = ContextValue::String(shown(arg).to_string());
            error.insert(kind, arg);
        }
    }
    // The old `polars-cli` (up to 0.9.0) took the query as its argument.
    if error.kind() == ErrorKind::UnknownArgument {
        if let Some(ContextValue::String(arg)) = error.get(ContextKind::InvalidArg) {
            if !arg.starts_with('-') {
                let tip = "give SQL with -c, or a script file with -f".into();
                error.insert(ContextKind::Suggested, ContextValue::StyledStrs(vec![tip]));
            }
        }
    }
    // The exit code stands also when the message cannot be written.
    let _ = error.print();
    error.exit_code() as u8
}

/// The first interrupt asks the running statement to stop. A second one ends the process, in
/// case the statement does not react. Returns the flag that an interrupt sets.
fn handle_interrupts() -> Arc<AtomicBool> {
    use signal_hook::consts::SIGINT;

    let interrupted = Arc::new(AtomicBool::new(false));
    // The actions of a signal run in the order they were registered: the check comes first, so
    // that it sees the flag of an earlier interrupt only.
    let registered = signal_hook::flag::register_conditional_shutdown(
        SIGINT,
        i32::from(exit_code::INTERRUPTED),
        Arc::clone(&interrupted),
    )
    .and_then(|_| signal_hook::flag::register(SIGINT, Arc::clone(&interrupted)));
    // Without these two, an interrupt still stops the statement through the Polars mechanism.
    drop(registered);

    polars::error::abort::register_polars_abort_mechanism();
    interrupted
}
