//! SIGINT, SIGTERM and SIGHUP stop the run and end the process by the signal; a third, at once.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};

#[cfg(unix)]
const STOP_SIGNALS: [i32; 3] = [libc::SIGINT, libc::SIGTERM, libc::SIGHUP];
#[cfg(not(unix))]
const STOP_SIGNALS: [i32; 1] = [signal_hook::consts::SIGINT];

/// Not 2: `timeout` and a closed terminal can deliver one stop twice.
const FORCED_AT: u32 = 3;

static RECEIVED: AtomicI32 = AtomicI32::new(0);
static COUNT: AtomicU32 = AtomicU32::new(0);
static RUNNING: AtomicBool = AtomicBool::new(false);

/// A signal ignored at start, as under `nohup`, stays ignored.
pub fn install() {
    // signal-hook drops a signal that arrives while it installs its handler.
    #[cfg(unix)]
    let unblock = block(&STOP_SIGNALS);
    let ignored = STOP_SIGNALS.map(is_ignored);
    for (signal, ignored) in STOP_SIGNALS.into_iter().zip(ignored) {
        if ignored {
            continue;
        }
        // SAFETY: the action is async-signal-safe.
        let registered =
            unsafe { signal_hook::low_level::register(signal, move || on_stop(signal)) };
        if let Err(error) = registered {
            eprintln!("warning: cannot handle signal {signal}: {error}");
        }
    }
    // After ours, so that a SIGINT is recorded before the statement sees it.
    polars::error::abort::register_polars_abort_mechanism();
    #[cfg(unix)]
    if ignored[0] {
        // SAFETY: undoes the Polars mechanism, which handles SIGINT regardless.
        unsafe { libc::signal(libc::SIGINT, libc::SIG_IGN) };
    }
    #[cfg(unix)]
    // SAFETY: restores the mask.
    unsafe {
        libc::pthread_sigmask(libc::SIG_SETMASK, &unblock, std::ptr::null_mut());
    }
}

/// Before this, a stop signal ends the process at once.
pub fn start_run() {
    RUNNING.store(true, Ordering::SeqCst);
}

pub fn end_run() -> Option<i32> {
    // Before the check, so that a later signal ends the process at once.
    RUNNING.store(false, Ordering::SeqCst);
    received()
}

pub fn received() -> Option<i32> {
    match RECEIVED.load(Ordering::SeqCst) {
        0 => None,
        signal => Some(signal),
    }
}

fn on_stop(signal: i32) {
    // Before the abort, so that the run sees which signal stopped it.
    let _ = RECEIVED.compare_exchange(0, signal, Ordering::SeqCst, Ordering::SeqCst);
    let count = COUNT.fetch_add(1, Ordering::SeqCst) + 1;
    if !RUNNING.load(Ordering::SeqCst) || count >= FORCED_AT {
        end_by_signal(RECEIVED.load(Ordering::SeqCst));
    }
    polars::error::abort::polars_abort_interrupt();
}

/// Exits with 128 + `signal` where the signal is ignored, as for PID 1. Async-signal-safe.
pub fn end_by_signal(signal: i32) -> ! {
    #[cfg(unix)]
    // SAFETY: async-signal-safe calls.
    unsafe {
        libc::signal(signal, libc::SIG_DFL);
        // A handler runs with its own signal blocked.
        let mut set = std::mem::zeroed::<libc::sigset_t>();
        libc::sigemptyset(&mut set);
        libc::sigaddset(&mut set, signal);
        libc::pthread_sigmask(libc::SIG_UNBLOCK, &set, std::ptr::null_mut());
        libc::raise(signal);
    }
    signal_hook::low_level::exit(128 + signal)
}

/// Returns the previous mask.
#[cfg(unix)]
fn block(signals: &[i32]) -> libc::sigset_t {
    // SAFETY: changes only this thread's mask.
    unsafe {
        let mut set = std::mem::zeroed::<libc::sigset_t>();
        let mut old = std::mem::zeroed::<libc::sigset_t>();
        libc::sigemptyset(&mut set);
        for &signal in signals {
            libc::sigaddset(&mut set, signal);
        }
        libc::pthread_sigmask(libc::SIG_BLOCK, &set, &mut old);
        old
    }
}

#[cfg(unix)]
fn is_ignored(signal: i32) -> bool {
    // SAFETY: reads only.
    unsafe {
        let mut action = std::mem::zeroed::<libc::sigaction>();
        libc::sigaction(signal, std::ptr::null(), &mut action) == 0
            && action.sa_sigaction == libc::SIG_IGN
    }
}

#[cfg(not(unix))]
fn is_ignored(_signal: i32) -> bool {
    false
}
