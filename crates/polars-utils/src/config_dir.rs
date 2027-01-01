//! Where the configuration files of the user are.
use std::path::PathBuf;

/// The home directory of the user, from `HOME` (`USERPROFILE` on Windows).
pub fn home_dir() -> Option<PathBuf> {
    let var = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    path_var(var)
}

/// The directory for the configuration of programs: `XDG_CONFIG_HOME` or `~/.config` on Linux,
/// `~/Library/Application Support` on macOS, `%LOCALAPPDATA%` on Windows.
pub fn config_dir() -> Option<PathBuf> {
    if cfg!(target_os = "macos") {
        Some(home_dir()?.join("Library/Application Support"))
    } else if cfg!(windows) {
        path_var("LOCALAPPDATA")
    } else {
        path_var("XDG_CONFIG_HOME").or_else(|| Some(home_dir()?.join(".config")))
    }
}

fn path_var(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
}
