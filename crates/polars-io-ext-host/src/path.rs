use std::sync::Arc;

use polars_error::{PolarsError, PolarsResult, polars_err};
use polars_io::cloud::object_path_from_str;
use polars_utils::pl_path::{CloudScheme, PlRefPath};

pub fn object_path(url: &PlRefPath, prefix: &str) -> PolarsResult<object_store::path::Path> {
    // Object store paths have no `.`, `..` or empty segments, which local paths can have.
    // Object keys are kept as they are: `a//b` is another key than `a/b`.
    if is_local(url) {
        object_path_from_str(&resolve_local_path(prefix)?)
    } else {
        object_path_from_str(prefix)
    }
}

/// `path` with its `..` segments applied as the filesystem applies them. On Unix, `link/..` is
/// the parent of the symlink's target rather than the directory holding `link`, so a path with
/// `..` is resolved by the filesystem. A path that does not resolve (e.g. a missing file) is an
/// error: its lexical normalization can name another, existing file.
fn resolve_local_path(path: &str) -> PolarsResult<String> {
    #[cfg(unix)]
    if path.split('/').any(|s| s == "..") {
        let resolved = std::fs::canonicalize(path).map_err(|e| PolarsError::IO {
            msg: Some(format!("{e}: {path}").into()),
            error: Arc::new(e),
        })?;
        return resolved
            .into_os_string()
            .into_string()
            .map_err(|p| polars_err!(ComputeError: "resolved path is not UTF-8: {}", p.display()));
    }

    Ok(normalize_local_path(path))
}

/// `path` without `.` and empty segments, and with `..` segments applied lexically, as Windows
/// applies them.
fn normalize_local_path(path: &str) -> String {
    let mut segments: Vec<&str> = Vec::new();

    for segment in path.split('/') {
        match segment {
            "" | "." => {},
            ".." => {
                segments.pop();
            },
            segment => segments.push(segment),
        }
    }

    let mut out = segments.join("/");

    if path.starts_with('/') {
        out.insert(0, '/');
    }

    out
}

pub(crate) fn is_local(url: &PlRefPath) -> bool {
    matches!(
        url.scheme(),
        None | Some(CloudScheme::File | CloudScheme::FileNoHostname)
    )
}

#[cfg(feature = "delta")]
pub(crate) fn decode_path(path: &str) -> Result<String, std::string::FromUtf8Error> {
    let bytes = path.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = |b: u8| (b as char).to_digit(16);
        match (
            bytes[i],
            bytes.get(i + 1).and_then(|&b| hex(b)),
            bytes.get(i + 2).and_then(|&b| hex(b)),
        ) {
            (b'%', Some(h), Some(l)) => {
                out.push((h * 16 + l) as u8);
                i += 3;
            },
            (b, ..) => {
                out.push(b);
                i += 1;
            },
        }
    }
    String::from_utf8(out)
}
