//! Delta's storage requests are limited to the table root.
use std::fs;
use std::io::ErrorKind;
use std::path::{Path as FsPath, PathBuf};
use std::sync::Arc;

use object_store::ObjectMeta;
use object_store::path::Path;
use polars_error::{PolarsError, PolarsResult, polars_bail, polars_ensure, polars_err};
use polars_io::cloud::CloudLocation;
use polars_utils::pl_path::{CloudScheme, PlRefPath};

use crate::path::{decode_path, object_path};

fn canonical_local_path(url: &PlRefPath) -> PolarsResult<PathBuf> {
    let CloudLocation { prefix, .. } = CloudLocation::new(url.clone(), false)?;
    let prefix = prefix.as_str();
    #[cfg(windows)]
    let prefix = windows_drive_path(prefix);
    let path = FsPath::new(prefix);
    fs::canonicalize(path).map_err(|e| local_error(e, path))
}

fn checked_local_path(table: &PlRefPath, url: &PlRefPath) -> PolarsResult<PathBuf> {
    let root = canonical_local_path(table)?;
    let path = canonical_local_path(url)?;
    polars_ensure!(
        path.starts_with(&root),
        ComputeError: "storage requested outside the Delta table root: {url}"
    );
    Ok(path)
}

pub(super) fn check_local_url(table: &PlRefPath, url: &PlRefPath) -> PolarsResult<()> {
    checked_local_path(table, url).map(drop)
}

pub(super) fn local_file_key(table: &PlRefPath, url: &PlRefPath) -> PolarsResult<Path> {
    let path = checked_local_path(table, url)?;
    let metadata = fs::metadata(&path).map_err(|e| local_error(e, &path))?;
    polars_ensure!(
        metadata.is_file(),
        ComputeError: "Delta storage can read only regular files: {url}"
    );
    local_key(&path)
}

#[cfg(any(windows, test))]
fn windows_drive_path(path: &str) -> &str {
    match path.as_bytes() {
        [b'/', drive, b':', b'/', ..] if drive.is_ascii_alphabetic() => &path[1..],
        _ => path,
    }
}

fn local_key(path: &FsPath) -> PolarsResult<Path> {
    Path::from_absolute_path(path).map_err(polars_error::to_compute_err)
}

fn local_error(error: std::io::Error, path: &FsPath) -> PolarsError {
    PolarsError::IO {
        msg: Some(format!("{error}: {}", path.display()).into()),
        error: Arc::new(error),
    }
}

fn logical_local_key(url: &PlRefPath) -> PolarsResult<Path> {
    let CloudLocation { prefix, .. } = CloudLocation::new(url.clone(), false)?;
    object_path(url, &prefix)
}

pub(super) fn local_list(
    table: &PlRefPath,
    url: &PlRefPath,
    after: Option<&Path>,
) -> PolarsResult<Vec<ObjectMeta>> {
    if let Some(after) = after {
        // Kernel can resolve a symlink in the table URI before computing the listing offset.
        polars_ensure!(
            after.prefix_matches(&logical_local_key(table)?)
                || after.prefix_matches(&local_key(&canonical_local_path(table)?)?),
            ComputeError: "storage list offset is outside the Delta table root: {after}"
        );
    }
    let prefix = match checked_local_path(table, url) {
        Err(PolarsError::IO { error, .. }) if error.kind() == ErrorKind::NotFound => {
            return Ok(Vec::new());
        },
        result => result?,
    };
    let logical_prefix = logical_local_key(url)?;
    let mut metas = Vec::new();
    // The shared local object store follows symlinks while enumerating. Refuse a listing with
    // symlinks rather than traversing outside the root or silently omitting a log entry.
    for entry in walkdir::WalkDir::new(&prefix).min_depth(1) {
        let entry = match entry {
            Ok(entry) => entry,
            Err(e)
                if e.io_error()
                    .is_some_and(|e| e.kind() == ErrorKind::NotFound) =>
            {
                continue;
            },
            Err(e) => {
                let path = e.path().unwrap_or(url.as_std_path()).to_owned();
                return Err(local_error(e.into(), &path));
            },
        };
        if entry.file_type().is_dir() {
            continue;
        }
        let path = entry.path();
        polars_ensure!(
            entry.file_type().is_file(),
            ComputeError: "cannot list a symlink or special file in Delta storage: {}", path.display()
        );
        // Keep the requested key spelling, including a symlink in the table root. Kernel
        // interprets list keys relative to the table URI it supplied.
        let suffix = path.strip_prefix(&prefix).unwrap();
        let suffix = suffix.to_str().ok_or_else(
            || polars_err!(ComputeError: "Delta storage path is not UTF-8: {}", path.display()),
        )?;
        #[cfg(windows)]
        let suffix = suffix.replace('\\', "/");
        #[cfg(windows)]
        let suffix = suffix.as_str();
        let location = if logical_prefix.is_root() {
            polars_io::cloud::object_path_from_str(suffix)?
        } else {
            polars_io::cloud::object_path_from_str(&format!("{logical_prefix}/{suffix}"))?
        };
        if after.is_some_and(|after| &location <= after)
            || location.filename().is_some_and(is_staging_file)
        {
            continue;
        }
        let meta = match entry.metadata() {
            Ok(meta) => meta,
            Err(e)
                if e.io_error()
                    .is_some_and(|e| e.kind() == ErrorKind::NotFound) =>
            {
                continue;
            },
            Err(e) => return Err(local_error(e.into(), path)),
        };
        polars_ensure!(
            meta.is_file(),
            ComputeError: "cannot list a symlink or special file in Delta storage: {}", path.display()
        );
        metas.push(ObjectMeta {
            location,
            size: meta.len(),
            last_modified: meta.modified().map_err(|e| local_error(e, path))?.into(),
            e_tag: None,
            version: None,
        });
    }
    Ok(metas)
}

// Match the local object store's staging-file filter. Its writers append "#<digits>" until
// the upload is committed by renaming the file.
fn is_staging_file(name: &str) -> bool {
    name.split_once('#')
        .is_some_and(|(_, suffix)| !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit()))
}

fn cloud_path(url: &PlRefPath) -> PolarsResult<Path> {
    let rest = &url.as_str()[url.authority_end_position()..];
    let key = rest.strip_prefix('/').unwrap_or(rest);
    let prefix = key.strip_suffix('/').unwrap_or(key);
    let path = polars_io::cloud::object_path_from_str(prefix)?;
    polars_ensure!(
        !key.starts_with('/') && path.as_ref() == prefix,
        ComputeError: "storage URL cannot be addressed without changing its object key: {url}"
    );
    Ok(path)
}

fn http_path(url: &PlRefPath) -> PolarsResult<Path> {
    let rest = &url.as_str()[url.authority_end_position()..];
    let bad_path = || polars_err!(ComputeError: "invalid Delta HTTP storage path: {url}");
    let decoded = decode_path(rest).map_err(|_| bad_path())?;
    // Keep the escaped form for the request, but validate the path also as seen by an HTTP
    // server. Encoded separators and dot segments must not change which directory is accessed.
    if rest.contains(['?', '#'])
        || decoded.contains(['\\', '%'])
        || rest.bytes().filter(|b| *b == b'/').count()
            != decoded.bytes().filter(|b| *b == b'/').count()
    {
        return Err(bad_path());
    }
    let key = decoded.strip_prefix('/').unwrap_or(&decoded);
    let prefix = key.strip_suffix('/').unwrap_or(key);
    let path = polars_io::cloud::object_path_from_str(prefix)?;
    if key.starts_with('/') || path.as_ref() != prefix {
        return Err(bad_path());
    }
    Ok(path)
}

fn is_http(table: &PlRefPath) -> bool {
    matches!(table.scheme(), Some(CloudScheme::Http | CloudScheme::Https))
}

pub(super) fn check_cloud_path(table: &PlRefPath, url: &PlRefPath) -> PolarsResult<()> {
    let path = if is_http(table) {
        http_path(url)?
    } else {
        cloud_path(url)?
    };
    let root = if is_http(table) {
        http_path(table)?
    } else {
        cloud_path(table)?
    };
    if !path.prefix_matches(&root) {
        polars_bail!(ComputeError: "storage requested outside the Delta table root: {url}");
    }
    Ok(())
}

pub(super) fn check_cloud_key(table: &PlRefPath, path: &Path) -> PolarsResult<()> {
    // HTTP storage does not support listing.
    polars_ensure!(
        path.prefix_matches(&cloud_path(table)?),
        ComputeError: "storage list offset is outside the Delta table root: {path}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_file_uri_drive_prefix_is_an_absolute_windows_path() {
        let url = PlRefPath::new("file:///C:/table");
        let location = CloudLocation::new(url, false).unwrap();
        assert_eq!(windows_drive_path(&location.prefix), "C:/table");
        assert_eq!(windows_drive_path("d:/table"), "d:/table");
        assert_eq!(windows_drive_path("/local/path"), "/local/path");
    }
}
