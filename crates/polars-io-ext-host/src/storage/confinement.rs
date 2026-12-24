//! Delta's storage requests are limited to the table root.
use std::fs;
use std::io::ErrorKind;
use std::path::{Path as FsPath, PathBuf};
use std::sync::Arc;

use object_store::ObjectMeta;
use object_store::path::Path;
use polars_error::{PolarsError, PolarsErrorKind, PolarsResult, polars_err};
use polars_io::cloud::CloudLocation;
use polars_utils::pl_path::PlRefPath;

use crate::error::storage_refusal;
use crate::path::object_path;

fn canonical_local_path(url: &PlRefPath) -> PolarsResult<PathBuf> {
    let CloudLocation { prefix, .. } = CloudLocation::new(url.clone(), false)?;
    let prefix = prefix.as_str();
    #[cfg(windows)]
    let prefix = windows_drive_path(prefix);
    let path = FsPath::new(prefix);
    fs::canonicalize(path).map_err(|e| local_error(e, path))
}

fn checked_local_path(
    table: &PlRefPath,
    url: &PlRefPath,
    allow_root: bool,
) -> PolarsResult<(PathBuf, PathBuf)> {
    let root = canonical_local_path(table)?;
    let path = canonical_local_path(url)?;
    if !path.starts_with(&root) || (!allow_root && path == root) {
        return Err(storage_refusal(format!(
            "storage requested outside the Delta table root: {url}"
        )));
    }
    Ok((root, path))
}

pub(super) fn check_local_url(table: &PlRefPath, url: &PlRefPath) -> PolarsResult<()> {
    checked_local_path(table, url, true).map(drop)
}

pub(super) fn local_file_key(table: &PlRefPath, url: &PlRefPath) -> PolarsResult<Path> {
    let (_, path) = checked_local_path(table, url, false)?;
    let metadata = fs::metadata(&path).map_err(|e| local_error(e, &path))?;
    if !metadata.is_file() {
        return Err(storage_refusal(format!(
            "Delta storage can read only regular files: {url}"
        )));
    }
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
        if !after.prefix_matches(&logical_local_key(table)?)
            && !after.prefix_matches(&local_key(&canonical_local_path(table)?)?)
        {
            return Err(storage_refusal(format!(
                "storage list offset is outside the Delta table root: {after}"
            )));
        }
    }
    let (root, prefix) = match checked_local_path(table, url, true) {
        Err(e) if e.kind() == PolarsErrorKind::IO(ErrorKind::NotFound) => {
            return Ok(Vec::new());
        },
        result => result?,
    };
    let logical_prefix = logical_local_key(url)?;
    let mut metas = Vec::new();
    // Walk without following directory links. Resolve only links to regular files.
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
        let target_metadata = if entry.file_type().is_file() {
            None
        } else if entry.file_type().is_symlink() {
            let target = fs::canonicalize(path).map_err(|error| {
                storage_refusal(format!(
                    "cannot resolve Delta storage symlink {}: {error}",
                    path.display()
                ))
            })?;
            if !target.starts_with(&root) {
                return Err(storage_refusal(format!(
                    "storage requested outside the Delta table root: {}",
                    path.display()
                )));
            }
            let metadata = fs::symlink_metadata(&target).map_err(|e| local_error(e, path))?;
            if !metadata.is_file() {
                return Err(storage_refusal(format!(
                    "Delta storage can list only regular files through symlinks: {}",
                    path.display()
                )));
            }
            Some(metadata)
        } else {
            return Err(storage_refusal(format!(
                "cannot list a special file in Delta storage: {}",
                path.display()
            )));
        };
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
        let meta = match target_metadata {
            Some(meta) => meta,
            None => match entry.metadata() {
                Ok(meta) => meta,
                Err(e)
                    if e.io_error()
                        .is_some_and(|e| e.kind() == ErrorKind::NotFound) =>
                {
                    continue;
                },
                Err(e) => return Err(local_error(e.into(), path)),
            },
        };
        if !meta.is_file() {
            return Err(storage_refusal(format!(
                "cannot list a special file in Delta storage: {}",
                path.display()
            )));
        }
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
    let invalid_key = || {
        storage_refusal(
            "storage URL cannot be addressed without changing its object key".to_owned(),
        )
    };
    let path = polars_io::cloud::object_path_from_str(prefix).map_err(|_| invalid_key())?;
    if key.starts_with('/') || path.as_ref() != prefix {
        return Err(invalid_key());
    }
    Ok(path)
}

pub(super) fn check_cloud_path(
    table: &PlRefPath,
    url: &PlRefPath,
    allow_root: bool,
) -> PolarsResult<()> {
    let path = cloud_path(url)?;
    let root = cloud_path(table)?;
    if !path.prefix_matches(&root) || (!allow_root && path == root) {
        return Err(storage_refusal(
            "storage requested outside the Delta table root".to_owned(),
        ));
    }
    Ok(())
}

pub(super) fn check_cloud_key(table: &PlRefPath, path: &Path) -> PolarsResult<()> {
    if !path.prefix_matches(&cloud_path(table)?) {
        return Err(storage_refusal(
            "storage list offset is outside the Delta table root".to_owned(),
        ));
    }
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
