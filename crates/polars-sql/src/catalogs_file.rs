//! Named catalogs in `catalogs.toml`, for the option `CATALOG '<entry>'` of `ATTACH`.
//!
//! ```toml
//! [prod]
//! uri = "https://catalog.example.com/iceberg"
//! token = { env = "PROD_TOKEN" }
//! ```
//!
//! Errors name the file, the entry and the key, never a secret.
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};

use polars_catalog::variables::{CATALOGS_FILE, REST_URI};
use polars_core::prelude::*;
use polars_utils::config_dir::{config_dir, home_dir};
use toml::Spanned;
use toml::de::{DeTable, DeValue};

use crate::attach::{AccessOptions, Secret};

/// The keys of an entry.
const KEYS: [&str; 13] = [
    "type",
    "uri",
    "warehouse",
    "token",
    "authorization_type",
    "sigv4_service",
    "sigv4_region",
    "client_id",
    "client_secret",
    "oauth2_server_uri",
    "oauth2_scope",
    "access_delegation_mode",
    "allow_http",
];

const DOT_HINT: &str = "The name of an entry with a dot is written in quotes, as [\"a.b\"].";

const STORAGE_HINT: &str = "The storage keys are those of the catalog, or with \
    access_delegation_mode = \"none\" those of the environment.";

/// At most this many entry names in an error.
const MAX_NAMES: usize = 20;

/// A larger file is refused.
const MAX_BYTES: u64 = 1 << 20;

/// An entry of catalogs.toml.
pub(crate) struct Entry {
    pub(crate) uri: String,
    pub(crate) warehouse: Option<String>,
    pub(crate) options: AccessOptions,
    pub(crate) allow_http: Option<bool>,
}

/// The entry `name` of the file. Reads the file again at each call.
pub(crate) fn entry(name: &str) -> PolarsResult<Entry> {
    let is_default = name == "default";
    let neither = |place: &str| {
        polars_err!(
            SQLInterface: "CATALOG 'default' needs the address of the catalog in {REST_URI}, or an entry [default] in {place}"
        )
    };
    let path = match path() {
        Err(_) if is_default && std::env::var_os(CATALOGS_FILE).is_none() => {
            return Err(neither(
                "catalogs.toml, of an unknown configuration directory",
            ));
        },
        path => path?,
    };
    let Some(path) = path else {
        let off = format!("catalogs.toml, which the empty {CATALOGS_FILE} turns off");
        return Err(match is_default {
            true => neither(&off),
            false => polars_err!(SQLInterface: "a CATALOG of ATTACH needs {off}"),
        });
    };
    let shown = path.display();
    let Some(text) = read(&path)? else {
        return Err(match is_default {
            true => neither(&shown.to_string()),
            false => polars_err!(
                SQLInterface: "a CATALOG of ATTACH needs catalogs.toml, which is not at {shown}; set {CATALOGS_FILE} for another place"
            ),
        });
    };
    let table = DeTable::parse(&text).map_err(|e| {
        let at = e.span().map_or(String::new(), |span| at(&text, span.start));
        // The message of the parser quotes nothing of the file.
        polars_err!(SQLInterface: "{shown} is not valid TOML{at}: {}", e.message())
    })?;
    let table = table.get_ref();
    if let Some((key, _)) = table.iter().find(|(_, value)| match value.get_ref() {
        // `token = { env = "X" }` above the first entry.
        DeValue::Table(table) => table.len() == 1 && table.contains_key("env"),
        _ => true,
    }) {
        polars_bail!(
            SQLInterface: "{shown} has a key outside an entry, or an array of tables{}; an entry is a table [<name>]",
            at(&text, key.span().start)
        );
    }
    let Some(entry) = table.get(name) else {
        if is_default {
            return Err(neither(&shown.to_string()));
        }
        let mut names: Vec<&str> = table.keys().map(|k| k.get_ref().as_ref()).collect();
        names.retain(|name| looks_like_name(name));
        let listed = match names.len() {
            0 if table.is_empty() => "it has no entries".to_string(),
            0 => "its entries have other names".to_string(),
            n if n > MAX_NAMES => format!("its entries include {}", names[..MAX_NAMES].join(", ")),
            _ => format!("its entries are {}", names.join(", ")),
        };
        let error =
            polars_err!(SQLInterface: "{shown} has no entry of the name in CATALOG; {listed}");
        return Err(match name.contains('.') {
            true => error.with_hint(DOT_HINT),
            false => error,
        });
    };
    let DeValue::Table(entry) = entry.get_ref() else {
        unreachable!("checked above")
    };
    let entry_name = match looks_like_name(name) {
        true => name,
        false => "<name>",
    };
    let what = format!("the entry [{entry_name}] of {shown}");
    parse_entry(entry, &text, what)
}

/// The path of the file, or `None` if turned off.
fn path() -> PolarsResult<Option<PathBuf>> {
    let Some(value) = std::env::var_os(CATALOGS_FILE) else {
        // A relative path would depend on the working directory.
        let Some(dir) = config_dir().filter(|dir| dir.is_absolute()) else {
            polars_bail!(
                SQLInterface: "the configuration directory of this user is not known, so neither is catalogs.toml; set {CATALOGS_FILE} to its path"
            );
        };
        return Ok(Some(dir.join("polars").join("catalogs.toml")));
    };
    if value.is_empty() {
        return Ok(None);
    }
    let path = PathBuf::from(value);
    let path = match path.strip_prefix("~") {
        Ok(rest) => match home_dir() {
            Some(home) => home.join(rest),
            None => polars_bail!(
                SQLInterface: "{CATALOGS_FILE} starts with ~, but the home directory is not known"
            ),
        },
        Err(_) => path,
    };
    polars_ensure!(
        path.is_absolute(),
        SQLInterface: "{CATALOGS_FILE} must be an absolute path, or start with ~"
    );
    Ok(Some(path))
}

/// The text of the file, or `None` if it is not there.
fn read(path: &Path) -> PolarsResult<Option<String>> {
    let shown = path.display();
    let not_read = |e: std::io::Error| polars_err!(SQLInterface: "{shown} cannot be read: {e}");
    // Before the open, which waits for a writer of a pipe.
    match std::fs::metadata(path) {
        Ok(metadata) => polars_ensure!(metadata.is_file(), SQLInterface: "{shown} is not a file"),
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(not_read(e)),
    }
    let file = File::open(path).map_err(not_read)?;
    let metadata = file.metadata().map_err(not_read)?;
    polars_ensure!(
        metadata.is_file() && metadata.len() <= MAX_BYTES,
        SQLInterface: "{shown} is not a file of at most 1 MiB"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if metadata.permissions().mode() & 0o002 != 0 {
            let error = polars_err!(
                SQLInterface: "every user of this machine can change {shown}, and so send its logins elsewhere"
            );
            return Err(error.with_hint(format!(
                "Make it private with `chmod 600`. On a drive without file modes, move it and set {CATALOGS_FILE}."
            )));
        }
    }
    let mut bytes = Vec::new();
    (file.take(MAX_BYTES).read_to_end(&mut bytes)).map_err(not_read)?;
    String::from_utf8(bytes)
        .map(Some)
        .map_err(|_| polars_err!(SQLInterface: "{shown} is not valid UTF-8"))
}

fn parse_entry(entry: &DeTable, text: &str, what: String) -> PolarsResult<Entry> {
    let mut uri = None;
    let mut warehouse = None;
    let mut allow_http = None;
    let mut options = AccessOptions::default();
    for (key, value) in entry.iter() {
        let key_name = key.get_ref().as_ref();
        let value = value.get_ref();
        let string = |slot: &mut Option<String>| match value {
            DeValue::String(text) if !text.is_empty() => {
                *slot = Some(text.to_string());
                Ok(())
            },
            _ => polars_bail!(
                SQLInterface: "{key_name} in {what} takes a string in quotes, which is not empty"
            ),
        };
        match key_name {
            "type" => match value {
                DeValue::String(kind) if kind.eq_ignore_ascii_case("iceberg") => {},
                _ => polars_bail!(SQLInterface: "type in {what} takes only 'iceberg'"),
            },
            "uri" => string(&mut uri)?,
            "warehouse" => string(&mut warehouse)?,
            "authorization_type" => string(&mut options.authorization_type)?,
            "sigv4_service" => string(&mut options.service)?,
            "sigv4_region" => string(&mut options.region)?,
            "oauth2_server_uri" => string(&mut options.server_uri)?,
            "oauth2_scope" => string(&mut options.scope)?,
            "access_delegation_mode" => string(&mut options.delegation)?,
            "token" => options.token = Some(secret(key_name, value, &what)?),
            "client_id" => options.client_id = Some(secret(key_name, value, &what)?),
            "client_secret" => options.client_secret = Some(secret(key_name, value, &what)?),
            "allow_http" => match value {
                DeValue::Boolean(allow) => allow_http = Some(*allow),
                _ => polars_bail!(SQLInterface: "allow_http in {what} takes true or false"),
            },
            _ => return Err(refused_key(key, value, text, &what)),
        }
    }
    let Some(uri) = uri else {
        polars_bail!(SQLInterface: "{what} has no uri, the address of the catalog");
    };
    options.entry = Some(what);
    Ok(Entry {
        uri,
        warehouse,
        options,
        allow_http,
    })
}

/// A string, or `{ env = "<variable>" }`.
fn secret(key: &str, value: &DeValue, what: &str) -> PolarsResult<Secret> {
    let env = match value {
        DeValue::String(text) => return Ok(Secret::Text(text.to_string())),
        DeValue::Table(table) if table.len() == 1 => table.get("env").map(Spanned::get_ref),
        _ => None,
    };
    match env {
        Some(DeValue::String(name)) if !name.is_empty() => Ok(Secret::Env(name.to_string())),
        _ => polars_bail!(
            SQLInterface: "{key} in {what} takes a string, or {{ env = \"<variable>\" }}"
        ),
    }
}

/// The error for a key that is not one of [`KEYS`].
fn refused_key(
    key: &Spanned<std::borrow::Cow<str>>,
    value: &DeValue,
    text: &str,
    what: &str,
) -> PolarsError {
    let at = at(text, key.span().start);
    let key = key.get_ref().as_ref();
    // A dotted key, quoted or not, as the spellings of Iceberg have.
    let mut dotted = key.to_string();
    let mut value = value;
    while let DeValue::Table(table) = value
        && let Some((sub, sub_value)) = table.iter().next()
    {
        dotted = format!("{dotted}.{}", sub.get_ref());
        value = sub_value.get_ref();
    }
    let spelling = |name: &str| match name {
        "scope" => Some("oauth2_scope"),
        "credential" => Some("client_id and client_secret"),
        "rest.sigv4-enabled" => Some("authorization_type = \"sigv4\""),
        "rest.signing-region" => Some("sigv4_region"),
        "rest.signing-name" => Some("sigv4_service"),
        _ => None,
    };
    let polars_key = (spelling(key).or_else(|| spelling(&dotted)))
        .map(str::to_string)
        .or_else(|| {
            let underscored = key.replace('-', "_");
            KEYS.contains(&underscored.as_str()).then_some(underscored)
        });
    if let Some(polars_key) = polars_key {
        return polars_err!(SQLInterface: "{what} uses another spelling{at}; write {polars_key}");
    }
    let shown = match looks_like_name(&dotted) {
        true => format!("the key {dotted}"),
        false => "a key".to_string(),
    };
    let is_storage = ["aws_", "s3.", "s3_", "adls.", "gcs.", "azure_"]
        .iter()
        .any(|prefix| dotted.starts_with(prefix));
    if is_storage {
        return polars_err!(
            SQLInterface: "{what} has {shown}{at}, but an entry has no storage login"
        )
        .with_hint(STORAGE_HINT);
    }
    if key != dotted || matches!(value, DeValue::Table(_)) {
        let shown = if looks_like_name(key) { key } else { "a key" };
        return polars_err!(
            SQLInterface: "{what} has the table {shown}{at}, which is no key of an entry"
        )
        .with_hint(DOT_HINT);
    }
    polars_err!(
        SQLInterface: "{what} has {shown}{at}, which is not known; the keys are {}",
        KEYS.join(", ")
    )
}

/// Where `offset` is in `text`, as " (line 3, column 7)".
fn at(text: &str, offset: usize) -> String {
    let before = text.get(..offset).unwrap_or(text);
    let line = before.matches('\n').count() + 1;
    let column = before.rsplit('\n').next().unwrap_or("").chars().count() + 1;
    format!(" (line {line}, column {column})")
}

/// Whether `text` can be shown: a name, not a misplaced secret.
fn looks_like_name(text: &str) -> bool {
    !text.is_empty()
        && text.len() <= 64
        && (text.bytes()).all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}
