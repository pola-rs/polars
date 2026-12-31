//! Storage keys in the answer of a catalog on a table.
use std::collections::BTreeMap;

use polars_error::{PolarsResult, polars_bail, polars_ensure};
use polars_io::cloud::CloudType;
use polars_io::cloud::vended::{
    VendedCloud, VendedCredential, VendedKeys, VendedScope, azure_host_of, has_prefix, is_below,
    without_secrets,
};
use polars_utils::pl_path::CloudScheme;

use crate::rest::{Properties, StorageCredential, get, is_aws};

pub(crate) const KEY_PREFIXES: [&str; 9] = [
    "s3.access-key-id",
    "s3.secret-access-key",
    "client.access-key-id",
    "client.secret-access-key",
    "client.session-token",
    "s3.session-token",
    "adls.account-key",
    "adls.sas-token",
    "gcs.oauth2.token",
];

const SAS_TOKEN: &str = "adls.sas-token";
const GOOGLE_HOST: &str = "https://storage.googleapis.com";

/// The keys for the files of one table.
pub(crate) struct TableKeys {
    pub(crate) scope: VendedScope,
    pub(crate) credential: VendedCredential,
}

impl TableKeys {
    /// The keys for `location`: of the longest prefix in `vended`, else the first in `settings`.
    pub(crate) fn select(
        location: &str,
        vended: &[StorageCredential],
        settings: [&Properties; 3],
    ) -> PolarsResult<Option<Self>> {
        let scheme = CloudScheme::from_path(location);
        let is_unknown = scheme.is_none() && location.contains("://");
        let cloud = scheme.map_or(CloudType::File, CloudType::from_cloud_scheme);
        if cloud == CloudType::File && !is_unknown {
            return Ok(None);
        }
        let directory = directory(location);
        let sources = sources(location, vended, settings);
        let n_vended = sources.len() - settings.len();
        for (i, (prefix, properties)) in sources.iter().enumerate() {
            if let Some(credential) = credential(&cloud, location, properties)? {
                let prefix =
                    (!prefix.is_empty() && has_prefix(&directory, prefix)).then_some(*prefix);
                // The endpoint of the table wins over the defaults, also for keys of the defaults.
                let own = (i < n_vended).then_some(*properties);
                let mut settings = Vec::from_iter(own);
                settings.extend(sources.iter().map(|(_, properties)| *properties));
                polars_ensure!(
                    !has_other_store(&cloud, prefix, vended, &settings),
                    ComputeError: "the catalog keeps the files of the table in several stores, which Polars does not support"
                );
                return Self::new(&cloud, location, prefix, &settings, credential).map(Some);
            }
        }
        let location = without_secrets(location);
        polars_bail!(
            ComputeError: "the catalog gives no storage credentials that Polars can use for the location of the table, {location}."
        )
    }

    fn new(
        cloud: &CloudType,
        location: &str,
        prefix: Option<&str>,
        settings: &[&Properties],
        credential: VendedCredential,
    ) -> PolarsResult<Self> {
        let setting = |keys: &[&str]| {
            (settings.iter())
                .find_map(|properties| keys.iter().find_map(|key| value(properties, key)))
        };
        let cloud = match cloud {
            CloudType::Aws => {
                let endpoint = setting(&["s3.endpoint"]);
                // The region may come from an entry for other files.
                let region = (endpoint.as_deref().and_then(aws_region).map(str::to_string))
                    .or_else(|| setting(&["s3.region", "client.region"]));
                VendedCloud::S3 {
                    // Without an endpoint on AWS, the store looks up the region of the bucket.
                    endpoint: endpoint.filter(|endpoint| region.is_some() || !is_aws(endpoint)),
                    region,
                }
            },
            CloudType::Azure => VendedCloud::Azure {
                host: azure_host_of(location).unwrap_or_default().to_string(),
            },
            _ => {
                let host = setting(&["gcs.service.host"]);
                polars_ensure!(
                    (host.iter()).all(|host| host.trim_end_matches('/') == GOOGLE_HOST),
                    ComputeError: "the catalog keeps its tables in Google storage at another address, which Polars does not support"
                );
                VendedCloud::Google
            },
        };
        Ok(Self {
            scope: VendedScope {
                prefix: prefix.map(str::to_string),
                cloud,
            },
            credential,
        })
    }
}

/// Whether an entry for a part of `prefix` names another store than `settings`, where a path may
/// be another file.
fn has_other_store(
    cloud: &CloudType,
    prefix: Option<&str>,
    entries: &[StorageCredential],
    settings: &[&Properties],
) -> bool {
    let (key, is_cloud): (_, fn(&str) -> bool) = match cloud {
        // Not a load balancer on AWS, which may have any store behind it.
        CloudType::Aws => ("s3.endpoint", |url| is_aws(url) && url.contains("//s3")),
        CloudType::Gcp => ("gcs.service.host", |url| url == GOOGLE_HOST),
        // The host is in the location.
        _ => return false,
    };
    // `None` is the store of the cloud itself.
    let store = |endpoint: Option<String>| {
        let endpoint = endpoint?;
        let url = url::Url::parse(&endpoint).map_or(endpoint, String::from);
        let url = url.trim_end_matches('/');
        (!is_cloud(url)).then(|| url.to_string())
    };
    let own = store(
        settings
            .iter()
            .find_map(|properties| value(properties, key)),
    );
    (entries.iter())
        .filter(|entry| {
            let part = entry.prefix.as_deref().unwrap_or_default();
            prefix.is_none_or(|prefix| has_prefix(part, prefix))
        })
        .filter_map(|entry| value(entry.config.as_ref()?, key))
        .any(|endpoint| store(Some(endpoint)) != own)
}

/// The settings for `location`, with the prefix of their files. The first one with a value wins.
fn sources<'a>(
    location: &str,
    vended: &'a [StorageCredential],
    settings: [&'a Properties; 3],
) -> Vec<(&'a str, &'a Properties)> {
    let is_azure = CloudScheme::from_path(location)
        .is_some_and(|scheme| CloudType::from_cloud_scheme(scheme) == CloudType::Azure);
    // OneLake names `https://` for `abfss` files, and the account in the name of the key.
    let is_account = |prefix: &str| {
        let Some(prefix) = prefix.strip_prefix("https://") else {
            return false;
        };
        let (host, path) = prefix.split_once('/').unwrap_or((prefix, ""));
        let is_own = azure_host_of(location).map(account_of) == Some(account_of(host));
        prefix.is_empty() || is_own && is_below(&azure_path_of(location), path)
    };
    let directory = directory(location);
    let mut sources: Vec<(&str, &Properties)> = (vended.iter())
        .filter_map(|entry| {
            let prefix = entry.prefix.as_deref().unwrap_or_default();
            let is_match = prefix.is_empty()
                || has_prefix(&directory, prefix)
                || is_azure && is_account(prefix);
            is_match.then_some((prefix, entry.config.as_ref()?))
        })
        .collect();
    // Without the scheme, such as `s3a`.
    let length = |prefix: &str| prefix.split_once(':').map_or(0, |(_, path)| path.len());
    sources.sort_by_key(|(prefix, _)| std::cmp::Reverse(length(prefix)));

    // The settings are for all locations.
    sources.extend(settings.map(|properties| ("", properties)));
    sources
}

/// All settings for the files at `location`, without empty ones.
pub(crate) fn merge(
    location: &str,
    vended: &[StorageCredential],
    settings: [&Properties; 3],
) -> BTreeMap<String, String> {
    (sources(location, vended, settings).into_iter().rev())
        .flat_map(|(_, properties)| {
            (properties.keys()).filter_map(|key| Some((key.clone(), value(properties, key)?)))
        })
        .collect()
}

fn directory(location: &str) -> String {
    format!("{}/", location.trim_end_matches('/'))
}

/// The account in the host of a file on Azure.
fn account_of(host: &str) -> String {
    let end = host.find(['.', '/']).unwrap_or(host.len());
    host[..end].to_lowercase()
}

/// `<container>/<path>/` of `abfss://<container>@<host>/<path>`.
fn azure_path_of(url: &str) -> String {
    let rest = url.split_once("://").map_or("", |(_, rest)| rest);
    let (authority, path) = rest.split_once('/').unwrap_or((rest, ""));
    let container = authority.split('@').next().unwrap();
    format!("{container}/{}/", path.trim_end_matches('/'))
}

/// The region in the host of an endpoint on AWS, such as `s3.us-east-1.amazonaws.com`.
fn aws_region(endpoint: &str) -> Option<&str> {
    let host = endpoint.split("//").nth(1)?.split(['/', ':']).next()?;
    let is_region = |label: &&str| {
        (label.rsplit_once('-')).is_some_and(|(name, number)| {
            name.contains('-')
                && name.bytes().all(|b| b.is_ascii_lowercase() || b == b'-')
                && number.len() == 1
                && number.bytes().all(|b| b.is_ascii_digit())
        })
    };
    host.rsplit('.')
        .find(is_region)
        .filter(|_| is_aws(endpoint) || host.to_lowercase().ends_with(".amazonaws.eu"))
}

fn value(properties: &Properties, key: &str) -> Option<String> {
    get(properties, key).filter(|value| !value.is_empty())
}

/// The keys in `properties` for the storage of `location`, if they are complete.
fn credential(
    cloud: &CloudType,
    location: &str,
    properties: &Properties,
) -> PolarsResult<Option<VendedCredential>> {
    let value = |key: &str| value(properties, key);
    let (keys, expiry) = match cloud {
        CloudType::Aws => {
            let keys = ["s3", "client"].into_iter().find_map(|name| {
                let value = |key: &str| value(&format!("{name}.{key}"));
                let keys = value("access-key-id").zip(value("secret-access-key"))?;
                Some((keys, value("session-token")))
            });
            let Some(((key_id, secret_key), token)) = keys else {
                return Ok(None);
            };
            let keys = VendedKeys::S3 {
                key_id,
                secret_key,
                token,
            };
            (
                VendedCredential::new(keys)?,
                value("s3.session-token-expires-at-ms"),
            )
        },
        CloudType::Azure => {
            // The keys of an account are under its host, such as `<account>.dfs.core.windows.net`.
            let Some(own) = azure_host_of(location).map(account_of) else {
                return Ok(None);
            };
            let of_account = |name: &str| {
                let name = format!("{name}.");
                (properties.keys())
                    .find(|key| key.strip_prefix(&name).map(account_of).as_ref() == Some(&own))
                    .and_then(|key| value(key))
            };
            let Some(sas) = of_account(SAS_TOKEN).or_else(|| value(SAS_TOKEN)) else {
                return Ok(None);
            };
            let expiry = "adls.sas-token-expires-at-ms";
            (
                VendedCredential::new(VendedKeys::Azure { sas })?,
                of_account(expiry).or_else(|| value(expiry)),
            )
        },
        CloudType::Gcp => {
            let Some(token) = value("gcs.oauth2.token") else {
                return Ok(None);
            };
            (
                VendedCredential::new(VendedKeys::Google { token })?,
                value("gcs.oauth2.token-expires-at"),
            )
        },
        _ => return Ok(None),
    };
    // In milliseconds. OneLake names it without its cloud.
    let expiry = expiry.or_else(|| value("expiration-time"));
    let expires_at = expiry
        .and_then(|ms| ms.parse::<f64>().ok())
        .filter(|ms| *ms > 0.0)
        .map(|ms| (ms / 1000.0) as u64);
    Ok(Some(keys.with_expiry(expires_at)))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn azure_and_google() {
        let host = "onelake.dfs.fabric.microsoft.com";
        let vended: Vec<StorageCredential> = serde_json::from_value(json!([{
            "prefix": "https://",
            "config": {format!("adls.sas-token.{host}"): "sv=1&sig=x", "expiration-time": 5e3},
        }]))
        .unwrap();
        let empty = Properties::new();
        let select = |location: &str, vended: &[StorageCredential]| {
            TableKeys::select(location, vended, [&empty, &empty, &empty])
        };
        let keys = select(&format!("abfss://w@{host}/t"), &vended)
            .unwrap()
            .unwrap();
        let host = host.to_string();
        assert_eq!(keys.scope.cloud, VendedCloud::Azure { host });
        assert_eq!(keys.scope.prefix, None);
        assert_eq!(keys.credential.expires_at(), Some(5));
        // Another account, another cloud, and a file of this machine.
        assert!(select("abfss://w@other.dfs.core.windows.net/t", &vended).is_err());
        assert!(select("gs://b/t", &vended).is_err());
        for location in ["https://h/t", "oss://b/t"] {
            assert!(select(location, &vended).is_err());
        }
        let of_prefix = |prefix: &str| {
            let config = json!({"adls.sas-token": "sv=1&sig=x"});
            let vended = json!([{"prefix": prefix, "config": config}]);
            select(
                "abfss://w@a.dfs.core.windows.net/t2",
                &serde_json::from_value::<Vec<_>>(vended).unwrap(),
            )
        };
        assert!(of_prefix("https://a.blob.core.windows.net/w/").is_ok());
        assert!(of_prefix("https://a.blob.core.windows.net/w/t2").is_ok());
        assert!(of_prefix("https://a.blob.core.windows.net/w/t").is_err());
        assert!(of_prefix("https://b.dfs.core.windows.net/w/").is_err());
        assert!(of_prefix("https://a.dfs.core.windows.net/other/").is_err());
        assert!(select("file:///t", &vended).unwrap().is_none());

        let settings = serde_json::from_value(json!({"gcs.oauth2.token": "x"})).unwrap();
        let keys = TableKeys::select("gs://b/t", &[], [&empty, &settings, &empty]);
        assert_eq!(keys.unwrap().unwrap().credential.expires_at(), None);
        let host = serde_json::from_value(json!({"gcs.service.host": "https://h"})).unwrap();
        assert!(TableKeys::select("gs://b/t", &[], [&host, &settings, &empty]).is_err());
    }

    #[test]
    fn s3_sources() {
        let properties = |value| serde_json::from_value::<Properties>(value).unwrap();
        let overrides = properties(json!({"s3.session-token": "x"}));
        let table = properties(json!({
            "s3.access-key-id": "a",
            "s3.secret-access-key": "b",
            "client.region": "eu-west-1",
            "s3.endpoint": "https://s3.eu-west-1.amazonaws.com",
        }));
        let defaults = properties(json!({
            "s3.session-token-expires-at-ms": "5000",
            "s3.region": "us-east-1",
        }));
        let select =
            |table: &Properties| TableKeys::select("s3://b/t", &[], [&overrides, table, &defaults]);
        let keys = select(&table).unwrap().unwrap();
        assert_eq!(keys.credential.expires_at(), None);
        let s3 = VendedCloud::S3 {
            endpoint: Some("https://s3.eu-west-1.amazonaws.com".to_string()),
            region: Some("eu-west-1".to_string()),
        };
        assert_eq!(keys.scope.cloud, s3);
        for (endpoint, region) in [
            ("https://s3.amazonaws.com", None),
            (
                "https://b-1.vpce-1a.s3.us-gov-west-1.vpce.amazonaws.com",
                Some("us-gov-west-1"),
            ),
            ("https://s3.cn-north-1.amazonaws.com.cn", Some("cn-north-1")),
            (
                "https://s3.eusc-de-east-1.amazonaws.eu",
                Some("eusc-de-east-1"),
            ),
            ("https://s3.us-east-1.example.com", None),
        ] {
            assert_eq!(aws_region(endpoint), region);
        }
        // The endpoint of the table, with the keys of the defaults.
        let endpoint = |uri| properties(json!({"s3.endpoint": uri}));
        let mut defaults = table.clone();
        defaults.extend(endpoint("https://old"));
        let settings = [&Default::default(), &endpoint("https://new"), &defaults];
        let keys = TableKeys::select("s3://b/t", &[], settings);
        let VendedCloud::S3 { endpoint, .. } = keys.unwrap().unwrap().scope.cloud else {
            unreachable!()
        };
        assert_eq!(endpoint.as_deref(), Some("https://new"));

        let incomplete = properties(json!({"s3.access-key-id": "a"}));
        let other_name = properties(json!({
            "client.access-key-id": "a",
            "client.secret-access-key": "b",
        }));
        assert!(select(&other_name).unwrap().is_some());
        assert!(select(&incomplete).is_err());

        // The prefix may be the directory of the table.
        let config = Some(table);
        let vended = ["s3a://b/t/", "s3://b/t2"].map(|prefix| StorageCredential {
            prefix: Some(prefix.to_string()),
            config: config.clone(),
        });
        let keys = TableKeys::select("s3://b/t", &vended, [&incomplete; 3]);
        let prefix = keys.unwrap().unwrap().scope.prefix;
        assert_eq!(prefix.as_deref(), Some("s3a://b/t/"));
    }
}
