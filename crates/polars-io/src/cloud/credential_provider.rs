use std::collections::BTreeMap;
use std::fmt::Debug;
use std::future::Future;
use std::hash::Hash;
use std::pin::Pin;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
#[cfg(feature = "aws")]
pub use object_store::aws::AwsCredential;
#[cfg(feature = "azure")]
pub use object_store::azure::AzureCredential;
#[cfg(feature = "gcp")]
pub use object_store::gcp::GcpCredential;
use polars_core::config;
use polars_error::{PolarsResult, polars_bail, to_compute_err};
use polars_utils::pl_str::PlSmallStr;
#[cfg(feature = "python")]
use polars_utils::python_function::PythonObject;
#[cfg(feature = "python")]
use python_impl::PythonCredentialProvider;

#[derive(Clone, Debug, PartialEq, Hash, Eq)]
pub enum PlCredentialProvider {
    /// Prefer using [`PlCredentialProvider::from_func`] instead of constructing this directly
    Function(CredentialProviderFunction),
    #[cfg(feature = "python")]
    Python(PythonCredentialProvider),
    /// Configuration for `credential_provider="auto"`. This is plain data, the provider is built
    /// from it by name on the side that executes the query.
    AutoInit(AutoInitConfig),
}

/// Inputs of an auto-initialized credential provider, extracted from `storage_options` and the
/// path on the client side.
///
/// Note: The JSON form of this is also the interface to the Python-side
/// `_build_auto_init_credential_provider()`.
#[derive(Clone, Debug, PartialEq, Hash, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub enum AutoInitConfig {
    Aws {
        profile_name: Option<PlSmallStr>,
        region_name: Option<PlSmallStr>,
        auto_init_unhandled_key: Option<PlSmallStr>,
        storage_options: BTreeMap<PlSmallStr, Option<PlSmallStr>>,
    },
    Azure {
        tenant_id: Option<PlSmallStr>,
        storage_account: Option<PlSmallStr>,
    },
    Gcp {},
    GcpToken {
        token: PlSmallStr,
    },
}

impl PlCredentialProvider {
    /// Accepts a function that returns (credential, expiry time as seconds since UNIX_EPOCH)
    ///
    /// This functionality is unstable.
    pub fn from_func(
        // Internal notes
        // * This function is exposed as the Rust API for `PlCredentialProvider`
        func: impl Fn() -> Pin<
            Box<dyn Future<Output = PolarsResult<(ObjectStoreCredential, u64)>> + Send + Sync>,
        > + Send
        + Sync
        + 'static,
    ) -> Self {
        Self::Function(CredentialProviderFunction(Arc::new(func)))
    }

    /// Intended to be called with an internal `CredentialProviderBuilder` from
    /// py-polars.
    #[cfg(feature = "python")]
    pub fn from_python_builder(func: pyo3::Py<pyo3::PyAny>) -> Self {
        Self::Python(python_impl::PythonCredentialProvider::Builder(Arc::new(
            PythonObject(func),
        )))
    }

    #[cfg(feature = "python")]
    pub fn from_auto_init_json(json: &str) -> PolarsResult<Self> {
        serde_json::from_str(json).map(Self::AutoInit).map_err(
            |e| polars_error::polars_err!(ComputeError: "invalid auto-init credential config: {e}"),
        )
    }

    /// Python passes a `CredentialProviderBuilder`, this calls the builder to build the final
    /// credential provider.
    ///
    /// This returns `Option` as the auto-initialization case is fallible and falls back to None.
    pub(crate) fn try_into_initialized(
        self,
        clear_cached_credentials: bool,
    ) -> PolarsResult<Option<Self>> {
        match self {
            Self::Function(_) => Ok(Some(self)),
            #[cfg(feature = "python")]
            Self::Python(v) => Ok(v
                .try_into_initialized(clear_cached_credentials)?
                .map(Self::Python)),
            Self::AutoInit(config) => config.try_into_initialized(clear_cached_credentials),
        }
    }

    pub fn stable_cache_key(&self) -> PolarsResult<Vec<u8>> {
        match self {
            Self::Function(CredentialProviderFunction(v)) => Ok((Arc::as_ptr(v) as *const ()
                as usize)
                .to_ne_bytes()
                .to_vec()),
            #[cfg(feature = "python")]
            Self::Python(v) => v.stable_cache_key(),
            Self::AutoInit(config) => {
                // Hashed, as the config can contain a token.
                let json = serde_json::to_vec(config).map_err(to_compute_err)?;
                let mut out = b"auto_init:".to_vec();
                out.extend_from_slice(blake3::hash(&json).as_bytes());
                Ok(out)
            },
        }
    }
}

impl AutoInitConfig {
    fn try_into_initialized(
        self,
        clear_cached_credentials: bool,
    ) -> PolarsResult<Option<PlCredentialProvider>> {
        // A token given in `storage_options` needs no Python.
        #[cfg(feature = "gcp")]
        if let Self::GcpToken { token } = &self {
            let credential = Arc::new(object_store::gcp::GcpCredential {
                bearer: token.to_string(),
            });

            return Ok(Some(PlCredentialProvider::from_func(move || {
                let credential = credential.clone();
                Box::pin(async move { Ok((ObjectStoreCredential::Gcp(credential), u64::MAX)) })
            })));
        }

        #[cfg(feature = "python")]
        {
            Ok(
                PythonCredentialProvider::build_auto_init(&self, clear_cached_credentials)?
                    .map(PlCredentialProvider::Python),
            )
        }

        // Without Python, fall back to the object_store's own environment-based credentials, as
        // when the Python provider's dependencies are not installed. A requested AWS profile is
        // read from the AWS files when the store is built.
        #[cfg(not(feature = "python"))]
        {
            let _ = clear_cached_credentials;
            Ok(None)
        }
    }
}

pub enum ObjectStoreCredential {
    #[cfg(feature = "aws")]
    Aws(Arc<object_store::aws::AwsCredential>),
    #[cfg(feature = "azure")]
    Azure(Arc<object_store::azure::AzureCredential>),
    #[cfg(feature = "gcp")]
    Gcp(Arc<object_store::gcp::GcpCredential>),
    /// For testing purposes
    None,
}

impl ObjectStoreCredential {
    fn variant_name(&self) -> &'static str {
        match self {
            #[cfg(feature = "aws")]
            Self::Aws(_) => "Aws",
            #[cfg(feature = "azure")]
            Self::Azure(_) => "Azure",
            #[cfg(feature = "gcp")]
            Self::Gcp(_) => "Gcp",
            Self::None => "None",
        }
    }

    fn panic_type_mismatch(&self, expected: &str) {
        panic!(
            "impl error: credential type mismatch: expected {}, got {} instead",
            expected,
            self.variant_name()
        )
    }

    #[cfg(feature = "aws")]
    fn unwrap_aws(self) -> Arc<object_store::aws::AwsCredential> {
        let Self::Aws(v) = self else {
            self.panic_type_mismatch("aws");
            unreachable!()
        };
        v
    }

    #[cfg(feature = "azure")]
    fn unwrap_azure(self) -> Arc<object_store::azure::AzureCredential> {
        let Self::Azure(v) = self else {
            self.panic_type_mismatch("azure");
            unreachable!()
        };
        v
    }

    #[cfg(feature = "gcp")]
    fn unwrap_gcp(self) -> Arc<object_store::gcp::GcpCredential> {
        let Self::Gcp(v) = self else {
            self.panic_type_mismatch("gcp");
            unreachable!()
        };
        v
    }
}

pub trait IntoCredentialProvider: Sized {
    #[cfg(feature = "aws")]
    fn into_aws_provider(self) -> object_store::aws::AwsCredentialProvider {
        unimplemented!()
    }

    #[cfg(feature = "azure")]
    fn into_azure_provider(self) -> object_store::azure::AzureCredentialProvider {
        unimplemented!()
    }

    #[cfg(feature = "gcp")]
    fn into_gcp_provider(self) -> object_store::gcp::GcpCredentialProvider {
        unimplemented!()
    }

    /// Note, technically shouldn't be under the `IntoCredentialProvider` trait, but it's here
    /// for convenience.
    fn storage_update_options(&self) -> PolarsResult<Vec<(PlSmallStr, PlSmallStr)>>;
}

impl IntoCredentialProvider for PlCredentialProvider {
    #[cfg(feature = "aws")]
    fn into_aws_provider(self) -> object_store::aws::AwsCredentialProvider {
        match self {
            Self::Function(v) => v.into_aws_provider(),
            #[cfg(feature = "python")]
            Self::Python(v) => v.into_aws_provider(),
            Self::AutoInit(_) => unreachable!("auto-init credential provider was not initialized"),
        }
    }

    #[cfg(feature = "azure")]
    fn into_azure_provider(self) -> object_store::azure::AzureCredentialProvider {
        match self {
            Self::Function(v) => v.into_azure_provider(),
            #[cfg(feature = "python")]
            Self::Python(v) => v.into_azure_provider(),
            Self::AutoInit(_) => unreachable!("auto-init credential provider was not initialized"),
        }
    }

    #[cfg(feature = "gcp")]
    fn into_gcp_provider(self) -> object_store::gcp::GcpCredentialProvider {
        match self {
            Self::Function(v) => v.into_gcp_provider(),
            #[cfg(feature = "python")]
            Self::Python(v) => v.into_gcp_provider(),
            Self::AutoInit(_) => unreachable!("auto-init credential provider was not initialized"),
        }
    }

    fn storage_update_options(&self) -> PolarsResult<Vec<(PlSmallStr, PlSmallStr)>> {
        match self {
            Self::Function(v) => v.storage_update_options(),
            #[cfg(feature = "python")]
            Self::Python(v) => v.storage_update_options(),
            Self::AutoInit(_) => unreachable!("auto-init credential provider was not initialized"),
        }
    }
}

type CredentialProviderFunctionImpl = Arc<
    dyn Fn() -> Pin<
            Box<dyn Future<Output = PolarsResult<(ObjectStoreCredential, u64)>> + Send + Sync>,
        > + Send
        + Sync,
>;

/// Wrapper that implements [`IntoCredentialProvider`], [`Debug`], [`PartialEq`], [`Hash`] etc.
#[derive(Clone)]
pub struct CredentialProviderFunction(CredentialProviderFunctionImpl);

macro_rules! build_to_object_store_err {
    ($s:expr) => {{
        fn to_object_store_err(
            e: impl std::error::Error + Send + Sync + 'static,
        ) -> object_store::Error {
            object_store::Error::Generic {
                store: $s,
                source: Box::new(e),
            }
        }

        to_object_store_err
    }};
}

impl IntoCredentialProvider for CredentialProviderFunction {
    #[cfg(feature = "aws")]
    fn into_aws_provider(self) -> object_store::aws::AwsCredentialProvider {
        #[derive(Debug)]
        struct S(
            CredentialProviderFunction,
            FetchedCredentialsCache<Arc<object_store::aws::AwsCredential>>,
        );

        #[async_trait]
        impl object_store::CredentialProvider for S {
            type Credential = object_store::aws::AwsCredential;

            async fn get_credential(&self) -> object_store::Result<Arc<Self::Credential>> {
                self.1
                    .get_maybe_update(async {
                        let (creds, expiry) = self.0.0().await?;
                        PolarsResult::Ok((creds.unwrap_aws(), expiry))
                    })
                    .await
                    .map_err(build_to_object_store_err!("credential-provider-aws"))
            }
        }

        Arc::new(S(
            self,
            FetchedCredentialsCache::new(Arc::new(AwsCredential {
                key_id: String::new(),
                secret_key: String::new(),
                token: None,
            })),
        ))
    }

    #[cfg(feature = "azure")]
    fn into_azure_provider(self) -> object_store::azure::AzureCredentialProvider {
        #[derive(Debug)]
        struct S(
            CredentialProviderFunction,
            FetchedCredentialsCache<Arc<object_store::azure::AzureCredential>>,
        );

        #[async_trait]
        impl object_store::CredentialProvider for S {
            type Credential = object_store::azure::AzureCredential;

            async fn get_credential(&self) -> object_store::Result<Arc<Self::Credential>> {
                self.1
                    .get_maybe_update(async {
                        let (creds, expiry) = self.0.0().await?;
                        PolarsResult::Ok((creds.unwrap_azure(), expiry))
                    })
                    .await
                    .map_err(build_to_object_store_err!("credential-provider-azure"))
            }
        }

        Arc::new(S(
            self,
            FetchedCredentialsCache::new(Arc::new(AzureCredential::BearerToken(String::new()))),
        ))
    }

    #[cfg(feature = "gcp")]
    fn into_gcp_provider(self) -> object_store::gcp::GcpCredentialProvider {
        #[derive(Debug)]
        struct S(
            CredentialProviderFunction,
            FetchedCredentialsCache<Arc<object_store::gcp::GcpCredential>>,
        );

        #[async_trait]
        impl object_store::CredentialProvider for S {
            type Credential = object_store::gcp::GcpCredential;

            async fn get_credential(&self) -> object_store::Result<Arc<Self::Credential>> {
                self.1
                    .get_maybe_update(async {
                        let (creds, expiry) = self.0.0().await?;
                        PolarsResult::Ok((creds.unwrap_gcp(), expiry))
                    })
                    .await
                    .map_err(build_to_object_store_err!("credential-provider-gcp"))
            }
        }

        Arc::new(S(
            self,
            FetchedCredentialsCache::new(Arc::new(GcpCredential {
                bearer: String::new(),
            })),
        ))
    }

    fn storage_update_options(&self) -> PolarsResult<Vec<(PlSmallStr, PlSmallStr)>> {
        Ok(vec![])
    }
}

/// A refresh callback for static credentials already supplied to the store builder.
#[cfg(feature = "python")]
#[cfg_attr(
    not(any(feature = "aws", feature = "azure", feature = "gcp")),
    allow(dead_code)
)]
#[derive(Clone, Debug)]
pub struct CredentialRenewal {
    provider: PythonCredentialProvider,
    runtime: tokio::runtime::Handle,
    expiry: u64,
    keys: Vec<String>,
    enabled: Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(feature = "python")]
impl CredentialRenewal {
    pub fn new(
        provider: pyo3::Py<pyo3::PyAny>,
        runtime: tokio::runtime::Handle,
        expiry: u64,
        keys: Vec<String>,
    ) -> Self {
        Self {
            provider: PythonCredentialProvider::Provider(Arc::new(PythonObject(provider))),
            runtime,
            expiry,
            keys,
            enabled: Default::default(),
        }
    }

    pub fn enable(&self) {
        self.enabled
            .store(true, std::sync::atomic::Ordering::Release);
    }

    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    pub(super) fn supplied<K: std::str::FromStr + PartialEq>(&self, key: K) -> bool {
        self.keys
            .iter()
            .any(|k| k.parse::<K>().is_ok_and(|k| k == key))
    }

    #[cfg(feature = "aws")]
    pub(super) fn aws_provider(
        &self,
        initial: AwsCredential,
    ) -> object_store::aws::AwsCredentialProvider {
        Arc::new(SeededCredentialProvider {
            fetch: self
                .provider
                .clone()
                .into_aws_function(Some(self.runtime.clone())),
            convert: ObjectStoreCredential::unwrap_aws,
            cache: FetchedCredentialsCache::seeded(Arc::new(initial), self.expiry),
            enabled: self.enabled.clone(),
        })
    }

    #[cfg(feature = "azure")]
    pub(super) fn azure_provider(
        &self,
        initial: AzureCredential,
        key: object_store::azure::AzureConfigKey,
    ) -> object_store::azure::AzureCredentialProvider {
        Arc::new(SeededCredentialProvider {
            fetch: self
                .provider
                .clone()
                .into_azure_function(Some(self.runtime.clone()), Some(key)),
            convert: ObjectStoreCredential::unwrap_azure,
            cache: FetchedCredentialsCache::seeded(Arc::new(initial), self.expiry),
            enabled: self.enabled.clone(),
        })
    }

    #[cfg(feature = "gcp")]
    pub(super) fn gcp_provider(
        &self,
        initial: GcpCredential,
    ) -> object_store::gcp::GcpCredentialProvider {
        Arc::new(SeededCredentialProvider {
            fetch: self
                .provider
                .clone()
                .into_gcp_function(Some(self.runtime.clone())),
            convert: ObjectStoreCredential::unwrap_gcp,
            cache: FetchedCredentialsCache::seeded(Arc::new(initial), self.expiry),
            enabled: self.enabled.clone(),
        })
    }
}

#[cfg(all(
    feature = "python",
    any(test, feature = "aws", feature = "azure", feature = "gcp")
))]
struct SeededCredentialProvider<C> {
    fetch: CredentialProviderFunction,
    convert: fn(ObjectStoreCredential) -> Arc<C>,
    cache: FetchedCredentialsCache<Arc<C>>,
    enabled: Arc<std::sync::atomic::AtomicBool>,
}

#[cfg(all(
    feature = "python",
    any(test, feature = "aws", feature = "azure", feature = "gcp")
))]
impl<C> Debug for SeededCredentialProvider<C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SeededCredentialProvider")
    }
}

#[cfg(all(
    feature = "python",
    any(test, feature = "aws", feature = "azure", feature = "gcp")
))]
#[async_trait]
impl<C: Send + Sync + 'static> object_store::CredentialProvider for SeededCredentialProvider<C> {
    type Credential = C;

    async fn get_credential(&self) -> object_store::Result<Arc<Self::Credential>> {
        if !self.enabled.load(std::sync::atomic::Ordering::Acquire) {
            return Ok(self.cache.0.lock().await.0.clone());
        }
        self.cache
            .get_maybe_update(async {
                let (credential, expiry) = self.fetch.0().await?;
                Ok(((self.convert)(credential), expiry))
            })
            .await
            .map_err(build_to_object_store_err!("credential-provider"))
    }
}

#[cfg(all(test, feature = "python"))]
mod seeded_provider_tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    use object_store::CredentialProvider;

    use super::*;

    fn provider(fetch: CredentialProviderFunction) -> SeededCredentialProvider<&'static str> {
        SeededCredentialProvider {
            fetch,
            convert: |_| Arc::new("renewed"),
            cache: FetchedCredentialsCache::seeded(Arc::new("initial"), 0),
            enabled: Arc::new(AtomicBool::new(false)),
        }
    }

    #[test]
    fn seeded_credentials_are_used_until_enabled_then_refreshed_once() {
        let started = Arc::new(AtomicUsize::new(0));
        let finish = Arc::new(tokio::sync::Notify::new());
        let fetch = CredentialProviderFunction(Arc::new({
            let started = started.clone();
            let finish = finish.clone();
            move || {
                let finish = finish.clone();
                started.fetch_add(1, Ordering::Relaxed);
                Box::pin(async move {
                    finish.notified().await;
                    Ok((ObjectStoreCredential::None, u64::MAX))
                })
            }
        }));
        let provider = provider(fetch);

        polars_core::runtime::ASYNC.block_on(async {
            assert_eq!(*provider.get_credential().await.unwrap(), "initial");
            assert_eq!(started.load(Ordering::Relaxed), 0);

            provider.enabled.store(true, Ordering::Release);
            let mut first = std::pin::pin!(provider.get_credential());
            let mut second = std::pin::pin!(provider.get_credential());
            assert!(futures::poll!(&mut first).is_pending());
            assert!(futures::poll!(&mut second).is_pending());
            assert_eq!(started.load(Ordering::Relaxed), 1);
            finish.notify_one();

            let (first, second) = futures::join!(first, second);
            assert_eq!(*first.unwrap(), "renewed");
            assert_eq!(*second.unwrap(), "renewed");
            assert_eq!(started.load(Ordering::Relaxed), 1);
        });
    }

    #[cfg(feature = "azure")]
    #[test]
    fn azure_refresh_uses_the_selected_credential_kind() {
        use object_store::azure::AzureConfigKey;
        use pyo3::prelude::*;
        use pyo3::types::PyModule;

        Python::initialize();
        let provider = Python::attach(|py| {
            let module = PyModule::from_code(
                py,
                c"def refresh(): return {'bearer_token': 'new', 'sas_token': 'sig=other'}, None",
                c"",
                c"",
            )
            .unwrap();
            PythonCredentialProvider::Provider(Arc::new(PythonObject(
                module.getattr("refresh").unwrap().unbind(),
            )))
        });
        let fetch = provider.into_azure_function(None, Some(AzureConfigKey::Token));
        let (credential, expiry) = polars_core::runtime::ASYNC.block_on(fetch.0()).unwrap();
        assert!(matches!(
            credential.unwrap_azure().as_ref(),
            AzureCredential::BearerToken(token) if token == "new"
        ));
        assert_eq!(expiry, u64::MAX);
    }

    #[test]
    fn seeded_credentials_report_refresh_errors_and_can_retry_later() {
        let calls = Arc::new(AtomicUsize::new(0));
        let fetch = CredentialProviderFunction(Arc::new({
            let calls = calls.clone();
            move || {
                let attempt = calls.fetch_add(1, Ordering::Relaxed);
                Box::pin(async move {
                    if attempt == 0 {
                        polars_bail!(ComputeError: "refresh failed");
                    }
                    Ok((ObjectStoreCredential::None, u64::MAX))
                })
            }
        }));
        let provider = provider(fetch);
        provider.enabled.store(true, Ordering::Release);

        polars_core::runtime::ASYNC.block_on(async {
            let err = provider.get_credential().await.unwrap_err();
            assert!(err.to_string().contains("refresh failed"));
            assert_eq!(calls.load(Ordering::Relaxed), 1);
            assert_eq!(*provider.get_credential().await.unwrap(), "renewed");
            assert_eq!(calls.load(Ordering::Relaxed), 2);
        });
    }
}

impl Debug for CredentialProviderFunction {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "credential provider function at 0x{:016x}",
            self.0.as_ref() as *const _ as *const () as usize
        )
    }
}

impl Eq for CredentialProviderFunction {}

impl PartialEq for CredentialProviderFunction {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Hash for CredentialProviderFunction {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write_usize(Arc::as_ptr(&self.0) as *const () as usize)
    }
}

/// Serialized form of [`PlCredentialProvider`].
///
/// Note: Variant order is part of the serialized format. `Builder` and `Provider` keep the
/// positions they had when this was `PythonCredentialProvider`.
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
enum SerializedCredentialProvider {
    #[cfg(feature = "python")]
    #[serde(
        serialize_with = "PythonObject::serialize_with_pyversion",
        deserialize_with = "PythonObject::deserialize_with_pyversion"
    )]
    Builder(Arc<PythonObject>),
    #[cfg(not(feature = "python"))]
    Builder(RequiresPython),
    #[cfg(feature = "python")]
    #[serde(
        serialize_with = "PythonObject::serialize_with_pyversion",
        deserialize_with = "PythonObject::deserialize_with_pyversion"
    )]
    Provider(Arc<PythonObject>),
    #[cfg(not(feature = "python"))]
    Provider(RequiresPython),
    AutoInit(AutoInitConfig),
}

#[cfg(all(feature = "serde", not(feature = "python")))]
enum RequiresPython {}

#[cfg(all(feature = "serde", not(feature = "python")))]
impl serde::Serialize for RequiresPython {
    fn serialize<S>(&self, _serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        match *self {}
    }
}

#[cfg(all(feature = "serde", not(feature = "python")))]
impl<'de> serde::Deserialize<'de> for RequiresPython {
    fn deserialize<D>(_deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        use serde::de::Error;
        Err(D::Error::custom(
            "cannot deserialize Python credential provider without Python",
        ))
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for PlCredentialProvider {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        Ok(
            match SerializedCredentialProvider::deserialize(deserializer)? {
                #[cfg(feature = "python")]
                SerializedCredentialProvider::Builder(v) => {
                    Self::Python(PythonCredentialProvider::Builder(v))
                },
                #[cfg(feature = "python")]
                SerializedCredentialProvider::Provider(v) => {
                    Self::Python(PythonCredentialProvider::Provider(v))
                },
                #[cfg(not(feature = "python"))]
                SerializedCredentialProvider::Builder(v)
                | SerializedCredentialProvider::Provider(v) => match v {},
                SerializedCredentialProvider::AutoInit(v) => Self::AutoInit(v),
            },
        )
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for PlCredentialProvider {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::Error;

        let v = match self {
            Self::Function(_) => {
                return Err(S::Error::custom(format!("cannot serialize {self:?}")));
            },
            #[cfg(feature = "python")]
            Self::Python(PythonCredentialProvider::Builder(v)) => {
                SerializedCredentialProvider::Builder(v.clone())
            },
            #[cfg(feature = "python")]
            Self::Python(PythonCredentialProvider::Provider(v)) => {
                SerializedCredentialProvider::Provider(v.clone())
            },
            Self::AutoInit(v) => SerializedCredentialProvider::AutoInit(v.clone()),
        };

        v.serialize(serializer)
    }
}

#[cfg(feature = "dsl-schema")]
impl schemars::JsonSchema for PlCredentialProvider {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "PlCredentialProvider".into()
    }

    fn schema_id() -> std::borrow::Cow<'static, str> {
        std::borrow::Cow::Borrowed(concat!(module_path!(), "::", "PlCredentialProvider"))
    }

    fn json_schema(generator: &mut schemars::SchemaGenerator) -> schemars::Schema {
        /// Schema of [`SerializedCredentialProvider`], with Python objects as bytes.
        #[derive(schemars::JsonSchema)]
        #[allow(dead_code)]
        enum CredentialProviderSchema {
            Builder(Vec<u8>),
            Provider(Vec<u8>),
            AutoInit(AutoInitConfig),
        }

        CredentialProviderSchema::json_schema(generator)
    }
}

/// Avoids calling the credential provider function if we have not yet passed the expiry time.
#[derive(Debug)]
struct FetchedCredentialsCache<C>(tokio::sync::Mutex<(C, u64, bool)>);

impl<C: Clone> FetchedCredentialsCache<C> {
    fn new(init_creds: C) -> Self {
        Self::seeded(init_creds, 0)
    }

    fn seeded(init_creds: C, expiry: u64) -> Self {
        Self(tokio::sync::Mutex::new((init_creds, expiry, true)))
    }

    async fn get_maybe_update(
        &self,
        // Taking an `impl Future` here allows us to potentially avoid a `Box::pin` allocation from
        // a `Fn() -> Pin<Box<dyn Future>>` by having it wrapped in an `async { f() }` block. We
        // will not poll that block if the credentials have not yet expired.
        update_func: impl Future<Output = PolarsResult<(C, u64)>>,
    ) -> PolarsResult<C> {
        let verbose = config::verbose();

        fn expiry_msg(last_fetched_expiry: u64, now: u64) -> String {
            if last_fetched_expiry == u64::MAX {
                "expiry = (never expires)".into()
            } else {
                format!(
                    "expiry = {} (in {} seconds)",
                    last_fetched_expiry,
                    last_fetched_expiry.saturating_sub(now)
                )
            }
        }

        let mut inner = self.0.lock().await;
        let (last_fetched_credentials, last_fetched_expiry, log_use_cached) = &mut *inner;

        let current_time = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();

        if *last_fetched_expiry <= current_time {
            if verbose {
                eprintln!(
                    "[FetchedCredentialsCache]: \
                    Call update_func: current_time = {}, \
                    last_fetched_expiry = {}",
                    current_time, *last_fetched_expiry
                )
            }

            let (credentials, expiry) = update_func.await?;

            *last_fetched_credentials = credentials;
            *last_fetched_expiry = expiry;
            *log_use_cached = true;

            if expiry < current_time && expiry != 0 {
                polars_bail!(
                    ComputeError:
                    "credential expiry time {} is older than system time {} \
                     by {} seconds",
                    expiry,
                    current_time,
                    current_time - expiry
                )
            }

            if verbose {
                eprintln!(
                    "[FetchedCredentialsCache]: Finish update_func: new {}",
                    expiry_msg(
                        *last_fetched_expiry,
                        SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .unwrap()
                            .as_secs()
                    )
                )
            }
        } else if verbose && *log_use_cached {
            *log_use_cached = false;
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_secs();
            eprintln!(
                "[FetchedCredentialsCache]: Using cached credentials: \
                current_time = {}, {}",
                now,
                expiry_msg(*last_fetched_expiry, now)
            )
        }

        Ok(last_fetched_credentials.clone())
    }
}

#[cfg(feature = "python")]
mod python_impl {
    use std::hash::Hash;
    use std::sync::Arc;

    use polars_error::{PolarsError, PolarsResult, polars_err, to_compute_err};
    use polars_utils::pl_str::PlSmallStr;
    use polars_utils::python_function::PythonObject;
    use pyo3::exceptions::PyValueError;
    use pyo3::pybacked::PyBackedStr;
    use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods};
    use pyo3::{Python, intern};

    use super::{AutoInitConfig, IntoCredentialProvider};

    #[derive(Clone, Debug)]
    pub enum PythonCredentialProvider {
        /// Indicates `py_object` is a `CredentialProviderBuilder`.
        Builder(Arc<PythonObject>),
        /// Indicates `py_object` is an instantiated credential provider
        Provider(Arc<PythonObject>),
    }

    impl PythonCredentialProvider {
        /// Builds the Python credential provider for an auto-init config, using the Python
        /// that executes the query. Returns `None` if it could not be auto-initialized.
        pub(super) fn build_auto_init(
            config: &AutoInitConfig,
            clear_cached_credentials: bool,
        ) -> PolarsResult<Option<Self>> {
            let config_json = serde_json::to_string(config).map_err(to_compute_err)?;

            let opt_initialized_py_object = Python::attach(|py| {
                let v = py
                    .import(intern!(py, "polars.io.cloud.credential_provider._builder"))?
                    .call_method1(
                        intern!(py, "_build_auto_init_credential_provider"),
                        (config_json, clear_cached_credentials),
                    )?;

                pyo3::PyResult::Ok((!v.is_none()).then(|| v.unbind()))
            })?;

            Ok(opt_initialized_py_object
                .map(PythonObject)
                .map(Arc::new)
                .map(Self::Provider))
        }

        /// Performs initialization if necessary.
        ///
        /// This exists as a separate step that must be called beforehand. This approach is easier
        /// as the alternative is to refactor the `IntoCredentialProvider` trait to return
        /// `PolarsResult<Option<T>>` for every single function.
        pub(super) fn try_into_initialized(
            self,
            clear_cached_credentials: bool,
        ) -> PolarsResult<Option<Self>> {
            match self {
                Self::Builder(py_object) => {
                    let opt_initialized_py_object = Python::attach(|py| {
                        let build_fn =
                            py_object.getattr(py, intern!(py, "build_credential_provider"))?;

                        let v = build_fn.call1(py, (clear_cached_credentials,))?;
                        let v = (!v.is_none(py)).then_some(v);

                        pyo3::PyResult::Ok(v)
                    })?;

                    Ok(opt_initialized_py_object
                        .map(PythonObject)
                        .map(Arc::new)
                        .map(Self::Provider))
                },
                Self::Provider(_) => {
                    // Note: We don't expect to hit here.
                    Ok(Some(self))
                },
            }
        }

        fn unwrap_as_provider(self) -> Arc<PythonObject> {
            match self {
                Self::Builder(_) => panic!(),
                Self::Provider(v) => v,
            }
        }

        pub(crate) fn unwrap_as_provider_ref(&self) -> &Arc<PythonObject> {
            match self {
                Self::Builder(_) => panic!(),
                Self::Provider(v) => v,
            }
        }

        pub(super) fn func_addr(&self) -> usize {
            (match self {
                Self::Builder(v) => Arc::as_ptr(v),
                Self::Provider(v) => Arc::as_ptr(v),
            }) as *const () as usize
        }

        pub fn stable_cache_key(&self) -> PolarsResult<Vec<u8>> {
            let obj = match self {
                Self::Builder(obj) | Self::Provider(obj) => obj,
            };
            let err = |e| {
                polars_err!(ComputeError:
                "failed to extract stable_cache_key: {e}")
            };
            Python::attach(|py| {
                obj.call_method0(py, "stable_cache_key")
                    .and_then(|r| r.extract::<Vec<u8>>(py))
            })
            .map_err(err)
        }
    }

    impl PythonCredentialProvider {
        #[cfg(feature = "aws")]
        pub(super) fn into_aws_function(
            self,
            runtime: Option<tokio::runtime::Handle>,
        ) -> super::CredentialProviderFunction {
            use polars_error::PolarsResult;

            use crate::cloud::credential_provider::{
                CredentialProviderFunction, ObjectStoreCredential,
            };

            let func = self.unwrap_as_provider();

            CredentialProviderFunction(Arc::new(move || {
                let func = func.clone();
                Box::pin(call_provider(runtime.clone(), move || {
                    let mut credentials = object_store::aws::AwsCredential {
                        key_id: String::new(),
                        secret_key: String::new(),
                        token: None,
                    };

                    let expiry = Python::attach(|py| {
                        let v = func.0.call0(py)?.into_bound(py);
                        let (storage_options, expiry) =
                            v.extract::<(pyo3::Bound<'_, PyDict>, Option<u64>)>()?;

                        for (k, v) in storage_options.iter() {
                            let k = k.extract::<PyBackedStr>()?;
                            let v = v.extract::<Option<String>>()?;

                            match k.as_ref() {
                                "aws_access_key_id" => {
                                    credentials.key_id = v.ok_or_else(|| {
                                        PyValueError::new_err("aws_access_key_id was None")
                                    })?;
                                },
                                "aws_secret_access_key" => {
                                    credentials.secret_key = v.ok_or_else(|| {
                                        PyValueError::new_err("aws_secret_access_key was None")
                                    })?
                                },
                                "aws_session_token" => credentials.token = v,
                                v => {
                                    return pyo3::PyResult::Err(PyValueError::new_err(format!(
                                        "unknown configuration key for aws: {}, \
                                    valid configuration keys are: \
                                    {}, {}, {}",
                                        v,
                                        "aws_access_key_id",
                                        "aws_secret_access_key",
                                        "aws_session_token"
                                    )));
                                },
                            }
                        }

                        pyo3::PyResult::Ok(expiry.unwrap_or(u64::MAX))
                    })?;

                    if credentials.key_id.is_empty() {
                        return Err(PolarsError::ComputeError(
                            "aws_access_key_id was empty or not given".into(),
                        ));
                    }

                    if credentials.secret_key.is_empty() {
                        return Err(PolarsError::ComputeError(
                            "aws_secret_access_key was empty or not given".into(),
                        ));
                    }

                    PolarsResult::Ok((ObjectStoreCredential::Aws(Arc::new(credentials)), expiry))
                }))
            }))
        }

        #[cfg(feature = "azure")]
        pub(super) fn into_azure_function(
            self,
            runtime: Option<tokio::runtime::Handle>,
            selected_key: Option<object_store::azure::AzureConfigKey>,
        ) -> super::CredentialProviderFunction {
            use object_store::azure::{AzureAccessKey, AzureConfigKey};
            use percent_encoding::percent_decode_str;
            use polars_core::config::verbose_print_sensitive;
            use polars_error::PolarsResult;

            use crate::cloud::credential_provider::{
                CredentialProviderFunction, ObjectStoreCredential,
            };

            let func = self.unwrap_as_provider();

            return CredentialProviderFunction(Arc::new(move || {
                let func = func.clone();
                Box::pin(call_provider(runtime.clone(), move || {
                    let mut credentials = None;

                    static VALID_KEYS_MSG: &str = "valid configuration keys are: ('account_key', 'bearer_token', 'sas_token')";

                    let expiry = Python::attach(|py| {
                        let v = func.0.call0(py)?.into_bound(py);
                        let (storage_options, expiry) =
                            v.extract::<(pyo3::Bound<'_, PyDict>, Option<u64>)>()?;

                        for (k, v) in storage_options.iter() {
                            let k = k.extract::<PyBackedStr>()?;
                            let key = if let Some(selected_key) = selected_key {
                                if k.parse::<AzureConfigKey>().ok() != Some(selected_key) {
                                    continue;
                                }
                                match selected_key {
                                    AzureConfigKey::AccessKey => "account_key",
                                    AzureConfigKey::Token => "bearer_token",
                                    AzureConfigKey::SasKey => "sas_token",
                                    _ => unreachable!(),
                                }
                            } else {
                                k.as_ref()
                            };
                            let v = v.extract::<String>()?;

                            match key {
                                "account_key" => {
                                    credentials =
                                        Some(object_store::azure::AzureCredential::AccessKey(
                                            AzureAccessKey::try_new(v.as_str()).map_err(|e| {
                                                PyValueError::new_err(e.to_string())
                                            })?,
                                        ))
                                },
                                "bearer_token" => {
                                    credentials =
                                        Some(object_store::azure::AzureCredential::BearerToken(v))
                                },
                                "sas_token" => {
                                    credentials =
                                        Some(object_store::azure::AzureCredential::SASToken(
                                            split_sas(&v).map_err(|err_msg| {
                                                verbose_print_sensitive(|| {
                                                    format!("error decoding SAS token: {err_msg} (token: {v})")
                                                });

                                                PyValueError::new_err(format!(
                                                    "error decoding SAS token: {err_msg}. \
                                                    Set POLARS_VERBOSE_SENSITIVE=1 to print the value"
                                                ))
                                            })?,
                                        ))
                                },
                                v => {
                                    return pyo3::PyResult::Err(PyValueError::new_err(format!(
                                        "unknown configuration key for azure: {v}, {VALID_KEYS_MSG}"
                                    )));
                                },
                            }
                        }

                        pyo3::PyResult::Ok(expiry.unwrap_or(u64::MAX))
                    })?;

                    let Some(credentials) = credentials else {
                        if let Some(key) = selected_key {
                            polars_error::polars_bail!(ComputeError: "the credential provider did not return the selected Azure credential key '{}'", key.as_ref());
                        }
                        return Err(PolarsError::ComputeError(
                            format!(
                                "did not find a valid configuration key for azure, {VALID_KEYS_MSG}"
                            )
                            .into(),
                        ));
                    };

                    PolarsResult::Ok((ObjectStoreCredential::Azure(Arc::new(credentials)), expiry))
                }))
            }));

            /// Copied and adjusted from object-store.
            ///
            /// https://github.com/apache/arrow-rs-object-store/blob/7a0504b4924fcecee17d768fd7190b8f71b0877f/src/azure/builder.rs#L1072-L1089
            fn split_sas(sas: &str) -> Result<Vec<(String, String)>, &'static str> {
                let sas = percent_decode_str(sas)
                    .decode_utf8()
                    .map_err(|_| "UTF-8 decode error")?;

                let kv_str_pairs = sas
                    .trim_start_matches('?')
                    .split('&')
                    .filter(|s| !s.chars().all(char::is_whitespace));

                let mut pairs = Vec::new();

                for kv_pair_str in kv_str_pairs {
                    let (k, v) = kv_pair_str
                        .trim()
                        .split_once('=')
                        .ok_or("missing SAS component")?;
                    pairs.push((k.into(), v.into()))
                }

                Ok(pairs)
            }
        }

        #[cfg(feature = "gcp")]
        pub(super) fn into_gcp_function(
            self,
            runtime: Option<tokio::runtime::Handle>,
        ) -> super::CredentialProviderFunction {
            use polars_error::PolarsResult;

            use crate::cloud::credential_provider::{
                CredentialProviderFunction, ObjectStoreCredential,
            };

            let func = self.unwrap_as_provider();

            CredentialProviderFunction(Arc::new(move || {
                let func = func.clone();
                Box::pin(call_provider(runtime.clone(), move || {
                    let mut credentials = object_store::gcp::GcpCredential {
                        bearer: String::new(),
                    };

                    let expiry = Python::attach(|py| {
                        let v = func.0.call0(py)?.into_bound(py);
                        let (storage_options, expiry) =
                            v.extract::<(pyo3::Bound<'_, PyDict>, Option<u64>)>()?;

                        for (k, v) in storage_options.iter() {
                            let k = k.extract::<PyBackedStr>()?;
                            let v = v.extract::<String>()?;

                            match k.as_ref() {
                                "bearer_token" => credentials.bearer = v,
                                v => {
                                    return pyo3::PyResult::Err(PyValueError::new_err(format!(
                                        "unknown configuration key for gcp: {}, \
                                    valid configuration keys are: {}",
                                        v, "bearer_token",
                                    )));
                                },
                            }
                        }

                        pyo3::PyResult::Ok(expiry.unwrap_or(u64::MAX))
                    })?;

                    if credentials.bearer.is_empty() {
                        return Err(PolarsError::ComputeError(
                            "bearer was empty or not given".into(),
                        ));
                    }

                    PolarsResult::Ok((ObjectStoreCredential::Gcp(Arc::new(credentials)), expiry))
                }))
            }))
        }
    }

    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    async fn call_provider<R: Send + 'static>(
        runtime: Option<tokio::runtime::Handle>,
        callback: impl FnOnce() -> PolarsResult<R> + Send + 'static,
    ) -> PolarsResult<R> {
        if let Some(runtime) = runtime {
            runtime
                .spawn_blocking(callback)
                .await
                .map_err(to_compute_err)?
        } else {
            callback()
        }
    }

    impl IntoCredentialProvider for PythonCredentialProvider {
        #[cfg(feature = "aws")]
        fn into_aws_provider(self) -> object_store::aws::AwsCredentialProvider {
            self.into_aws_function(None).into_aws_provider()
        }

        #[cfg(feature = "azure")]
        fn into_azure_provider(self) -> object_store::azure::AzureCredentialProvider {
            self.into_azure_function(None, None).into_azure_provider()
        }

        #[cfg(feature = "gcp")]
        fn into_gcp_provider(self) -> object_store::gcp::GcpCredentialProvider {
            self.into_gcp_function(None).into_gcp_provider()
        }

        /// # Panics
        /// Panics if `self` is not an initialized provider.
        fn storage_update_options(&self) -> PolarsResult<Vec<(PlSmallStr, PlSmallStr)>> {
            let py_object = self.unwrap_as_provider_ref();

            Python::attach(|py| {
                py_object
                    .getattr(py, "_storage_update_options")
                    .map_or(Ok(vec![]), |f| {
                        let v = f
                            .call0(py)?
                            .extract::<pyo3::Bound<'_, PyDict>>(py)
                            .map_err(pyo3::PyErr::from)?;

                        let mut out = Vec::with_capacity(v.len());

                        for dict_item in v.call_method0("items")?.try_iter()? {
                            let (key, value) =
                                dict_item?.extract::<(PyBackedStr, PyBackedStr)>()?;

                            out.push(((&*key).into(), (&*value).into()))
                        }

                        Ok(out)
                    })
            })
        }
    }

    // Note: We don't consider `is_builder` for hash/eq - we don't expect the same Arc<PythonObject>
    // to be referenced as both true and false from the `is_builder` field.

    impl Eq for PythonCredentialProvider {}

    impl PartialEq for PythonCredentialProvider {
        fn eq(&self, other: &Self) -> bool {
            self.func_addr() == other.func_addr()
        }
    }

    impl Hash for PythonCredentialProvider {
        fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
            // # Safety
            // * Inner is an `Arc`
            // * Visibility is limited to super
            // * No code in `mod python_impl` or `super` mutates the Arc inner.
            state.write_usize(self.func_addr())
        }
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "serde")]
    #[allow(clippy::redundant_pattern_matching)]
    #[test]
    fn test_serde() {
        use super::*;

        assert!(matches!(
            serde_json::to_string(&Some(PlCredentialProvider::from_func(|| {
                Box::pin(core::future::ready(PolarsResult::Ok((
                    ObjectStoreCredential::None,
                    0,
                ))))
            }))),
            Err(_)
        ));

        assert!(matches!(
            serde_json::to_string(&Option::<PlCredentialProvider>::None),
            Ok(String { .. })
        ));

        assert!(matches!(
            serde_json::from_str::<Option<PlCredentialProvider>>(
                serde_json::to_string(&Option::<PlCredentialProvider>::None)
                    .unwrap()
                    .as_str()
            ),
            Ok(None)
        ));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_serde_auto_init() {
        use super::*;

        let provider = PlCredentialProvider::AutoInit(AutoInitConfig::Aws {
            profile_name: Some("p".into()),
            region_name: None,
            auto_init_unhandled_key: None,
            storage_options: [("region".into(), Some("eu-west-1".into()))]
                .into_iter()
                .collect(),
        });

        let mut bytes = vec![];
        polars_utils::pl_serialize::serialize_dsl(&mut bytes, &provider).unwrap();
        let out: PlCredentialProvider =
            polars_utils::pl_serialize::deserialize_dsl(&mut bytes.as_slice()).unwrap();
        assert_eq!(out, provider);

        let out: PlCredentialProvider =
            serde_json::from_str(&serde_json::to_string(&provider).unwrap()).unwrap();
        assert_eq!(out, provider);

        // The format Python passes in.
        let PlCredentialProvider::AutoInit(config) = &provider else {
            unreachable!()
        };
        assert_eq!(
            serde_json::to_string(config).unwrap(),
            r#"{"aws":{"profile_name":"p","region_name":null,"auto_init_unhandled_key":null,"storage_options":{"region":"eu-west-1"}}}"#
        );
        assert_eq!(
            serde_json::from_str::<AutoInitConfig>(r#"{"gcp":{}}"#).unwrap(),
            AutoInitConfig::Gcp {}
        );
    }

    #[cfg(feature = "gcp")]
    #[test]
    fn test_auto_init_gcp_token_is_native() {
        use super::*;

        let provider =
            PlCredentialProvider::AutoInit(AutoInitConfig::GcpToken { token: "A".into() })
                .try_into_initialized(false)
                .unwrap()
                .unwrap();

        let PlCredentialProvider::Function(CredentialProviderFunction(f)) = provider else {
            panic!()
        };
        let (credential, expiry) = futures::executor::block_on(f()).unwrap();
        assert_eq!(credential.unwrap_gcp().bearer, "A");
        assert_eq!(expiry, u64::MAX);
    }
}
