//! Signatures for AWS services other than S3.
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use http::HeaderMap;
use object_store::aws::{AmazonS3ConfigKey, AwsAuthorizer, AwsCredential, AwsCredentialProvider};
use object_store::client::{HttpRequest, HttpRequestBody};
use polars_error::{PolarsError, PolarsResult, polars_ensure, polars_err, to_compute_err};
use polars_utils::pl_path::PlRefPath;
use tokio::sync::{Mutex as AsyncMutex, MutexGuard};

use super::{CloudOptions, ObjectStoreErrorContext};

const CREDENTIALS_HINT: &str = "Set AWS credentials in the environment, or AWS_PROFILE.";

/// Fails if the environment no longer selects the login of the signer.
type CheckLogin = Box<dyn Fn() -> PolarsResult<()> + Send + Sync>;

/// Signs requests with the AWS credentials of the environment or the selected profile.
pub struct AwsSigner {
    service: String,
    region: String,
    /// As for a file on S3.
    options: CloudOptions,
    check: CheckLogin,
    state: AsyncMutex<CredentialState>,
    n_failed: AtomicUsize,
    /// The credentials of the last signatures, oldest first.
    used: Mutex<Vec<Arc<AwsCredential>>>,
}

#[derive(Default)]
struct CredentialState {
    provider: Option<AwsCredentialProvider>,
    /// Goes up with each look for other credentials, and when they change.
    version: usize,
    /// The version that the current credentials came with.
    changed_at: usize,
    /// The error of the last lookup.
    failed: Option<PolarsError>,
}

impl AwsSigner {
    pub fn new(
        service: &str,
        region: &str,
        options: CloudOptions,
        check: impl Fn() -> PolarsResult<()> + Send + Sync + 'static,
    ) -> Self {
        Self {
            service: service.to_string(),
            region: region.to_string(),
            options,
            check: Box::new(check),
            state: Default::default(),
            n_failed: Default::default(),
            used: Default::default(),
        }
    }

    /// The state, and the error of a lookup that failed while this request waited for it.
    async fn lock(&self) -> (MutexGuard<'_, CredentialState>, Option<PolarsError>) {
        let n_failed = self.n_failed.load(Ordering::Relaxed);
        let state = self.state.lock().await;
        let has_failed = self.n_failed.load(Ordering::Relaxed) > n_failed;
        let failed = state.failed.clone().filter(|_| has_failed);
        (state, failed)
    }

    fn set_failed(&self, state: &mut CredentialState, e: PolarsError) -> PolarsError {
        self.n_failed.fetch_add(1, Ordering::Relaxed);
        state.failed = Some(e.clone());
        e
    }

    /// Whether there are other credentials than those at `version`, which were refused.
    pub async fn refresh(&self, version: usize) -> PolarsResult<bool> {
        let (mut state, failed) = self.lock().await;
        if let Some(e) = failed {
            return Err(e);
        }
        if state.version != version {
            return Ok(state.changed_at > version);
        }
        state.version += 1;
        let result = async {
            (self.check)()?;
            let provider = self.env_provider().await?;
            let credential = provider.get_credential().await.map_err(to_compute_err)?;
            (self.check)()?;
            PolarsResult::Ok((provider, credential))
        };
        let (provider, credential) = match result.await {
            Ok(found) => found,
            Err(e) => return Err(self.set_failed(&mut state, e)),
        };
        state.failed = None;
        if self.used.lock().unwrap().last() == Some(&credential) {
            return Ok(false);
        }
        state.provider = Some(provider);
        state.changed_at = state.version;
        Ok(true)
    }

    async fn env_provider(&self) -> PolarsResult<AwsCredentialProvider> {
        let url = PlRefPath::new("s3://signer/");
        let store = (self.options.clone())
            .with_aws([
                (AmazonS3ConfigKey::Region, self.region.as_str()),
                (AmazonS3ConfigKey::SkipSignature, "false"),
                (AmazonS3ConfigKey::S3Express, "false"),
            ])
            .build_aws(
                url.clone(),
                ObjectStoreErrorContext::for_build(url, true),
                true,
                None,
            )
            .await?;
        Ok(store.credentials().clone())
    }

    /// The credentials, looked up on the first call and after an error.
    async fn credential(&self, state: &mut CredentialState) -> PolarsResult<Arc<AwsCredential>> {
        let is_lookup = state.provider.is_none();
        let provider = match state.provider.take() {
            Some(provider) => provider,
            None => {
                (self.check)()?;
                self.env_provider().await?
            },
        };
        let credential = provider.get_credential().await.map_err(|e| {
            polars_err!(ComputeError: "cannot load AWS credentials: {e}")
                .with_hint(CREDENTIALS_HINT)
        })?;
        // The signer panics on these.
        let is_header = |text: &str| text.bytes().all(|byte| byte.is_ascii_graphic());
        polars_ensure!(
            is_header(&credential.key_id) && credential.token.as_deref().is_none_or(is_header),
            ComputeError: "the AWS access key ID or session token is not valid"
        );
        {
            let mut used = self.used.lock().unwrap();
            if used.last() != Some(&credential) {
                // The provider may have looked at the environment again.
                (self.check)()?;
                state.failed = None;
                if !used.is_empty() {
                    state.version += 1;
                    state.changed_at = state.version;
                }
                // Requests in flight may still use the one before.
                let n_old = used.len().saturating_sub(1);
                used.drain(..n_old);
                used.push(credential.clone());
            }
        }
        state.provider = Some(provider);
        if is_lookup {
            state.failed = None;
        }
        Ok(credential)
    }

    /// `headers` with the signature of a `GET` of `url`, the version of the login, and the secrets
    /// in them.
    pub async fn sign_get(
        &self,
        url: &str,
        headers: HeaderMap,
    ) -> PolarsResult<(HeaderMap, usize, Vec<String>)> {
        let (mut state, failed) = self.lock().await;
        // After a failed refresh, the provider is still there.
        if state.provider.is_none()
            && let Some(e) = failed
        {
            return Err(e);
        }
        let credential = match self.credential(&mut state).await {
            Ok(credential) => credential,
            Err(e) => return Err(self.set_failed(&mut state, e)),
        };
        let version = state.version;
        drop(state);
        let mut request: HttpRequest = http::Request::get(url)
            .body(HttpRequestBody::empty())
            .map_err(to_compute_err)?;
        *request.headers_mut() = headers;
        AwsAuthorizer::new(&credential, &self.service, &self.region)
            .try_authorize(&mut request, None)
            .map_err(to_compute_err)?;
        let mut headers = std::mem::take(request.headers_mut());
        headers
            .values_mut()
            .for_each(|value| value.set_sensitive(true));
        let sent = std::iter::once(credential.key_id.clone()).chain(credential.token.clone());
        Ok((headers, version, sent.collect()))
    }

    /// `text` without the credentials.
    pub fn redact(&self, text: &str) -> String {
        let used = self.used.lock().unwrap();
        let mut secrets: Vec<&String> = (used.iter())
            .flat_map(|used| {
                [
                    Some(&used.key_id),
                    Some(&used.secret_key),
                    used.token.as_ref(),
                ]
            })
            .flatten()
            .filter(|secret| !secret.is_empty())
            .collect();
        // Longest first, as one may contain another.
        secrets.sort_by_key(|secret| std::cmp::Reverse(secret.len()));
        secrets.iter().fold(text.to_string(), |text, secret| {
            text.replace(secret.as_str(), "<credential>")
        })
    }
}
