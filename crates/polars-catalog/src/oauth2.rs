//! Tokens of an OAuth2 login server, for a client ID and secret.
use std::sync::Mutex as SyncMutex;
use std::time::{Duration, Instant};

use object_store::RetryConfig;
use polars_error::{PolarsError, PolarsResult, polars_bail, polars_ensure, polars_err};
use polars_io::cloud::HttpTimeouts;
use reqwest::header::{ACCEPT, CONTENT_TYPE};
use serde::Deserialize;
use serde_json::Value;
use tokio::sync::Mutex;

use crate::OAuth2Login;
use crate::rest::{
    MESSAGE_HINT, READ_TIMEOUT_SECONDS, Retries, SCOPE_HINT, code, is_transient, transport_error,
    without_secret,
};

/// Renewal starts this long before a token expires.
const RENEW_BEFORE_EXPIRY: Duration = Duration::from_secs(60);
/// The wait after a failed renewal.
const RETRY_AFTER: Duration = Duration::from_secs(10);

/// The number of earlier tokens that are kept out of errors.
const MAX_PREVIOUS: usize = 8;

/// More than any token answer.
const MAX_ANSWER_BYTES: usize = 1 << 20;

/// Gets a token on the first call, and renews it.
pub(crate) struct TokenSource {
    login: OAuth2Login,
    client: reqwest::Client,
    retry: RetryConfig,
    /// Held during a login, so that there is one at a time.
    logging_in: Mutex<()>,
    state: SyncMutex<State>,
    /// The last tokens, newest last.
    used: SyncMutex<Vec<String>>,
}

#[derive(Default)]
struct State {
    token: Option<Token>,
    /// Goes up with each login.
    version: usize,
    /// The version that the current token came with.
    changed_at: usize,
    /// The last version that the catalog refused.
    refused: usize,
    n_failed: usize,
    /// The error of the last login that failed.
    failed: Option<PolarsError>,
}

struct Token {
    text: String,
    /// `None` if the server does not tell.
    expiry: Option<Expiry>,
}

struct Expiry {
    renew_at: Instant,
    expires_at: Instant,
}

impl Token {
    fn is_expired(&self) -> bool {
        (self.expiry.as_ref()).is_some_and(|expiry| expiry.expires_at <= Instant::now())
    }
}

#[derive(Deserialize)]
struct TokenAnswer {
    access_token: String,
    token_type: Option<String>,
    /// Some servers send a string.
    expires_in: Option<Value>,
}

impl State {
    /// The token and its version, if `is_good` for its expiry.
    fn token(&self, is_good: impl Fn(&Expiry) -> bool) -> Option<(String, usize)> {
        let token = self.token.as_ref()?;
        let is_good = token.expiry.as_ref().is_none_or(is_good);
        is_good.then(|| (token.text.clone(), self.version))
    }

    fn set_failed(&mut self, e: PolarsError) {
        self.n_failed += 1;
        self.failed = Some(e);
    }

    /// The error of a login that failed after the first `n_failed`.
    fn failed_since(&self, n_failed: usize) -> Option<PolarsError> {
        self.failed.clone().filter(|_| self.n_failed > n_failed)
    }
}

impl TokenSource {
    pub(crate) fn new(login: OAuth2Login, client: reqwest::Client, retry: RetryConfig) -> Self {
        Self {
            login,
            client,
            retry,
            logging_in: Default::default(),
            state: Default::default(),
            used: Default::default(),
        }
    }

    /// The token, renewed if it expires soon, and its version.
    pub(crate) async fn token(&self) -> PolarsResult<(String, usize)> {
        let (n_failed, version) = {
            let state = self.state.lock().unwrap();
            (state.n_failed, state.version)
        };
        let fresh = || {
            let state = self.state.lock().unwrap();
            state.token(|expiry| expiry.renew_at > Instant::now())
        };
        let usable = || {
            let state = self.state.lock().unwrap();
            state.token(|expiry| expiry.expires_at > Instant::now())
        };
        if let Some(token) = fresh() {
            return Ok(token);
        }
        // One request logs in. The others wait only if they have to.
        let _guard = match (self.logging_in.try_lock(), usable()) {
            (Ok(guard), _) => guard,
            (Err(_), Some(token)) => return Ok(token),
            (Err(_), None) => self.logging_in.lock().await,
        };
        // One that came while this request waited may already be due for renewal.
        let came = || usable().filter(|(_, now)| *now != version);
        if let Some(token) = fresh().or_else(came) {
            return Ok(token);
        }
        // A login that failed while this request waited is not repeated.
        let failed = self.state.lock().unwrap().failed_since(n_failed);
        let result = match failed {
            Some(e) => Err(e),
            None => self.renew().await,
        };
        if let Err(e) = result {
            // After the login, which may have taken a while.
            let token = usable().ok_or_else(|| e.clone())?;
            if polars_config::config().verbose() {
                eprintln!("cannot renew the token of the catalog, retried soon: {e}");
            }
            let mut state = self.state.lock().unwrap();
            if let Some(expiry) = state.token.as_mut().and_then(|token| token.expiry.as_mut()) {
                expiry.renew_at = expiry.expires_at.min(Instant::now() + RETRY_AFTER);
            }
            return Ok(token);
        }
        let state = self.state.lock().unwrap();
        Ok(state.token(|_| true).unwrap())
    }

    /// Whether there is another token than the one at `version`, which was refused.
    pub(crate) async fn refresh(&self, version: usize) -> PolarsResult<bool> {
        let n_failed = {
            let mut state = self.state.lock().unwrap();
            state.refused = state.refused.max(version);
            state.n_failed
        };
        let _guard = self.logging_in.lock().await;
        {
            let state = self.state.lock().unwrap();
            // Another request has logged in since.
            if state.version != version {
                return Ok(state.changed_at > version);
            }
            if let Some(e) = state.failed_since(n_failed) {
                return Err(e);
            }
        }
        self.renew().await?;
        Ok(self.state.lock().unwrap().changed_at > version)
    }

    /// Logs in. The caller holds `logging_in`.
    async fn renew(&self) -> PolarsResult<()> {
        let result = self.log_in().await;
        self.store(result)
    }

    fn store(&self, result: PolarsResult<Token>) -> PolarsResult<()> {
        let mut state = self.state.lock().unwrap();
        let has_good = state.refused != state.version
            && state.token.as_ref().is_some_and(|old| !old.is_expired());
        let result = result.and_then(|token| {
            polars_ensure!(
                !(has_good && token.is_expired()),
                ComputeError: "the login server at {} sends a token that has expired", self.login.shown_uri()
            );
            Ok(token)
        });
        let token = match result {
            Ok(token) => token,
            Err(e) => {
                state.set_failed(e.clone());
                return Err(e);
            },
        };
        state.version += 1;
        if state
            .token
            .as_ref()
            .is_none_or(|old| old.text != token.text)
        {
            state.changed_at = state.version;
            let mut used = self.used.lock().unwrap();
            used.retain(|text| *text != token.text);
            // Requests in flight may still use an earlier one.
            let n_old = used.len().saturating_sub(MAX_PREVIOUS);
            used.drain(..n_old);
            used.push(token.text.clone());
        }
        state.token = Some(token);
        Ok(())
    }

    fn form(&self) -> String {
        let OAuth2Login {
            client_id,
            client_secret,
            scope,
            ..
        } = &self.login;
        let mut form = url::form_urlencoded::Serializer::new(String::new());
        form.append_pair("grant_type", "client_credentials");
        if let Some(client_id) = client_id {
            form.append_pair("client_id", client_id);
        }
        form.append_pair("client_secret", client_secret);
        if let Some(scope) = scope {
            form.append_pair("scope", scope);
        }
        form.finish()
    }

    async fn log_in(&self) -> PolarsResult<Token> {
        let server_uri = self.login.shown_uri();
        let form = self.form();
        // For the whole answer, as other requests wait for it.
        let timeouts = HttpTimeouts::from_env_or_read(READ_TIMEOUT_SECONDS);
        let timeout = timeouts.request.or(timeouts.read);
        let mut retries = Retries::new(&self.retry);
        let (start, status, body) = loop {
            let start = Instant::now();
            let mut request = (self.client.post(self.login.server_uri.as_str()))
                .header(ACCEPT, "application/json")
                .header(CONTENT_TYPE, "application/x-www-form-urlencoded")
                .body(form.clone());
            if let Some(timeout) = timeout {
                request = request.timeout(timeout);
            }
            let answer = async {
                let mut response = request.send().await?;
                let status = response.status();
                let mut body = vec![];
                while body.len() < MAX_ANSWER_BYTES {
                    match response.chunk().await {
                        Ok(Some(chunk)) => body.extend_from_slice(&chunk),
                        Ok(None) => break,
                        // The status tells enough.
                        Err(_) if !status.is_success() => break,
                        Err(e) => return Err(e),
                    }
                }
                reqwest::Result::Ok((status, body))
            };
            match answer.await {
                Ok((status, _)) if is_transient(status) && retries.may_retry() => {},
                Ok((status, body)) => break (start, status, body),
                Err(e) if retries.may_retry() && !e.is_connect() && !e.is_timeout() => {},
                Err(e) => polars_bail!(
                    ComputeError: "cannot reach the login server at {server_uri}: {}", self.redact(&transport_error(e))
                ),
            }
            retries.wait().await;
        };
        polars_ensure!(
            !status.is_redirection(),
            ComputeError: "the login server at {server_uri} redirects to another address (status {}). Use that address if you trust it.",
            status.as_u16()
        );
        if !status.is_success() {
            let answer = serde_json::from_slice::<Value>(&body).unwrap_or_default();
            // The text of the server may quote the secret.
            let text = |key: &str| Some(self.redact(answer[key].as_str()?));
            let description = text("error_description");
            if polars_config::config().verbose_sensitive()
                && let Some(description) = &description
            {
                eprintln!("login server at {server_uri}: {description}");
            }
            let is_down = status.is_server_error() || is_transient(status);
            let what = match is_down {
                true => "cannot answer",
                false => "refuses the login",
            };
            let error = polars_err!(
                ComputeError: "the login server at {server_uri} {what} (status {}{})",
                status.as_u16(), code(text("error").as_deref())
            );
            let hints = [
                (self.login.scope.is_none() && !is_down).then_some(SCOPE_HINT),
                description.map(|_| MESSAGE_HINT),
            ];
            let hints = hints.into_iter().flatten().collect::<Vec<_>>();
            return Err(match hints.is_empty() {
                true => error,
                false => error.with_hint(hints.join(" ")),
            });
        }
        // The error of the parser may quote the answer.
        let answer = serde_json::from_slice::<TokenAnswer>(&body).ok();
        let is_usable = |answer: &TokenAnswer| {
            // Some servers write `BearerToken`.
            let is_bearer = |kind: &String| {
                ["bearer", "bearertoken"].contains(&kind.to_ascii_lowercase().as_str())
            };
            crate::is_token(&answer.access_token)
                && answer.token_type.as_ref().is_none_or(is_bearer)
        };
        let Some(answer) = answer.filter(is_usable) else {
            polars_bail!(
                ComputeError: "the login server at {server_uri} sends no token that Polars can use"
            );
        };
        let seconds = answer.expires_in.and_then(|seconds| match seconds {
            Value::String(seconds) => seconds.parse().ok(),
            seconds => seconds.as_f64(),
        });
        // A server that sends 0 does not tell.
        let expiry = (seconds.and_then(|seconds| Duration::try_from_secs_f64(seconds).ok()))
            .filter(|valid_for| !valid_for.is_zero())
            .and_then(|valid_for| {
                let until_renewal = valid_for.saturating_sub(RENEW_BEFORE_EXPIRY);
                Some(Expiry {
                    // A short one is used for half its time.
                    renew_at: start.checked_add(until_renewal.max(valid_for / 2))?,
                    expires_at: start.checked_add(valid_for)?,
                })
            });
        Ok(Token {
            text: answer.access_token,
            expiry,
        })
    }

    /// `text` without the secrets of the login.
    pub(crate) fn redact(&self, text: &str) -> String {
        let mut text = without_secret(text, &self.login.client_secret, "<secret>");
        // The address may have a key. A short value could be a part of any word.
        let query = self.login.server_uri.split_once('?').map_or("", |(_, q)| q);
        let raw = (query.split('&')).map(|part| {
            part.split_once('=')
                .map_or(part, |(_, value)| value)
                .to_string()
        });
        let decoded = url::form_urlencoded::parse(query.as_bytes())
            .map(|(name, value)| if value.is_empty() { name } else { value }.into_owned());
        let mut values: Vec<String> = (raw.chain(decoded).chain([query.to_string()]))
            .filter(|value| value.len() >= 8)
            .collect();
        // Longest first, as one may contain another.
        values.sort_by_key(|value| std::cmp::Reverse(value.len()));
        for value in values {
            text = without_secret(&text, &value, "<query>");
        }
        let used = self.used.lock().unwrap();
        (used.iter()).fold(text, |text, token| without_secret(&text, token, "<token>"))
    }

    pub(crate) fn login(&self) -> &OAuth2Login {
        &self.login
    }
}

#[cfg(test)]
mod tests {
    use polars_async::ASYNC;

    use super::*;
    use crate::Login;
    use crate::rest::new_client;

    /// With a token that is due for renewal, and no server to renew it.
    fn source(expires_in: u64) -> TokenSource {
        let login = Login::oauth2("http://127.0.0.1:1", None, "secret".to_string(), None);
        let Ok(Login::OAuth2(login)) = login else {
            unreachable!()
        };
        let client = new_client(&login.server_uri, true, false).unwrap();
        let mut source = TokenSource::new(login, client, Default::default());
        let now = Instant::now();
        *source.state.get_mut().unwrap() = State {
            token: Some(Token {
                text: "old".to_string(),
                expiry: Some(Expiry {
                    renew_at: now,
                    expires_at: now + Duration::from_secs(expires_in),
                }),
            }),
            version: 2,
            changed_at: 2,
            ..Default::default()
        };
        source
    }

    #[test]
    fn failed_renewal() {
        let token = |expires_in| ASYNC.block_on(async move { source(expires_in).token().await });
        assert_eq!(token(3600).unwrap(), ("old".to_string(), 2));
        assert!(token(0).is_err());
    }

    #[test]
    fn one_renewal_for_refusals_at_once() {
        let refresh = |version| ASYNC.block_on(async move { source(3600).refresh(version).await });
        assert!(refresh(1).unwrap());
        assert!(refresh(2).is_err());
    }

    #[test]
    fn secrets_in_the_address() {
        let mut source = source(0);
        for (query, text) in [
            (
                "a=1&key=sample%20value",
                "sample%20value sample+value sample value",
            ),
            ("sample-key==", "sample-key=="),
            ("t=tenant01&key=tenant01%3Asample", "tenant01:sample"),
        ] {
            source.login.server_uri = format!("https://h/t?{query}").into();
            assert!(!source.redact(text).contains("sample"));
        }
        source.login.server_uri = "https://h/t?".into();
        assert_eq!(source.redact("status 401"), "status 401");
    }

    fn new_token(expires_in: u64) -> PolarsResult<Token> {
        let now = Instant::now();
        let expiry = Expiry {
            renew_at: now,
            expires_at: now + Duration::from_secs(expires_in),
        };
        Ok(Token {
            text: "new".to_string(),
            expiry: Some(expiry),
        })
    }

    #[test]
    fn expired_new_token() {
        for (old_expires_in, is_refused, text) in
            [(3600, false, "old"), (3600, true, "new"), (0, false, "new")]
        {
            let source = source(old_expires_in);
            source.state.lock().unwrap().refused = if is_refused { 2 } else { 1 };
            let result = source.store(new_token(0));
            assert_eq!(result.is_err(), text == "old");
            let state = source.state.lock().unwrap();
            assert_eq!(state.token.as_ref().unwrap().text, text);
        }
    }

    #[test]
    fn token_of_another_request() {
        ASYNC.block_on(async {
            let source = source(0);
            let guard = source.logging_in.lock().await;
            let other = async {
                source.store(new_token(3600)).unwrap();
                drop(guard);
            };
            // The first one waits for the other.
            let (result, ()) = tokio::join!(biased; source.token(), other);
            assert_eq!(result.unwrap(), ("new".to_string(), 3));
            assert_eq!(source.state.lock().unwrap().n_failed, 0);
        });
    }

    #[test]
    fn refusal_during_a_renewal() {
        ASYNC.block_on(async {
            let source = source(3600);
            let guard = source.logging_in.lock().await;
            let renewal = async {
                source.store(new_token(0)).unwrap();
                drop(guard);
            };
            // The first one waits for the renewal.
            let (has_other, ()) = tokio::join!(biased; source.refresh(2), renewal);
            assert!(has_other.unwrap());
        });
    }

    #[test]
    fn failure_of_another_request() {
        ASYNC.block_on(async {
            let source = source(0);
            let guard = source.logging_in.lock().await;
            let other = async {
                let e = polars_err!(ComputeError: "of another request");
                source.state.lock().unwrap().set_failed(e);
                drop(guard);
            };
            // The first one waits for the other.
            let (result, ()) = tokio::join!(biased; source.token(), other);
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("of another request")
            );
            let e = source.token().await.unwrap_err();
            assert!(!e.to_string().contains("of another request"));
        });
    }
}
