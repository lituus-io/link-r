// Author: support@lituus.io
// Copyright: lituus-io, all rights reserved
//
//! The HTTP(S) fetcher (rustls), generic over a consumer-injected [`AuthProvider`].
//!
//! This is where async auth refresh flows through the GAT [`Fetcher`] unboxed:
//! `needs_refresh()` (atomic) → maybe `refresh().await` (the only async auth step)
//! → `credential()` (sync, lock-free) → apply header → GET.

use crate::auth::{AuthProvider, Credential};
use crate::error::{Error, Result};
use crate::fetch::{FetchMeta, FetchOptions, Fetched, Fetcher};
use crate::payload::DocPayload;
use crate::resource::{Resource, ResourceKind};
use bytes::BytesMut;
use compact_str::CompactString;
use futures::StreamExt;
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, ETAG, IF_NONE_MATCH, LOCATION, USER_AGENT};
use std::time::{Duration, Instant};

/// Default User-Agent sent with crawl requests.
pub(crate) const DEFAULT_UA: &str = concat!("link-r/", env!("CARGO_PKG_VERSION"));
/// Connection-establishment timeout for the default client.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// Whole-request timeout (headers + body) for the default client.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Maximum redirects followed for one fetch before erroring.
const MAX_REDIRECTS: usize = 5;

/// An HTTP(S) fetcher over `reqwest` + rustls.
#[derive(Debug)]
pub struct HttpFetcher<A: AuthProvider> {
    client: reqwest::Client,
    auth: A,
    user_agent: CompactString,
    /// Whether this fetcher follows redirects itself (the default client does
    /// not). A caller-provided client keeps its own redirect policy.
    follow_redirects: bool,
}

/// The client [`HttpFetcher::new`] builds: rustls, connect/request timeouts,
/// and **no** redirect following -- the fetcher follows redirects itself so it
/// can decide, hop by hop, whether a credential may be sent (see
/// [`HttpFetcher`]). Built once per facade index and reused (its connection
/// pool and TLS configuration with it) across runs.
pub(crate) fn default_client() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .user_agent(DEFAULT_UA)
        .connect_timeout(CONNECT_TIMEOUT)
        .timeout(REQUEST_TIMEOUT)
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| Error::backend("reqwest", e.to_string()))
}

impl<A: AuthProvider> HttpFetcher<A> {
    /// Build a fetcher with a default client: rustls, a bounded redirect policy,
    /// and connect/request timeouts.
    ///
    /// # Errors
    /// Returns [`Error::Backend`] if the HTTP client cannot be constructed.
    pub fn new(auth: A) -> Result<Self> {
        let client = default_client()?;
        Ok(Self::with_default_client(client, auth))
    }

    /// Build over a client from [`default_client`] (one that follows no
    /// redirects), so this fetcher follows them under its own credential rule.
    #[must_use]
    pub(crate) fn with_default_client(client: reqwest::Client, auth: A) -> Self {
        Self {
            client,
            auth,
            user_agent: CompactString::from(DEFAULT_UA),
            follow_redirects: true,
        }
    }

    /// Build with a caller-provided client (e.g. custom timeouts/proxy).
    ///
    /// The client's own redirect policy applies, and with it the client's own
    /// handling of credentials across a redirect: `reqwest` drops
    /// `Authorization` when the host changes but forwards a custom header
    /// credential unchanged. Scope such a credential to its host
    /// ([`crate::StaticTokenAuth::header_scoped`]) or build the client with
    /// `redirect(Policy::none())`.
    #[must_use]
    pub fn with_client(client: reqwest::Client, auth: A) -> Self {
        Self {
            client,
            auth,
            user_agent: CompactString::from(DEFAULT_UA),
            follow_redirects: false,
        }
    }

    /// Override the User-Agent.
    #[must_use]
    pub fn user_agent(mut self, ua: impl Into<CompactString>) -> Self {
        self.user_agent = ua.into();
        self
    }
}

/// Whether two URLs share scheme-default port and host: the test `reqwest`
/// applies before forwarding `Authorization` across a redirect, applied here
/// to every kind of credential.
fn same_origin(a: &url::Url, b: &url::Url) -> bool {
    a.host_str() == b.host_str() && a.port_or_known_default() == b.port_or_known_default()
}

/// Where a redirect response points, if it is one this fetcher follows: a
/// `301`/`302`/`303`/`307`/`308` whose `Location` resolves to an `http(s)` URL.
fn redirect_target(resp: &reqwest::Response) -> Option<url::Url> {
    if !matches!(resp.status().as_u16(), 301 | 302 | 303 | 307 | 308) {
        return None;
    }
    let location = resp.headers().get(LOCATION)?.to_str().ok()?;
    let next = resp.url().join(location).ok()?;
    matches!(next.scheme(), "http" | "https").then_some(next)
}

fn map_reqwest(e: &reqwest::Error, started: Instant) -> Error {
    if e.is_timeout() {
        Error::Timeout {
            duration_ms: started.elapsed().as_millis() as u64,
        }
    } else {
        Error::backend("reqwest", e.to_string())
    }
}

/// A body-stream error that can be turned into a crate [`Error`], carrying the
/// request start so a timeout mid-body reports a real elapsed duration. Static
/// dispatch keeps [`collect_capped`] free of `dyn`.
trait StreamErr {
    fn into_error(self, started: Instant) -> Error;
}

impl StreamErr for reqwest::Error {
    fn into_error(self, started: Instant) -> Error {
        map_reqwest(&self, started)
    }
}

#[cfg(test)]
impl StreamErr for std::convert::Infallible {
    fn into_error(self, _started: Instant) -> Error {
        match self {}
    }
}

/// Drain a byte stream into contiguous `Bytes`, enforcing an incremental size cap
/// so a chunked response (no `Content-Length`) cannot bypass `max_bytes`. Factored
/// out for direct unit testing over any chunk stream.
async fn collect_capped<S, E>(
    mut stream: S,
    hint: Option<u64>,
    max: Option<u64>,
    status: u16,
    started: Instant,
) -> Result<bytes::Bytes>
where
    S: futures::Stream<Item = std::result::Result<bytes::Bytes, E>> + Unpin,
    E: StreamErr,
{
    // Pre-size to the smaller of the length hint and the cap, so a hostile hint
    // can't force a huge allocation.
    let cap = match (hint, max) {
        (Some(h), Some(m)) => h.min(m),
        (Some(h), None) => h,
        (None, _) => 0,
    };
    let cap = usize::try_from(cap).unwrap_or(0).min(1 << 20);
    let mut body = BytesMut::with_capacity(cap);
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| e.into_error(started))?;
        if let Some(max) = max {
            if body.len() as u64 + chunk.len() as u64 > max {
                return Err(Error::http(status, format!("body exceeds max {max} bytes")));
            }
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body.freeze())
}

impl<A: AuthProvider> Fetcher for HttpFetcher<A> {
    type FetchFuture<'a>
        = impl std::future::Future<Output = Result<Fetched<'a>>> + Send + 'a
    where
        Self: 'a;

    fn fetch<'a>(
        &'a self,
        resource: &'a Resource,
        opts: FetchOptions<'a>,
    ) -> Self::FetchFuture<'a> {
        async move {
            let started = Instant::now();
            // The only async auth step — its concrete future keeps this unboxed.
            if self.auth.needs_refresh() {
                self.auth.refresh().await?;
            }

            let ua = opts.user_agent.unwrap_or(self.user_agent.as_str());
            // Redirects are followed here, not by the client, so that every
            // hop is a fresh decision about the credential: it is sent only
            // while the request stays on the origin it was issued for, and
            // only if the provider grants one for that hop's URL. Nothing in
            // HTTP marks a custom header as a credential, so a client that
            // follows redirects itself forwards one to wherever a page points.
            let mut hop: Option<Resource> = None;
            let mut hops = 0;
            let resp = loop {
                let target = hop.as_ref().unwrap_or(resource);
                let mut req = self.client.get(target.url.clone()).header(USER_AGENT, ua);
                if same_origin(&target.url, &resource.url) {
                    match self.auth.credential(target) {
                        Credential::Bearer(token) => {
                            req = req.header(AUTHORIZATION, format!("Bearer {token}"));
                        }
                        Credential::Header { name, value } => {
                            req = req.header(name, value.as_ref());
                        }
                        Credential::Anonymous | Credential::Presigned => {}
                    }
                }
                if let Some(etag) = opts.if_none_match {
                    req = req.header(IF_NONE_MATCH, etag);
                }
                let resp = req.send().await.map_err(|e| map_reqwest(&e, started))?;
                if !self.follow_redirects {
                    break resp;
                }
                let Some(next) = redirect_target(&resp) else {
                    break resp;
                };
                hops += 1;
                if hops > MAX_REDIRECTS {
                    return Err(Error::http(
                        resp.status().as_u16(),
                        format!("more than {MAX_REDIRECTS} redirects from {}", resource.url),
                    ));
                }
                hop = Some(Resource::new(next));
            };
            let status = resp.status().as_u16();
            match status {
                304 => return Err(Error::not_modified(resource.url.as_str())),
                401 => return Err(Error::unauthenticated(resource.url.as_str())),
                403 => return Err(Error::permission_denied(resource.url.as_str())),
                // A definite absence, distinct from the other 4xx answers: the
                // refresh retention policy evicts on it, and it used to arrive
                // as a generic `Http` error that nothing matched.
                404 => return Err(Error::not_found(resource.url.as_str())),
                429 => return Err(rate_limited(&resp)),
                // A redirect this fetcher would not follow (no usable
                // `Location`, or one that leaves http/https) is a failure,
                // not a page with an empty body.
                s if self.follow_redirects && (300..400).contains(&s) => {
                    return Err(Error::http(
                        s,
                        format!("unfollowable redirect from {}", resource.url),
                    ));
                }
                s if s >= 400 => {
                    return Err(Error::http(s, resource.url.as_str()));
                }
                _ => {}
            }

            // The URL after any redirects reqwest followed; only surfaced when it
            // actually differs, so the crawler keys/scopes on the real location.
            let final_url = (resp.url() != &resource.url).then(|| resp.url().clone());
            let classify_path = resp.url().path().to_owned();

            // Header first, refined by the path: a generic `text/plain` (the
            // answer raw.githubusercontent gives for everything) yields to a
            // more specific extension, while a real header claim stands.
            let kind = resp
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .map_or(ResourceKind::Unknown, ResourceKind::from_content_type)
                .refine_with_path(&classify_path);

            let etag = resp
                .headers()
                .get(ETAG)
                .and_then(|v| v.to_str().ok())
                .map(CompactString::from);

            // Enforce max_bytes early via Content-Length when present, then stream
            // the body with an incremental cap so a chunked response can't bypass it.
            let hint = resp.content_length();
            if let (Some(max), Some(len)) = (opts.max_bytes, hint) {
                if len > max {
                    return Err(Error::http(status, format!("body {len} exceeds max {max}")));
                }
            }
            let bytes =
                collect_capped(resp.bytes_stream(), hint, opts.max_bytes, status, started).await?;

            Ok(Fetched {
                meta: FetchMeta {
                    kind,
                    etag,
                    status,
                    final_url,
                },
                payload: DocPayload::Owned(bytes),
            })
        }
    }
}

/// Floor and ceiling for a server-suggested retry delay. The ceiling keeps a
/// hostile or misconfigured `Retry-After: <far future date>` from parking a
/// refresh for hours; the crawl loop applies its own tighter clamp on top.
const RETRY_AFTER_MIN_MS: u64 = 1_000;
const RETRY_AFTER_MAX_MS: u64 = 300_000;

fn rate_limited(resp: &reqwest::Response) -> Error {
    // Retry-After in either RFC 9110 form, else x-ratelimit-reset (epoch
    // seconds); clamped into a sane window.
    let now_ms = graph_r::fsio::now_ms();
    let header = |name: &str| resp.headers().get(name).and_then(|v| v.to_str().ok());
    let retry_after_ms = header("retry-after")
        .and_then(|v| objstore_r::net::retry_after(v, now_ms))
        .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
        .or_else(|| {
            header("x-ratelimit-reset")
                .and_then(|s| s.trim().parse::<u64>().ok())
                .map(|epoch_s| epoch_s.saturating_mul(1000).saturating_sub(now_ms))
        })
        .unwrap_or(RETRY_AFTER_MIN_MS)
        .clamp(RETRY_AFTER_MIN_MS, RETRY_AFTER_MAX_MS);
    Error::rate_limited(retry_after_ms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::AnonymousAuth;

    #[test]
    fn constructs_with_anonymous_auth() {
        let fetcher = HttpFetcher::new(AnonymousAuth).unwrap();
        assert_eq!(fetcher.user_agent, CompactString::from(DEFAULT_UA));
    }

    #[test]
    fn user_agent_override() {
        let fetcher = HttpFetcher::new(AnonymousAuth)
            .unwrap()
            .user_agent("my-bot/1.0");
        assert_eq!(fetcher.user_agent, "my-bot/1.0");
    }

    fn chunks(
        parts: &[&[u8]],
    ) -> impl futures::Stream<Item = std::result::Result<bytes::Bytes, std::convert::Infallible>>
    {
        let owned: Vec<_> = parts
            .iter()
            .map(|p| Ok(bytes::Bytes::copy_from_slice(p)))
            .collect();
        futures::stream::iter(owned)
    }

    #[tokio::test]
    async fn collect_capped_under_cap_passes() {
        let started = Instant::now();
        let out = collect_capped(
            chunks(&[b"hello ", b"world"]),
            None,
            Some(1024),
            200,
            started,
        )
        .await
        .unwrap();
        assert_eq!(&out[..], b"hello world");
    }

    #[tokio::test]
    async fn collect_capped_over_cap_errors_without_length_hint() {
        // The chunked-bypass regression: no length hint, cap exceeded mid-stream.
        let started = Instant::now();
        let err = collect_capped(
            chunks(&[b"aaaa", b"bbbb", b"cccc"]),
            None,
            Some(8),
            200,
            started,
        )
        .await
        .unwrap_err();
        match err {
            Error::Http { status, .. } => assert_eq!(status, 200),
            other => panic!("expected Http cap error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn collect_capped_no_max_reads_all() {
        let started = Instant::now();
        let out = collect_capped(chunks(&[b"a", b"b", b"c"]), Some(3), None, 200, started)
            .await
            .unwrap();
        assert_eq!(&out[..], b"abc");
    }
}
