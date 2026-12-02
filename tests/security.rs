// Author: support@lituus.io
// Copyright: lituus-io, all rights reserved
//
//! Security tests for credential handling on private-source crawls.
//!
//! Covers the credential-leak defenses: redirects (the fetcher follows them
//! itself and sends no credential of any kind once a hop leaves the origin the
//! request was issued for), scoping (host-scoped tokens are never sent
//! off-host) and persistence (canonicalization drops URL userinfo before it is
//! stored or logged).
#![cfg(feature = "http")]

#[path = "support/http_site.rs"]
mod support;

use link_r::auth::{AuthProvider, Credential, StaticTokenAuth};
use link_r::fetch::{FetchOptions, Fetcher, HttpFetcher};
use link_r::resource::Resource;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::mpsc;
use std::thread;
use url::Url;

/// Accept one HTTP/1.1 connection, capture whether it carried an `Authorization`
/// header, send `response`, and report the capture over `tx`.
fn serve_once(listener: TcpListener, response: String, tx: mpsc::Sender<bool>) {
    thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
            let mut buf = [0u8; 4096];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).to_lowercase();
            let had_auth = req.contains("authorization:");
            let _ = stream.write_all(response.as_bytes());
            let _ = stream.flush();
            let _ = tx.send(had_auth);
        } else {
            let _ = tx.send(false);
        }
    });
}

#[tokio::test]
async fn authorization_is_stripped_on_cross_host_redirect() {
    // Two listeners on loopback; the client reaches the first via the "localhost"
    // hostname and is redirected to the second via "127.0.0.1" — a host change, so
    // the Authorization header must not be on the second request.
    let a = TcpListener::bind("127.0.0.1:0").unwrap();
    let b = TcpListener::bind("127.0.0.1:0").unwrap();
    let a_port = a.local_addr().unwrap().port();
    let b_port = b.local_addr().unwrap().port();

    let (tx_a, rx_a) = mpsc::channel();
    let (tx_b, rx_b) = mpsc::channel();
    serve_once(
        a,
        format!("HTTP/1.1 301 Moved Permanently\r\nLocation: http://127.0.0.1:{b_port}/t\r\nContent-Length: 0\r\n\r\n"),
        tx_a,
    );
    serve_once(
        b,
        "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n\r\nok".to_string(),
        tx_b,
    );

    // An *unscoped* bearer token, so this tests the redirect rule alone (the
    // scoped-token defense is tested separately).
    let fetcher = HttpFetcher::new(StaticTokenAuth::bearer("SUPER-SECRET-PAT")).unwrap();
    let resource = Resource::new(Url::parse(&format!("http://localhost:{a_port}/")).unwrap());
    let fetched = fetcher.fetch(&resource, FetchOptions::default()).await;
    assert!(fetched.is_ok(), "redirect should be followed: {fetched:?}");

    let a_had_auth = rx_a
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    let b_had_auth = rx_b
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    assert!(a_had_auth, "the original host must receive the token");
    assert!(
        !b_had_auth,
        "the token must NOT survive a cross-host redirect"
    );
}

#[test]
fn scoped_token_withheld_from_foreign_host() {
    // Application-layer defense: a token scoped to one host yields no credential
    // for any other host, so an in-scope-by-config link to a foreign host cannot
    // exfiltrate it.
    let auth = StaticTokenAuth::bearer_scoped("SECRET", "github.com");
    let foreign = Resource::new(Url::parse("https://raw.githubusercontent.com/x").unwrap());
    assert!(matches!(auth.credential(&foreign), Credential::Anonymous));
    let home = Resource::new(Url::parse("https://github.com/o/r").unwrap());
    assert!(matches!(auth.credential(&home), Credential::Bearer(_)));
}

#[test]
fn token_is_never_in_debug_output() {
    let secret = "ghp_TopSecretValue123";
    let auth = StaticTokenAuth::bearer_scoped(secret, "github.com");
    assert!(!format!("{auth:?}").contains(secret));
    let fetcher = HttpFetcher::new(auth).unwrap();
    assert!(!format!("{fetcher:?}").contains(secret));
}

// The other tests in this file need only `http`; this one drives the facade,
// which exists only under `crawl`. Gating the single test rather than the whole
// file keeps the credential-leak coverage alive for narrower feature sets.
#[cfg(feature = "crawl")]
#[tokio::test]
async fn persisted_index_never_contains_url_userinfo() {
    // A crawl URL carrying `user:password@` must have its credentials dropped by
    // canonicalization before the URL is stored — the saved index bytes must not
    // contain the password.
    use link_r::facade::LinkIndex;
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("kb.lnkr");

    // Drive one document with a userinfo-bearing URL through the public builder.
    let mut idx = LinkIndex::in_memory().unwrap();
    // The in-memory helper isn't public, so exercise it via a tiny manual upsert
    // through the index builder API.
    use link_r::index::{Document, IndexBuilder};
    use link_r::metric::Metric;
    use link_r::resource::ResourceKind;
    let mut builder = IndexBuilder::new(1, Metric::Cosine, 0);
    builder
        .upsert(Document {
            url: Url::parse("https://alice:hunter2@secret.dev/docs/a").unwrap(),
            kind: ResourceKind::Html,
            content_hash: 1,
            title: None,
            snippet: "s".into(),
            lang: None,
            tags: Default::default(),
            terms: vec!["term".into()],
            vector: vec![1.0],
            edges: Vec::new(),
            fetched_at_ms: 0,
            etag: None,
            pinned: false,
        })
        .unwrap();
    builder.save(&path).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    let haystack = String::from_utf8_lossy(&bytes);
    assert!(
        !haystack.contains("hunter2"),
        "index must not persist URL password"
    );
    assert!(
        !haystack.contains("alice:hunter2"),
        "index must not persist URL userinfo"
    );
    let _ = &mut idx;
}

fn at(url: &str) -> Resource {
    Resource::new(Url::parse(url).unwrap())
}

/// Nothing in HTTP marks a custom header as a credential, so a client that
/// follows redirects itself forwards `x-api-key` to wherever a page points --
/// `reqwest` strips only `Authorization`. The fetcher follows redirects itself
/// and applies one rule to every kind of credential.
#[tokio::test]
async fn a_custom_header_credential_does_not_survive_a_cross_host_redirect() {
    let home = support::Site::start();
    let foreign = support::Site::start();
    foreign.set("/t", support::Route::body("text/plain", "ok"));
    home.set("/", support::Route::redirect(&foreign.url("/t")));

    let fetcher = HttpFetcher::new(StaticTokenAuth::header("x-api-key", "SUPER-SECRET")).unwrap();
    let start = at(&home.url("/"));
    let got = fetcher
        .fetch(&start, FetchOptions::default())
        .await
        .unwrap();
    // The redirect was followed, and the final location is reported.
    assert_eq!(
        got.meta.final_url.as_ref().map(Url::as_str),
        Some(foreign.url("/t").as_str())
    );

    let first = &home.seen()[0];
    assert!(
        first.head.contains("x-api-key: super-secret"),
        "{}",
        first.head
    );
    let second = &foreign.seen()[0];
    assert!(!second.has_header("x-api-key"), "leaked: {}", second.head);
    assert!(!second.head.contains("super-secret"));
}

/// The rule is about leaving the origin, not about redirects as such: a
/// redirect within the origin keeps its credential (a private site that
/// redirects `/docs` to `/docs/` must keep working), and it is restored if a
/// chain returns to the origin.
#[tokio::test]
async fn a_credential_follows_a_same_origin_redirect_and_returns_with_the_chain() {
    let home = support::Site::start();
    let foreign = support::Site::start();
    home.set("/docs", support::Route::redirect("/docs/"))
        .set("/docs/", support::Route::redirect(&foreign.url("/bounce")))
        .set("/final", support::Route::body("text/plain", "ok"));
    foreign.set("/bounce", support::Route::redirect(&home.url("/final")));

    for auth in [
        StaticTokenAuth::bearer("SECRET-TOKEN"),
        StaticTokenAuth::header("x-api-key", "SECRET-TOKEN"),
    ] {
        home.clear_seen();
        foreign.clear_seen();
        let fetcher = HttpFetcher::new(auth).unwrap();
        fetcher
            .fetch(&at(&home.url("/docs")), FetchOptions::default())
            .await
            .unwrap();
        let home_seen = home.seen();
        assert_eq!(
            home_seen
                .iter()
                .map(|s| s.path.as_str())
                .collect::<Vec<_>>(),
            vec!["/docs", "/docs/", "/final"]
        );
        assert!(home_seen.iter().all(|s| s.head.contains("secret-token")));
        assert!(foreign
            .seen()
            .iter()
            .all(|s| !s.head.contains("secret-token")));
    }
}

/// A scoped credential is not sent to a foreign host the fetcher is asked for
/// directly (a link followed by the crawl), header and bearer alike.
#[tokio::test]
async fn scoped_credentials_never_reach_a_foreign_host() {
    let foreign = support::Site::start();
    foreign.set("/t", support::Route::body("text/plain", "ok"));
    for auth in [
        StaticTokenAuth::bearer_scoped("SECRET-TOKEN", "docs.example.com"),
        StaticTokenAuth::header_scoped("x-api-key", "SECRET-TOKEN", "docs.example.com"),
    ] {
        foreign.clear_seen();
        let fetcher = HttpFetcher::new(auth).unwrap();
        fetcher
            .fetch(&at(&foreign.url("/t")), FetchOptions::default())
            .await
            .unwrap();
        let seen = foreign.seen();
        assert_eq!(seen.len(), 1);
        assert!(!seen[0].head.contains("secret-token"), "{}", seen[0].head);
        assert!(!seen[0].has_header("authorization") && !seen[0].has_header("x-api-key"));
    }
}

/// A redirect loop ends in an error after a bounded number of requests, and a
/// redirect to a non-HTTP scheme is not followed at all.
#[tokio::test]
async fn redirects_are_bounded_and_stay_on_http() {
    let site = support::Site::start();
    site.set("/loop", support::Route::redirect("/loop"))
        .set("/file", support::Route::redirect("file:///etc/passwd"));
    let fetcher = HttpFetcher::new(link_r::AnonymousAuth).unwrap();

    let err = fetcher
        .fetch(&at(&site.url("/loop")), FetchOptions::default())
        .await
        .unwrap_err();
    assert!(err.to_string().contains("redirects"), "{err}");
    assert_eq!(site.seen().len(), 6, "the first request and five redirects");

    site.clear_seen();
    let err = fetcher
        .fetch(&at(&site.url("/file")), FetchOptions::default())
        .await
        .unwrap_err();
    assert!(
        matches!(err, link_r::Error::Http { status: 302, .. }),
        "{err}"
    );
    assert_eq!(site.seen().len(), 1);
}

/// How each status reaches the caller. The refresh retention policy is built
/// on these distinctions, and it was wrong while a `404` arrived as a generic
/// `Http` error.
#[tokio::test]
async fn each_status_maps_to_its_own_error() {
    use link_r::Error;
    let site = support::Site::start();
    for status in [401, 403, 404, 410, 429, 500, 503] {
        site.set(&format!("/{status}"), support::Route::status(status));
    }
    site.set(
        "/etag",
        support::Route::body("text/plain", "ok").with_etag("\"v1\""),
    );
    let fetcher = HttpFetcher::new(link_r::AnonymousAuth).unwrap();
    let fetch = |path: &str, inm: Option<&'static str>| {
        let resource = at(&site.url(path));
        let fetcher = &fetcher;
        async move {
            let opts = FetchOptions {
                if_none_match: inm,
                ..FetchOptions::default()
            };
            fetcher.fetch(&resource, opts).await.map(|f| f.meta.status)
        }
    };
    assert!(matches!(
        fetch("/401", None).await,
        Err(Error::Unauthenticated { .. })
    ));
    assert!(matches!(
        fetch("/403", None).await,
        Err(Error::PermissionDenied { .. })
    ));
    assert!(matches!(
        fetch("/404", None).await,
        Err(Error::NotFound { .. })
    ));
    assert!(matches!(
        fetch("/missing", None).await,
        Err(Error::NotFound { .. })
    ));
    assert!(matches!(
        fetch("/410", None).await,
        Err(Error::Http { status: 410, .. })
    ));
    assert!(matches!(
        fetch("/429", None).await,
        Err(Error::RateLimited { .. })
    ));
    assert!(matches!(
        fetch("/500", None).await,
        Err(Error::Http { status: 500, .. })
    ));
    assert!(matches!(
        fetch("/503", None).await,
        Err(Error::Http { status: 503, .. })
    ));
    assert!(matches!(
        fetch("/etag", Some("\"v1\"")).await,
        Err(Error::NotModified { .. })
    ));
    assert!(matches!(fetch("/etag", Some("\"v0\"")).await, Ok(200)));
    assert!(matches!(fetch("/etag", None).await, Ok(200)));
}
