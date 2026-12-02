// Author: support@lituus.io
// Copyright: lituus-io, all rights reserved
//
//! The refresh retention policy and crawl freshness, through the real HTTP
//! fetcher against a loopback site.
//!
//! These exist because the same behaviour passed its mock-fetcher tests while
//! being wrong over HTTP: a `404` arrived as a generic `Http` error that the
//! eviction path did not match, so dead pages were kept forever, while `401`
//! and `403` were evicted -- one lapsed token could empty a private index.

#![cfg(feature = "crawl")]

#[path = "support/http_site.rs"]
mod support;

use link_r::facade::LinkIndex;
use std::collections::HashMap;
use std::time::Duration;
use support::{Route, Site};

/// `/kb` linking to four children, all live.
fn site() -> Site {
    let site = Site::start();
    site.set(
        "/kb",
        Route::html("root", &["/kb/a", "/kb/b", "/kb/c", "/kb/d"]),
    );
    for (path, title) in [
        ("/kb/a", "alpha"),
        ("/kb/b", "bravo"),
        ("/kb/c", "charlie"),
        ("/kb/d", "delta"),
    ] {
        site.set(path, Route::html(title, &[]));
    }
    site
}

async fn crawled(site: &Site) -> LinkIndex {
    let mut idx = LinkIndex::in_memory().unwrap();
    let report = idx.update(site.url("/kb")).depth(1).run().await.unwrap();
    assert_eq!(report.added, 5, "{report:?}");
    idx
}

fn urls(idx: &LinkIndex) -> Vec<String> {
    let mut urls: Vec<String> = idx.export().unwrap().map(|d| d.meta.url.clone()).collect();
    urls.sort();
    urls
}

fn fetched_at(idx: &LinkIndex) -> HashMap<String, u64> {
    idx.export()
        .unwrap()
        .map(|d| (d.meta.url.clone(), d.meta.fetched_at_ms))
        .collect()
}

#[tokio::test]
async fn gone_pages_are_evicted_and_refused_pages_are_kept() {
    let site = site();
    let mut idx = crawled(&site).await;
    site.set("/kb/a", Route::status(404))
        .set("/kb/b", Route::status(403))
        .set("/kb/c", Route::status(410))
        .set("/kb/d", Route::status(401));

    let report = idx.refresh().ttl(Duration::ZERO).run().await.unwrap();
    assert_eq!(report.removed, 2, "404 and 410 are evicted: {report:?}");
    assert_eq!(
        report.failed, 2,
        "401 and 403 are failures, not evictions: {report:?}"
    );
    assert_eq!(
        urls(&idx),
        vec![site.url("/kb"), site.url("/kb/b"), site.url("/kb/d")]
    );
    // The eviction is reported page by page, for a backend that tombstones.
    let removed: Vec<&str> = report
        .pages
        .iter()
        .filter(|p| p.change == link_r::facade::PageChange::Removed)
        .map(|p| p.url.as_str())
        .collect();
    assert_eq!(removed.len(), 2);
    assert!(removed
        .iter()
        .all(|u| u.ends_with("/kb/a") || u.ends_with("/kb/c")));
}

#[tokio::test]
async fn refused_pages_are_evicted_only_on_request() {
    let site = site();
    let mut idx = crawled(&site).await;
    site.set("/kb/b", Route::status(403))
        .set("/kb/d", Route::status(401));

    // A whole run of refusals changes nothing by default.
    for _ in 0..3 {
        let report = idx.refresh().ttl(Duration::ZERO).run().await.unwrap();
        assert_eq!((report.removed, report.failed), (0, 2), "{report:?}");
    }
    assert_eq!(idx.len(), 5);

    let report = idx
        .refresh()
        .ttl(Duration::ZERO)
        .evict_forbidden(true)
        .run()
        .await
        .unwrap();
    assert_eq!(report.removed, 2, "{report:?}");
    assert_eq!(idx.len(), 3);

    // ...and never when eviction as a whole is off.
    site.set("/kb/a", Route::status(404))
        .set("/kb/c", Route::status(403));
    let report = idx
        .refresh()
        .ttl(Duration::ZERO)
        .evict_unreachable(false)
        .evict_forbidden(true)
        .run()
        .await
        .unwrap();
    assert_eq!((report.removed, report.failed), (0, 2), "{report:?}");
}

#[tokio::test]
async fn a_pinned_page_survives_being_gone() {
    let site = site();
    let mut idx = crawled(&site).await;
    assert_eq!(idx.pin(&site.url("/kb/a")).unwrap(), 1);
    site.set("/kb/a", Route::status(404))
        .set("/kb/b", Route::status(404));

    let report = idx.refresh().ttl(Duration::ZERO).run().await.unwrap();
    assert_eq!((report.removed, report.failed), (1, 1), "{report:?}");
    assert!(urls(&idx).contains(&site.url("/kb/a")));
    assert!(!urls(&idx).contains(&site.url("/kb/b")));
}

#[tokio::test]
async fn a_server_error_is_transient_and_evicts_nothing() {
    let site = site();
    let mut idx = crawled(&site).await;
    site.set("/kb/a", Route::status(500))
        .set("/kb/b", Route::status(503));
    let report = idx.refresh().ttl(Duration::ZERO).run().await.unwrap();
    assert_eq!((report.removed, report.failed), (0, 2), "{report:?}");
    assert_eq!(idx.len(), 5);
}

/// A re-crawl that finds a page unchanged has verified it, so it must advance
/// the page's freshness: by the same body (no validator), and by a `304`.
#[tokio::test]
async fn a_recrawl_of_unchanged_pages_advances_their_freshness() {
    let site = site();
    // Two children answer conditionally, two do not.
    site.set("/kb/a", Route::html("alpha", &[]).with_etag("\"a1\""))
        .set("/kb/b", Route::html("bravo", &[]).with_etag("\"b1\""));
    let mut idx = crawled(&site).await;
    let before = fetched_at(&idx);

    tokio::time::sleep(Duration::from_millis(40)).await;
    site.clear_seen();
    let report = idx.update(site.url("/kb")).depth(1).run().await.unwrap();
    assert_eq!(
        (report.added, report.updated, report.unchanged),
        (0, 0, 5),
        "{report:?}"
    );
    // The conditional pages really were answered with a 304.
    let conditional = site
        .seen()
        .iter()
        .filter(|s| s.has_header("if-none-match"))
        .count();
    assert_eq!(conditional, 2);

    let after = fetched_at(&idx);
    for (url, was) in &before {
        assert!(
            after[url] > *was,
            "{url} was verified but its fetch time did not move"
        );
    }

    // The consequence that mattered: an age limit must not evict pages that
    // were confirmed live a moment ago.
    let report = idx
        .refresh()
        .ttl(Duration::from_secs(3600))
        .max_age(Duration::from_millis(30))
        .run()
        .await
        .unwrap();
    assert_eq!(report.removed, 0, "{report:?}");
    assert_eq!(idx.len(), 5);
}

/// The validator a re-crawl receives replaces the stored one, so the next
/// conditional request uses the server's current value.
#[tokio::test]
async fn a_recrawl_keeps_validators_current() {
    let site = site();
    let mut idx = crawled(&site).await;
    // Same body, but the server starts sending a validator.
    site.set("/kb/a", Route::html("alpha", &[]).with_etag("\"a2\""));
    idx.update(site.url("/kb")).depth(1).run().await.unwrap();

    site.clear_seen();
    let report = idx.refresh().ttl(Duration::ZERO).run().await.unwrap();
    assert_eq!(report.unchanged, 5, "{report:?}");
    let a = site.seen().into_iter().find(|s| s.path == "/kb/a").unwrap();
    assert!(a.head.contains("if-none-match: \"a2\""), "{}", a.head);
}

/// The canonical URL of `/docs/` is `/docs`, and those are different resources
/// to a server that does not redirect between them. Refresh must ask for the
/// form the page was fetched under; asking for the canonical one read as a
/// `404`, which (now that a `404` evicts) would delete a live page.
#[tokio::test]
async fn refresh_requests_the_form_a_page_was_fetched_under() {
    let site = Site::start();
    site.set(
        "/docs/",
        Route::html("root", &["/docs/guide/", "/docs/s?z=1&a=2"]),
    )
    .set("/docs/guide/", Route::html("guide", &[]))
    .set("/docs/s?z=1&a=2", Route::html("search", &[]));
    let mut idx = LinkIndex::in_memory().unwrap();
    let report = idx.update(site.url("/docs/")).depth(1).run().await.unwrap();
    assert_eq!(report.added, 3, "{report:?}");
    // Identity and display stay canonical.
    assert_eq!(
        urls(&idx),
        vec![
            site.url("/docs"),
            site.url("/docs/guide"),
            site.url("/docs/s?a=2&z=1")
        ]
    );

    site.clear_seen();
    let report = idx.refresh().ttl(Duration::ZERO).run().await.unwrap();
    assert_eq!(
        (report.unchanged, report.removed, report.failed),
        (3, 0, 0),
        "{report:?}"
    );
    let mut asked = site.paths();
    asked.sort();
    assert_eq!(asked, vec!["/docs/", "/docs/guide/", "/docs/s?z=1&a=2"]);

    // The same holds after a save and reopen: the form is persisted.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("kb.lnkr");
    idx.save_as(&path).unwrap();
    let mut reopened = LinkIndex::open(&path).unwrap();
    site.clear_seen();
    let report = reopened.refresh().ttl(Duration::ZERO).run().await.unwrap();
    assert_eq!((report.unchanged, report.removed), (3, 0), "{report:?}");
    assert!(site
        .paths()
        .iter()
        .all(|p| p != "/docs" && p != "/docs/guide"));
}

/// An index written before the request form was kept has only canonical URLs.
/// A directory-shaped one that answers `404` is retried with its slash before
/// being evicted; a file-shaped one, or one that is really gone, is not rescued.
#[tokio::test]
async fn a_page_without_a_recorded_form_is_retried_with_its_slash_before_eviction() {
    use link_r::source::Source;
    use link_r::{DocPayload, Page, Resource, SourceRef};

    /// Hands the index canonical (slash-stripped) URLs, as an older index holds.
    struct Canonical(Vec<String>);
    impl Source for Canonical {
        type Pages<'a> = futures::stream::Iter<std::vec::IntoIter<link_r::Result<Page<'a>>>>;
        fn kind(&self) -> &'static str {
            "canonical"
        }
        fn discover<'a>(&'a self, _root: &'a SourceRef) -> Self::Pages<'a> {
            let pages: Vec<link_r::Result<Page<'a>>> = self
                .0
                .iter()
                .map(|u| {
                    Ok(Page::new(
                        Resource::new(url::Url::parse(u).unwrap())
                            .with_kind(link_r::ResourceKind::Html),
                        DocPayload::Owned(bytes::Bytes::from(
                            "<html><title>old</title><p>old words</p></html>",
                        )),
                    ))
                })
                .collect();
            futures::stream::iter(pages)
        }
    }

    let site = Site::start();
    site.set("/docs/", Route::html("root", &[]));
    site.set("/docs/file.html", Route::status(404));
    let mut idx = LinkIndex::in_memory().unwrap();
    let source = Canonical(vec![
        site.url("/docs"),           // lives at /docs/
        site.url("/docs/gone"),      // gone under either form
        site.url("/docs/file.html"), // a file: no slash retry
    ]);
    let root = SourceRef::http(&site.url("/docs")).unwrap();
    idx.ingest_from(&source, &root, 8, false).await.unwrap();
    assert_eq!(idx.len(), 3);

    let report = idx.refresh().ttl(Duration::ZERO).run().await.unwrap();
    assert_eq!((report.refreshed, report.removed), (1, 2), "{report:?}");
    assert_eq!(urls(&idx), vec![site.url("/docs")]);
    let asked = site.paths();
    assert!(asked.contains(&"/docs/gone/".to_owned()));
    assert!(!asked.contains(&"/docs/file.html/".to_owned()));

    // The rescue recorded the working form: the next refresh asks once.
    site.clear_seen();
    idx.refresh().ttl(Duration::ZERO).run().await.unwrap();
    assert_eq!(site.paths(), vec!["/docs/"]);
}
