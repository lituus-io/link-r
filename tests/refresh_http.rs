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
