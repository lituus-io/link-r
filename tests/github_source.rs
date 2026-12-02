// Author: support@lituus.io
// Copyright: lituus-io, all rights reserved
//
//! The GitHub tree-API sync, end to end through the facade, against a
//! loopback fake GitHub (tree JSON on the "API host", file bytes on the
//! "raw host" — one server playing both roles via its URL paths).
//!
//! The properties that make this source worth having are asserted as counts,
//! not vibes: an unchanged repository costs exactly ONE request; a one-file
//! change costs exactly one tree call plus one blob fetch; the unchanged
//! remainder is reported so a freshness tracker learns of every check.

#![cfg(all(feature = "crawl", feature = "github"))]

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use link_r::facade::{LinkIndex, PageChange};
use link_r::UrlKey;

/// A fake GitHub: `/repos/{o}/{r}` (default branch), `/repos/{o}/{r}/git/trees/…`
/// (the tree), `/raw/{o}/{r}/{ref}/{path}` (blob bytes). Counts tree calls and
/// blob fetches, and records every Authorization header it sees.
struct FakeGithub {
    port: u16,
    tree_calls: Arc<AtomicU32>,
    blob_fetches: Arc<AtomicU32>,
    auth_seen: Arc<Mutex<Vec<String>>>,
    /// Whether the tree call reports itself truncated; switchable mid-test.
    truncated: Arc<std::sync::atomic::AtomicBool>,
    /// Blob requests that carried an `If-None-Match`.
    conditional_blob_fetches: Arc<AtomicU32>,
}

type Files = HashMap<String, (String, String)>; // path -> (sha, body)

fn tree_json(files: &Files, truncated: bool) -> String {
    let entries: Vec<String> = files
        .iter()
        .map(|(path, (sha, body))| {
            format!(
                r#"{{"path":"{path}","mode":"100644","type":"blob","sha":"{sha}","size":{}}}"#,
                body.len()
            )
        })
        .collect();
    format!(
        r#"{{"sha":"root","truncated":{truncated},"tree":[{}]}}"#,
        entries.join(",")
    )
}

fn serve(files: Arc<Mutex<Files>>, truncated: bool) -> FakeGithub {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let tree_calls = Arc::new(AtomicU32::new(0));
    let blob_fetches = Arc::new(AtomicU32::new(0));
    let auth_seen = Arc::new(Mutex::new(Vec::new()));
    let (tc, bf, auth) = (tree_calls.clone(), blob_fetches.clone(), auth_seen.clone());
    let truncated = Arc::new(std::sync::atomic::AtomicBool::new(truncated));
    let conditional_blob_fetches = Arc::new(AtomicU32::new(0));
    let (trunc, cbf) = (truncated.clone(), conditional_blob_fetches.clone());
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let mut buf = [0u8; 8192];
            let n = stream.read(&mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]);
            let path = req.split_whitespace().nth(1).unwrap_or("/").to_string();
            if let Some(a) = req.lines().find_map(|l| {
                l.strip_prefix("authorization: ")
                    .or_else(|| l.strip_prefix("Authorization: "))
            }) {
                auth.lock().unwrap().push(format!("{path} {}", a.trim()));
            }
            let files = files.lock().unwrap();
            let respond = |body: &str, ctype: &str| {
                format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: {ctype}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                    body.len()
                )
            };
            let response = if path.contains("/git/trees/") {
                tc.fetch_add(1, Ordering::Relaxed);
                respond(
                    &tree_json(&files, trunc.load(Ordering::Relaxed)),
                    "application/json",
                )
            } else if path.starts_with("/repos/") {
                respond(r#"{"default_branch":"main"}"#, "application/json")
            } else if let Some(rest) = path.strip_prefix("/raw/o/r/main/") {
                match files.get(rest) {
                    Some((_, body)) => {
                        bf.fetch_add(1, Ordering::Relaxed);
                        if req.to_lowercase().contains("if-none-match:") {
                            cbf.fetch_add(1, Ordering::Relaxed);
                        }
                        // Like the real raw host: everything is text/plain,
                        // under an entity tag that is not the blob SHA.
                        format!(
                            "HTTP/1.1 200 OK\r\ncontent-type: text/plain; charset=utf-8\r\netag: W/\"raw-{}\"\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                            body.len(),
                            body.len()
                        )
                    }
                    None => {
                        "HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
                            .into()
                    }
                }
            } else {
                "HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".into()
            };
            let _ = stream.write_all(response.as_bytes());
        }
    });
    FakeGithub {
        port,
        tree_calls,
        blob_fetches,
        auth_seen,
        truncated,
        conditional_blob_fetches,
    }
}

fn corpus() -> Files {
    [
        (
            "stacks/README.md".to_string(),
            (
                "sha-r1".to_string(),
                "# Stacks\n\nexample corpus index words".to_string(),
            ),
        ),
        (
            "stacks/big_query/tables/Pulumi.yaml".to_string(),
            (
                "sha-y1".to_string(),
                "name: bq-tables\nruntime: yaml\ndescription: bigquery table example".to_string(),
            ),
        ),
        (
            "stacks/big_query/tables/README.md".to_string(),
            (
                "sha-m1".to_string(),
                "# BigQuery Tables\n\nHow to declare a bigquery table stack".to_string(),
            ),
        ),
    ]
    .into()
}

fn bases(port: u16) -> (String, String) {
    (
        format!("http://127.0.0.1:{port}"),
        format!("http://127.0.0.1:{port}/raw"),
    )
}

#[tokio::test]
async fn unchanged_repo_costs_exactly_one_request() {
    let files = Arc::new(Mutex::new(corpus()));
    let gh = serve(files, false);
    let (api, raw) = bases(gh.port);

    // Session one: everything is new — one tree call, three blob fetches.
    let mut first = LinkIndex::in_memory().unwrap();
    let report = first
        .update_github("github:o/r@main//stacks")
        .unwrap()
        .bases(&api, &raw)
        .token("sekrit")
        .run()
        .await
        .unwrap();
    assert_eq!(report.added, 3, "{report:?}");
    assert_eq!(gh.tree_calls.load(Ordering::Relaxed), 1);
    assert_eq!(gh.blob_fetches.load(Ordering::Relaxed), 3);

    // The backend absorbs (url, blob-sha) pairs, then the index is DROPPED.
    let seeds: Vec<(UrlKey, compact_str::CompactString)> = first
        .export()
        .unwrap()
        .map(|d| {
            (
                d.meta.url_key,
                d.meta.etag.clone().expect("blob sha stored as etag"),
            )
        })
        .collect();
    assert_eq!(seeds.len(), 3);
    drop(first);

    // Session two: fresh index, seeded validators. Exactly ONE request total
    // (the tree), zero blob fetches, and all three checks are reported.
    let mut second = LinkIndex::in_memory().unwrap();
    let report = second
        .update_github("github:o/r@main//stacks")
        .unwrap()
        .bases(&api, &raw)
        .token("sekrit")
        .validators(seeds.clone())
        .run()
        .await
        .unwrap();
    assert_eq!(
        gh.tree_calls.load(Ordering::Relaxed),
        2,
        "one more tree call"
    );
    assert_eq!(
        gh.blob_fetches.load(Ordering::Relaxed),
        3,
        "ZERO new blob fetches"
    );
    assert_eq!(report.added, 0, "{report:?}");
    assert_eq!(
        report.unchanged, 3,
        "every skipped file is reported: {report:?}"
    );
    assert!(report
        .pages
        .iter()
        .all(|p| p.change == PageChange::Unchanged));

    // The token reached both loopback "hosts" (api paths and raw paths alike):
    // the fetch layer applied Bearer auth to every request we served.
    let auth = gh.auth_seen.lock().unwrap();
    assert!(auth
        .iter()
        .any(|a| a.contains("/git/trees/") && a.contains("Bearer sekrit")));
    assert!(auth
        .iter()
        .any(|a| a.contains("/raw/") && a.contains("Bearer sekrit")));
}

#[tokio::test]
async fn a_one_file_change_costs_one_tree_call_and_one_fetch() {
    let files = Arc::new(Mutex::new(corpus()));
    let gh = serve(files.clone(), false);
    let (api, raw) = bases(gh.port);

    let mut first = LinkIndex::in_memory().unwrap();
    first
        .update_github("github:o/r@main//stacks")
        .unwrap()
        .bases(&api, &raw)
        .run()
        .await
        .unwrap();
    let seeds: Vec<(UrlKey, compact_str::CompactString)> = first
        .export()
        .unwrap()
        .map(|d| (d.meta.url_key, d.meta.etag.clone().unwrap()))
        .collect();
    drop(first);
    let fetched_before = gh.blob_fetches.load(Ordering::Relaxed);

    // One file's blob SHA moves.
    files.lock().unwrap().insert(
        "stacks/big_query/tables/README.md".into(),
        (
            "sha-m2".into(),
            "# BigQuery Tables\n\nNow with partitioned table guidance".into(),
        ),
    );

    let mut second = LinkIndex::in_memory().unwrap();
    let report = second
        .update_github("github:o/r@main//stacks")
        .unwrap()
        .bases(&api, &raw)
        .validators(seeds)
        .run()
        .await
        .unwrap();
    assert_eq!(
        gh.blob_fetches.load(Ordering::Relaxed),
        fetched_before + 1,
        "exactly the changed file transfers"
    );
    assert_eq!(
        report.added, 1,
        "fresh index: the changed file arrives as added: {report:?}"
    );
    assert_eq!(report.unchanged, 2, "{report:?}");
    // The new content is really in the index.
    let hits = second
        .search("partitioned table guidance", 5)
        .await
        .unwrap();
    assert!(
        hits[0].url.ends_with("/stacks/big_query/tables/README.md"),
        "{hits:?}"
    );
}

#[tokio::test]
async fn a_bare_spec_resolves_the_default_branch_first() {
    let files = Arc::new(Mutex::new(corpus()));
    let gh = serve(files, false);
    let (api, raw) = bases(gh.port);

    let mut idx = LinkIndex::in_memory().unwrap();
    let report = idx
        .update_github("github:o/r") // no ref: needs the /repos/o/r lookup
        .unwrap()
        .bases(&api, &raw)
        .run()
        .await
        .unwrap();
    assert_eq!(report.added, 3, "{report:?}");
}

#[tokio::test]
async fn a_truncated_tree_is_a_typed_error_not_a_partial_index() {
    let files = Arc::new(Mutex::new(corpus()));
    let gh = serve(files, true); // server sets truncated: true
    let (api, raw) = bases(gh.port);

    let mut idx = LinkIndex::in_memory().unwrap();
    let err = idx
        .update_github("github:o/r@main//stacks")
        .unwrap()
        .bases(&api, &raw)
        .run()
        .await
        .unwrap_err();
    assert!(err.to_string().contains("truncated"), "{err}");
    assert_eq!(idx.len(), 0, "a partial listing must index nothing");
}

#[tokio::test]
async fn depth_and_extension_filters_confine_the_sync() {
    let files = Arc::new(Mutex::new(corpus()));
    let gh = serve(files, false);
    let (api, raw) = bases(gh.port);

    // depth 0 → only files directly in stacks/ (the README).
    let mut idx = LinkIndex::in_memory().unwrap();
    let report = idx
        .update_github("github:o/r@main//stacks")
        .unwrap()
        .bases(&api, &raw)
        .depth(0)
        .run()
        .await
        .unwrap();
    assert_eq!(report.added, 1, "{report:?}");

    // .md filter → the two markdown files, not the yaml.
    let mut idx = LinkIndex::in_memory().unwrap();
    let report = idx
        .update_github("github:o/r@main//stacks")
        .unwrap()
        .bases(&api, &raw)
        .accept_extension("md")
        .run()
        .await
        .unwrap();
    assert_eq!(report.added, 2, "{report:?}");
}

fn indexed(idx: &LinkIndex) -> Vec<String> {
    let mut urls: Vec<String> = idx.export().unwrap().map(|d| d.meta.url.clone()).collect();
    urls.sort();
    urls
}

async fn synced(gh: &FakeGithub) -> LinkIndex {
    let (api, raw) = bases(gh.port);
    let mut idx = LinkIndex::in_memory().unwrap();
    let report = idx
        .update_github("github:o/r@main//stacks")
        .unwrap()
        .bases(&api, &raw)
        .run()
        .await
        .unwrap();
    assert_eq!(report.added, 3, "{report:?}");
    idx
}

/// A file deleted upstream used to stay indexed forever: the tree sync only
/// ever added and updated. It is removed now, and reported, so a graph
/// backend can tombstone it.
#[tokio::test]
async fn a_file_deleted_upstream_is_removed_and_reported() {
    let files = Arc::new(Mutex::new(corpus()));
    let gh = serve(files.clone(), false);
    let (api, raw) = bases(gh.port);
    let mut idx = synced(&gh).await;

    files
        .lock()
        .unwrap()
        .remove("stacks/big_query/tables/Pulumi.yaml");
    let report = idx
        .update_github("github:o/r@main//stacks")
        .unwrap()
        .bases(&api, &raw)
        .run()
        .await
        .unwrap();
    assert_eq!(
        (report.added, report.updated, report.unchanged),
        (0, 0, 2),
        "{report:?}"
    );
    let removed: Vec<&str> = report
        .pages
        .iter()
        .filter(|p| p.change == PageChange::Removed)
        .map(|p| p.url.as_str())
        .collect();
    assert_eq!(removed.len(), 1, "{report:?}");
    assert!(removed[0].ends_with("/stacks/big_query/tables/Pulumi.yaml"));
    assert_eq!(idx.len(), 2);
    // Gone from search as well as from the table.
    let hits = idx.search("bq-tables runtime yaml", 5).await.unwrap();
    assert!(hits.iter().all(|h| !h.url.ends_with("Pulumi.yaml")));
}

/// Narrowing a sync is not a deletion: the listing that decides what is gone
/// ignores the depth and extension filters.
#[tokio::test]
async fn narrowing_the_filters_removes_nothing() {
    let gh = serve(Arc::new(Mutex::new(corpus())), false);
    let (api, raw) = bases(gh.port);
    let mut idx = synced(&gh).await;
    let before = indexed(&idx);

    for narrow in ["md", "depth0", "tiny"] {
        let mut b = idx
            .update_github("github:o/r@main//stacks")
            .unwrap()
            .bases(&api, &raw);
        b = match narrow {
            "md" => b.accept_extension("md"),
            "depth0" => b.depth(0),
            _ => b.max_bytes(1),
        };
        let report = b.run().await.unwrap();
        assert!(
            report.pages.iter().all(|p| p.change != PageChange::Removed),
            "{narrow}: {report:?}"
        );
        assert_eq!(indexed(&idx), before, "{narrow}");
    }
}

/// Only a tree call that completed may declare a file gone, and a pinned
/// file is kept regardless.
#[tokio::test]
async fn a_failed_listing_and_a_pin_both_keep_the_file() {
    let files = Arc::new(Mutex::new(corpus()));
    let gh = serve(files.clone(), false);
    let (api, raw) = bases(gh.port);
    let mut idx = synced(&gh).await;
    let before = indexed(&idx);

    files.lock().unwrap().remove("stacks/README.md");
    gh.truncated.store(true, Ordering::Relaxed);
    let err = idx
        .update_github("github:o/r@main//stacks")
        .unwrap()
        .bases(&api, &raw)
        .run()
        .await;
    assert!(err.is_err());
    assert_eq!(indexed(&idx), before);

    gh.truncated.store(false, Ordering::Relaxed);
    assert_eq!(
        idx.pin(&format!("{raw}/o/r/main/stacks/README.md"))
            .unwrap(),
        1
    );
    let report = idx
        .update_github("github:o/r@main//stacks")
        .unwrap()
        .bases(&api, &raw)
        .run()
        .await
        .unwrap();
    assert!(
        report.pages.iter().all(|p| p.change != PageChange::Removed),
        "{report:?}"
    );
    assert_eq!(indexed(&idx), before);
}

/// Another spec's files are outside the listing and are left alone: the sync
/// of `stacks` says nothing about `stacks2` or about a different ref.
#[tokio::test]
async fn only_files_under_the_synced_spec_can_be_removed() {
    let files = Arc::new(Mutex::new(corpus()));
    files.lock().unwrap().insert(
        "stacks2/README.md".to_string(),
        (
            "sha-o1".to_string(),
            "# Other\n\nsibling directory words".to_string(),
        ),
    );
    let gh = serve(files.clone(), false);
    let (api, raw) = bases(gh.port);
    let mut idx = synced(&gh).await;
    idx.update_github("github:o/r@main//stacks2")
        .unwrap()
        .bases(&api, &raw)
        .run()
        .await
        .unwrap();
    assert_eq!(idx.len(), 4);

    // stacks2 loses its only file upstream, but only `stacks` is synced.
    files.lock().unwrap().remove("stacks2/README.md");
    let report = idx
        .update_github("github:o/r@main//stacks")
        .unwrap()
        .bases(&api, &raw)
        .run()
        .await
        .unwrap();
    assert!(
        report.pages.iter().all(|p| p.change != PageChange::Removed),
        "{report:?}"
    );
    assert_eq!(idx.len(), 4);
    // Syncing stacks2 itself removes it.
    idx.update_github("github:o/r@main//stacks2")
        .unwrap()
        .bases(&api, &raw)
        .run()
        .await
        .unwrap();
    assert_eq!(idx.len(), 3);
}

/// The validator is stored as `git:<sha>`, and an index written before that
/// (a bare SHA) still revalidates for free.
#[tokio::test]
async fn blob_shas_are_stored_as_git_validators_and_bare_ones_still_match() {
    let gh = serve(Arc::new(Mutex::new(corpus())), false);
    let (api, raw) = bases(gh.port);
    let idx = synced(&gh).await;
    let mut etags: Vec<String> = idx
        .export()
        .unwrap()
        .map(|d| d.meta.etag.clone().unwrap().to_string())
        .collect();
    etags.sort();
    assert_eq!(etags, vec!["git:sha-m1", "git:sha-r1", "git:sha-y1"]);

    let bare: Vec<(UrlKey, compact_str::CompactString)> = idx
        .export()
        .unwrap()
        .map(|d| {
            let sha = d.meta.etag.as_deref().unwrap().trim_start_matches("git:");
            (d.meta.url_key, sha.into())
        })
        .collect();
    let mut fresh = LinkIndex::in_memory().unwrap();
    let report = fresh
        .update_github("github:o/r@main//stacks")
        .unwrap()
        .bases(&api, &raw)
        .validators(bare)
        .run()
        .await
        .unwrap();
    assert_eq!(report.unchanged, 3, "{report:?}");
    assert_eq!(
        gh.blob_fetches.load(Ordering::Relaxed),
        3,
        "no new blob fetch"
    );
}

/// A TTL refresh of GitHub-sourced pages used to send the blob SHA as an
/// `If-None-Match` (never a match), then store the raw host's entity tag over
/// it -- so the next tree sync matched nothing and fetched every file again.
#[tokio::test]
async fn a_refresh_between_syncs_keeps_the_next_sync_free() {
    let files = Arc::new(Mutex::new(corpus()));
    let gh = serve(files.clone(), false);
    let (api, raw) = bases(gh.port);
    let mut idx = synced(&gh).await;

    let report = idx
        .refresh()
        .ttl(std::time::Duration::ZERO)
        .run()
        .await
        .unwrap();
    assert_eq!((report.unchanged, report.failed), (3, 0), "{report:?}");
    assert_eq!(gh.blob_fetches.load(Ordering::Relaxed), 6);
    assert_eq!(
        gh.conditional_blob_fetches.load(Ordering::Relaxed),
        0,
        "a blob SHA is never sent as If-None-Match"
    );
    assert!(idx.export().unwrap().all(|d| d
        .meta
        .etag
        .as_deref()
        .is_some_and(|e| e.starts_with("git:sha-"))));

    let report = idx
        .update_github("github:o/r@main//stacks")
        .unwrap()
        .bases(&api, &raw)
        .run()
        .await
        .unwrap();
    assert_eq!(report.unchanged, 3, "{report:?}");
    assert_eq!(
        gh.blob_fetches.load(Ordering::Relaxed),
        6,
        "the sync fetched no blob"
    );

    // A refresh that finds new content cannot know the new SHA, so it clears
    // the validator; the next sync fetches that one file and restores it.
    files.lock().unwrap().insert(
        "stacks/README.md".to_string(),
        (
            "sha-r2".to_string(),
            "# Stacks\n\nrewritten corpus index".to_string(),
        ),
    );
    let report = idx
        .refresh()
        .ttl(std::time::Duration::ZERO)
        .run()
        .await
        .unwrap();
    assert_eq!((report.refreshed, report.unchanged), (1, 2), "{report:?}");
    let before = gh.blob_fetches.load(Ordering::Relaxed);
    let report = idx
        .update_github("github:o/r@main//stacks")
        .unwrap()
        .bases(&api, &raw)
        .run()
        .await
        .unwrap();
    assert_eq!(report.unchanged, 3, "{report:?}");
    assert_eq!(gh.blob_fetches.load(Ordering::Relaxed), before + 1);
    assert!(idx
        .export()
        .unwrap()
        .any(|d| d.meta.etag.as_deref() == Some("git:sha-r2")));
}
