// Author: support@lituus.io
// Copyright: lituus-io, all rights reserved
//
//! Format stability for indexes written by link-r 0.4.6, the first version to
//! write the optional `FetchUrls` section (the as-fetched URL of a document
//! whose request form differs from its canonical URL).
//!
//! `tests/fixtures/v0.4.6/facade.lnkr` holds the golden corpus with two pages
//! fetched under a trailing slash. Canonical identity is unchanged by that, so
//! everything observable is the 0.4.0 dump exactly; what the fixture adds is
//! the section. Every later version must read it identically and keep writing
//! it byte for byte. `LINKR_WRITE_GOLDEN=1` rewrites the fixture (only when the
//! format deliberately changes).

#![cfg(all(feature = "crawl", not(feature = "onnx")))]

#[path = "support/golden.rs"]
mod golden;

use bytes::Bytes;
use link_r::index::format::{IndexFile, SectionKind};
use link_r::source::Source;
use link_r::{DocPayload, Index, LinkIndex, Page, Resource, SourceRef, Url, UrlKey, UrlKeyExt};
use std::path::{Path, PathBuf};

/// (canonical URL, the form it was fetched under).
const FETCHED_AS: [(&str, &str); 4] = [
    (
        "https://docs.example.com/networking/psc",
        "https://docs.example.com/networking/psc/",
    ),
    (
        "https://docs.example.com/compute/autopilot",
        "https://docs.example.com/compute/autopilot/",
    ),
    (
        "https://docs.example.com/data/bigquery",
        "https://docs.example.com/data/bigquery",
    ),
    (
        "https://docs.example.com/guides/security.md",
        "https://docs.example.com/guides/security.md",
    ),
];

/// The golden corpus, each page under the form in [`FETCHED_AS`].
struct SlashSource;

impl Source for SlashSource {
    type Pages<'a> = futures::stream::Iter<std::vec::IntoIter<link_r::Result<Page<'a>>>>;
    fn kind(&self) -> &'static str {
        "mem"
    }
    fn discover<'a>(&'a self, _root: &'a SourceRef) -> Self::Pages<'a> {
        let pages: Vec<link_r::Result<Page<'a>>> = golden::corpus()
            .into_iter()
            .map(|(url, kind, body)| {
                let fetched = FETCHED_AS.iter().find(|(c, _)| *c == url).unwrap().1;
                Ok(Page::new(
                    Resource::new(Url::parse(fetched).unwrap()).with_kind(kind),
                    DocPayload::Owned(Bytes::from_static(body.as_bytes())),
                ))
            })
            .collect();
        futures::stream::iter(pages)
    }
}

async fn ingest(index: &mut LinkIndex) {
    let root = SourceRef::http("https://docs.example.com/").unwrap();
    index
        .ingest_from(&SlashSource, &root, 2, false)
        .await
        .unwrap();
    index.pin("https://docs.example.com/guides/").unwrap();
}

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v0.4.6/facade.lnkr")
}

/// Identity and ranking do not depend on the request form, so the expected
/// dump is the 0.4.0 one.
fn expected() -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v0.4.0/facade.dump");
    std::fs::read_to_string(path).unwrap()
}

fn assert_fetch_urls(image: &[u8]) {
    assert!(IndexFile::parse(image)
        .unwrap()
        .section_range(SectionKind::FetchUrls)
        .is_some());
    let index = Index::from_bytes(Bytes::copy_from_slice(image)).unwrap();
    for (canonical, fetched) in FETCHED_AS {
        let key = UrlKey::from_url(&Url::parse(canonical).unwrap());
        assert_eq!(index.fetch_url(key), Some(fetched));
    }
}

#[tokio::test]
async fn the_fixture_is_current() {
    let mut index = LinkIndex::in_memory().unwrap();
    ingest(&mut index).await;
    let written = index.to_bytes().unwrap();
    if std::env::var_os("LINKR_WRITE_GOLDEN").is_some() {
        std::fs::write(fixture(), &written).unwrap();
    }
    // Fetch times differ per run, so the fresh build matches by content.
    assert_eq!(golden::dump(&index).await, expected());
    assert_fetch_urls(&written);
}

#[tokio::test]
async fn a_046_index_reads_identically_from_disk_and_from_bytes() {
    let from_disk = LinkIndex::open(fixture()).unwrap();
    assert_eq!(golden::dump(&from_disk).await, expected());
    let bytes = std::fs::read(fixture()).unwrap();
    assert_fetch_urls(&bytes);
    let from_bytes = LinkIndex::from_bytes(Bytes::from(bytes)).unwrap();
    assert_eq!(golden::dump(&from_bytes).await, expected());
}

#[tokio::test]
async fn today_serializes_the_046_index_byte_identically() {
    let original = std::fs::read(fixture()).unwrap();
    // Unmutated: the loaded image is written back as it was read.
    let index = LinkIndex::from_bytes(Bytes::from(original.clone())).unwrap();
    assert_eq!(index.to_bytes().unwrap(), original);
    // Fully decoded (the builder materialized) and re-encoded by today's writer.
    let mut index = LinkIndex::from_bytes(Bytes::from(original.clone())).unwrap();
    index.pin("https://docs.example.com/guides/").unwrap(); // a no-op mutation
    assert_eq!(index.to_bytes().unwrap(), original);
}

/// The section is the only difference from an index of the same pages fetched
/// under their canonical URLs: removing it must not disturb anything else a
/// reader that predates it relies on.
#[tokio::test]
async fn a_reader_that_ignores_the_section_sees_the_040_documents() {
    let with = LinkIndex::open(fixture()).unwrap();
    let without = LinkIndex::open(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/v0.4.0/facade.lnkr"),
    )
    .unwrap();
    assert_eq!(golden::dump(&with).await, golden::dump(&without).await);
}
