// Author: support@lituus.io
// Copyright: lituus-io, all rights reserved
//
//! Arbitrary bytes through every content extractor.
//!
//! An extractor reads pages this crate did not write, in any encoding and any
//! script, and slices the text it finds. A byte offset that lands inside a
//! multibyte character is a panic, and the plain-text extractor had exactly
//! that at byte 120 of a first line. Whatever the bytes, extraction returns a
//! descriptor or a typed error.

#![no_main]

use libfuzzer_sys::fuzz_target;
use link_r::resource::{Resource, ResourceKind};
use link_r::{AutoExtractor, Extractor, Url};

const KINDS: [ResourceKind; 7] = [
    ResourceKind::Html,
    ResourceKind::Markdown,
    ResourceKind::Code,
    ResourceKind::Text,
    ResourceKind::Pdf,
    ResourceKind::Json,
    ResourceKind::Unknown,
];

fuzz_target!(|data: &[u8]| {
    let Some((&selector, body)) = data.split_first() else {
        return;
    };
    let kind = KINDS[usize::from(selector) % KINDS.len()];
    let url = Url::parse("https://x.dev/docs/guide/page.md").unwrap();
    let resource = Resource::new(url).with_kind(kind);
    if let Ok(d) = AutoExtractor.extract(&resource, body) {
        // The descriptor's text is sliced again downstream (snippets, embed
        // text): it must be whole characters all the way through.
        let _ = (d.snippet.chars().count(), d.embed_text.chars().count());
        let _ = d.is_empty();
    }
    let _ = link_r::extract::html::extract_links(body);
});
