// Author: support@lituus.io
// Copyright: lituus-io, all rights reserved
//
//! Checksum-valid images that describe an incoherent index.
//!
//! Random bytes almost never pass the container checksum, so the byte-level
//! targets exercise the *rejection* path and little else. This one starts from
//! a real image, rewrites section payloads and header fields as the input
//! directs, and seals the result again with correct checksums -- the image a
//! buggy writer or a deliberate attacker produces. The loader must refuse it or
//! hand back an index that can be searched, walked and rebuilt without a panic.
//!
//! (A BM25 posting naming a document past the table loaded and then panicked
//! at search time; no byte-level target could have found that.)

#![no_main]

#[path = "common/mod.rs"]
mod common;

use libfuzzer_sys::fuzz_target;
use link_r::index::format::{self, IndexFile, IndexWriter, SectionKind};
use link_r::metric::Metric;
use link_r::resource::ResourceKind;
use link_r::{Document, IndexBuilder, Url, UrlKey, UrlKeyExt as _};

/// On-disk kinds of every section an image can carry.
const SECTIONS: [u16; 5] = [
    SectionKind::DocMeta as u16,
    SectionKind::Dense as u16,
    SectionKind::Bm25 as u16,
    SectionKind::Edges as u16,
    format::extension::FETCH_URLS,
];

/// A cursor over the input that yields zeros once it runs out.
struct Input<'a>(std::slice::Iter<'a, u8>);

impl Input<'_> {
    fn byte(&mut self) -> u8 {
        self.0.next().copied().unwrap_or(0)
    }
    fn done(&self) -> bool {
        self.0.len() == 0
    }
}

fn url(i: usize, slash: bool) -> Url {
    let tail = if slash { "/" } else { "" };
    Url::parse(&format!("https://x.dev/d/{i}{tail}")).unwrap()
}

/// A small valid corpus shaped by the input.
fn base_image(input: &mut Input<'_>) -> Vec<u8> {
    let docs = usize::from(input.byte() % 6) + 1;
    let dim = usize::from(input.byte() % 4) + 1;
    let mut builder = IndexBuilder::new(dim, Metric::Cosine, 1);
    for i in 0..docs {
        let shape = input.byte();
        let terms = (0..usize::from(shape % 5))
            .map(|_| common::VOCAB[usize::from(input.byte()) % common::VOCAB.len()].into())
            .collect();
        let vector = (0..dim).map(|_| f32::from(input.byte()) / 255.0).collect();
        let edges = (0..docs)
            .filter(|j| *j != i && (shape >> (j % 4)) & 0x10 != 0)
            .map(|j| UrlKey::from_url(&url(j, false)))
            .collect();
        let _ = builder.upsert(Document {
            url: url(i, shape & 0x20 != 0),
            kind: ResourceKind::Html,
            content_hash: u64::from(shape),
            title: (shape & 0x40 != 0).then(|| "title".into()),
            snippet: "snippet".into(),
            lang: None,
            tags: std::iter::once("docs".into()).collect(),
            terms,
            vector,
            edges,
            fetched_at_ms: u64::from(shape),
            etag: (shape & 0x80 != 0).then(|| "\"e\"".into()),
            pinned: shape & 0x08 != 0,
        });
    }
    builder.serialize()
}

fuzz_target!(|data: &[u8]| {
    let mut input = Input(data.iter());
    let base = base_image(&mut input);
    let Ok(file) = IndexFile::parse(&base) else {
        panic!("the builder wrote an image the parser refuses");
    };
    let mut header = file.header;
    let mut payloads: Vec<Option<Vec<u8>>> = SECTIONS
        .iter()
        .map(|&kind| file.extension(kind).ok().flatten().map(|b| b.into_owned()))
        .collect();

    // Each four input bytes are one edit: which part, where, and the new value.
    let mut edits = 0;
    while !input.done() && edits < 64 {
        edits += 1;
        let (what, lo, hi, value) = (input.byte(), input.byte(), input.byte(), input.byte());
        let at = usize::from(lo) | usize::from(hi) << 8;
        match what % 12 {
            which @ 0..=4 => {
                if let Some(payload) = payloads[usize::from(which)].as_mut() {
                    if !payload.is_empty() {
                        let at = at % payload.len();
                        payload[at] = value;
                    }
                }
            }
            which @ 5..=6 => {
                // Shorten or lengthen a payload.
                let slot = &mut payloads[usize::from(lo) % SECTIONS.len()];
                let payload = slot.get_or_insert_with(Vec::new);
                if which == 5 {
                    payload.truncate(usize::from(hi) % (payload.len() + 1));
                } else {
                    payload.extend(std::iter::repeat(value).take(usize::from(hi) % 16));
                }
            }
            7 => header.doc_count = u32::from(value % 9),
            8 => header.dim = u32::from(value % 9),
            9 => header.flags = u16::from(value),
            10 => header.metric = u32::from(value),
            _ => payloads[usize::from(lo) % SECTIONS.len()] = None,
        }
    }

    let mut writer = IndexWriter::new(header);
    for (&kind, payload) in SECTIONS.iter().zip(payloads) {
        let Some(payload) = payload else { continue };
        if kind == SectionKind::Dense as u16 {
            writer.add_extension(kind, 0, payload);
        } else {
            writer.add_extension(kind, format::sflags::ZSTD, format::zstd_section(&payload, 1));
        }
    }
    let image = writer.finish();
    if let Ok(index) = link_r::Index::from_bytes(bytes::Bytes::from(image)) {
        common::exercise(index, data);
    }
});
