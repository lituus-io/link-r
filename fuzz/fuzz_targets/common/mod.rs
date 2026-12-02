// Author: support@lituus.io
// Copyright: lituus-io, all rights reserved
//
//! What every index-loading target does with an image the loader accepted.
//!
//! Accepting an image is a promise that it is usable: the container checksum
//! proves the bytes are the ones written, not that they describe a coherent
//! index. So an accepted image is searched, walked and re-serialized here, and
//! none of that may panic.
#![allow(dead_code)] // each target uses a subset

use link_r::query::{PreparedQuery, RankParams};
use link_r::{Filter, Index, UrlKey};

/// Terms the generated corpora are built from, so queries actually hit postings.
pub const VOCAB: [&str; 8] = [
    "cluster", "network", "policy", "service", "private", "endpoint", "access", "zebra",
];

/// Largest embedding dimension a target will allocate a query vector for.
const MAX_QUERY_DIM: usize = 4096;

/// Search, walk and re-serialize an accepted index.
pub fn exercise(index: Index, data: &[u8]) {
    let byte = |i: usize| data.get(i).copied().unwrap_or(0);
    let keys: Vec<UrlKey> = index.documents().iter().map(|d| d.url_key).collect();
    for d in index.documents() {
        let _ = (&d.url, &d.title, &d.snippet, d.fetched_at_ms, d.pinned);
    }
    let _ = index.edge_lists();
    let _ = index.dense();
    for &key in &keys {
        let _ = index.fetch_url(key);
        let _ = index.contains(key);
        for hit in index.related(key, usize::from(byte(1) % 8)).iter() {
            let _ = (hit.url, hit.score, hit.title, hit.snippet, hit.tags().count());
        }
    }
    let _ = index.fetch_url(UrlKey(u64::from(byte(2))));
    let _ = index.related(UrlKey(u64::from(byte(3))), 4).len();

    let dim = index.dim();
    if dim <= MAX_QUERY_DIM {
        let vector: Vec<f32> = (0..dim)
            .map(|i| f32::from(byte(4 + i)) / 255.0 - 0.5)
            .collect();
        let terms: Vec<_> = (0..usize::from(byte(0) % 5))
            .map(|i| VOCAB[usize::from(byte(8 + i)) % VOCAB.len()].into())
            .collect();
        let filters = [
            Filter::All,
            Filter::Tag("docs".into()),
            Filter::PathPrefix("/d".into()),
        ];
        for filter in &filters {
            for graph_boost in [0.0, 0.5] {
                let query = PreparedQuery {
                    vector: &vector,
                    terms: &terms,
                    filter,
                    limit: usize::from(byte(5) % 17),
                    rank: RankParams {
                        graph_boost,
                        ..RankParams::default()
                    },
                };
                if let Ok(hits) = index.search_prepared(&query) {
                    for hit in hits.iter() {
                        let _ = (hit.url, hit.score, hit.title, hit.snippet, hit.kind);
                    }
                }
            }
        }
    }

    let _ = index.serialize();
    if let Ok(builder) = index.into_builder() {
        // What the builder writes, the loader reads back.
        let image = builder.serialize();
        let reloaded = Index::from_bytes(bytes::Bytes::from(image));
        assert!(reloaded.is_ok(), "a rebuilt image is refused: {reloaded:?}");
    }
}
