// Author: support@lituus.io
// Copyright: lituus-io, all rights reserved
//
//! Property-based tests: invariants that must hold for arbitrary inputs.

use compact_str::CompactString;
use link_r::index::IndexBuilder;
use link_r::metric::Metric;
use link_r::query::{PreparedQuery, RankParams};
use link_r::resource::ResourceKind;
use link_r::url_key::{canonicalize, UrlKey};
use link_r::UrlKeyExt as _;
use link_r::{Document, Filter, Index};
use proptest::prelude::*;
use url::Url;

const DIM: usize = 8;

/// A single document: a unique path, some terms, and a vector.
fn document_strategy() -> impl Strategy<Value = (String, Vec<String>, Vec<f32>)> {
    (
        "[a-z][a-z0-9]{0,7}",
        prop::collection::vec("[a-z]{1,6}", 1..6),
        prop::collection::vec(-1.0f32..1.0, DIM..=DIM),
    )
}

fn corpus_strategy() -> impl Strategy<Value = Vec<(String, Vec<String>, Vec<f32>)>> {
    prop::collection::vec(document_strategy(), 1..12)
}

fn build_index(corpus: &[(String, Vec<String>, Vec<f32>)]) -> Index {
    let mut builder = IndexBuilder::new(DIM, Metric::Cosine, 1);
    for (i, (slug, terms, vector)) in corpus.iter().enumerate() {
        // Make URLs unique even if slugs collide.
        let url = Url::parse(&format!("https://x.dev/{slug}/{i}")).unwrap();
        let doc = Document {
            url,
            kind: ResourceKind::Text,
            content_hash: i as u64,
            title: None,
            snippet: CompactString::from("s"),
            lang: None,
            tags: smallvec_from(&[]),
            terms: terms.iter().map(CompactString::from).collect(),
            vector: vector.clone(),
            edges: Vec::new(),
            fetched_at_ms: 0,
            etag: None,
            pinned: false,
        };
        builder.upsert(doc).unwrap();
    }
    builder.build()
}

fn smallvec_from(items: &[&str]) -> smallvec::SmallVec<[CompactString; 4]> {
    items.iter().map(|s| CompactString::from(*s)).collect()
}

fn url_strategy() -> impl Strategy<Value = String> {
    (
        "[a-z]{1,6}",
        prop::collection::vec("[a-z0-9]{1,5}", 0..4),
        prop::option::of("[a-z]{1,3}=[a-z0-9]{1,4}"),
        prop::option::of("[a-z]{1,5}"),
    )
        .prop_map(|(host, segs, query, frag)| {
            let mut url = format!("https://{host}.dev/{}", segs.join("/"));
            if let Some(q) = query {
                url.push('?');
                url.push_str(&q);
            }
            if let Some(f) = frag {
                url.push('#');
                url.push_str(&f);
            }
            url
        })
}

proptest! {
    /// Building, saving, and reopening yields an index that resolves identically.
    #[test]
    fn index_save_open_roundtrip(corpus in corpus_strategy()) {
        let index = build_index(&corpus);
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("idx.lnkr");
        index.save(&path).unwrap();
        let reopened = Index::open(&path).unwrap();

        prop_assert_eq!(index.len(), reopened.len());

        // A fixed query must return the same ranked URLs from both.
        let query = vec![0.5f32; DIM];
        let terms: Vec<CompactString> = vec![CompactString::from("a")];
        let filter = Filter::All;
        let pq = PreparedQuery {
            vector: &query,
            terms: &terms,
            filter: &filter,
            limit: 8,
            rank: RankParams::default(),
        };
        let a: Vec<String> = index.search_prepared(&pq).unwrap().iter().map(|h| h.url.to_owned()).collect();
        let b: Vec<String> = reopened.search_prepared(&pq).unwrap().iter().map(|h| h.url.to_owned()).collect();
        prop_assert_eq!(a, b);
    }

    /// Saving the same corpus twice yields byte-identical files (reproducible).
    #[test]
    fn index_is_byte_reproducible(corpus in corpus_strategy()) {
        let tmp = tempfile::tempdir().unwrap();
        let p1 = tmp.path().join("a.lnkr");
        let p2 = tmp.path().join("b.lnkr");
        build_index(&corpus).save(&p1).unwrap();
        build_index(&corpus).save(&p2).unwrap();
        prop_assert_eq!(std::fs::read(&p1).unwrap(), std::fs::read(&p2).unwrap());
    }

    /// URL canonicalization is idempotent and key-stable.
    #[test]
    fn url_canonicalization_idempotent(url in url_strategy()) {
        let parsed = Url::parse(&url).unwrap();
        let once = canonicalize(&parsed);
        let twice = canonicalize(&Url::parse(&once).unwrap());
        prop_assert_eq!(&once, &twice);
        // The key derived from the canonical form is stable.
        prop_assert_eq!(UrlKey::parse(&url).unwrap(), UrlKey::parse(&once).unwrap());
    }

    /// Dropping a fragment never changes the canonical URL or its key.
    #[test]
    fn fragment_does_not_affect_key(base in url_strategy(), frag in "[a-z]{1,8}") {
        // Strip any existing fragment from `base` first.
        let base_no_frag = base.split('#').next().unwrap().to_owned();
        let with_frag = format!("{base_no_frag}#{frag}");
        prop_assert_eq!(
            UrlKey::parse(&base_no_frag).unwrap(),
            UrlKey::parse(&with_frag).unwrap()
        );
    }
}

/// One step against the builder: which page (by slot), under which request
/// form, with what content.
#[derive(Clone, Debug)]
enum Op {
    Upsert { slot: u8, slash: bool, hash: u8 },
    Remove { slot: u8 },
    Touch { slot: u8 },
}

fn op_strategy() -> impl Strategy<Value = Op> {
    prop_oneof![
        4 => (0u8..6, any::<bool>(), 0u8..3)
            .prop_map(|(slot, slash, hash)| Op::Upsert { slot, slash, hash }),
        2 => (0u8..6).prop_map(|slot| Op::Remove { slot }),
        1 => (0u8..6).prop_map(|slot| Op::Touch { slot }),
    ]
}

fn slot_url(slot: u8, slash: bool) -> Url {
    let tail = if slash { "/" } else { "" };
    Url::parse(&format!("https://x.dev/d/{slot}{tail}")).unwrap()
}

fn slot_doc(slot: u8, slash: bool, hash: u8) -> Document {
    Document {
        url: slot_url(slot, slash),
        kind: ResourceKind::Text,
        content_hash: u64::from(hash),
        title: None,
        snippet: CompactString::from("s"),
        lang: None,
        tags: smallvec_from(&[]),
        terms: vec![
            CompactString::from(format!("slot{slot}")),
            CompactString::from(format!("hash{hash}")),
        ],
        vector: (0..DIM).map(|i| f32::from(slot) + i as f32 * 0.1).collect(),
        edges: vec![UrlKey::from_url(&slot_url((slot + 1) % 6, false))],
        fetched_at_ms: 1,
        etag: None,
        pinned: false,
    }
}

proptest! {
    /// Every per-document column (metadata, vectors, terms, edges, the
    /// as-fetched URL) moves together through any sequence of upserts,
    /// removals and touches. A model keyed by canonical URL says what the
    /// index must hold; the image must say the same after a round trip, and
    /// rebuilding it must reproduce it byte for byte.
    #[test]
    fn builder_columns_stay_aligned_through_any_edit_sequence(
        ops in prop::collection::vec(op_strategy(), 1..40)
    ) {
        let mut builder = IndexBuilder::new(DIM, Metric::Cosine, 1);
        // canonical URL -> (request form, content hash)
        let mut model: std::collections::BTreeMap<String, (String, u8)> = Default::default();
        for op in &ops {
            match *op {
                Op::Upsert { slot, slash, hash } => {
                    builder.upsert(slot_doc(slot, slash, hash)).unwrap();
                    model.insert(
                        canonicalize(&slot_url(slot, false)),
                        (slot_url(slot, slash).to_string(), hash),
                    );
                }
                Op::Remove { slot } => {
                    let removed = builder.remove(&slot_url(slot, false));
                    let expected = model.remove(&canonicalize(&slot_url(slot, false))).is_some();
                    prop_assert_eq!(removed, expected);
                }
                Op::Touch { slot } => {
                    let touched = builder.touch(&slot_url(slot, true), 99);
                    prop_assert_eq!(touched, model.contains_key(&canonicalize(&slot_url(slot, false))));
                }
            }
        }

        let image = builder.serialize();
        let index = Index::from_bytes(bytes::Bytes::from(image.clone())).unwrap();
        prop_assert_eq!(index.len(), model.len());
        let dense = index.dense().unwrap().to_vec();
        for (i, doc) in index.documents().iter().enumerate() {
            let (fetched_as, hash) = model.get(&doc.url).expect("an indexed page the model lacks");
            prop_assert_eq!(doc.content_hash, u64::from(*hash));
            prop_assert_eq!(index.fetch_url(doc.url_key), Some(fetched_as.as_str()));
            // The row, the terms and the edge list are this document's own.
            let slot: u8 = doc.url.rsplit('/').next().unwrap().parse().unwrap();
            prop_assert_eq!(index.edge_lists()[i].clone(), slot_doc(slot, false, *hash).edges);
            // (Cosine rows are normalized: compare direction by the first two components.)
            let row = &dense[i * DIM..(i + 1) * DIM];
            let want = slot_doc(slot, false, *hash).vector;
            prop_assert!((row[0] * want[1] - row[1] * want[0]).abs() < 1e-4);
            let term = [CompactString::from(format!("slot{slot}"))];
            let query = PreparedQuery {
                vector: &want,
                terms: &term,
                filter: &Filter::All,
                limit: 3,
                rank: RankParams { dense_weight: 0.0, ..RankParams::default() },
            };
            let hits = index.search_prepared(&query).unwrap();
            prop_assert_eq!(hits.iter().next().map(|h| h.url.to_owned()), Some(doc.url.clone()));
        }
        let rebuilt = index.into_builder().unwrap().serialize();
        prop_assert_eq!(rebuilt, image);
    }

    /// Whatever the text, extraction returns: no slice lands inside a
    /// character, in any extractor, for any script.
    #[test]
    fn extractors_never_panic_on_arbitrary_text(
        text in "\\PC{0,400}",
        lead in prop::collection::vec(any::<char>(), 0..130),
        kind in 0usize..7,
    ) {
        use link_r::{AutoExtractor, Extractor, Resource};
        let kinds = [
            ResourceKind::Html, ResourceKind::Markdown, ResourceKind::Code, ResourceKind::Text,
            ResourceKind::Pdf, ResourceKind::Json, ResourceKind::Unknown,
        ];
        // A long first line of arbitrary characters, then the body: the shape
        // that put a title cut inside a multibyte character.
        let mut body: String = lead.into_iter().filter(|c| *c != '\n' && *c != '\r').collect();
        body.push('\n');
        body.push_str(&text);
        let resource = Resource::new(Url::parse("https://x.dev/docs/page").unwrap()).with_kind(kinds[kind]);
        let d = AutoExtractor.extract(&resource, body.as_bytes()).unwrap();
        if matches!(kinds[kind], ResourceKind::Text | ResourceKind::Pdf | ResourceKind::Json | ResourceKind::Unknown) {
            prop_assert!(d.title.as_deref().is_none_or(|t| t.chars().count() <= 120));
        }
        // Truncated mid-character, the bytes are no longer UTF-8 at all.
        for cut in [body.len() / 2, body.len().saturating_sub(1)] {
            let _ = AutoExtractor.extract(&resource, &body.as_bytes()[..cut]);
        }
    }

    /// The best `k` of a BM25 ranking are the first `k` of the full ranking,
    /// in the same order: selecting the top is not allowed to reorder it.
    #[test]
    fn a_bm25_top_k_is_a_prefix_of_the_full_ranking(
        corpus in prop::collection::vec(prop::collection::vec(0u8..6, 0..8), 1..40),
        query in prop::collection::vec(0u8..7, 1..5),
        k in 0usize..12,
    ) {
        use link_r::index::sparse::{Bm25, DEFAULT_B, DEFAULT_K1};
        let term = |t: u8| CompactString::from(format!("t{t}"));
        let docs: Vec<Vec<CompactString>> =
            corpus.iter().map(|d| d.iter().copied().map(term).collect()).collect();
        let bm25 = Bm25::build(&docs, DEFAULT_K1, DEFAULT_B);
        let query: Vec<CompactString> = query.into_iter().map(term).collect();
        let full = bm25.score(&query, None, docs.len());
        let top = bm25.score(&query, None, k);
        prop_assert_eq!(&top[..], &full[..k.min(full.len())]);
        prop_assert!(full.windows(2).all(|w| w[0].1 > w[1].1 || (w[0].1 == w[1].1 && w[0].0 < w[1].0)));
    }
}
