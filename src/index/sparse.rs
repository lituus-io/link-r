// Author: support@lituus.io
// Copyright: lituus-io, all rights reserved
//
//! The BM25 sparse index — the lexical half of hybrid retrieval.
//!
//! Captures exact terms (a resource name, `WIF`, `PSC`) that dense embeddings
//! blur. Built fresh from per-document token lists (so incremental upserts never
//! have to mutate an inverted index in place), serialized with roaring posting
//! lists, and decoded zero-allocation-per-query at search time.

use crate::error::{Error, Result};
use crate::resource::DocId;
use compact_str::CompactString;
use graph_r::bytesio::{put_f32, put_len_prefixed, put_u16, put_u32, Reader};
use roaring::RoaringBitmap;
use std::cmp::Ordering;
use std::collections::HashMap;

/// Standard BM25 term-saturation parameter.
pub const DEFAULT_K1: f32 = 1.2;
/// Standard BM25 length-normalization parameter.
pub const DEFAULT_B: f32 = 0.75;
/// Corpus size below which the `parallel` build path isn't worth rayon's overhead.
#[cfg(feature = "parallel")]
const PAR_MIN_DOCS: usize = 512;

/// One term's posting list: the doc set plus aligned term frequencies.
#[derive(Debug)]
struct TermPosting {
    term: CompactString,
    docs: RoaringBitmap,
    /// Term frequencies, in the same ascending doc order roaring iterates.
    tf: Vec<u16>,
}

/// A queryable, serializable BM25 index.
#[derive(Debug)]
pub struct Bm25 {
    k1: f32,
    b: f32,
    avgdl: f32,
    doc_count: u32,
    doc_len: Vec<u32>,
    terms: Vec<TermPosting>,
    term_index: HashMap<CompactString, usize>,
}

/// Count the term frequencies within one document.
fn local_counts(terms: &[CompactString]) -> HashMap<CompactString, u16> {
    let mut counts: HashMap<CompactString, u16> = HashMap::with_capacity(terms.len());
    for term in terms {
        let entry = counts.entry(term.clone()).or_insert(0);
        *entry = entry.saturating_add(1);
    }
    counts
}

/// One term's postings while the corpus is accumulated: `(doc, tf)` pairs.
type Postings = Vec<(DocId, u16)>;

/// Accumulate `term -> [(doc, tf)]` across the corpus. Dispatches to a rayon
/// path for large corpora; both paths produce equal postings (see the
/// equivalence test).
///
/// Documents are merged in id order, so every posting list comes out sorted by
/// document with no per-term map and no sort afterwards.
fn accumulate(doc_terms: &[Vec<CompactString>]) -> HashMap<CompactString, Postings> {
    #[cfg(feature = "parallel")]
    if doc_terms.len() >= PAR_MIN_DOCS {
        return accumulate_parallel(doc_terms);
    }
    accumulate_sequential(doc_terms)
}

/// Sequential accumulation: per-document local counts merged in doc order.
fn accumulate_sequential(doc_terms: &[Vec<CompactString>]) -> HashMap<CompactString, Postings> {
    let mut acc: HashMap<CompactString, Postings> = HashMap::new();
    for (doc, terms) in doc_terms.iter().enumerate() {
        let doc = doc as DocId;
        for (term, tf) in local_counts(terms) {
            acc.entry(term).or_default().push((doc, tf));
        }
    }
    acc
}

/// Parallel accumulation: per-document local counts computed with rayon, then
/// merged sequentially in doc order — deterministic, so serialization is
/// byte-identical to the sequential path.
#[cfg(feature = "parallel")]
fn accumulate_parallel(doc_terms: &[Vec<CompactString>]) -> HashMap<CompactString, Postings> {
    use rayon::prelude::*;
    let locals: Vec<HashMap<CompactString, u16>> =
        doc_terms.par_iter().map(|t| local_counts(t)).collect();
    let mut acc: HashMap<CompactString, Postings> = HashMap::new();
    for (doc, local) in locals.into_iter().enumerate() {
        let doc = doc as DocId;
        for (term, tf) in local {
            acc.entry(term).or_default().push((doc, tf));
        }
    }
    acc
}

/// Order `(doc, score)` pairs best first: descending score, ascending id on a
/// tie. A total order over the scores BM25 and fusion produce, so the top
/// `limit` are the same whether the whole list is sorted or only selected.
#[allow(clippy::trivially_copy_pass_by_ref)] // the signature `sort_by` takes
pub(crate) fn by_score_then_id(a: &(DocId, f32), b: &(DocId, f32)) -> Ordering {
    b.1.partial_cmp(&a.1)
        .unwrap_or(Ordering::Equal)
        .then(a.0.cmp(&b.0))
}

/// Keep the best `limit` of `ranked`, in order. Selects before sorting, so a
/// large candidate set costs `O(n + limit log limit)` rather than a full sort.
pub(crate) fn top_ranked(mut ranked: Vec<(DocId, f32)>, limit: usize) -> Vec<(DocId, f32)> {
    if limit == 0 {
        return Vec::new();
    }
    if ranked.len() > limit {
        ranked.select_nth_unstable_by(limit - 1, by_score_then_id);
        ranked.truncate(limit);
    }
    ranked.sort_unstable_by(by_score_then_id);
    ranked
}

/// Postings touched per document below which a query is scored through a hash
/// map instead of a per-document array: a selective query (one rare term in a
/// large corpus) should not pay to zero an array the size of the corpus.
const DENSE_SCORE_DIVISOR: u64 = 16;

/// BM25 inverse document frequency of a term in `df` of `n` documents
/// (the `+1` form: never negative).
#[must_use]
#[inline]
pub fn idf(n: f32, df: f32) -> f32 {
    (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
}

/// BM25 weight of a term with frequency `tf` (fractional for field-weighted
/// documents) in a document of length `dl`, before IDF.
#[must_use]
#[inline]
pub fn term_weight(tf: f32, dl: f32, avgdl: f32, k1: f32, b: f32) -> f32 {
    tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * dl / avgdl.max(1.0)))
}

impl Bm25 {
    /// Build from each document's normalized token list (token order irrelevant;
    /// frequencies are counted). `doc_terms[d]` are the tokens of document `d`.
    #[must_use]
    pub fn build(doc_terms: &[Vec<CompactString>], k1: f32, b: f32) -> Self {
        let doc_count = doc_terms.len() as u32;
        let doc_len: Vec<u32> = doc_terms.iter().map(|t| t.len() as u32).collect();
        let total_len: u64 = doc_len.iter().map(|&l| u64::from(l)).sum();
        let avgdl = if doc_count == 0 {
            0.0
        } else {
            total_len as f32 / doc_count as f32
        };

        // term -> (doc -> tf), accumulated across the corpus. The accumulation
        // strategy (sequential or rayon-parallel) does not affect the result: the
        // finalize step below sorts terms and postings, so output is byte-identical.
        let acc = accumulate(doc_terms);

        // Finalize into sorted term postings for deterministic serialization.
        let mut term_strings: Vec<CompactString> = acc.keys().cloned().collect();
        term_strings.sort_unstable();
        let mut terms = Vec::with_capacity(term_strings.len());
        let mut term_index = HashMap::with_capacity(term_strings.len());
        let mut acc = acc;
        for (i, term) in term_strings.into_iter().enumerate() {
            // Already in ascending doc order: documents were merged in order.
            let postings = acc.remove(&term).unwrap_or_default();
            let mut docs = RoaringBitmap::new();
            let mut tf = Vec::with_capacity(postings.len());
            for (d, f) in postings {
                docs.push(d);
                tf.push(f);
            }
            term_index.insert(term.clone(), i);
            terms.push(TermPosting { term, docs, tf });
        }

        Self {
            k1,
            b,
            avgdl,
            doc_count,
            doc_len,
            terms,
            term_index,
        }
    }

    /// Number of documents.
    #[must_use]
    pub fn doc_count(&self) -> u32 {
        self.doc_count
    }

    /// Average document length (for the index header).
    #[must_use]
    pub fn avgdl(&self) -> f32 {
        self.avgdl
    }

    /// BM25 `k1`.
    #[must_use]
    pub fn k1(&self) -> f32 {
        self.k1
    }

    /// BM25 `b`.
    #[must_use]
    pub fn b(&self) -> f32 {
        self.b
    }

    /// Score documents against `query_terms` (already normalized), optionally
    /// restricted to `allowed`. Returns the top `limit` `(DocId, score)` descending.
    #[must_use]
    pub fn score(
        &self,
        query_terms: &[CompactString],
        allowed: Option<&RoaringBitmap>,
        limit: usize,
    ) -> Vec<(DocId, f32)> {
        if self.doc_count == 0 || limit == 0 {
            return Vec::new();
        }
        // De-duplicate query terms so a repeated term doesn't double-count idf.
        let mut postings: Vec<&TermPosting> = Vec::with_capacity(query_terms.len());
        for (i, term) in query_terms.iter().enumerate() {
            if query_terms[..i].contains(term) {
                continue;
            }
            if let Some(&ti) = self.term_index.get(term) {
                postings.push(&self.terms[ti]);
            }
        }
        let touched: u64 = postings.iter().map(|p| p.docs.len()).sum();
        let ranked = if touched.saturating_mul(DENSE_SCORE_DIVISOR) >= u64::from(self.doc_count) {
            self.score_dense(&postings, allowed)
        } else {
            self.score_sparse(&postings, allowed)
        };
        top_ranked(ranked, limit)
    }

    /// One posting's contribution to one document.
    #[inline]
    fn contribution(&self, idf: f32, doc: DocId, tf: u16) -> Option<f32> {
        // `get`, not indexing: the loader refuses a posting past the table.
        let dl = *self.doc_len.get(doc as usize)? as f32;
        Some(idf * term_weight(f32::from(tf), dl, self.avgdl, self.k1, self.b))
    }

    /// Score through a per-document array: no hashing in the inner loop. Each
    /// document's contributions are added in query-term order, exactly as
    /// [`Self::score_sparse`] adds them, so the two agree bit for bit.
    fn score_dense(
        &self,
        postings: &[&TermPosting],
        allowed: Option<&RoaringBitmap>,
    ) -> Vec<(DocId, f32)> {
        let n = self.doc_count as f32;
        let mut scores = vec![0.0f32; self.doc_len.len()];
        let mut seen = vec![false; self.doc_len.len()];
        let mut hit: Vec<DocId> = Vec::new();
        for posting in postings {
            let idf = idf(n, posting.docs.len() as f32);
            for (doc, &tf) in posting.docs.iter().zip(&posting.tf) {
                if allowed.is_some_and(|a| !a.contains(doc)) {
                    continue;
                }
                let Some(add) = self.contribution(idf, doc, tf) else {
                    continue;
                };
                let slot = doc as usize;
                scores[slot] += add;
                if !seen[slot] {
                    seen[slot] = true;
                    hit.push(doc);
                }
            }
        }
        hit.into_iter().map(|d| (d, scores[d as usize])).collect()
    }

    /// Score through a hash map: for a query touching few documents.
    fn score_sparse(
        &self,
        postings: &[&TermPosting],
        allowed: Option<&RoaringBitmap>,
    ) -> Vec<(DocId, f32)> {
        let n = self.doc_count as f32;
        let mut scores: HashMap<DocId, f32> = HashMap::new();
        for posting in postings {
            let idf = idf(n, posting.docs.len() as f32);
            for (doc, &tf) in posting.docs.iter().zip(&posting.tf) {
                if allowed.is_some_and(|a| !a.contains(doc)) {
                    continue;
                }
                if let Some(add) = self.contribution(idf, doc, tf) {
                    *scores.entry(doc).or_insert(0.0) += add;
                }
            }
        }
        scores.into_iter().collect()
    }

    /// Reconstruct each document's term multiset (term repeated by frequency).
    ///
    /// Term *order* within a document is not preserved, but BM25 is order-free, so
    /// this losslessly seeds a rebuild after an incremental upsert.
    #[must_use]
    pub fn to_doc_terms(&self) -> Vec<Vec<CompactString>> {
        let mut docs: Vec<Vec<CompactString>> = vec![Vec::new(); self.doc_count as usize];
        for posting in &self.terms {
            for (doc, &tf) in posting.docs.iter().zip(&posting.tf) {
                let bucket = &mut docs[doc as usize];
                for _ in 0..tf {
                    bucket.push(posting.term.clone());
                }
            }
        }
        docs
    }

    /// Serialize to the BM25 section payload.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        put_f32(&mut buf, self.k1);
        put_f32(&mut buf, self.b);
        put_f32(&mut buf, self.avgdl);
        put_u32(&mut buf, self.doc_count);
        put_u32(&mut buf, self.terms.len() as u32);
        for &len in &self.doc_len {
            put_u32(&mut buf, len);
        }
        for posting in &self.terms {
            put_len_prefixed(&mut buf, posting.term.as_bytes());
            put_u32(&mut buf, posting.docs.len() as u32);
            let mut roaring_bytes = Vec::new();
            posting
                .docs
                .serialize_into(&mut roaring_bytes)
                .expect("roaring serialize into Vec is infallible");
            put_len_prefixed(&mut buf, &roaring_bytes);
            for &tf in &posting.tf {
                put_u16(&mut buf, tf);
            }
        }
        buf
    }

    /// Decode from a BM25 section payload.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut r = Reader::new(bytes);
        let k1 = r.f32()?;
        let b = r.f32()?;
        let avgdl = r.f32()?;
        let doc_count = r.u32()?;
        let term_count = r.u32()?;
        // Cap every pre-allocation by remaining bytes so a malicious count cannot
        // trigger a huge allocation before the reader runs out of input.
        let mut doc_len = Vec::with_capacity((doc_count as usize).min(r.remaining()));
        for _ in 0..doc_count {
            doc_len.push(r.u32()?);
        }
        let mut terms = Vec::with_capacity((term_count as usize).min(r.remaining()));
        let mut term_index = HashMap::with_capacity((term_count as usize).min(r.remaining()));
        for i in 0..term_count as usize {
            let term = CompactString::from(r.blob()?);
            let df = r.u32()? as usize;
            let roaring_bytes = r.len_prefixed()?;
            let docs = RoaringBitmap::deserialize_from(roaring_bytes)
                .map_err(|e| Error::format(format!("roaring decode: {e}")))?;
            if docs.len() as usize != df {
                return Err(Error::format("BM25 df mismatch"));
            }
            // A posting indexes `doc_len` at score time and the metadata table
            // when hits are read, so an id past the corpus must be refused
            // here: the container checksum proves integrity, not validity.
            if docs.max().is_some_and(|max| max >= doc_count) {
                return Err(Error::format(
                    "BM25 posting names a document past doc_count",
                ));
            }
            let mut tf = Vec::with_capacity(df.min(r.remaining()));
            for _ in 0..df {
                tf.push(r.u16()?);
            }
            term_index.insert(term.clone(), i);
            terms.push(TermPosting { term, docs, tf });
        }
        Ok(Self {
            k1,
            b,
            avgdl,
            doc_count,
            doc_len,
            terms,
            term_index,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn terms(words: &[&str]) -> Vec<CompactString> {
        words.iter().map(|w| CompactString::from(*w)).collect()
    }

    fn sample() -> Bm25 {
        // doc0: about cats; doc1: about dogs; doc2: cats and dogs
        let docs = vec![
            terms(&["the", "cat", "sat", "cat"]),
            terms(&["the", "dog", "ran"]),
            terms(&["cat", "and", "dog"]),
        ];
        Bm25::build(&docs, DEFAULT_K1, DEFAULT_B)
    }

    #[test]
    fn sequential_and_parallel_accumulate_agree() {
        // A corpus large enough to engage the parallel path; both accumulation
        // strategies must yield identical counts (byte-reproducibility follows).
        let mut docs: Vec<Vec<CompactString>> = Vec::new();
        for i in 0..600usize {
            docs.push(vec![
                CompactString::from("common"),
                CompactString::from(format!("t{}", i % 23)),
                CompactString::from(format!("u{}", i % 7)),
            ]);
        }
        let seq = accumulate_sequential(&docs);
        #[cfg(feature = "parallel")]
        {
            let par = accumulate_parallel(&docs);
            assert_eq!(seq, par, "parallel accumulation diverged from sequential");
        }
        // The full build is deterministic regardless of the path taken.
        let bytes_a = Bm25::build(&docs, DEFAULT_K1, DEFAULT_B).to_bytes();
        let bytes_b = Bm25::build(&docs, DEFAULT_K1, DEFAULT_B).to_bytes();
        assert_eq!(bytes_a, bytes_b);
        assert_eq!(seq.get("common").map(Vec::len), Some(600));
        // Every posting list is already in ascending document order.
        assert!(seq.values().all(|p| p.windows(2).all(|w| w[0].0 < w[1].0)));
    }

    #[test]
    fn scores_rank_relevant_docs_first() {
        let bm = sample();
        let hits = bm.score(&terms(&["cat"]), None, 10);
        // doc0 has tf=2 for "cat", doc2 has tf=1 → doc0 should rank first.
        assert_eq!(hits[0].0, 0);
        assert!(hits.iter().any(|(d, _)| *d == 2));
        assert!(!hits.iter().any(|(d, _)| *d == 1)); // doc1 has no "cat"
    }

    #[test]
    fn idf_decreases_with_document_frequency() {
        let bm = sample();
        // "cat" appears in 2 docs, a unique rare term would score higher idf.
        let common = bm.score(&terms(&["the"]), None, 10); // appears in 2 docs
        let rare = bm.score(&terms(&["sat"]), None, 10); // appears in 1 doc
                                                         // rare term's top score should exceed the common term's top score.
        assert!(rare[0].1 > common[0].1);
    }

    #[test]
    fn allowed_filter_restricts_results() {
        let bm = sample();
        let mut allowed = RoaringBitmap::new();
        allowed.insert(2);
        let hits = bm.score(&terms(&["cat"]), Some(&allowed), 10);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, 2);
    }

    #[test]
    fn repeated_query_term_not_double_counted() {
        let bm = sample();
        let once = bm.score(&terms(&["cat"]), None, 10);
        let twice = bm.score(&terms(&["cat", "cat"]), None, 10);
        assert!((once[0].1 - twice[0].1).abs() < f32::EPSILON);
    }

    #[test]
    fn unknown_terms_score_nothing() {
        let bm = sample();
        assert!(bm.score(&terms(&["zebra"]), None, 10).is_empty());
    }

    #[test]
    fn serialization_roundtrips() {
        let bm = sample();
        let bytes = bm.to_bytes();
        let decoded = Bm25::from_bytes(&bytes).unwrap();
        assert_eq!(decoded.doc_count, bm.doc_count);
        assert!((decoded.avgdl - bm.avgdl).abs() < 1e-6);
        // identical scoring after roundtrip
        let a = bm.score(&terms(&["cat", "dog"]), None, 10);
        let b = decoded.score(&terms(&["cat", "dog"]), None, 10);
        assert_eq!(a, b);
    }

    #[test]
    fn decode_rejects_truncated_bytes() {
        let bytes = sample().to_bytes();
        assert!(Bm25::from_bytes(&bytes[..bytes.len() / 2]).is_err());
    }

    #[test]
    fn decode_rejects_huge_counts_without_oom() {
        // Regression for the fuzz-found OOM: huge doc/term counts with a truncated
        // body must error via capped pre-allocation, not allocate gigabytes.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&DEFAULT_K1.to_bits().to_le_bytes());
        bytes.extend_from_slice(&DEFAULT_B.to_bits().to_le_bytes());
        bytes.extend_from_slice(&1.0f32.to_bits().to_le_bytes());
        bytes.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // doc_count
        bytes.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // term_count
        assert!(Bm25::from_bytes(&bytes).is_err());
    }

    #[test]
    fn empty_corpus_scores_nothing() {
        let bm = Bm25::build(&[], DEFAULT_K1, DEFAULT_B);
        assert!(bm.score(&terms(&["cat"]), None, 10).is_empty());
    }

    /// A posting may only name documents the index holds. An image whose BM25
    /// section was built over more documents than its metadata (checksums
    /// intact) used to load and then index past `doc_len` on the first search.
    #[test]
    fn a_posting_past_doc_count_is_refused() {
        let mut docs = vec![Vec::new(); 6];
        docs[5] = terms(&["needle"]);
        let mut bytes = Bm25::build(&docs, DEFAULT_K1, DEFAULT_B).to_bytes();
        // Claim a one-document corpus: doc_count is the u32 after k1, b, avgdl.
        // The five trailing doc_len entries then shift the term table, so the
        // payload is rebuilt rather than patched in place.
        let mut patched = Vec::new();
        patched.extend_from_slice(&bytes[..12]);
        patched.extend_from_slice(&1u32.to_le_bytes());
        patched.extend_from_slice(&bytes[16..20]); // term_count
        patched.extend_from_slice(&bytes[20..24]); // doc_len[0]
        patched.extend_from_slice(&bytes[20 + 6 * 4..]); // the term table
        bytes = patched;
        let err = Bm25::from_bytes(&bytes).unwrap_err();
        assert!(err.to_string().contains("past doc_count"), "{err}");
    }

    /// The scorer as it was before the per-document array and the selection:
    /// one hash map, one full sort. Kept as the reference the fast paths must
    /// reproduce exactly.
    fn reference_score(
        bm25: &Bm25,
        query_terms: &[CompactString],
        allowed: Option<&RoaringBitmap>,
        limit: usize,
    ) -> Vec<(DocId, f32)> {
        if bm25.doc_count == 0 || limit == 0 {
            return Vec::new();
        }
        let n = bm25.doc_count as f32;
        let mut scores: HashMap<DocId, f32> = HashMap::new();
        let mut seen: std::collections::HashSet<&CompactString> = std::collections::HashSet::new();
        for term in query_terms {
            if !seen.insert(term) {
                continue;
            }
            let Some(&ti) = bm25.term_index.get(term) else {
                continue;
            };
            let posting = &bm25.terms[ti];
            let idf = idf(n, posting.docs.len() as f32);
            for (doc, &tf) in posting.docs.iter().zip(&posting.tf) {
                if allowed.is_some_and(|a| !a.contains(doc)) {
                    continue;
                }
                let dl = bm25.doc_len[doc as usize] as f32;
                *scores.entry(doc).or_insert(0.0) +=
                    idf * term_weight(f32::from(tf), dl, bm25.avgdl, bm25.k1, bm25.b);
            }
        }
        let mut ranked: Vec<(DocId, f32)> = scores.into_iter().collect();
        ranked.sort_by(by_score_then_id);
        ranked.truncate(limit);
        ranked
    }

    /// A deterministic pseudo-random corpus: `docs` documents over `vocab`
    /// terms, lengths varying, many exact score ties.
    fn corpus(docs: usize, vocab: usize, seed: u64) -> Vec<Vec<CompactString>> {
        let mut state = seed | 1;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        (0..docs)
            .map(|_| {
                let len = (next() % 12) as usize;
                (0..len)
                    .map(|_| CompactString::from(format!("t{}", next() % vocab as u64)))
                    .collect()
            })
            .collect()
    }

    #[test]
    fn both_scoring_paths_reproduce_the_reference_exactly() {
        for (docs, vocab, seed) in [
            (1, 3, 1),
            (40, 6, 2),
            (700, 9, 3),
            (700, 400, 4),
            (3000, 50, 5),
        ] {
            let bm25 = Bm25::build(&corpus(docs, vocab, seed), DEFAULT_K1, DEFAULT_B);
            let allowed: RoaringBitmap = (0..docs as u32).filter(|d| d % 3 != 0).collect();
            let queries: Vec<Vec<CompactString>> = vec![
                vec!["t0".into()],
                vec!["t1".into(), "t2".into(), "t1".into()],
                (0..vocab.min(8))
                    .map(|i| CompactString::from(format!("t{i}")))
                    .collect(),
                vec!["absent".into(), format!("t{}", vocab - 1).into()],
                Vec::new(),
            ];
            for q in &queries {
                for limit in [0, 1, 3, 10, docs, docs + 5] {
                    for filter in [None, Some(&allowed)] {
                        let want = reference_score(&bm25, q, filter, limit);
                        assert_eq!(
                            bm25.score(q, filter, limit),
                            want,
                            "{docs} {vocab} {q:?} {limit}"
                        );
                        // Each path on its own, whichever `score` would pick.
                        let postings: Vec<&TermPosting> = {
                            let mut seen = Vec::new();
                            q.iter()
                                .filter(|t| {
                                    let new = !seen.contains(t);
                                    seen.push(*t);
                                    new
                                })
                                .filter_map(|t| bm25.term_index.get(t).map(|&i| &bm25.terms[i]))
                                .collect()
                        };
                        assert_eq!(top_ranked(bm25.score_dense(&postings, filter), limit), want);
                        assert_eq!(
                            top_ranked(bm25.score_sparse(&postings, filter), limit),
                            want
                        );
                    }
                }
            }
        }
    }

    /// The image the builder writes is a function of the corpus alone: the
    /// same bytes from either accumulation path, and the bytes the reference
    /// construction (a map per term, sorted afterwards) produces.
    #[test]
    fn the_build_is_byte_identical_to_the_reference_construction() {
        for (docs, vocab, seed) in [(0, 3, 1), (1, 3, 2), (60, 7, 3), (900, 300, 4)] {
            let doc_terms = corpus(docs, vocab, seed);
            let built = Bm25::build(&doc_terms, DEFAULT_K1, DEFAULT_B).to_bytes();

            let mut by_term: std::collections::BTreeMap<
                CompactString,
                std::collections::BTreeMap<DocId, u16>,
            > = std::collections::BTreeMap::new();
            for (doc, terms) in doc_terms.iter().enumerate() {
                for term in terms {
                    let tf = by_term
                        .entry(term.clone())
                        .or_default()
                        .entry(doc as DocId)
                        .or_insert(0);
                    *tf = tf.saturating_add(1);
                }
            }
            let reference = Bm25 {
                k1: DEFAULT_K1,
                b: DEFAULT_B,
                avgdl: if docs == 0 {
                    0.0
                } else {
                    doc_terms.iter().map(|t| t.len() as u64).sum::<u64>() as f32 / docs as f32
                },
                doc_count: docs as u32,
                doc_len: doc_terms.iter().map(|t| t.len() as u32).collect(),
                terms: by_term
                    .into_iter()
                    .map(|(term, postings)| TermPosting {
                        term,
                        docs: postings.keys().copied().collect(),
                        tf: postings.values().copied().collect(),
                    })
                    .collect(),
                term_index: HashMap::new(),
            };
            assert_eq!(built, reference.to_bytes(), "{docs} {vocab}");
            assert_eq!(
                Bm25::build(&doc_terms, DEFAULT_K1, DEFAULT_B).to_bytes(),
                Bm25::from_bytes(&built).unwrap().to_bytes()
            );
        }
    }
}
