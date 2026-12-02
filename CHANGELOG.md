# Changelog

All notable changes to link-r are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning is
[SemVer](https://semver.org/spec/v2.0.0.html).

## 0.4.6

Fixes for four defects reproduced against 0.4.5, the hardening around them,
and one dependency advisory. Additive: no public item is removed or changed.
The format stays version 2, and every existing index reads, saves and
re-serializes byte for byte.

### Behaviour changes to know about

- **Refresh evicts what is gone and keeps what is refused.** Over real HTTP
  the retention policy was inverted: a `404` arrived as a generic `Http` error
  the eviction path did not match, so dead pages were kept forever, while `401`
  and `403` were evicted, so a lapsed token or a 403-shaped rate limit emptied
  a private index. Now `404` and `410` evict; `401` and `403` are counted in
  `failed` and the page is kept. `RefreshBuilder::evict_forbidden(true)`
  (Python: `refresh(evict_forbidden=True)`) evicts those as well.
- **`HttpFetcher` reports a `404` as `Error::NotFound`**, not
  `Error::Http { status: 404 }`. A caller matching on the latter must match
  the former.
- **A re-crawl counts as a check.** `update`, `update_github` and
  `KnowledgeBase::sync_crawl` now advance a page's fetch time when they find
  it unchanged (same body, or a `304`), and store the validator they
  received. They did neither, so `refresh().max_age(..)` evicted pages
  confirmed live moments earlier. One consequence: a re-crawl that changes no
  content still changes the image (its timestamps), so `Remote::publish`
  uploads a new generation after it.
- **GitHub syncs remove files deleted upstream.** `update_github` removes
  unpinned documents under the synced spec that the tree no longer lists, and
  reports each as `PageChange::Removed` (which `bridge` tombstones). The
  listing that decides this ignores the depth, size and extension filters, so
  narrowing a sync deletes nothing; a truncated or failed listing deletes
  nothing.
- **Redirects.** `HttpFetcher` follows redirects itself, at most five, and
  sends no credential of any kind once a hop leaves the origin the request
  was issued for. `reqwest` strips only `Authorization`; a custom header
  credential (`StaticTokenAuth::header`) used to be forwarded to wherever a
  page pointed. A redirect that cannot be followed is an error rather than an
  empty page. `HttpFetcher::with_client` keeps the caller's client and that
  client's redirect policy.
- **HTML extraction reads every visible text node once.** Text in `<div>`,
  `<span>`, `<pre>`, `<code>` and the like was dropped; text in a link inside
  a paragraph, list item or table cell was counted twice. `<noscript>` and
  `<template>` content is no longer indexed. Term lists, and so rankings, of
  re-indexed HTML pages change accordingly; stored documents are untouched
  until their content changes.

### Fixed

- `extract_plain` panicked when byte 120 of a document's first line fell
  inside a multibyte character. Titles are cut by character.
- A checksum-valid image whose BM25 postings named a document past the table
  loaded, then panicked at search time. `Index::from_bytes` / `open` refuse it
  (`BM25 posting names a document past doc_count`, `BM25 doc-count
  mismatch`), and reading hits no longer indexes unchecked.
- Refresh requested a page's canonical URL, which drops a trailing slash and
  sorts the query: a page living at `/docs/` was asked for at `/docs`. The
  URL a page was fetched under is now kept (new optional section, kind 8,
  `format::extension::FETCH_URLS`, written only when some document's request
  form differs, ignored by older readers; userinfo and fragment are never
  stored) and used by refresh
  and by the conditional re-crawl. `Index::fetch_url(key)` exposes it. For
  an index written before this, a directory-shaped URL that answers gone is
  retried once with its slash before it is evicted.
- A TTL refresh between two GitHub syncs sent each blob SHA as an
  `If-None-Match`, then stored the raw host's entity tag over it, so the next
  sync fetched every file again. Blob SHAs are stored as `git:<sha>` (a bare
  SHA from an older index still matches) and are never sent as entity tags.
- `Remote::publish` deleted the previous image the moment `HEAD` moved, so a
  replica that had read the old `HEAD` and not yet fetched its image got a
  missing object. The previous image is kept for one more generation.

### Added

- `RefreshBuilder::evict_forbidden`, `LinkIndex::mark_revalidated`,
  `Index::fetch_url`, `IndexWriter::add_extension`, `IndexFile::extension`
  and `has_extension`, `GitHubSource::take_listed` and `GithubListing`,
  `StaticTokenAuth::header_scoped`, `OAuthRefreshAuth::scoped_to`.
- Fuzz targets `fuzz_index_mutate` (a valid image with section payloads and
  header fields rewritten and the checksums sealed again: the input that
  finds a loader accepting an incoherent index) and `fuzz_extract`
  (arbitrary bytes through every extractor). The two index targets now
  search, walk and rebuild every image they manage to load.

### Performance

- BM25 scoring accumulates into a per-document array when a query touches a
  meaningful share of the corpus (a hash map otherwise), and both it and
  fusion select the top `limit` instead of sorting every candidate.
- The BM25 build appends postings in document order instead of building and
  sorting a map per term. Same bytes out.
- HTML extraction walks the parsed tree once instead of running five selector
  queries over it.

Old and new binaries alternated on one machine (best of four runs each;
two untouched controls read 1.00 and 1.01):

| benchmark | 0.4.5 | 0.4.6 |
|---|---|---|
| `kernels/bm25_score` (10k docs, 8-term query) | 1.30 ms | 203 µs |
| `kernels/bm25_score_selective` (one rare term) | 188 ns | 164 ns |
| `kernels/rrf_fuse` (two 100-candidate lists) | 13.2 µs | 4.7 µs |
| `query/10000` (hybrid search end to end) | 3.78 ms | 2.32 ms |
| `kernels/bm25_build` (10k docs) | 22.2 ms | 15.7 ms |
| `crawl_kernels/extract_html` (8 KiB page) | 64.5 µs | 54.1 µs |
| `build/10000` | 31.4 ms | 30.7 ms |

Every fast path is checked against the implementation it replaced: scoring
and selection reproduce the old ranking exactly, score for score, and the
build reproduces the old bytes.

### Security

- `url` 2.5.9 in every lockfile, and as the manifest floor (RUSTSEC-2026-0592).

## 0.4.5

- Security: every lockfile (crate, Python binding, fuzz) refreshed to
  patched releases. The PyPI wheels are built from these.
  - rustls-webpki 0.103.16 and webpki-roots 1.0.11 (RUSTSEC-2026-0382,
    -0381): certificate paths through the distrusted emSign intermediates,
    whose private keys are public, are rejected. This is the TLS stack that
    `HttpFetcher` and the `onnx` model download use.
  - zstd 0.13.4, zstd-safe 7.4.0 and zstd-sys 2.1.2 (RUSTSEC-2026-0391,
    -0398, -0403, -0410, plus the unsound notices RUSTSEC-2026-0395 to
    -0397 and -0399 to -0406). link-r only calls `zstd::bulk`, which none of
    these reach, but the patched code is what ships.
- The Security workflow fails only on vulnerabilities. Unmaintained and
  unsound advisories and yanked crates are reported as warnings on the run
  instead of failing it.
- Builds against uu-graph-r 0.6.1 and uu-objstore-r 0.4.2, the patch releases
  carrying the same lockfile refresh (the sibling pins move from v0.6.0 and
  v0.4.1).
- No API or behaviour change.

## 0.4.4

- Accepts uu-objstore-r 0.4 beside 0.2 and 0.3 (`>=0.2.0, <0.5`). 0.4 adds a
  request policy and caller-only credentials to its HTTP client; link-r does
  not use that client, so there is no API or behaviour change here, and a
  build that takes objstore-r 0.4 no longer pulls a second objstore-r core.
- CI and the release now build against the siblings the lockfile names
  (graph-r v0.6.0, objstore-r v0.4.1); the pins had stayed at graph-r v0.4.1
  and objstore-r v0.2.1. CI fails when the lockfile does not match them.

## 0.4.3

- Builds on uu-graph-r 0.4, 0.5 or 0.6 (`>=0.4.0, <0.7`), so a graph-r 0.6
  build -- one checksummed log record per transaction, whole or absent
  after a crash -- can link link-r without a duplicate graph-r core. No API
  or behaviour change here: `bridge` keeps calling `set_edges`, which stays
  infallible in 0.6, and the suite passes against 0.6.
- Accepts uu-objstore-r 0.3 beside 0.2 (`>=0.2.0, <0.4`): 0.3 bounds GCS
  transfers by stalls rather than sizes and resumes uploads and downloads.
  link-r uses its defaults, so nothing else changes.

## 0.4.2

- Builds on uu-graph-r 0.4 or 0.5 (`>=0.4.0, <0.6`), so a graph-r 0.5
  build -- writer lock taken per commit, so several processes can write one
  store -- can link link-r without a duplicate graph-r core. No API or
  behaviour change; the suite passes against both minor lines.

## 0.4.1

- Security: every lockfile (crate, Python binding, fuzz) refreshed to
  patched releases, among them rustls 0.23.46 (RUSTSEC-2026-0346, -0347,
  -0348, -0349) and the earlier rustls and quinn-proto fixes
  (RUSTSEC-2026-0285, -0338 to -0342). The PyPI wheels are built from these.
- The Security workflow audits all three lockfiles, not only the crate's.
- CI: cargo-deny runs on the host; the golden test reads byte-exact fixtures
  on Windows.
- Builds against uu-graph-r 0.4.1 and uu-objstore-r 0.2.1.

## 0.4.0

Breaking: index format 2 (indexes from 0.3 are rebuilt by re-indexing; the
golden fixture moved to `tests/fixtures/v0.4.0`, whose dump is the 0.2.0 dump
unchanged — every document, score and edge survives the change).

- The file is a `graph_r::container`: one checksum per byte, zero padding,
  per-section flags; the separate whole-file trailer is gone.
- Byte codecs, mmap (`cast_f32`), atomic writes, hashing and the text rules
  are graph-r's core; `link_r::UrlKey` is `graph_r::UrlKey`, built through
  the `UrlKeyExt` trait (`UrlKey::from_url`, `UrlKey::parse`).
- Retry status set, jittered backoff and `Retry-After` (both RFC 9110 forms)
  are objstore-r's `net` policy, shared with every HTTP client of the stack.
- `index::sparse::{idf, term_weight}` and `index::fuse::rrf_term`: the BM25
  and RRF formulas, public for indexes with their own layout (crab-r's
  schema linker, graph-r-kb's fused lookups).
- Published as **uu-link-r** on crates.io (the library is still `link_r`).
  The former satellite crates are features: `remote` (was link-r-objstore;
  `link_r::remote::Remote`, on `objstore_r::fenced`), `graph` (the graph-r
  bridge, was graph-r-link; `link_r::bridge`) and `kb` (was graph-r-kb;
  `link_r::kb::KnowledgeBase`), plus `gcs`.

## 0.3.0

Additive release: every 0.2 API, feature, file format and default behaviour
is unchanged (`cargo semver-checks` against 0.2.0: 196/196 checks pass as a
minor release), and indexes written by 0.2.0 read identically from disk and
from bytes, save byte-identically, and re-serialize byte-identically
(golden fixture in `tests/fixtures/v0.2.0`).

### In-memory images (object storage)

- `Index::from_bytes(Bytes)` and `Index::serialize()`; `LinkIndex::from_bytes`
  and `LinkIndex::to_bytes`. The dense block is borrowed from the buffer when
  it is `f32`-aligned (copied once otherwise), so an index fetched from a
  bucket is searched without a temp file or a second copy.
- New crate `objstore/` (**link-r-objstore**): `Remote::load`, `publish`
  (create-only generations + conditional `HEAD` swap; a racing publisher is
  fenced), `load_if_changed` / `load_if_changed_into` (one metadata request
  when unchanged; the latter refreshes a replica in place), and
  `load_or_empty_with` (a writer's first start), over
  objstore-r's GCS, local-directory and in-memory backends. Separate crate,
  so link-r's own manifest gains no dependency.

### Bring your own embedder

- `LinkIndex<E: Embedder = DefaultEmbedder>`: existing code infers exactly
  as before; `open_or_create_with`, `open_with`, `in_memory_with` and
  `from_bytes_with` take any `Embedder` (e.g. a remote embedding API), and
  the header's embedder-identity check still refuses a mismatched index.
  The update/refresh/GitHub builders follow the index's embedder.
- `facade::default_embedder()` is public; `LinkIndex::embedder()`.
- `LinkIndex::reload_from_bytes`: swap a newer image in place, keeping the
  embedder (the replica refresh path).

### Performance and resources

- `LinkIndex::freeze()`: after a sync, replace the builder and its search
  snapshot (two copies of the corpus) with one image searched zero-copy.
- Saving an index that was loaded and not mutated writes the original image
  (no decode/re-encode, no zstd pass).
- One HTTP client per `LinkIndex`, reused by every update/refresh/GitHub
  run (connection pool and TLS configuration survive between runs); same
  client configuration as `HttpFetcher::new`.

### Fixes

- `atomic_write` temporaries are named by pid **and** a process-wide counter
  and created exclusively: two threads (or two indexes) saving in one process
  could previously truncate each other's half-written temporary.

### Security

- Lockfiles (crate and Python binding) move to rustls 0.23.45 for
  RUSTSEC-2026-0285.

### Tooling

- Fuzz target `fuzz_index_from_bytes` (every buffer alignment; accepted
  images must re-serialize to themselves), seeded with the 0.2.0 fixture.
- Benchmarks for image load and the save fast path; CI jobs for the
  objstore crate (with the GCS emulator), semver and the golden fixture;
  `scripts/ci-local.sh`.
- `rust-version` is now 1.89; the pinned nightly is unchanged.

## 0.2.0

### GitHub tree-API source (feature `github`)

Index a GitHub repository — or one subdirectory of it — without crawling
anything, and without depending on its link structure:

- One `git/trees/{ref}?recursive=1` call lists every file with its blob SHA.
  The SHA is the change token: entries matching a caller-supplied validator
  are reported as revalidated and **never fetched**, so an unchanged
  repository costs **exactly one HTTPS request per sync**. Oversized files
  are skipped from the tree's own size field — no fetch ever issued.
- New/changed blobs are fetched from raw.githubusercontent.com, classified by
  path (raw serves everything as `text/plain`), and yielded with the blob SHA
  as their entity tag — which a persistent backend stores and hands back as
  the next sync's validators, closing the loop across process restarts.
- `GithubSpec::parse` accepts both spellings and normalizes them:
  `https://github.com/owner/repo[/tree/ref[/dir]]` and
  `github:owner/repo@ref[//dir]` (the only unambiguous form for branch names
  containing `/`). A bare repo resolves its default branch with one extra call.
- `GithubAuth` confines the bearer token to exactly `api.github.com` and
  `raw.githubusercontent.com` (overridable for GHE) — a document may link
  anywhere; the token must not follow. Works for public, private, and
  internal repositories (raw accepts `Bearer`).
- Facade: `LinkIndex::update_github(spec)` with token/depth (directory
  levels)/max-bytes/extension filters, folding revalidated files into the
  report exactly as the crawler folds 304s.
- Hermetic end-to-end tests against a loopback fake GitHub pin the counts:
  1 tree call + 0 fetches for an unchanged repo, +1 fetch for a one-file
  change, typed error on a truncated listing, depth/extension confinement,
  and token confinement to the two hosts.

### Fixed

- Content-type classification now refines a generic `text/plain` with path
  evidence (`ResourceKind::refine_with_path`): raw.githubusercontent serves
  `.md` as `text/plain`, which classified markdown as plain text and disabled
  link-following on the crawl path. A specific header claim is never
  overridden.

### CI

- The Python-binding job runs on Linux, macOS, and Windows on every push (it
  was ubuntu-only outside releases), so persisted-store read/write is proven
  per-OS continuously.

## 0.1.0

Initial release: a tiny, embeddable crawl-and-resolve link index. Give it a
parent URL; it crawls sublinks to a configurable depth, distills each page, and
builds a small mmap-able hybrid index. Queries resolve to ranked **remote URLs** —
document bodies stay at the URL and are fetched lazily by the caller.

### Acquisition

- Recursive crawler with settable depth, scope (path-prefix, same-host,
  subdomains, allowlist), page caps, bounded concurrency, per-host politeness
  pacing, retry with `Retry-After` honoured in both RFC 9110 forms, optional
  `robots.txt`, and independent follow/index filters.
- **Conditional revalidation**: stored ETags are sent as `If-None-Match`, a 304
  skips the body entirely, and previously indexed links keep the crawl frontier
  alive — so a re-crawl of an unchanged site transfers zero bodies.
- rustls-only HTTP fetcher with redirect handling, incremental size caps that
  chunked encoding cannot bypass, gzip, and pluggable auth (anonymous,
  host-scoped bearer tokens in zeroizing secrets, single-flight OAuth refresh).
- Filesystem source for local corpora and hermetic tests.

### Extraction

- Per-format extractors — HTML via a fuzz-hardened byte scanner plus DOM,
  Markdown with front-matter and ATX headings, code, and plain text — each
  distilling a page into a `Descriptor`: title, headings with depths, keywords,
  tags, snippet, BM25 terms, embed text, and outbound links.
- One canonicalization recipe and one `UrlKey` (xxh3 of the canonical URL),
  emitted from a single chunk stream so the key is identical to the hash of the
  canonical string by construction, not by convention.

### Index

- A single mmap-able file: dense vectors, BM25, document metadata, and a
  persisted link graph, all checksummed, byte-reproducible, and loaded
  zero-copy.
- Hybrid retrieval: dense embeddings fused with BM25 via reciprocal-rank
  fusion, categorical metadata prefilters, an optional one-hop graph boost, and
  `related(url)` over outbound targets and co-cited siblings.
- Knowledge-base lifecycle: TTL `refresh()`, subset refresh by URL, eviction,
  pinning, and `export()` for external backends to absorb.

### Embedders and features

- Deterministic zero-dependency hash embedder by default; ONNX `bge-small`
  behind the `onnx` feature.
- Fine-grained features so capability is installed by requirement:
  `hash`, `onnx`, `markdown`, `html`, `http`, `crawl`, `fs`, `oauth`, `robots`,
  `quant`, `parallel`.

### Verification

- Unit, hermetic pipeline, property, and security suites; three fuzz targets;
  criterion benchmarks; zero clippy warnings.
- Security posture is tested, not assumed: tokens are stripped on cross-host
  redirects, withheld from foreign hosts, never rendered in `Debug`, and URL
  userinfo is never persisted.

### Python bindings

- PyO3/maturin wheel exposing the three-verb facade (`update`, `search`,
  `refresh`) with the GIL released around blocking work.
