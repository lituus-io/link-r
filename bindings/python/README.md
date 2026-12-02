# link-r

[![CI](https://github.com/lituus-io/link-r/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/lituus-io/link-r/actions/workflows/ci.yml)
[![Security](https://github.com/lituus-io/link-r/actions/workflows/security.yml/badge.svg?branch=main)](https://github.com/lituus-io/link-r/actions/workflows/security.yml)
[![Fuzz](https://github.com/lituus-io/link-r/actions/workflows/fuzz.yml/badge.svg?branch=main)](https://github.com/lituus-io/link-r/actions/workflows/fuzz.yml)
[![Benchmark](https://github.com/lituus-io/link-r/actions/workflows/benchmark.yml/badge.svg?branch=main)](https://github.com/lituus-io/link-r/actions/workflows/benchmark.yml)
[![Release](https://github.com/lituus-io/link-r/actions/workflows/release.yaml/badge.svg)](https://github.com/lituus-io/link-r/releases/latest)
[![crates.io](https://img.shields.io/crates/v/uu-link-r?label=crates.io)](https://crates.io/crates/uu-link-r)
[![docs.rs](https://img.shields.io/docsrs/uu-link-r?label=docs.rs)](https://docs.rs/uu-link-r)
[![PyPI](https://img.shields.io/pypi/v/uu-link-r?label=PyPI)](https://pypi.org/project/uu-link-r/)
[![Python](https://img.shields.io/pypi/pyversions/uu-link-r)](https://pypi.org/project/uu-link-r/)
[![License](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue)](https://github.com/lituus-io/link-r/blob/main/LICENSE)

`pip install uu-link-r` → `import link_r` (Python ≥ 3.12, one `abi3` wheel per
platform).

A tiny, embeddable crawl-and-resolve link index. Give it a parent URL: it
crawls sublinks to a configurable depth, distills keywords and topics from
each page, and builds a compact hybrid index (dense embeddings + BM25 +
metadata filters). Queries resolve to ranked **remote URLs** — document bodies
stay at the URL and are fetched lazily by the caller.

```python
import link_r

idx = link_r.LinkIndex.open_or_create("kb.lnkr")
idx.update("https://docs.example.com/", depth=2)
idx.save()

for hit in idx.search("how does auth work", k=10):
    print(f"{hit.score:.3f}  {hit.url}")

# Keep the knowledge base fresh: 304s are free, links that are gone (404/410)
# are evicted. A refused link (401/403) is kept and counted as failed, since
# that usually means a lapsed token; evict_forbidden=True evicts those too.
idx.refresh(ttl_secs=86_400)
```

- **Zero-copy.** The on-disk index *is* the file: search runs against mapped
  pages with no deserialization step, verified byte-reproducible.
- **Hybrid retrieval.** Dense embeddings (deterministic hash embedder by
  default; ONNX `bge-small` behind the `onnx` feature) fused with BM25 via
  reciprocal-rank fusion, with categorical prefilters and an optional
  link-graph boost.
- **Conditional everything.** Stored `ETag`s become `If-None-Match`; an
  unchanged page answers `304` and transfers no body, and previously indexed
  links keep the crawl frontier alive through it.
- **Credential-safe.** Tokens are never sent past a cross-origin redirect and
  never rendered in debug output; URL userinfo is never persisted. Pass
  `token_host` with `token`: without it the token goes to every host the
  crawl or refresh touches.
- **Thread-safe.** Blocking calls detach from the interpreter; driving the
  index through `asyncio.to_thread` is the intended pattern. One `abi3` wheel
  per platform (Python ≥ 3.12).

Dual-licensed AGPL-3.0-or-later / commercial (contact spicyzhug@gmail.com).
