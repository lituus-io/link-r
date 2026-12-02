// Author: support@lituus.io
// Copyright: lituus-io, all rights reserved
//
//! The as-fetched URL of a document, where it differs from the canonical one.
//!
//! The index keys and displays every link by its canonical URL, which drops a
//! trailing slash and sorts the query. That form is right for identity and
//! wrong for a request: `/docs/` and `/docs` are different resources to a
//! server that does not redirect between them. So the form a page was actually
//! fetched under is kept beside the canonical one, only for the documents
//! where the two differ, and a refresh asks for that.
//!
//! Stored as an optional section: an index with no differing document writes
//! none, and a reader that predates the section ignores it.

use crate::error::{Error, Result};
use crate::resource::DocId;
use graph_r::bytesio::{put_len_prefixed, put_u32, Reader};
use url::Url;

/// The request form of `url`: the URL itself without fragment or userinfo
/// (a credential in a URL is never persisted), or `None` when that equals
/// `canonical` and so needs no separate record.
#[must_use]
pub(crate) fn request_form(url: &Url, canonical: &str) -> Option<Box<str>> {
    let mut u = url.clone();
    u.set_fragment(None);
    // Both setters fail only for URLs that cannot carry userinfo at all.
    let _ = u.set_username("");
    let _ = u.set_password(None);
    (u.as_str() != canonical).then(|| Box::from(u.as_str()))
}

/// Encode the differing entries of `urls` (parallel to the document table)
/// into the section payload. Empty when no document has one.
#[must_use]
pub fn encode(urls: &[Option<Box<str>>]) -> Vec<u8> {
    let count = urls.iter().filter(|u| u.is_some()).count();
    if count == 0 {
        return Vec::new();
    }
    let mut buf = Vec::new();
    put_u32(&mut buf, count as u32);
    for (id, url) in urls.iter().enumerate() {
        if let Some(url) = url {
            put_u32(&mut buf, id as u32);
            put_len_prefixed(&mut buf, url.as_bytes());
        }
    }
    buf
}

/// Decode the section payload into a table parallel to `doc_count` documents.
///
/// Ids must be strictly ascending and below `doc_count`; like the other
/// section decoders, nothing is allocated from a count the input merely
/// declares.
pub fn decode(bytes: &[u8], doc_count: usize) -> Result<Vec<Option<Box<str>>>> {
    let mut r = Reader::new(bytes);
    let count = r.u32()? as usize;
    // Every entry is at least an id and a length prefix, so a count the
    // remaining bytes cannot back is refused before anything is sized by it.
    if count > doc_count || count > r.remaining() / 8 {
        return Err(Error::format("more fetch URLs than the section holds"));
    }
    let mut out: Vec<Option<Box<str>>> = vec![None; doc_count];
    let mut next_min: DocId = 0;
    for _ in 0..count {
        let id = r.u32()?;
        if id < next_min || id as usize >= doc_count {
            return Err(Error::format("fetch URL ids out of order or range"));
        }
        next_min = id + 1;
        out[id as usize] = Some(Box::from(r.blob()?));
    }
    if r.remaining() != 0 {
        return Err(Error::format("trailing bytes in FetchUrls section"));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn url(s: &str) -> Url {
        Url::parse(s).unwrap()
    }

    fn form(s: &str) -> Option<Box<str>> {
        let u = url(s);
        request_form(&u, &crate::url_key::canonicalize(&u))
    }

    #[test]
    fn only_a_differing_form_is_recorded() {
        assert_eq!(form("https://x.dev/docs"), None);
        assert_eq!(form("https://x.dev/"), None);
        assert_eq!(form("https://x.dev"), None);
        assert_eq!(form("https://x.dev/s?a=1&b=2"), None);
        assert_eq!(
            form("https://x.dev/docs/").as_deref(),
            Some("https://x.dev/docs/")
        );
        assert_eq!(
            form("https://x.dev/s?b=2&a=1").as_deref(),
            Some("https://x.dev/s?b=2&a=1")
        );
    }

    #[test]
    fn userinfo_and_fragment_are_never_recorded() {
        assert_eq!(form("https://user:pass@x.dev/docs#top"), None);
        assert_eq!(
            form("https://user:pass@x.dev/docs/#top").as_deref(),
            Some("https://x.dev/docs/")
        );
    }

    #[test]
    fn round_trips_sparse_tables() {
        let table: Vec<Option<Box<str>>> = vec![
            None,
            Some("https://x.dev/a/".into()),
            None,
            None,
            Some("https://x.dev/s?b=2&a=1".into()),
        ];
        let bytes = encode(&table);
        assert_eq!(decode(&bytes, table.len()).unwrap(), table);
        // Nothing to record is nothing written.
        assert!(encode(&[None, None]).is_empty());
    }

    #[test]
    fn hostile_payloads_error_instead_of_allocating_or_panicking() {
        let mut one = Vec::new();
        put_u32(&mut one, 1);
        put_u32(&mut one, 0);
        put_len_prefixed(&mut one, b"https://x.dev/a/");
        assert!(decode(&one, 1).is_ok());
        // An id past the table.
        assert!(decode(&one, 0).is_err());
        // A count the payload cannot back.
        let mut big = Vec::new();
        put_u32(&mut big, u32::MAX);
        assert!(decode(&big, 4).is_err());
        // Duplicate / descending ids.
        let mut dup = Vec::new();
        put_u32(&mut dup, 2);
        for _ in 0..2 {
            put_u32(&mut dup, 1);
            put_len_prefixed(&mut dup, b"https://x.dev/a/");
        }
        assert!(decode(&dup, 4).is_err());
        // Trailing bytes and truncation.
        let mut trailing = one.clone();
        trailing.push(0);
        assert!(decode(&trailing, 1).is_err());
        assert!(decode(&one[..one.len() - 1], 1).is_err());
        assert!(decode(&[], 1).is_err());
    }
}
