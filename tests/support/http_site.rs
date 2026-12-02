// Author: support@lituus.io
// Copyright: lituus-io, all rights reserved
//
//! A scriptable loopback HTTP/1.1 site for tests that must exercise the real
//! fetcher stack: per-path status, headers, body and `ETag`, changeable while
//! the test runs, with every request recorded.
//!
//! Mock fetchers return `link_r::Error` values directly, so they cannot catch a
//! defect in how a status code *becomes* an error -- which is exactly where the
//! refresh retention policy went wrong. Tests of that mapping run through here.
#![allow(dead_code)] // each test binary uses a different subset

use std::collections::HashMap;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::{Arc, Mutex};
use std::thread;

/// What one path answers.
#[derive(Clone, Debug)]
pub struct Route {
    pub status: u16,
    pub content_type: &'static str,
    pub etag: Option<String>,
    pub location: Option<String>,
    pub body: String,
}

impl Route {
    /// A `200` HTML page titled `title`, linking to `links`.
    pub fn html(title: &str, links: &[&str]) -> Self {
        let anchors: String = links
            .iter()
            .map(|l| format!("<a href=\"{l}\">{l}</a>"))
            .collect();
        Self {
            status: 200,
            content_type: "text/html",
            etag: None,
            location: None,
            body: format!(
                "<html><head><title>{title}</title></head><body><p>{title} words about \
                 {title}</p>{anchors}</body></html>"
            ),
        }
    }

    /// A `200` body of the given content type.
    pub fn body(content_type: &'static str, body: &str) -> Self {
        Self {
            status: 200,
            content_type,
            etag: None,
            location: None,
            body: body.to_owned(),
        }
    }

    /// An empty answer with this status.
    pub fn status(status: u16) -> Self {
        Self {
            status,
            content_type: "text/plain",
            etag: None,
            location: None,
            body: String::new(),
        }
    }

    /// A redirect to `location`.
    pub fn redirect(location: &str) -> Self {
        Self {
            status: 302,
            location: Some(location.to_owned()),
            ..Self::status(302)
        }
    }

    /// Answer `304` to a matching `If-None-Match`.
    pub fn with_etag(mut self, etag: &str) -> Self {
        self.etag = Some(etag.to_owned());
        self
    }
}

/// One recorded request: its path and its header block, lowercased.
#[derive(Clone, Debug)]
pub struct Seen {
    pub path: String,
    pub head: String,
}

impl Seen {
    /// Whether the request carried a header with this (lowercase) name.
    pub fn has_header(&self, name: &str) -> bool {
        self.head
            .lines()
            .any(|l| l.split(':').next().is_some_and(|n| n.trim() == name))
    }
}

/// A running site. Paths without a route answer `404`.
#[derive(Clone)]
pub struct Site {
    pub port: u16,
    routes: Arc<Mutex<HashMap<String, Route>>>,
    seen: Arc<Mutex<Vec<Seen>>>,
}

impl Site {
    /// Bind a loopback port and serve until the process exits.
    pub fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let site = Self {
            port: listener.local_addr().unwrap().port(),
            routes: Arc::new(Mutex::new(HashMap::new())),
            seen: Arc::new(Mutex::new(Vec::new())),
        };
        let served = site.clone();
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let served = served.clone();
                thread::spawn(move || {
                    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
                    let mut buf = [0u8; 8192];
                    let n = stream.read(&mut buf).unwrap_or(0);
                    let head = String::from_utf8_lossy(&buf[..n]).to_string();
                    let path = head.split_whitespace().nth(1).unwrap_or("/").to_owned();
                    let lower = head.to_lowercase();
                    let inm = lower
                        .lines()
                        .find_map(|l| l.strip_prefix("if-none-match:"))
                        .map(|v| v.trim().to_owned());
                    served.seen.lock().unwrap().push(Seen {
                        path: path.clone(),
                        head: lower,
                    });
                    let route = served
                        .routes
                        .lock()
                        .unwrap()
                        .get(&path)
                        .cloned()
                        .unwrap_or_else(|| Route::status(404));
                    let _ = stream.write_all(render(&route, inm.as_deref()).as_bytes());
                    let _ = stream.flush();
                });
            }
        });
        site
    }

    /// Set (or replace) what `path` answers.
    pub fn set(&self, path: &str, route: Route) -> &Self {
        self.routes.lock().unwrap().insert(path.to_owned(), route);
        self
    }

    /// The absolute URL of `path` on this site.
    pub fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.port)
    }

    /// Every request so far, in arrival order.
    pub fn seen(&self) -> Vec<Seen> {
        self.seen.lock().unwrap().clone()
    }

    /// The paths requested so far, in arrival order.
    pub fn paths(&self) -> Vec<String> {
        self.seen().into_iter().map(|s| s.path).collect()
    }

    /// Forget the requests recorded so far.
    pub fn clear_seen(&self) {
        self.seen.lock().unwrap().clear();
    }
}

fn render(route: &Route, if_none_match: Option<&str>) -> String {
    if let (Some(etag), Some(inm)) = (&route.etag, if_none_match) {
        if etag.to_lowercase() == inm {
            return format!(
                "HTTP/1.1 304 Not Modified\r\netag: {etag}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
            );
        }
    }
    let mut out = format!(
        "HTTP/1.1 {} X\r\ncontent-type: {}\r\ncontent-length: {}\r\nconnection: close\r\n",
        route.status,
        route.content_type,
        route.body.len()
    );
    if let Some(etag) = &route.etag {
        out.push_str(&format!("etag: {etag}\r\n"));
    }
    if let Some(location) = &route.location {
        out.push_str(&format!("location: {location}\r\n"));
    }
    out.push_str("\r\n");
    out.push_str(&route.body);
    out
}
