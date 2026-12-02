# Author: support@lituus.io
# Copyright: lituus-io, all rights reserved
#
# Hermetic end-to-end smoke test for the link_r Python bindings.
#
# Serves a tiny two-page site from a local http.server (no external network),
# crawls it, searches, and verifies dedup on re-crawl. Run with:
#   maturin develop && pytest -q

import functools
import http.server
import socketserver
import tempfile
import threading
from pathlib import Path

import link_r


def _serve(directory: str):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=directory)
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, port


def _make_site(root: Path):
    (root / "index.html").write_text(
        "<html><head><title>Home</title></head><body>"
        "<h1>Welcome</h1><p>alpha root content about widgets</p>"
        '<a href="page.html">details</a></body></html>'
    )
    (root / "page.html").write_text(
        "<html><head><title>Details</title></head><body>"
        "<h1>Private Service Connect</h1>"
        "<p>PSC reaches services privately over an internal endpoint.</p>"
        "</body></html>"
    )


def test_crawl_index_search_and_dedup():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _make_site(root)
        httpd, port = _serve(tmp)
        base = f"http://127.0.0.1:{port}/"
        try:
            idx = link_r.LinkIndex.in_memory()
            report = idx.update(base, depth=2)
            assert report.added >= 2, report
            assert len(idx) >= 2

            hits = idx.search("private service connect", k=5)
            assert hits, "expected at least one hit"
            assert any("page.html" in h.url for h in hits), [h.url for h in hits]

            # Re-crawling the unchanged site must add nothing (dedup by URL).
            report2 = idx.update(base, depth=2)
            assert report2.added == 0, report2
            assert report2.unchanged >= 2, report2
        finally:
            httpd.shutdown()


def test_save_and_reopen(tmp_path):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _make_site(root)
        httpd, port = _serve(tmp)
        base = f"http://127.0.0.1:{port}/"
        index_path = str(tmp_path / "kb.lnkr")
        try:
            idx = link_r.LinkIndex.open_or_create(index_path)
            idx.update(base, depth=1)
            n = len(idx)
            idx.save()
        finally:
            httpd.shutdown()

        reopened = link_r.LinkIndex.open(index_path)
        assert len(reopened) == n
        hits = reopened.search("widgets", k=5)
        assert hits


def test_refresh_pin_and_filtered_search():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _make_site(root)
        httpd, port = _serve(tmp)
        base = f"http://127.0.0.1:{port}/"
        try:
            idx = link_r.LinkIndex.in_memory()
            idx.update(base, depth=2, concurrency=4, embed_batch=8)
            n = len(idx)
            assert n >= 2

            # Pin retains links across a max-age refresh (nothing evicted).
            assert idx.pin(base) >= 1
            report = idx.refresh(ttl_secs=0, max_age_secs=0)
            assert report.removed == 0, report
            assert len(idx) == n

            # Categorical filtered search still resolves the target page.
            hits = idx.search("private service connect", k=5, path_prefix="/")
            assert hits
            assert isinstance(report.total, int)
        finally:
            httpd.shutdown()


class _Scripted(http.server.BaseHTTPRequestHandler):
    """Answers each path with the (status, body) the test put in `routes`."""

    routes: dict = {}

    def do_GET(self):  # noqa: N802 (http.server's naming)
        status, body = self.routes.get(self.path, (404, ""))
        payload = body.encode("utf-8")
        self.send_response(status)
        self.send_header("content-type", "text/html; charset=utf-8")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args):  # keep test output quiet
        pass


def _serve_scripted(routes: dict):
    handler = type("Handler", (_Scripted,), {"routes": routes})
    httpd = socketserver.ThreadingTCPServer(("127.0.0.1", 0), handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, httpd.server_address[1]


def _page(title: str, links=()) -> str:
    anchors = "".join(f'<a href="{href}">{href}</a>' for href in links)
    return f"<html><head><title>{title}</title></head><body><p>{title} words</p>{anchors}</body></html>"


def test_refresh_evicts_gone_pages_and_keeps_refused_ones():
    routes = {
        "/kb": (200, _page("root", ["/kb/a", "/kb/b"])),
        "/kb/a": (200, _page("alpha")),
        "/kb/b": (200, _page("bravo")),
    }
    httpd, port = _serve_scripted(routes)
    try:
        idx = link_r.LinkIndex.in_memory()
        assert idx.update(f"http://127.0.0.1:{port}/kb", depth=1).added == 3

        # A lapsed token looks like this: it must not empty the index.
        routes["/kb/a"] = (403, "")
        routes["/kb/b"] = (401, "")
        report = idx.refresh(ttl_secs=0)
        assert (report.removed, report.failed) == (0, 2), report
        assert len(idx) == 3

        # Gone is gone.
        routes["/kb/b"] = (404, "")
        report = idx.refresh(ttl_secs=0)
        assert (report.removed, report.failed) == (1, 1), report
        assert len(idx) == 2

        # Refused pages go only when asked.
        report = idx.refresh(ttl_secs=0, evict_forbidden=True)
        assert report.removed == 1, report
        assert len(idx) == 1
    finally:
        httpd.shutdown()


def test_a_long_non_ascii_first_line_in_plain_text_is_indexed():
    # 119 ASCII bytes then a two-byte character: the title cut used to land
    # inside it and panic the extractor.
    line = "a" * 119 + "é tail of the line"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "notes.txt").write_text(line + "\nplain body about zebras\n", encoding="utf-8")
        (root / "index.html").write_text(_page("home", ["notes.txt"]))
        httpd, port = _serve(tmp)
        try:
            idx = link_r.LinkIndex.in_memory()
            report = idx.update(f"http://127.0.0.1:{port}/", depth=1)
            assert report.added == 2, report
            hits = idx.search("zebras", k=3)
            assert any(h.url.endswith("notes.txt") for h in hits), [h.url for h in hits]
        finally:
            httpd.shutdown()
