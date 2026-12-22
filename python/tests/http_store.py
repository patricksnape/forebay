"""A dataset served over HTTP from a local directory, counting its reads and failing on request."""

import email.utils
import http.server
import os
import re
import threading
from collections.abc import Callable


class Server(http.server.ThreadingHTTPServer):
    """Serves `root`: ranged GETs (counted unless under `_forebay/`), HEAD, and a WebDAV listing."""

    #: The engine connects many times at once: the default of 5 drops some, and they stall.
    request_queue_size = 128

    def __init__(self, root: str) -> None:
        self.root, self.media = root, []
        # The status to answer a read of a path outside `_forebay/` with, or None to serve it.
        self.fail: Callable[[str], int | None] = lambda path: None
        self.lock = threading.Lock()
        super().__init__(("127.0.0.1", 0), Handler)


class Handler(http.server.SimpleHTTPRequestHandler):
    server: Server

    def __init__(self, *a, **k):
        super().__init__(*a, directory=a[2].root, **k)

    def log_message(self, *a):
        pass

    def do_HEAD(self):
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(os.path.getsize(path)))
        self.end_headers()

    def do_GET(self):
        path = self.translate_path(self.path)
        code = None if "/_forebay/" in self.path else self.server.fail(self.path)
        if code is not None:
            self.send_error(code)
            return
        if not os.path.isfile(path):
            self.send_error(404)
            return
        size = os.path.getsize(path)
        m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        # A suffix range: the last N bytes.
        if m and not m.group(1):
            a, b = max(size - int(m.group(2)), 0), size - 1
        elif m:
            a, b = int(m.group(1)), min(int(m.group(2)), size - 1) if m.group(2) else size - 1
        else:
            a, b = 0, size - 1
        with open(path, "rb") as f:
            f.seek(a)
            data = f.read(b - a + 1)
        try:
            self.send_response(206 if m else 200)
            self.send_header("Accept-Ranges", "bytes")
            if m:
                self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (
            BrokenPipeError,
            ConnectionResetError,
        ):
            # A read cancelled when the iterator closes.
            return
        if "/_forebay/" not in self.path:
            with self.server.lock:
                self.server.media.append(len(data))

    def do_PROPFIND(self):
        path = self.translate_path(self.path)
        if not os.path.exists(path):
            self.send_error(404)
            return
        base = self.path.split("?")[0].rstrip("/")
        entries = [(base + "/", path)]
        if os.path.isdir(path):
            if self.headers.get("Depth", "1") == "1":
                entries += [
                    (
                        f"{base}/{n}" + ("/" if os.path.isdir(os.path.join(path, n)) else ""),
                        os.path.join(path, n),
                    )
                    for n in sorted(os.listdir(path))
                ]
            else:
                for d, ds, fs in os.walk(path):
                    # URL paths: '/' on Windows too.
                    rel = os.path.relpath(d, path).replace(os.sep, "/")
                    pre = base if rel == "." else f"{base}/{rel}"
                    entries += [(f"{pre}/{n}/", os.path.join(d, n)) for n in ds]
                    entries += [(f"{pre}/{n}", os.path.join(d, n)) for n in fs]
        parts = []
        for href, p in entries:
            st = os.stat(p)
            rt = (
                "<D:resourcetype><D:collection/></D:resourcetype>"
                if os.path.isdir(p)
                else "<D:resourcetype/>"
            )
            ln = (
                "" if os.path.isdir(p) else f"<D:getcontentlength>{st.st_size}</D:getcontentlength>"
            )
            parts.append(
                f"<D:response><D:href>{href}</D:href><D:propstat><D:prop>{rt}{ln}<D:getlastmodified>"
                f"{email.utils.formatdate(st.st_mtime, usegmt=True)}</D:getlastmodified></D:prop>"
                "<D:status>HTTP/1.1 200 OK</D:status></D:propstat></D:response>"
            )
        body = (
            '<?xml version="1.0" encoding="utf-8"?><D:multistatus xmlns:D="DAV:">'
            + "".join(parts)
            + "</D:multistatus>"
        ).encode()
        self.send_response(207)
        self.send_header("Content-Type", "application/xml; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
