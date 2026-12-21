"""Plan.view's requests and bytes against a transport that counts them: a local HTTP server serving the dataset.

The lanes read ahead of the consumer, so the test waits until reading stops (the read-ahead is full), then requires
the GET requests and bytes the server saw to equal the plan's for a prefix of it: whole steps for the image lane, whose
reads merge, and whole samples for the tensor lane, which reads one per sample. Every read, merged ranges included, is
as planned."""

import email.utils
import http.server
import io
import os
import re
import threading
import time

import numpy as np
import pytest

import forebay


class _Server(http.server.ThreadingHTTPServer):
    """Serves `root`: ranged GETs (counted unless under `_forebay/`), HEAD, and a WebDAV listing."""

    def __init__(self, root: str) -> None:
        self.root, self.media = root, []
        self.lock = threading.Lock()
        super().__init__(("127.0.0.1", 0), _Handler)


class _Handler(http.server.SimpleHTTPRequestHandler):
    server: _Server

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
        if not os.path.isfile(path):
            self.send_error(404)
            return
        size = os.path.getsize(path)
        m = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        if m and not m.group(1):  # (a suffix range: the last N bytes)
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
        ):  # (a read cancelled when the iterator closes)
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
                    rel = os.path.relpath(d, path).replace(
                        os.sep, "/"
                    )  # (URL paths: '/' on Windows too)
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


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """512 rows written packed (64 per group): a 4 KB tensor and a 32 x 32 PNG each, served over HTTP."""
    from PIL import Image

    from forebay import writer

    root = str(tmp_path_factory.mktemp("served"))
    rng = np.random.default_rng(0)

    def png() -> bytes:
        b = io.BytesIO()
        Image.fromarray(rng.integers(0, 255, (32, 32, 3), np.uint8)).save(b, "PNG")
        return b.getvalue()

    schema = {"t": writer.Blob(), "image": writer.Blob(), "label": np.int64}
    with writer.Writer(root + "/ds", schema, group_rows=64) as w:
        w.write(
            {
                "t": [rng.bytes(4096) for _ in range(512)],
                "image": [png() for _ in range(512)],
                "label": list(range(512)),
            }
        )
    srv = _Server(root)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, f"http://127.0.0.1:{srv.server_address[1]}/ds"
    srv.shutdown()


@pytest.mark.parametrize("shuffle", [forebay.Runs(16), forebay.Shuffle.GLOBAL])
@pytest.mark.parametrize("lane", ["image", "tensor"])
def test_the_plan_view_predicts_the_requests_and_bytes_read(served, lane, shuffle):
    srv, url = served
    plan = forebay.Plan(forebay.Dataset(url), global_batch_size=32, seed=0, shuffle=shuffle)
    pipe = (
        forebay.Pipeline(plan, forebay.Image()).transform(forebay.Resize((32, 32)))
        if lane == "image"
        else forebay.Pipeline(plan, forebay.Tensor("t", dtype=forebay.DType.UINT8, shape=(4096,)))
    )
    pipe = pipe.tuned(forebay.Tuning(loader=forebay.tuning.Loader(lookahead=1))).to_numpy()
    with srv.lock:
        srv.media.clear()
    it = iter(pipe)
    for _ in range(8):
        next(it)
    last, still = -1, 0
    while still < 10:  # (until the read-ahead is full: no new request for two seconds)
        time.sleep(0.2)
        with srv.lock:
            n = len(srv.media)
        still = still + 1 if n == last else 0
        last = n
    with srv.lock:
        gets, fetched = len(srv.media), sum(srv.media)
    it.close()
    view = pipe.view(steps=64)  # (as this pipeline reads it)
    if lane == "image":  # (merged reads: whole merge groups, so whole steps)
        g, f = np.cumsum(view.steps["gets"]), np.cumsum(view.steps["fetched"])
    else:  # (one GET per sample: the tensor lane's read-ahead stops between samples)
        g, f = np.arange(1, len(view.samples["bytes"]) + 1), np.cumsum(view.samples["bytes"])
    prefix = [k + 1 for k in range(len(g)) if round(g[k]) == gets and round(f[k]) == fetched]
    assert prefix and fetched >= f[8 * 32 - 1 if lane == "tensor" else 7], (
        gets,
        fetched,
        g[:40],
        f[:40],
    )


def test_a_dataset_written_again_at_the_same_url_is_read_afresh(tmp_path):
    """The local mirror of a remote manifest is the penstock's own: index parts of an earlier dataset written to
    the same URL (the same version number) are never read for the new one."""
    from forebay import writer

    srv = _Server(str(tmp_path))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/ds"
    try:
        # (each dataset is written to its own directory and served at the same URL: Windows refuses to overwrite
        # files the first one's reads still hold open)
        for first, rows in ((0, 96), (1000, 160)):
            srv.root = str(tmp_path / str(first))
            with writer.Writer(
                srv.root + "/ds", {"t": writer.Blob(), "label": np.int64}, group_rows=32
            ) as w:
                w.write(
                    {
                        "t": [np.int64(first + i).tobytes() for i in range(rows)],
                        "label": list(range(first, first + rows)),
                    }
                )
            plan = forebay.Plan(
                forebay.Dataset(url), global_batch_size=rows, seed=0, shuffle=forebay.Shuffle.NONE
            )
            pipe = forebay.Pipeline(
                plan,
                forebay.Tensor("t", dtype=forebay.DType.INT64, shape=(1,)),
                forebay.Fields("label"),
            ).to_numpy()
            it = iter(pipe)
            _, b = next(it)
            it.close()
            np.testing.assert_array_equal(np.asarray(b["t"]).reshape(-1), np.asarray(b["label"]))
            assert sorted(np.asarray(b["label"]).tolist()) == list(range(first, first + rows))
    finally:
        srv.shutdown()
