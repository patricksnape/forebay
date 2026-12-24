"""Plan.view's requests and bytes against a transport that counts them: a local HTTP server serving
the dataset.

The lanes read ahead of the consumer, so the test waits until reading stops (the read-ahead is
full), then requires the GET requests and bytes the server saw to equal the plan's for a prefix of
it: whole steps for the image lane, whose reads merge, and whole samples for the tensor lane, which
reads one per sample. Every read, merged ranges included, is as planned."""

import io
import threading
import time

import numpy as np
import pytest
from http_store import Server

import forebay


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """512 rows written packed (64 per group): a 4 KB tensor and a 32 x 32 PNG each, served over
    HTTP."""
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
    srv = Server(root)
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
    it = pipe.steps()
    for _ in range(8):
        next(it)
    last, still = -1, 0
    # Until the read-ahead is full: no new request for two seconds.
    while still < 10:
        time.sleep(0.2)
        with srv.lock:
            n = len(srv.media)
        still = still + 1 if n == last else 0
        last = n
    with srv.lock:
        gets, fetched = len(srv.media), sum(srv.media)
    it.close()
    # As this pipeline reads it.
    view = pipe.view(steps=64)
    # Merged reads: whole merge groups, so whole steps.
    if lane == "image":
        g, f = np.cumsum(view.steps["gets"]), np.cumsum(view.steps["fetched"])
    else:
        # One GET per sample: the tensor lane's read-ahead stops between samples.
        g, f = np.arange(1, len(view.samples["bytes"]) + 1), np.cumsum(view.samples["bytes"])
    prefix = [k + 1 for k in range(len(g)) if round(g[k]) == gets and round(f[k]) == fetched]
    assert prefix and fetched >= f[8 * 32 - 1 if lane == "tensor" else 7], (
        gets,
        fetched,
        g[:40],
        f[:40],
    )


def test_a_dataset_written_again_at_the_same_url_is_read_afresh(tmp_path):
    """The local mirror of a remote manifest is the penstock's own: index parts of an earlier
    dataset written to the same URL (the same version number) are never read for the new one."""
    from forebay import writer

    srv = Server(str(tmp_path))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/ds"
    try:
        # Each dataset gets its own directory behind the same URL: Windows refuses to overwrite
        # files the first one's reads still hold open.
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
            it = pipe.steps()
            _, b = next(it)
            it.close()
            np.testing.assert_array_equal(np.asarray(b["t"]).reshape(-1), np.asarray(b["label"]))
            assert sorted(np.asarray(b["label"]).tolist()) == list(range(first, first + rows))
    finally:
        srv.shutdown()
