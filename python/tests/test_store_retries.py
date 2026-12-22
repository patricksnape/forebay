"""Reads of a remote store that fails: sent again while it may recover, and `ReadFailed` once it
stays down."""

import io
import re
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from http_store import Server
from PIL import Image

import forebay
from forebay import writer

N = 32


@pytest.fixture
def store(tmp_path: Path) -> Iterator[tuple[Server, str]]:
    """A server of a dataset of images and tensors, and the dataset's URI."""
    images = []
    for i in range(N):
        b = io.BytesIO()
        Image.fromarray(np.full((16, 16, 3), 5 * i, np.uint8)).save(b, "PNG")
        images.append(b.getvalue())
    schema = {"image": writer.Blob(), "t": writer.Blob()}
    with writer.Writer(str(tmp_path / "ds"), schema) as w:
        w.write({"image": images, "t": [np.full(4, i, np.float32).tobytes() for i in range(N)]})
    s = Server(str(tmp_path))
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield s, f"http://127.0.0.1:{s.server_address[1]}/ds"
    s.shutdown()


def _pipe(
    uri: str,
    source: str,
    on_failure: forebay.OnFailure = forebay.OnFailure.REPLACE,
    **retry: float,
) -> forebay.Pipeline:
    plan = forebay.Plan(forebay.Dataset(uri), global_batch_size=8, shuffle=forebay.Shuffle.NONE)
    src = (
        forebay.Image()
        if source == "image"
        else forebay.Tensor("t", dtype=forebay.DType.FLOAT32, shape=(4,))
    )
    tuning = forebay.Tuning(io=forebay.tuning.IO(retry=forebay.tuning.Retry(**retry)))
    pipe = forebay.Pipeline(plan, src)
    if source == "image":
        pipe = pipe.transform(forebay.Resize((16, 16)))
    return pipe.to_numpy(tuning=tuning, on_failure=on_failure)


def _value(b: dict, source: str) -> list[int]:
    x = b[source].reshape(8, -1)[:, 0]
    return (x // 5 if source == "image" else x).astype(int).tolist()


@pytest.mark.parametrize("source", ["image", "t"])
@pytest.mark.parametrize("status", [500, 503])
def test_an_outage_that_ends_costs_no_sample(
    store: tuple[Server, str], source: str, status: int
) -> None:
    server, uri = store
    left, lock = 8, threading.Lock()

    def fail(path: str) -> int | None:
        nonlocal left
        with lock:
            left -= 1
            return status if left >= 0 else None

    server.fail = fail
    pipe = _pipe(uri, source, overload_first_wait_ms=50, overload_max_wait_ms=200)
    rows: list[int] = []
    for _, b in pipe.epoch(0):
        assert b["failures"] == 0 and _value(b, source) == b["row"].tolist()
        rows += b["row"].tolist()
    assert rows == list(range(N))
    report = pipe.explain(print_report=False).text()
    sent_again = re.search(r"store: (\d+) reads failed and were sent again", report)
    # (a request the server is too slow to answer is sent again as well)
    assert sent_again is not None and int(sent_again[1]) >= 8, report


@pytest.mark.parametrize("source", ["image", "t"])
@pytest.mark.parametrize("on_failure", list(forebay.OnFailure))
def test_an_outage_that_lasts_raises_and_replaces_nothing(
    store: tuple[Server, str], source: str, on_failure: forebay.OnFailure
) -> None:
    server, uri = store
    server.fail = lambda path: 500
    pipe = _pipe(uri, source, on_failure, timeout_ms=300, max_wait_ms=50)
    with pytest.raises(
        forebay.errors.ReadFailed, match=r"(?s)step 0: the store failed \d+ times.*timeout_ms.*500"
    ):
        next(iter(pipe))
    # The refused step is the one a checkpoint resumes at.
    assert pipe.state_dict()["step"] == 0


def test_a_missing_object_fails_at_once(store: tuple[Server, str]) -> None:
    server, uri = store
    server.fail = lambda path: 404
    t = time.monotonic()
    with pytest.raises(forebay.errors.StepFailed):
        next(iter(_pipe(uri, "image")))
    assert time.monotonic() - t < 10


def test_retry_settings_are_saved_and_checked(tmp_path: Path) -> None:
    tuning = forebay.Tuning(io=forebay.tuning.IO(retry=forebay.tuning.Retry(timeout_ms=5_000)))
    path = tuning.save(str(tmp_path / "t.json"))
    assert forebay.Tuning.load(path) == tuning
    with pytest.raises(ValueError, match="first_wait_ms=-1"):
        forebay.tuning.Retry(first_wait_ms=-1)
