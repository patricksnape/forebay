"""Datasets indexed, opened and primed through paths relative to the current directory read the same bytes
as through absolute ones (forebay._paths.location: local paths resolve once, where they enter the API).
CPU only (Python stage)."""

import os

import numpy as np
import pytest

pytest.importorskip("pyarrow")

import forebay as fb  # noqa: E402


def _blobs(ds_uri, n):
    p = fb.Pipeline(
        fb.Plan(fb.Dataset(ds_uri), global_batch_size=n, seed=0, shuffle=fb.Shuffle.NONE),
        fb.Python(lambda s: {"v": np.frombuffer(s["blob"], np.uint8).copy()}),
    ).tuned(fb.Tuning(python=fb.tuning.Python(threads=1)))
    it = iter(p)
    _, b = next(it)
    it.close()
    return [bytes(v) for v in b["v"]]


@pytest.mark.parametrize(
    "paths", ["inside_absolute", "inside_relative_to_dataset", "outside_relative_to_cwd"]
)
def test_relative_dataset_reads_its_files(tmp_path, monkeypatch, paths):
    monkeypatch.chdir(tmp_path)
    os.makedirs("data/ds/files")
    os.makedirs("elsewhere")
    rows = []
    for i in range(6):
        if paths == "outside_relative_to_cwd":
            f = f"elsewhere/{i}.bin"
            ref = os.path.abspath(
                f
            )  # (index_table resolves relative file paths against the dataset)
        else:
            f = f"data/ds/files/{i}.bin"
            ref = os.path.abspath(f) if paths == "inside_absolute" else f"files/{i}.bin"
        with open(f, "wb") as fh:
            fh.write(bytes([i]) * 5)
        rows.append({"blob": ref, "label": i})
    fb.index.table("data/ds", rows, file_columns={"blob": fb.index.File()})
    want = [bytes([i]) * 5 for i in range(6)]
    assert _blobs("data/ds", 6) == want
    assert _blobs(str(tmp_path / "data" / "ds"), 6) == want
    assert fb.Dataset("data/ds").dataset_dir == str(tmp_path / "data" / "ds")


@pytest.mark.parametrize(
    "uri, hint",
    [
        ("gs://bucket/ds", "storage.googleapis.com"),
        ("hf://datasets/x/y", "snapshot_download"),
        ("az://c/ds", ""),
    ],
)
def test_unread_url_schemes_are_refused_when_built(uri, hint):
    for make in (fb.Dataset, fb.Pack):
        with pytest.raises(ValueError, match="forebay reads local paths, s3:// and http") as e:
            make(uri)
        assert hint in str(e.value)


def test_file_urls_are_local_paths_and_schemes_are_lower_case(tmp_path):
    from forebay._paths import location

    assert location(tmp_path.as_uri()) == str(tmp_path)
    assert location("S3://bucket/ds") == "s3://bucket/ds"
    with pytest.raises(FileNotFoundError):
        fb.Dataset((tmp_path / "missing").as_uri())


def test_a_directory_never_indexed_says_to_index_it(tmp_path):
    """A plain directory of files opens as a Dataset; the first use that reads its manifest says it has none and
    how to make one, instead of a file-system error about the manifest's internals."""
    import numpy as np
    from PIL import Image

    (tmp_path / "a").mkdir()
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(tmp_path / "a" / "0.png")
    ds = fb.Dataset(str(tmp_path))
    plan = fb.Plan(ds, global_batch_size=1, seed=0)
    for use in (
        lambda: len(ds),
        lambda: plan.steps(0),
        lambda: next(iter(fb.Pipeline(plan, fb.Image()).to_numpy())),
    ):
        with pytest.raises(Exception, match="has no forebay manifest.*forebay.index.files"):
            use()
