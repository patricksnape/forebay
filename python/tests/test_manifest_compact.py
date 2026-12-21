"""The manifest's compact stored locations and integers: written small, read back in full."""

import numpy as np
from PIL import Image

import forebay
from forebay import _table
from forebay.tools import _manifest as M


def _images(tmp_path, n=12):
    for i in range(n):
        d = tmp_path / "img" / f"c{i % 3}"
        d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((16, 16, 3), i * 20, np.uint8)).save(d / f"{i:02d}.png")
    out = forebay.index.files(
        str(tmp_path / "ds"),
        str(tmp_path / "img" / "**" / "*.png"),
        fields_from_path=forebay.index.IMAGE_FOLDER,
    )
    return out


def test_files_in_place_store_only_their_lengths(tmp_path):
    out = _images(tmp_path)
    stored = _table.read(out.manifest_path + "/rows.arrow")
    assert "image_len" in stored and "image_object" not in stored and "image_offset" not in stored
    assert np.asarray(stored["label"]).dtype == np.int32  # (codes: stored in 32 bits)
    rows = M.read_rows(out.manifest_path)  # (read back in full)
    assert (
        np.array_equal(rows["image_object"], np.arange(12))
        and not np.asarray(rows["image_offset"]).any()
    )
    assert np.asarray(rows["label"]).dtype == np.int64


def test_the_engine_reads_compact_locations(tmp_path):
    out = _images(tmp_path)
    pipe = forebay.Pipeline(
        forebay.Plan(out.dataset, global_batch_size=12, shuffle=forebay.Shuffle.NONE),
        forebay.Image(),
    )
    it = pipe.to_numpy().steps()
    _, b = next(it)
    it.close()
    names = list(
        _table.read(out.manifest_path + "/objects.arrow")["path"]
    )  # (row r's file: object r)
    want = [int(p.rsplit("/", 1)[1][:2]) * 20 for p in names]
    assert [int(np.asarray(x)[0, 0, 0]) for x in b["image"]] == [want[r] for r in b["row"]]
    assert sorted(set(np.asarray(b["label"]).tolist())) == [0, 1, 2]


def test_offsets_are_32_bit_until_one_does_not_fit():
    lens = np.asarray([5, 6], np.uint64)
    small = M._locations("x", [0, 0], [0, 7], lens, 1)
    assert small["x_object"].dtype == np.uint32 and small["x_offset"].dtype == np.uint32
    big = M._locations("x", [0, 0], [0, 5 << 32], lens, 1)
    assert big["x_offset"].dtype == np.uint64 and int(big["x_offset"][1]) == 5 << 32
    own = M._locations("x", [0, 1], [0, 0], lens, 2)  # (each row its own object, from its start)
    assert set(own) == {"x_len"}
    shared = M._locations(
        "x", [0, 1], [0, 0], lens, 3
    )  # (more objects than rows: the index is kept)
    assert "x_object" in shared and "x_offset" not in shared
