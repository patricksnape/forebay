"""Decode lanes (`forebay.Tensor(column)`, `forebay.Tensor(column, decoder=forebay.Decoder(...))`):
the registry, the point-cloud and npy decoders, ragged and nullable outputs, whole-example failure,
ranks, threads and resume."""

from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import forebay
from forebay import writer
from forebay._outputs import validate
from forebay.keys import field_of, is_null_of, length_of, offsets_of

gpu = pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1", reason="needs FOREBAY_GPU_TESTS=1"
)
ROWS = 12


def ply(points: np.ndarray, intensity: np.ndarray | None = None) -> bytes:
    """A binary little-endian PLY file of float32 points (and intensities)."""
    extra = "property float intensity\n" if intensity is not None else ""
    head = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\nproperty float x\n"
        f"property float y\nproperty float z\n{extra}end_header\n"
    )
    cols = [np.asarray(points, "<f4").reshape(-1, 3)]
    if intensity is not None:
        cols.append(np.asarray(intensity, "<f4").reshape(-1, 1))
    return head.encode() + np.hstack(cols).tobytes()


def cloud(r: int) -> np.ndarray:
    """Row r's cloud: r % 4 points, point k of row r at (r, k, -r)."""
    return np.array([[r, k, -r] for k in range(r % 4)], np.float32).reshape(-1, 3)


def npy(a: np.ndarray) -> bytes:
    b = io.BytesIO()
    np.save(b, a)
    return b.getvalue()


@pytest.fixture(scope="module")
def clouds(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Row r: `cloud` (r % 4 points with intensities), `raw` (the same bytes) and label r."""
    d = tmp_path_factory.mktemp("clouds") / "ds"
    data = [ply(cloud(r), np.full(r % 4, r / 10)) for r in range(ROWS)]
    writer.write(
        str(d),
        {"cloud": writer.Blob(), "raw": writer.Blob(), "label": np.int64},
        [{"cloud": data, "raw": list(data), "label": list(range(ROWS))}],
    )
    return str(d)


@pytest.fixture(scope="module")
def corrupt(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Rows 2 and 5 are not PLY files."""
    d = tmp_path_factory.mktemp("corrupt") / "ds"
    data = [b"not a cloud" if r in (2, 5) else ply(cloud(r)) for r in range(ROWS)]
    writer.write(
        str(d),
        {"cloud": writer.Blob(), "label": np.int64},
        [{"cloud": data, "label": list(range(ROWS))}],
    )
    return str(d)


def _pipe(
    ds: str,
    batch: int = 4,
    last: forebay.Last = forebay.Last.PARTIAL,
    world: int = 1,
    rank: int = 0,
    intensity: bool = True,
    tuning: forebay.Tuning | None = None,
) -> forebay.Pipeline:
    plan = forebay.Plan(
        forebay.Dataset(ds),
        global_batch_size=batch * world,
        seed=5,
        last=last,
        world_size=world,
        rank=rank,
    )
    dec = forebay.Decoder("pointcloud", options={"intensity": intensity})
    return forebay.Pipeline(
        plan, forebay.Tensor("cloud", decoder=dec), forebay.Fields("label")
    ).to_numpy(tuning=tuning)


def _check_clouds(b: dict[str, Any]) -> None:
    rows, off = np.asarray(b["row"]), np.asarray(b[offsets_of("cloud")])
    assert off[0] == 0 and len(off) == len(rows) + 1
    np.testing.assert_array_equal(np.asarray(b[length_of("cloud")]), np.diff(off))
    for i, r in enumerate(rows):
        np.testing.assert_array_equal(b["cloud"][off[i] : off[i + 1]], cloud(int(r)))
        if field_of("cloud", "intensity") in b:
            np.testing.assert_array_equal(
                b[field_of("cloud", "intensity")][off[i] : off[i + 1]],
                np.full(r % 4, r / 10, np.float32),
            )
    np.testing.assert_array_equal(np.asarray(b["label"]), rows)


def test_the_registry_lists_its_decoders_and_refuses_unknown_names_and_options() -> None:
    names = forebay.Decoder.available()
    assert {"npy", "pointcloud"} <= set(names)
    with pytest.raises(
        ValueError,
        match=r'no decoder named "nope" in this build \(decoders: npy, chat_images, pointcloud',
    ):
        forebay.Decoder("nope").outputs()
    with pytest.raises(ValueError, match='unknown option "colour"'):
        forebay.Decoder("pointcloud", options={"colour": True}).outputs()
    with pytest.raises(ValueError, match="not a bool"):
        forebay.Decoder("pointcloud", options={"intensity": 3}).outputs()
    out = forebay.Decoder("pointcloud").outputs()
    assert [(o.name, o.dtype, o.ragged, o.shape, o.nullable) for o in out] == [
        ("points", forebay.DType.FLOAT32, True, (3,), False)
    ]


def test_clouds_arrive_ragged_by_row_and_match_their_declarations(clouds: str) -> None:
    pipe = _pipe(clouds)
    seen = []
    for _, b in pipe.epoch(0):
        assert validate(pipe._outputs(), b) == []
        assert b["cloud"].dtype == np.float32 and b["cloud"].shape[1:] == (3,)
        # Named after the source.
        assert field_of("cloud", "intensity") in b and "intensity" not in b
        _check_clouds(b)
        seen += np.asarray(b["row"]).tolist()
    assert sorted(seen) == list(range(ROWS))
    assert "Tensor(column='cloud'" in repr(pipe) and "Decoder(name='pointcloud'" in repr(pipe)


def test_item_at_cuts_a_sample_by_its_offsets(clouds: str) -> None:
    pipe = _pipe(clouds)
    b = pipe.batch_at(1)
    for slot, pos in enumerate(np.asarray(b["position"]).tolist()):
        item = pipe.item_at(pos)
        r = int(item["row"])
        np.testing.assert_array_equal(item["cloud"], cloud(r))
        np.testing.assert_array_equal(item[offsets_of("cloud")], [0, r % 4])
        assert int(item[length_of("cloud")]) == r % 4


def test_a_corrupt_cloud_is_replaced_whole_and_counted(corrupt: str) -> None:
    pipe = _pipe(corrupt, batch=ROWS, intensity=False)
    with pytest.warns(RuntimeWarning, match="failed to read or decode"):
        _, b = next(iter(pipe.epoch(0)))
    rows = np.asarray(b["row"]).tolist()
    assert 2 not in rows and 5 not in rows and len(rows) == ROWS
    assert b["failures"] == 2
    # Each slot's points, label and row are one example.
    _check_clouds(b)


def test_a_step_whose_every_cloud_is_corrupt_fails(tmp_path: Path) -> None:
    writer.write(str(tmp_path / "ds"), {"cloud": writer.Blob()}, [{"cloud": [b"x", b"y"]}])
    plan = forebay.Plan(forebay.Dataset(str(tmp_path / "ds")), global_batch_size=2, seed=0)
    pipe = forebay.Pipeline(
        plan, forebay.Tensor("cloud", decoder=forebay.Decoder("pointcloud"))
    ).to_numpy()
    with pytest.raises(RuntimeError, match="every sample of step 0 failed"):
        next(iter(pipe.epoch(0)))


def test_threads_and_steps_in_flight_change_nothing(clouds: str) -> None:
    def run(threads: int, inflight: int) -> list[dict[str, Any]]:
        t = forebay.Tuning(
            python=forebay.tuning.Python(threads=threads, steps_in_flight=inflight, lookahead=1)
        )
        it = _pipe(clouds, last=forebay.Last.WRAP, tuning=t).steps()
        try:
            return [b for _, (s, b) in zip(range(7), it)]
        finally:
            it.close()

    a, b = run(1, 1), run(6, 3)
    for x, y in zip(a, b):
        for k in x:
            np.testing.assert_array_equal(np.asarray(x[k]), np.asarray(y[k]), err_msg=k)


def _npy_file(path: Path, a: np.ndarray, version: tuple[int, int] = (1, 0)) -> str:
    with open(path, "wb") as f:
        np.lib.format.write_array(f, a, version=version)
    return str(path)


def test_indexed_npy_files_decode_ragged_and_a_missing_file_is_null(tmp_path: Path) -> None:
    arrays = [np.arange(r * 2, dtype=np.int64).reshape(r, 2) + 2**53 for r in range(5)]
    paths: list[str | None] = [
        None if r == 3 else _npy_file(tmp_path / f"{r}.npy", a) for r, a in enumerate(arrays)
    ]
    ix = forebay.index.table(
        str(tmp_path / "ds"), {"emb": paths}, file_columns={"emb": forebay.index.File()}
    )
    plan = forebay.Plan(ix.dataset, global_batch_size=5, seed=0, shuffle=forebay.Shuffle.NONE)
    pipe = forebay.Pipeline(plan, forebay.Tensor("emb")).to_numpy()
    b = pipe.batch_at(0)
    assert validate(pipe._outputs(), b) == []
    rows, off = np.asarray(b["row"]), np.asarray(b[offsets_of("emb")])
    for i, r in enumerate(rows):
        want = np.zeros((0, 2), np.int64) if r == 3 else arrays[r]
        # Exact past 2**53.
        np.testing.assert_array_equal(b["emb"][off[i] : off[i + 1]], want)
    # Row 0: no rows, no bytes.
    np.testing.assert_array_equal(b[is_null_of("emb")], (rows == 3) | (rows == 0))
    with pytest.raises(ValueError, match=r'unknown option "dtype"'):
        forebay.Pipeline(
            plan, forebay.Tensor("emb", decoder=forebay.Decoder("npy", options={"dtype": "int64"}))
        )


def test_npy_refuses_opaque_bytes_and_counts_a_part_row_corrupt(tmp_path: Path) -> None:
    writer.write(
        str(tmp_path / "opaque"),
        {"emb": writer.Blob()},
        [{"emb": [npy(np.zeros((2, 2), np.float32))]}],
    )
    plan = forebay.Plan(forebay.Dataset(str(tmp_path / "opaque")), global_batch_size=1, seed=0)
    with pytest.raises(
        ValueError,
        match=r'column "emb" has no kind: index its .npy files with forebay.index.files or '
        r"forebay.index.table",
    ):
        forebay.Pipeline(plan, forebay.Tensor("emb", decoder=forebay.Decoder("npy")))
    with pytest.raises(
        ValueError, match=r"forebay.Tensor\('emb'\): the column records no dtype and shape"
    ):
        forebay.Pipeline(plan, forebay.Tensor("emb"))
    rows = [np.full((1 + r % 3, 2), r, np.float32).tobytes() for r in range(8)]
    # Not whole rows.
    rows[5] = rows[5][:-4]
    kind = forebay.kinds.Kind(forebay.Codec.RAW, dtype=forebay.DType.FLOAT32, shape=(None, 2))
    writer.write(
        str(tmp_path / "rows"), {"emb": writer.Blob()}, [{"emb": rows}], kinds={"emb": kind}
    )
    plan = forebay.Plan(
        forebay.Dataset(str(tmp_path / "rows")),
        global_batch_size=8,
        seed=0,
        shuffle=forebay.Shuffle.NONE,
    )
    with pytest.warns(RuntimeWarning, match="failed to read or decode"):
        _, b = next(forebay.Pipeline(plan, forebay.Tensor("emb")).to_numpy().steps())
    assert b["failures"] == 1
    off = np.asarray(b[offsets_of("emb")])
    for i, r in enumerate(np.asarray(b["row"]).tolist()):
        assert r != 5
        np.testing.assert_array_equal(
            b["emb"][off[i] : off[i + 1]], np.full((1 + r % 3, 2), r, np.float32)
        )


def test_npy_headers_of_every_version_parse_and_bad_ones_are_refused() -> None:
    from forebay import _forebay

    a = np.arange(6, dtype="<u2").reshape(3, 2)
    for v in ((1, 0), (2, 0), (3, 0)):
        b = io.BytesIO()
        np.lib.format.write_array(b, a, version=v)
        raw = b.getvalue()
        n = _forebay.npy_header_len(raw[:12])
        assert _forebay.npy_header(raw) == ("<u2", "uint16", False, [3, 2], False, n, 12)
        assert raw[n:] == a.tobytes()
    with pytest.raises(ValueError, match="not a .npy array"):
        _forebay.npy_header(b"\x89PNG\r\n\x1a\n" + bytes(100))
    with pytest.raises(ValueError, match="truncated: it needs 128 bytes"):
        _forebay.npy_header(npy(a)[:40])


def test_indexed_npy_files_hold_exactly_their_data_as_ragged_rows(tmp_path: Path) -> None:
    arrays = [np.full((r, 4), r, np.float32) for r in range(1, 6)]
    paths = [
        _npy_file(tmp_path / f"{r}.npy", a, (1, 0) if r % 2 else (2, 0))
        for r, a in enumerate(arrays)
    ]
    ix = forebay.index.table(
        str(tmp_path / "ds"), {"emb": paths}, file_columns={"emb": forebay.index.File()}
    )
    assert forebay.kinds.kinds(ix.dataset)["emb"] == forebay.kinds.Kind(
        forebay.Codec.RAW, dtype=forebay.DType.FLOAT32, shape=(None, 4)
    )
    plan = forebay.Plan(ix.dataset, global_batch_size=5, seed=0, shuffle=forebay.Shuffle.NONE)
    _, b = next(iter(forebay.Pipeline(plan, forebay.Bytes("emb")).to_numpy().epoch(0)))
    assert b["emb"] == [a.tobytes() for a in arrays]


@pytest.mark.parametrize(
    "bad, match",
    [
        (
            np.zeros((2, 4), np.float64),
            r"1\.npy: float64 rows of shape \(4,\), but the column's first file .*0\.npy has "
            r"float32 rows of shape \(4,\)",
        ),
        (np.zeros((2, 5), np.float32), r"1\.npy: float32 rows of shape \(5,\)"),
        (np.asfortranarray(np.zeros((2, 4), np.float32)), r"1\.npy: an array in Fortran order"),
        (np.zeros((2, 4), ">f4"), r"1\.npy: big-endian data \(>f4\)"),
        (np.zeros((2, 4), "<c8"), r"1\.npy: dtype <c8 is not a number type"),
        (b"not an array at all", r"1\.npy: not a \.npy array"),
        (
            npy(np.zeros((2, 4), np.float32))[:-4],
            r"1\.npy: truncated: its header needs 160 bytes, the file has 156",
        ),
    ],
)
def test_an_npy_file_unlike_the_columns_first_is_refused_at_index_time(
    tmp_path: Path, bad: Any, match: str
) -> None:
    first = _npy_file(tmp_path / "0.npy", np.zeros((3, 4), np.float32))
    other = tmp_path / "1.npy"
    if isinstance(bad, bytes):
        other.write_bytes(bad)
    else:
        _npy_file(other, bad)
    with pytest.raises(ValueError, match=r"forebay.index: column 'emb': .*" + match):
        forebay.index.files(str(tmp_path / "ds"), [first, str(other)], column="emb")


def _io(summary: str) -> tuple[int, float]:
    """(requests, MB read) of a lane's IO summary."""
    m = re.match(r"(\d+) reads \(\d+ parts, ([\d.]+) MB\)", summary)
    assert m, summary
    return int(m.group(1)), float(m.group(2))


def test_the_coalescing_gap_is_the_transports_unless_tuned(tmp_path: Path) -> None:
    # 256 shuffled 8 KiB rows in one file: a step's rows lie ~128 KiB apart, past the 16 KiB local
    # gap; a 4 MiB gap merges each step into one read. Read-ahead varies, so bounds are loose.
    data = [np.full((2048,), r, np.float32) for r in range(256)]
    writer.write(
        str(tmp_path / "ds"),
        {"emb": writer.Tensor(forebay.DType.FLOAT32, (None,))},
        [{"emb": data}],
    )
    plan = forebay.Plan(forebay.Dataset(str(tmp_path / "ds")), global_batch_size=16, seed=0)
    got = {}
    for kb in (None, 4096):
        tuning = forebay.Tuning(io=forebay.tuning.IO(coalesce_kb=kb))
        p = forebay.Pipeline(plan, forebay.Tensor("emb")).tuned(tuning).to_numpy()
        rows = [int(r) for _, b in p.epoch(0) for r in np.asarray(b["row"])]
        assert sorted(rows) == list(range(256))
        got[kb] = _io(p.stats()["io"][0])
    (n_local, mb_local), (n_wide, mb_wide) = got[None], got[4096]
    # (the rows are 2.1 MB; read-ahead past the epoch can add up to about as much again)
    assert n_local > 150 and mb_local < 3 * 2.1, got
    assert n_wide < n_local / 5 and mb_wide > 5 * mb_local, got


def test_a_decode_lane_runs_alone_or_with_fields(clouds: str) -> None:
    plan = forebay.Plan(forebay.Dataset(clouds), global_batch_size=4, seed=0)
    clouds_ = forebay.Tensor("cloud", decoder=forebay.Decoder("pointcloud"))
    with pytest.raises(ValueError, match="a Python source joins no other engine"):
        forebay.Pipeline(plan, clouds_, forebay.Python(lambda s: s))
    with pytest.raises(ValueError, match="a Python source joins no other engine"):
        forebay.Pipeline(plan, forebay.Python(lambda s: s), clouds_)
    # The decoded column's stored bytes beside it: two decode lanes on the same rows, one join.
    both = forebay.Pipeline(plan, clouds_, forebay.Bytes("raw")).to_numpy().batch_at(0)
    alone = forebay.Pipeline(plan, forebay.Bytes("raw")).to_numpy().batch_at(0)
    np.testing.assert_array_equal(both["row"], alone["row"])
    assert both["raw"] == alone["raw"] and all(len(x) > 0 for x in both["raw"])
    with pytest.raises(ValueError, match="both read column 'cloud'"):
        forebay.Pipeline(plan, clouds_, forebay.Bytes("cloud", name="stored"))
    with pytest.raises(TypeError, match=r"Tensor\(decoder=\)"):
        forebay.Tensor("cloud", decoder="pointcloud")  # type: ignore[arg-type]
    # (fields first: the decode lane takes over the rows lane that fields alone run on)
    b = forebay.Pipeline(plan, forebay.Fields("label"), clouds_).to_numpy().batch_at(0)
    np.testing.assert_array_equal(b["label"], b["row"])


def test_one_decoder_reads_several_columns_and_one_column_under_several_names(
    clouds: str,
) -> None:
    """Each decoder lane writes its own keys: two columns of one decoder, or one column read twice
    with other options, each arrive under their own names, in step with each other."""
    plan = forebay.Plan(forebay.Dataset(clouds), global_batch_size=4, seed=0)
    points = forebay.Decoder("pointcloud")
    both = forebay.Decoder("pointcloud", options={"intensity": True})
    pipe = forebay.Pipeline(
        plan,
        forebay.Tensor("cloud", decoder=points),
        forebay.Tensor("raw", decoder=both),
        forebay.Tensor("cloud", name="again", decoder=both),
        forebay.Fields("label"),
    ).to_numpy()
    for _, b in pipe.epoch(0):
        assert field_of("cloud", "intensity") not in b
        _check_clouds(b)
        for key in ("raw", "again"):
            _check_clouds(
                {
                    **b,
                    "cloud": b[key],
                    **{
                        offsets_of("cloud"): b[offsets_of(key)],
                        length_of("cloud"): b[length_of(key)],
                        field_of("cloud", "intensity"): b[field_of(key, "intensity")],
                    },
                }
            )
    with pytest.raises(ValueError, match="both deliver batch key 'cloud'"):
        forebay.Pipeline(
            plan, forebay.Tensor("cloud", decoder=points), forebay.Tensor("cloud", decoder=both)
        )


def test_a_decoder_takes_no_options_it_would_ignore() -> None:
    dec = forebay.Decoder("pointcloud")
    for options in ({"pad": 5}, {"dtype": forebay.DType.INT32}, {"role": forebay.Role.POINTS}):
        with pytest.raises(ValueError, match=rf"decoder=\) .* takes no {next(iter(options))}="):
            forebay.Tensor("cloud", decoder=dec, **options)  # type: ignore[arg-type]
    assert forebay.Tensor("cloud", name="c", decoder=dec).key == "c"


def test_a_decoder_beside_spans_needs_the_rows_durations(clouds: str) -> None:
    """Under `Spans(seconds=)` a decoder is told the span drawn from each row's duration."""
    plan = forebay.Plan(
        forebay.Dataset(clouds), global_batch_size=4, units=forebay.Spans(seconds=1.0)
    )
    with pytest.raises(ValueError, match=r"beside Spans\(seconds=\).* `duration` column"):
        forebay.Pipeline(plan, forebay.Tensor("cloud", decoder=forebay.Decoder("pointcloud")))


def test_two_ranks_split_each_step_and_resume_on_another_layout(clouds: str) -> None:
    whole = [
        b for _, (s, b) in zip(range(3), _pipe(clouds, batch=4, last=forebay.Last.WRAP).steps())
    ]
    for rank in range(2):
        got = [
            b
            for _, (s, b) in zip(
                range(3), _pipe(clouds, batch=2, world=2, rank=rank, last=forebay.Last.WRAP).steps()
            )
        ]
        for w, g in zip(whole, got):
            np.testing.assert_array_equal(
                np.asarray(g["row"]), np.asarray(w["row"])[2 * rank : 2 * rank + 2]
            )
            _check_clouds(g)
    first = _pipe(clouds, last=forebay.Last.WRAP)
    it = first.steps()
    next(it), next(it)
    state = first.state_dict()
    it.close()
    again = _pipe(clouds, last=forebay.Last.WRAP)
    again.load_state_dict(state)
    it = again.steps()
    step, b = next(it)
    it.close()
    assert step == 2
    np.testing.assert_array_equal(np.asarray(b["row"]), np.asarray(whole[2]["row"]))


@gpu
def test_clouds_arrive_on_the_gpu(clouds: str) -> None:
    plan = forebay.Plan(forebay.Dataset(clouds), global_batch_size=4, seed=5)
    pipe = forebay.Pipeline(
        plan, forebay.Tensor("cloud", decoder=forebay.Decoder("pointcloud"))
    ).to_torch("cuda:0")
    b = pipe.batch_at(0)
    assert b["cloud"].is_cuda and b[offsets_of("cloud")].is_cuda
    host = {k: (v.cpu().numpy() if hasattr(v, "cpu") else v) for k, v in b.items()}
    host["label"] = host["row"]
    _check_clouds(host)


def _host(b: dict[str, Any]) -> dict[str, np.ndarray]:
    return {k: (v.cpu().numpy() if hasattr(v, "cpu") else np.asarray(v)) for k, v in b.items()}


@gpu
@pytest.mark.filterwarnings("ignore:forebay. .* failed to read or decode")
@pytest.mark.parametrize("pinned_mb", [None, 0, 1])
def test_gpu_outputs_equal_the_cpu_lanes_whatever_pinned_memory_holds(
    tmp_path: Path, corrupt: str, pinned_mb: float | None
) -> None:
    # Default staging: every step decodes into pinned memory; 0: every step goes through pageable
    # memory; 1 MiB: some steps fit, the rest do not while steps decoded ahead hold it.
    rng = np.random.default_rng(1)
    rows = [
        rng.standard_normal((int(n), 64)).astype(np.float32).tobytes()
        for n in rng.integers(0, 200, 96)
    ]
    # Not whole rows: replaced whole, from another example of its step.
    rows[7] = rows[7][:-4]
    kind = forebay.kinds.Kind(forebay.Codec.RAW, dtype=forebay.DType.FLOAT32, shape=(None, 64))
    writer.write(
        str(tmp_path / "rows"), {"emb": writer.Blob()}, [{"emb": rows}], kinds={"emb": kind}
    )
    tuning = forebay.Tuning(python=forebay.tuning.Python(pinned_mb=pinned_mb, lookahead=6))
    for ds, col, dec in (
        (str(tmp_path / "rows"), "emb", forebay.Decoder("npy")),
        (corrupt, "cloud", forebay.Decoder("pointcloud")),
    ):
        plan = forebay.Plan(forebay.Dataset(ds), global_batch_size=8, seed=3)
        src = forebay.Tensor(col) if dec.name == "npy" else forebay.Tensor(col, decoder=dec)
        cpu = [_host(b) for _, b in forebay.Pipeline(plan, src).to_numpy().epoch(0)]
        outs = dec.outputs(forebay.kinds.kinds(forebay.Dataset(ds)).get(col))
        keys = [
            key
            for name in [col, *(field_of(col, o.name) for o in outs[1:])]
            for key in (name, offsets_of(name), length_of(name), is_null_of(name))
        ]
        got = []
        for _, b in forebay.Pipeline(plan, src).to_torch("cuda:0", tuning=tuning).epoch(0):
            assert all(b[k].is_cuda for k in keys if k in b)
            got.append(_host(b))
        assert len(got) == len(cpu)
        for x, y in zip(cpu, got):
            for k in [*keys, "row", "failures"]:
                if k in x:
                    assert y[k].dtype == x[k].dtype, k
                    np.testing.assert_array_equal(y[k], x[k], err_msg=k)


@gpu
@pytest.mark.parametrize("pinned_mb", [None, 0])
def test_a_gpu_decode_lane_closes_mid_stream(tmp_path: Path, pinned_mb: float | None) -> None:
    # (its decode thread uploads steps ahead of the loop: closing with them in flight drains them)
    torch = pytest.importorskip("torch")
    rows = [np.full((1 + r % 50, 256), r, np.float32).tobytes() for r in range(400)]
    kind = forebay.kinds.Kind(forebay.Codec.RAW, dtype=forebay.DType.FLOAT32, shape=(None, 256))
    writer.write(
        str(tmp_path / "rows"), {"emb": writer.Blob()}, [{"emb": rows}], kinds={"emb": kind}
    )
    plan = forebay.Plan(forebay.Dataset(str(tmp_path / "rows")), global_batch_size=16, seed=1)
    tuning = forebay.Tuning(python=forebay.tuning.Python(pinned_mb=pinned_mb))
    for _ in range(2):
        it = forebay.Pipeline(plan, forebay.Tensor("emb")).to_torch("cuda:0", tuning=tuning).steps()
        for _ in range(3):
            _, b = next(it)
            off = b[offsets_of("emb")].cpu().numpy()
            rows_ = b["row"].tolist() if hasattr(b["row"], "tolist") else list(b["row"])
            for i, r in enumerate(rows_):
                assert (b["emb"][off[i] : off[i + 1]] == r).all()
        it.close()
        torch.cuda.synchronize()
