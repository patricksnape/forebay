"""What a prime publishes: the loader's own tensors, fresh media after a source changes, complete
versions only, and a lossless default without nvCOMP."""

import io
import os

import numpy as np
import pytest
from PIL import Image

import forebay
from forebay import priming
from forebay import _manifest as M


def _ds(tmp_path, n=16, size=(80, 100)):
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0 : size[0], 0 : size[1]]
    paths = []
    for i in range(n):
        a = np.stack([(x * 2 + i * 10) % 256, (y * 3) % 256, ((x + y) * 1.5) % 256], -1)
        a = (a + rng.integers(0, 40, a.shape)).clip(0, 255).astype(np.uint8)
        p = tmp_path / f"{i}.png"
        # Uncompressed: a replacement has the same length.
        Image.fromarray(a).save(p, compress_level=0)
        paths.append(str(p))
    os.makedirs(tmp_path / "ds")
    forebay.index.table(
        str(tmp_path / "ds"),
        {"image": paths, "label": list(range(n))},
        file_columns={"image": forebay.index.File()},
    )
    return forebay.Dataset(str(tmp_path / "ds")), paths


def _pipe(ds, interpolation=forebay.Interpolation.AREA, center=True):
    ops = (
        [forebay.Resize(40, interpolation=interpolation), forebay.CenterCrop(32)]
        if center
        else [forebay.Resize((32, 32), interpolation=interpolation)]
    )
    return forebay.Pipeline(
        forebay.Plan(ds, global_batch_size=8, seed=0, shuffle=forebay.Shuffle.NONE), forebay.Image()
    ).transform(*ops)


def _images(pipe, steps=2):
    it = pipe.to_numpy().steps()
    try:
        out = {}
        for _, (_s, b) in zip(range(steps), it):
            for r, a in zip(np.asarray(b["row"]).tolist(), np.asarray(b["image"])):
                out[r] = a
        return out
    finally:
        it.close()


@pytest.mark.parametrize("center", [False, True])
def test_output_prime_is_the_loaders_tensors(tmp_path, center):
    ds, _ = _ds(tmp_path)
    pipe = _pipe(ds, center=center)
    rep = forebay.priming.prime_for(
        pipe, str(tmp_path / "out"), store=forebay.options.PrimeStore.OUTPUT, verify=8
    )
    v = rep.verify["image"]
    assert v["ok"] and v["loader_rows"] == 8 and v["loader_max_abs"] == 0, v
    a, b = _images(pipe), _images(rep.pipeline)
    src = forebay.source_rows(rep.pipeline)
    assert all(np.array_equal(b[r], a[int(src[r])]) for r in b)


def test_output_prime_refuses_a_resize_it_cannot_reproduce(tmp_path):
    ds, _ = _ds(tmp_path, n=4)
    with pytest.raises(ValueError, match="interpolation=forebay.Interpolation.AREA"):
        forebay.priming.prime_for(
            _pipe(ds, forebay.Interpolation.BILINEAR),
            str(tmp_path / "out"),
            store=forebay.options.PrimeStore.OUTPUT,
        )


def test_lossless_prime_compares_png_and_fbzc(tmp_path, monkeypatch):
    ds, _ = _ds(tmp_path)
    monkeypatch.setattr(forebay, "_nvcomp_path", lambda: "nvcomp")

    def choose(pipe, *, candidates, **kw):
        assert candidates == (forebay.Codec.PNG, forebay.Codec.FBZC)
        return forebay.Codec.PNG, [(forebay.Codec.PNG, 100, 512)]

    monkeypatch.setattr(priming, "choose_codec", choose)
    report = priming.prime_for(_pipe(ds), str(tmp_path / "out"))
    assert any("-> PNG" in note for note in report.notes)


def test_lossless_source_stays_lossless_without_nvcomp(tmp_path, monkeypatch):
    ds, _ = _ds(tmp_path, n=4)
    monkeypatch.setattr(forebay, "_nvcomp_path", lambda: None)
    specs, lane, notes = forebay.priming.plan_prime(_pipe(ds))
    assert specs["image"].codec is forebay.Codec.PNG and lane["image"] == {}
    assert "PNG" in notes[0]
    # Asked for: lossy.
    specs, _, _ = forebay.priming.plan_prime(_pipe(ds), codec=forebay.Codec.JPEG)
    assert specs["image"].codec is forebay.Codec.JPEG


def test_a_failed_verify_leaves_the_last_version_current(tmp_path, monkeypatch):
    ds, _ = _ds(tmp_path, n=8)
    out = str(tmp_path / "out")
    kw = {
        "transcode": {"image": forebay.writer.Image(forebay.Codec.PNG, short_side=40)},
        "verify": 4,
    }
    forebay.prime(ds, out, **kw)
    before = M.versions(f"{out}/_forebay")
    real = priming._image_job

    # A transcode that drifts from the source.
    def off_by_one(data, spec, role):
        b, st = real(data, spec, role)
        px = priming._pixels(b, False).copy()
        px[0, 0] ^= 1
        buf = io.BytesIO()
        Image.fromarray(px).save(buf, "PNG")
        return buf.getvalue(), st

    monkeypatch.setattr(priming, "_image_job", off_by_one)
    with pytest.raises(forebay.errors.VerifyFailed) as e:
        forebay.prime(ds, out, **{**kw, "group_rows": 4})
    assert e.value.columns == ["image"] and not e.value.report.verify["image"]["ok"]
    assert M.versions(f"{out}/_forebay") == before


def test_the_loader_check_withdraws_a_drifting_prime(tmp_path, monkeypatch):
    ds, _ = _ds(tmp_path, n=8)
    out = str(tmp_path / "out")
    pipe = _pipe(ds)
    forebay.priming.prime_for(
        pipe, str(tmp_path / "out"), store=forebay.options.PrimeStore.OUTPUT, verify=4
    )
    before = M.versions(f"{out}/_forebay")
    real = priming._image_job

    def drift(data, spec, role):
        b, st = real(data, spec, role)
        return bytes([b[0] ^ 1]) + b[1:], st

    monkeypatch.setattr(priming, "_image_job", drift)
    # Only the loader check can see it.
    monkeypatch.setattr(priming, "_verify_image", lambda *a: (True, []))
    with pytest.raises(forebay.errors.VerifyFailed, match="image"):
        forebay.priming.prime_for(
            pipe, out, store=forebay.options.PrimeStore.OUTPUT, verify=4, group_rows=4
        )
    assert M.versions(f"{out}/_forebay") == before


def test_a_replaced_source_object_is_primed_again(tmp_path):
    ds, paths = _ds(tmp_path, n=8)
    out = str(tmp_path / "out")
    forebay.prime(ds, out, file_mb=0, group_rows=4)
    n = os.path.getsize(paths[3])
    Image.fromarray(np.full((80, 100, 3), 200, np.uint8)).save(paths[3], compress_level=0)
    # Same length, different pixels.
    assert os.path.getsize(paths[3]) == n
    rep = forebay.prime(ds, out, file_mb=0, group_rows=4)
    assert not any(x.startswith("resumed") for x in rep.notes)
    got = _images(
        forebay.Pipeline(
            forebay.Plan(
                forebay.Dataset(out), global_batch_size=8, seed=0, shuffle=forebay.Shuffle.NONE
            ),
            forebay.Image(),
        ).transform(forebay.Resize((80, 100))),
        steps=1,
    )
    assert (got[3] == 200).all()


def test_shards_reject_a_source_changed_after_planning(tmp_path):
    ds, paths = _ds(tmp_path, n=8)
    out = str(tmp_path / "out")
    shards = priming.shard(ds, out, file_mb=0, group_rows=4)
    # Touched: the plan no longer describes it.
    os.utime(paths[0])
    with pytest.raises(RuntimeError, match="changed since the prime was planned"):
        priming.run(shards[0])


def test_commit_refuses_a_missing_shard_and_pending_lists_it(tmp_path):
    ds, _ = _ds(tmp_path, n=8)
    out = str(tmp_path / "out")
    for s in priming.shard(ds, out, file_mb=0, group_rows=4):
        priming.run(s)
    data = sorted(os.listdir(f"{out}/data"))
    os.unlink(f"{out}/data/{data[1]}")
    assert [s.index for s in priming.pending(out)] == [1]
    # A truncated file: present, the wrong size.
    with open(f"{out}/data/{data[1]}", "wb") as f:
        f.write(b"x")
    with pytest.raises(RuntimeError, match="missing or not the size"):
        priming.commit(out)
    assert M.versions(f"{out}/_forebay") == []
    assert [s.index for s in priming.pending(out)] == [1]
    for s in priming.pending(out):
        priming.run(s)
    priming.commit(out)
    assert len(M.versions(f"{out}/_forebay")) == 1


def test_an_interrupted_label_write_publishes_nothing(tmp_path, monkeypatch):
    from forebay import sql

    ds, _ = _ds(tmp_path, n=8)
    out = str(tmp_path / "out")
    forebay.prime(ds, out)
    before = M.versions(f"{out}/_forebay")

    def boom(ds):
        raise KeyboardInterrupt

    monkeypatch.setattr(sql, "write_labels", boom)
    with pytest.raises(KeyboardInterrupt):
        forebay.prime(ds, out, group_rows=4)
    assert M.versions(f"{out}/_forebay") == before
    assert forebay.Dataset(out).sql("SELECT COUNT(*) AS n FROM labels")[0]["n"] == 8


def test_report_separates_payload_and_stored_bytes(tmp_path):
    ds, _ = _ds(tmp_path, n=8)
    one = forebay.prime(ds, str(tmp_path / "g1"), group_rows=1)
    big = forebay.prime(ds, str(tmp_path / "g8"), group_rows=8)
    assert one.out_bytes == big.out_bytes
    assert one.stored_bytes > big.stored_bytes > big.out_bytes
    assert one.stored_bytes == sum(
        os.path.getsize(tmp_path / "g1" / "data" / f) for f in os.listdir(tmp_path / "g1" / "data")
    )


def test_dry_run_estimates_the_stored_size(tmp_path):
    ds, _ = _ds(tmp_path, n=16)
    for kw in (
        {"group_rows": 1},
        {"group_rows": 8},
        {
            "group_rows": 4,
            "transcode": {"image": forebay.writer.Image(forebay.Codec.PNG, short_side=40)},
        },
    ):
        est = forebay.prime(ds, str(tmp_path / "est"), dry_run=True, **kw)
        real = forebay.prime(ds, str(tmp_path / f"real{len(os.listdir(tmp_path))}"), **kw)
        assert abs(est.estimated_stored_bytes - real.stored_bytes) <= 0.05 * real.stored_bytes, (
            kw,
            est,
            real,
        )
        if "transcode" not in kw:
            assert est.estimated_out_bytes == real.out_bytes


@pytest.mark.parametrize("fmt, lossy", [("JPEG", True), ("PNG", False)])
def test_an_unrecorded_codec_is_read_from_the_bytes(tmp_path, fmt, lossy):
    # A packed source often records no codec (here: `.bin`). Priming must not assume lossless (FBZC
    # on JPEGs) or lossy (PNGs as JPEG): it reads the codec from the blobs' first bytes.
    paths = []
    for i in range(6):
        p = tmp_path / f"{i}.bin"
        Image.fromarray(np.full((40, 50, 3), i * 30, np.uint8)).save(p, format=fmt)
        paths.append(str(p))
    os.makedirs(tmp_path / "ds")
    forebay.index.table(
        str(tmp_path / "ds"),
        {"image": paths, "label": list(range(6))},
        file_columns={"image": forebay.index.File()},
    )
    ds = forebay.Dataset(str(tmp_path / "ds"))
    pipe = forebay.Pipeline(forebay.Plan(ds, global_batch_size=2), forebay.Image()).transform(
        forebay.RandomResizedCrop(32), forebay.HFlip()
    )
    assert priming._sniff_codecs(ds, ["image"]) == {"image": forebay.Codec[fmt]}
    assert priming._lossy_columns(pipe) == ({"image"} if lossy else set())


@pytest.mark.skipif(
    os.environ.get("FOREBAY_GPU_TESTS") != "1" or not forebay._forebay.HAS_CUDA,
    reason="needs FOREBAY_GPU_TESTS=1 and an NVIDIA platform (not macOS)",
)
def test_primed_pipeline_measures_a_gpu_only_pipeline_on_the_gpu(tmp_path):
    # reads=AUTO times item against block reads; a pipeline with GPU-only options and no to_torch()
    # yet (as training code writes it) is timed on the GPU it needs, not on the CPU.
    ds, _ = _ds(tmp_path, n=64)
    pipe = forebay.Pipeline(
        forebay.Plan(ds, global_batch_size=8, seed=0), forebay.Image(resize_on=forebay.On.GPU)
    ).transform(forebay.RandomResizedCrop(32), forebay.HFlip())
    out = str(tmp_path / "primed")
    forebay.prime(ds, out, order=pipe)
    primed = priming.primed_pipeline(pipe, out)
    _, b = next(primed.to_torch("cuda:0").steps())
    assert tuple(b["image"].shape[:2]) == (8, 3)
    # The prime keeps the source's PNG, and the lane reads it as PNG.


def test_multiband_uint16_tiff_is_kept_verbatim_by_prime_for(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    paths = []
    for i in range(4):
        arr = np.full((32, 32, 4), 1000 + i * 500, dtype=np.uint16)
        arr[..., 3] = 4000 + i * 100
        p = tmp_path / f"{i}.tif"
        tifffile.imwrite(str(p), arr)
        paths.append(str(p))
    os.makedirs(tmp_path / "ds")
    forebay.index.table(
        str(tmp_path / "ds"),
        {"image": paths},
        file_columns={"image": forebay.index.File()},
    )
    ds = forebay.Dataset(str(tmp_path / "ds"))
    pipe = forebay.Pipeline(
        forebay.Plan(
            ds,
            global_batch_size=2,
            shuffle=forebay.Shuffle.NONE,
            units=forebay.Patches((16, 16), per_row=1),
        ),
        forebay.Image("image", pixels=forebay.Pixels(channels=None, dtype=forebay.DType.UINT16)),
    )
    specs, _, notes = priming.plan_prime(pipe)
    assert "image" not in specs
    assert any("kept as stored" in n for n in notes)
    with pytest.raises(ValueError, match="8-bit RGB"):
        priming.prime_for(pipe, str(tmp_path / "bad"), codec=forebay.Codec.PNG)
    with pytest.raises(ValueError, match="8-bit RGB"):
        priming.prime_for(pipe, str(tmp_path / "bad2"), store=forebay.options.PrimeStore.OUTPUT)
    rep = priming.prime_for(pipe, str(tmp_path / "out"), verify=4)
    assert rep.verify["image"]["ok"]
    _, b = next(iter(rep.pipeline.to_numpy().epoch(0)))
    assert b["image"].shape == (2, 4, 16, 16)
    assert b["image"].dtype == np.uint16
    assert int(b["image"][:, 3].min()) >= 4000
    assert int(b["failures"]) == 0
