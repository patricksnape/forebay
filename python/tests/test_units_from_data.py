"""Units from data: spans of an annotation set (`within=`), crop boxes (`crop=`), evenly placed
clips (`Even`) and spatial views (`views=`) of `forebay.Clips` and `forebay.Rows`, compiled
from the manifest into the units the engines read (`forebay._units`).

Each compiled unit table is checked against an independent reference: the zoo entry's own
construction in plain Python (faces_star's face tracks with boxes, s2v_talkverse's usable spans,
landmarks_rwsa's one-frame face boxes) or mmaction2's test-time sampling (video_multiview), and the
pipelines over both deliver identical batches."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

import forebay
from forebay import _units
from forebay._clips import ClipUnits, FrameClips

FPS = 10
#: (frames, width, height) of each video.
VIDEOS = [(30, 64, 48), (22, 48, 64), (40, 80, 48)]
#: The face tracks: (video, start s, end s, box).
TRACKS = [
    (0, 0.0, 1.5, (4.0, 6.0, 40.0, 42.0)),
    (0, 1.6, 2.9, (10.0, 0.0, 50.0, 30.0)),
    (1, 0.3, 2.1, (0.0, 8.0, 30.0, 60.0)),
    (2, 0.5, 3.8, (20.0, 4.0, 70.0, 44.0)),
]


@pytest.fixture(scope="module")
def videos(tmp_path_factory: pytest.TempPathFactory) -> str:
    if shutil.which("ffmpeg") is None:
        pytest.skip("needs ffmpeg")
    d = tmp_path_factory.mktemp("units-videos")
    paths = []
    for i, (n, w, h) in enumerate(VIDEOS):
        p = str(d / f"v{i}.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                f"testsrc2=duration={n / FPS}:size={w}x{h}:rate={FPS},hue=h={60 * i}",
                "-c:v",
                "libx264",
                "-g",
                "5",
                "-pix_fmt",
                "yuv420p",
                p,
            ],
            check=True,
        )
        paths.append(p)
    out = str(d / "ds")
    forebay.index.table(
        out, {"media": paths, "source": paths}, file_columns={"media": forebay.index.File()}
    )
    ann = forebay.annotations.annotate(forebay.Dataset(out), "tracks")
    cols = forebay.units.box_columns("box")
    ann.from_table(
        {
            "path": [paths[v] for v, *_ in TRACKS],
            "t0": [a for _, a, _, _ in TRACKS],
            "t1": [b for _, _, b, _ in TRACKS],
            **{c: [bx[k] for *_, bx in TRACKS] for k, c in enumerate(cols)},
        },
        on="path",
        start="t0",
        end="t1",
        columns={c: forebay.annotations.Numeric() for c in cols},
    )
    ann.commit()
    # s2v_talkverse's usable spans: [0, (n - margin) / fps) of each video long enough for a clip.
    usable = [(i, 0.0, (n - 5) / FPS) for i, (n, _, _) in enumerate(VIDEOS) if n - 25 - 5 >= 0]
    ann = forebay.annotations.annotate(forebay.Dataset(out), "usable")
    ann.from_table(
        {
            "path": [paths[v] for v, _, _ in usable],
            "t0": [a for _, a, _ in usable],
            "t1": [b for _, _, b in usable],
        },
        on="path",
        start="t0",
        end="t1",
        columns={},
    )
    ann.commit()
    return out


def _batches(clips: forebay.Clips, ds: str, *box: forebay.CropBox) -> list[dict[str, Any]]:
    """The batches of a public pipeline over `clips`, cropped to `box`."""
    plan = forebay.Plan(forebay.Dataset(ds), global_batch_size=2, seed=4, units=clips)
    pipe = (
        forebay.Pipeline(plan, forebay.Video(decode=forebay.VideoDecode.CPU))
        .transform(*box, forebay.Resize((16, 16)))
        .to_numpy()
    )
    return [
        {k: np.asarray(v) for k, v in b.items() if hasattr(v, "shape")} for _, b in pipe.epoch(0)
    ]


def _reference(units: forebay._UnitTable, ds: str, **video: Any) -> list[dict[str, Any]]:
    """The batches of the video engine reading a hand-built unit table."""
    plan = forebay.Plan(
        forebay.Dataset(ds), global_batch_size=2, seed=4, units=forebay.Clips(frames=4)
    )
    pipe = (
        forebay.Pipeline(plan, _units=units)
        ._add_video(frames=4, decode=forebay.VideoDecode.CPU, **video)
        .transform(forebay.Resize((16, 16)))
        .to_numpy()
    )
    return [
        {k: np.asarray(v) for k, v in b.items() if hasattr(v, "shape")} for _, b in pipe.epoch(0)
    ]


def _same(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> None:
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x.keys() == y.keys()
        for k in x:
            np.testing.assert_array_equal(x[k], y[k], err_msg=k)


def test_tracks_with_boxes_are_faces_stars_unit_table(videos: str) -> None:
    """faces_star: one unit per face track, cropped to its box, as its hand-built UnitTable."""
    clips = forebay.Clips(4, within="tracks")
    got = _units.unit_table(forebay.Dataset(videos), clips, "box")
    ref = forebay._UnitTable(
        video=tuple(v for v, *_ in TRACKS),
        start=tuple(a for _, a, _, _ in TRACKS),
        end=tuple(b for _, _, b, _ in TRACKS),
        box=tuple(bx for *_, bx in TRACKS),
    )
    assert got == ref
    _same(
        _batches(clips, videos, forebay.CropBox("box", jitter=(0.1, 0.05))),
        _reference(ref, videos, crop=forebay._VideoCrop.UNITS, crop_jitter=(0.1, 0.05)),
    )


def test_usable_spans_are_s2v_talkverses_unit_table(videos: str) -> None:
    """s2v_talkverse: clips start within each video's usable span; short videos are left out."""
    got = _units.unit_table(
        forebay.Dataset(videos),
        forebay.Clips(25, within="usable", per_row=1, at=forebay.Anywhere()),
    )
    keep = [i for i, (n, _, _) in enumerate(VIDEOS) if n - 25 - 5 >= 0]
    ref = forebay._UnitTable(
        video=tuple(keep),
        start=(0.0,) * len(keep),
        end=tuple((VIDEOS[i][0] - 5) / FPS for i in keep),
    )
    assert got == ref


def _mmaction(
    n: int, w: int, h: int, clips: int, frames: int, stride: int, short: int, crops: int
) -> list[tuple[float, float, tuple[float, float, float, float]]]:
    """mmaction2's SampleFrames(test_mode=True) clip offsets with ThreeCrop / CenterCrop after
    Resize(-1, short), in source seconds and pixels (written from mmaction2's definitions, not from
    forebay's code)."""
    ori = frames * stride
    avg = (n - ori + 1) / clips
    offsets = [int(avg / 2.0 + avg * i) for i in range(clips)] if n > ori - 1 else [0] * clips
    scale = short / min(w, h)
    nw, nh = int(w * scale + 0.5), int(h * scale + 0.5)
    # Landscape: crops along x.
    if nh == short:
        # ThreeCrop: offsets 0, 2 * step, step.
        step = (nw - short) // 2
        xs = [0, 2 * step, step] if crops == 3 else [step]
        pos = [(x, 0) for x in xs]
    else:
        step = (nh - short) // 2
        ys = [0, 2 * step, step] if crops == 3 else [step]
        pos = [(0, y) for y in ys]
    out = []
    for o in offsets:
        for x, y in pos:
            out.append(
                (
                    o / FPS,
                    (o + (frames - 1) * stride + 1) / FPS,
                    (x / scale, y / scale, (x + short) / scale, (y + short) / scale),
                )
            )
    return out


@pytest.mark.parametrize("views", [forebay.ThreeViews(32), forebay.CenterView(32)])
def test_even_clips_and_views_are_mmaction_test_sampling(videos: str, views: Any) -> None:
    """video_multiview: per_row clips at the centres of equal parts, each cut into views, as
    mmaction2 samples them at test time."""
    ds = forebay.Dataset(videos)
    clips = forebay.Clips(4, stride=2, per_row=3, at=forebay.Even(), views=views)
    got = _units.unit_table(ds, clips)
    crops = 3 if isinstance(views, forebay.ThreeViews) else 1
    ref = [
        (i, *u)
        for i, (n, w, h) in enumerate(VIDEOS)
        for u in _mmaction(n, w, h, 3, 4, 2, 32, crops)
    ]
    assert got.video == tuple(r[0] for r in ref)
    np.testing.assert_allclose(got.start, [r[1] for r in ref], rtol=0, atol=1e-9)
    np.testing.assert_allclose(got.end, [r[2] for r in ref], rtol=0, atol=1e-9)
    assert got.box is not None
    np.testing.assert_allclose(
        np.asarray(got.box), np.asarray([r[3] for r in ref]), rtol=0, atol=1e-9
    )
    plan = forebay.Plan(ds, global_batch_size=3 * crops, shuffle=forebay.Shuffle.NONE, units=clips)
    assert plan.samples(0) == len(ref)
    assert plan.view(steps=1).samples["row"].tolist() == [r[0] for r in ref[: 3 * crops]]


def test_a_box_and_views_do_not_combine(videos: str) -> None:
    clips = forebay.Clips(4, views=forebay.ThreeViews(32))
    pipe = forebay.Pipeline(forebay.Plan(forebay.Dataset(videos), units=clips), forebay.Video())
    with pytest.raises(ValueError, match="without views="):
        pipe.transform(forebay.CropBox("box"))


def test_a_missing_set_or_box_is_named(videos: str) -> None:
    ds = forebay.Dataset(videos)
    with pytest.raises(ValueError, match="no annotation set of spans of that name"):
        forebay.Plan(ds, units=forebay.Clips(4, within="nope", per_row=2)).samples()
    with pytest.raises(ValueError, match="has no column 'face_x0'"):
        forebay.Pipeline(
            forebay.Plan(ds, units=forebay.Clips(4, within="tracks")), forebay.Video()
        ).transform(forebay.CropBox("face"))


#: landmarks_rwsa's faces: (image row, box), several per image.
FACES = [
    (0, (2.0, 3.0, 20.0, 25.0)),
    (0, (10.0, 10.0, 30.0, 30.0)),
    (1, (0.0, 0.0, 16.0, 16.0)),
    (2, (5.0, 1.0, 31.0, 27.0)),
]


@pytest.fixture(scope="module")
def images(tmp_path_factory: pytest.TempPathFactory) -> str:
    d = tmp_path_factory.mktemp("units-images")
    paths = []
    for r in range(3):
        p = d / f"{r}.png"
        Image.fromarray(
            (np.arange(32 * 32 * 3).reshape(32, 32, 3) * (r + 1) % 256).astype(np.uint8)
        ).save(p)
        paths.append(str(p))
    out = str(d / "ds")
    forebay.index.table(
        out, {"image": paths, "source": paths}, file_columns={"image": forebay.index.File()}
    )
    ann = forebay.annotations.annotate(forebay.Dataset(out), "faces")
    cols = forebay.units.box_columns("box")
    ann.from_table(
        {
            "path": [paths[r] for r, _ in FACES],
            **{c: [bx[k] for _, bx in FACES] for k, c in enumerate(cols)},
        },
        on="path",
        box="box",
        columns={c: forebay.annotations.Numeric() for c in cols},
    )
    ann.commit()
    return out


def test_face_boxes_are_landmarks_rwsas_one_frame_clips(images: str) -> None:
    """landmarks_rwsa: one sample per face box of an image row (a region set), decoded as the box
    alone."""
    rows = forebay.Rows(within="faces")
    got = _units.clip_units(forebay.Dataset(images), rows, "box", "image")
    ref = ClipUnits(first=[r for r, _ in FACES], rows=[1] * len(FACES), box=[bx for _, bx in FACES])
    assert got == ref
    plan = forebay.Plan(forebay.Dataset(images), global_batch_size=2, seed=1, units=rows)
    pipe = forebay.Pipeline(plan, forebay.Image()).transform(
        forebay.CropBox("box"), forebay.Resize((8, 8))
    )
    public = [
        {k: np.asarray(v) for k, v in b.items() if hasattr(v, "shape")}
        for _, b in pipe.to_numpy().epoch(0)
    ]
    plan = forebay.Plan(forebay.Dataset(images), global_batch_size=2, seed=1)
    pipe = (
        forebay.Pipeline(plan)
        ._add_image(clips=FrameClips(1, ref))
        .transform(forebay.Resize((8, 8)))
    )
    clips = [
        {k: np.asarray(v) for k, v in b.items() if hasattr(v, "shape")}
        for _, b in pipe.to_numpy().epoch(0)
    ]
    # One-frame clips: the frame axis holds the rows' samples.
    for b in clips:
        b["image"], b["crop"], b["row"] = b["image"][:, 0], b["crop"][:, 0], b["row"][:, 0]
    _same(public, clips)


def test_regions_without_a_box_read_whole_images(images: str) -> None:
    """One sample per region, each the region's whole image."""
    ds = forebay.Dataset(images)
    plan = forebay.Plan(
        ds, global_batch_size=4, shuffle=forebay.Shuffle.NONE, units=forebay.Rows(within="faces")
    )
    assert plan.samples() == len(FACES)
    pipe = forebay.Pipeline(plan, forebay.Image()).transform(forebay.Resize((32, 32)))
    _, b = next(pipe.to_numpy().steps())
    assert b["row"].tolist() == [r for r, _ in FACES]
    for image, row in zip(b["image"], b["row"]):
        want = np.arange(32 * 32 * 3).reshape(32, 32, 3) * (int(row) + 1) % 256
        np.testing.assert_array_equal(image, want.transpose(2, 0, 1))


def test_a_box_opens_the_chain_and_crops_every_image(images: str) -> None:
    ds = forebay.Dataset(images)
    faces = forebay.Plan(ds, units=forebay.Rows(within="faces"))
    pipe = forebay.Pipeline(faces, forebay.Image())
    box, size = forebay.CropBox("box"), forebay.Resize((8, 8))
    with pytest.raises(ValueError, match="opens the chain"):
        pipe.transform(size, box)
    with pytest.raises(ValueError, match="opens the first chain"):
        pipe.transform(size).transform(box)
    two = forebay.Pipeline(forebay.Plan(ds), forebay.Image(), forebay.Image("source"))
    with pytest.raises(ValueError, match="crops every image"):
        two.transform(box, size, columns=["image"])
    drawn = forebay.Plan(ds, units=forebay.RandomRows("source", count=1))
    with pytest.raises(ValueError, match="one box of each row"):
        forebay.Pipeline(drawn, forebay.Image()).transform(box, size)
    with pytest.raises(ValueError, match="after the CropBox"):
        next(pipe.transform(box).to_numpy().steps())
    with pytest.raises(ValueError, match="size them with"):
        pipe.transform(box, forebay.RandomResizedCrop(8))
    with pytest.raises(ValueError, match="at least 0"):
        forebay.CropBox("box", jitter=(-0.1, 0.0))


def test_a_box_column_of_the_dataset_crops_each_row(images: str, tmp_path: Path) -> None:
    """Without within=, the box is the dataset's own columns: one unit per row."""
    paths = [str(Path(images).parent / f"{r}.png") for r in range(3)]
    out = str(tmp_path / "ds")
    cols = forebay.units.box_columns("box")
    forebay.index.table(
        out,
        {"image": paths, **{c: [float(k + r) for r in range(3)] for k, c in enumerate(cols)}},
        file_columns={"image": forebay.index.File()},
    )
    got = _units.clip_units(forebay.Dataset(out), forebay.Rows(), "box", "image")
    assert got == ClipUnits(
        first=[0, 1, 2],
        rows=[1, 1, 1],
        box=[(float(r), r + 1.0, r + 2.0, r + 3.0) for r in range(3)],
    )


def _boxed_video(root: Path) -> tuple[str, str]:
    """An index with one row per half second of a video of 20 frames, each with a box; the video."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("needs ffmpeg")
    path = str(root / "v.mp4")
    src = f"testsrc2=duration=2:size=64x48:rate={FPS}"
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", src, "-pix_fmt", "yuv420p"]
    subprocess.run([*cmd, path], check=True)
    rows = [
        {
            "media": path,
            "t": 0.5 * i + 0.01,
            **dict(zip(forebay.units.box_columns("box"), (8.0 * i, 4.0, 8.0 * i + 32, 36.0))),
        }
        for i in range(3)
    ]
    out = str(root / "boxed")
    forebay.index.table(out, rows, file_columns={"media": forebay.index.File()})
    return out, path


@pytest.mark.parametrize(
    "clips",
    [
        forebay.Clips(8, at=forebay.Grid()),
        forebay.Clips(2, offsets=(0.0, 0.2), at=forebay.RowTime("t")),
        forebay.Clips(4),
        forebay.Clips(4, at=forebay.Even(), per_row=2),
    ],
    ids=["grid", "row-time", "anywhere", "even"],
)
def test_a_box_crops_clips_of_every_placement(tmp_path: Path, clips: forebay.Clips) -> None:
    """Each clip shows its row's box, and the pixels of the whole frame there."""
    uri, _ = _boxed_video(tmp_path)
    plan = forebay.Plan(
        forebay.Dataset(uri),
        global_batch_size=2,
        seed=3,
        shuffle=forebay.Shuffle.NONE,
        last=forebay.Last.PARTIAL,
        units=clips,
    )
    video = forebay.Video(decode=forebay.VideoDecode.CPU)
    size = forebay.Resize((32, 32))
    boxed = forebay.Pipeline(plan, video).transform(forebay.CropBox("box"), size).to_numpy()
    whole = forebay.Pipeline(plan, video).transform(forebay.Resize((48, 64))).to_numpy()
    seen = 0
    for (_, a), (_, b) in zip(boxed.epoch(0), whole.epoch(0), strict=True):
        np.testing.assert_array_equal(a["frame"], b["frame"])
        for i, row in enumerate(a["row"].tolist()):
            x = 8 * row
            np.testing.assert_allclose(a["crop"][i], (x, 4, 32, 32), atol=1e-4)
            shown = np.asarray(a["frame"][i]) >= 0
            want = np.asarray(b["video"][i])[shown][..., 4:36, x : x + 32].astype(np.int16)
            assert np.abs(np.asarray(a["video"][i])[shown].astype(np.int16) - want).max() <= 1
            seen += 1
    assert seen == plan.samples(0)


def test_clips_name_the_placements_they_refuse() -> None:
    for at in (forebay.Keyframe(), forebay.Even()):
        with pytest.raises(ValueError, match=r"Clips\(group=\)"):
            forebay.Clips(4, group="track", at=at)
    with pytest.raises(ValueError, match="per_row="):
        forebay.Clips(4, group="track", per_row=2)
    with pytest.raises(ValueError, match="leave stride= out"):
        forebay.Clips(4, at=forebay.Grid(stride=2))
    with pytest.raises(ValueError, match="covers each whole row once"):
        forebay.Clips(4, at=forebay.Grid(), within="tracks")
    with pytest.raises(ValueError, match="no tile="):
        forebay.Clips(4, at=forebay.Even(), tile=forebay.Tile(1.0))
