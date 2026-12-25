"""The audio lane decodes the common containers (WAV, FLAC, MP3, Ogg Vorbis / Opus, M4A) and takes
an integer `duration` column. Needs ffmpeg; the lane runs on the CPU."""

import os
import shutil
import subprocess

import numpy as np
import pytest

pytest.importorskip("pyarrow")
pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")

import forebay as fb  # noqa: E402

FORMATS = [
    ("wav", "pcm_s16le"),
    ("flac", "flac"),
    ("mp3", "libmp3lame"),
    ("ogg", "libvorbis"),
    ("opus", "libopus"),
    ("m4a", "aac"),
]


@pytest.mark.parametrize("ext,codec", FORMATS)
def test_audio_lane_decodes(tmp_path, ext, codec):
    paths = []
    for i in range(4):
        p = str(tmp_path / f"{i}.{ext}")
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency={300 + 100 * i}:duration=1",
                "-ar",
                "48000",
                "-c:a",
                codec,
                p,
            ],
            check=True,
        )
        paths.append(p)
    fb.index.table(
        str(tmp_path / "ds"),
        {"audio": paths, "label": [0, 1, 2, 3], "duration": [1, 1, 1, 1]},
        file_columns={"audio": fb.index.File()},
    )
    pipe = fb.Pipeline(
        fb.Plan(
            fb.Dataset(str(tmp_path / "ds")),
            global_batch_size=4,
            seed=0,
            units=fb.Spans(seconds=0.5),
        ),
        fb.Audio(rate=16000),
    )
    if fb.gpu_available():
        pipe = pipe.to_numpy(0, tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2)))
    it = pipe.steps()
    _, b = next(it)
    it.close()
    a = np.asarray(b["audio"])
    assert b["failures"] == 0 and a.shape[-1] == 8000 and np.abs(a).max() > 0.1


def test_clip_audio_ignores_rounded_container_timestamps(tmp_path):
    """An MP4 whose sample table lists AAC frames of 1023 / 1025 samples (muxer rounding; each
    decodes to 1024): clip audio is placed by the decoded samples, so every cut equals the
    contiguous decode."""
    av = pytest.importorskip("av")
    src, dst = str(tmp_path / "src.mp4"), str(tmp_path / "jitter.mp4")
    subprocess.run(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc=size=64x64:rate=25:duration=4",
            "-f",
            "lavfi",
            "-i",
            "aevalsrc=0.5*sin(440*2*PI*t)+0.3*sin(3517*2*PI*t)*sin(5*t):s=44100:d=4",
            "-c:v",
            "libx264",
            "-g",
            "25",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-aac_pns",
            "0",
            "-shortest",
            src,
        ],
        check=True,
    )
    with av.open(src) as i, av.open(dst, "w") as o:
        vs, as_ = (
            o.add_stream_from_template(i.streams.video[0]),
            o.add_stream_from_template(i.streams.audio[0]),
        )
        k = 0
        for pkt in i.demux():
            if pkt.dts is None:
                continue
            if pkt.stream.type == "audio":
                # One sample early: the neighbours become 1023 and 1025 samples long.
                if k % 3 == 1:
                    pkt.pts -= 1
                    pkt.dts -= 1
                k += 1
                pkt.stream = as_
            else:
                pkt.stream = vs
            o.mux(pkt)
    durs = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "packet=duration",
            "-of",
            "csv=p=0",
            dst,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split()
    # The jitter is in the file.
    assert {"1023", "1025"} <= set(durs)
    with av.open(dst) as c:
        ref = np.concatenate([f.to_ndarray() for f in c.decode(audio=0)], axis=1).mean(axis=0)
    fb.index.table(
        str(tmp_path / "ds"),
        {"media": [dst], "label": [0]},
        file_columns={"media": fb.index.File()},
    )
    ds = fb.Dataset(str(tmp_path / "ds"))
    _, keys = fb.annotations.row_keys(ds)
    for f0 in range(20, 40):
        ann = fb.annotations.annotate(ds, f"at{f0}")
        ann.from_table(
            {"key": keys, "t0": [f0 / 25], "t1": [f0 / 25 + 0.04]}, on="key", start="t0", end="t1"
        )
        ann.commit()
        plan = fb.Plan(
            fb.Dataset(str(tmp_path / "ds")),
            global_batch_size=1,
            seed=0,
            units=fb.Clips(frames=1, fps=25, within=f"at{f0}"),
        )
        pipe = fb.Pipeline(
            plan,
            fb.Video(
                decode=fb.VideoDecode.CPU, audio=fb.ClipAudio(rate=44100, mono=True, seconds=0.5)
            ),
        ).transform(fb.Resize((32, 32)))
        it = pipe.to_numpy().steps()
        _, b = next(it)
        it.close()
        a = np.asarray(b["audio"])[0, 0]
        s0 = f0 * 1764
        assert np.allclose(a, ref[s0 : s0 + len(a)], atol=1e-5), f0


@pytest.mark.parametrize("recorded", [True, False], ids=["duration column", "decoded length"])
def test_spans_start_where_the_plan_draws_them(tmp_path, recorded):
    """`batch["start_sample"]` is where each span starts, and `batch["start"]` the same in seconds:
    the span holds the row's samples from there. The start is the plan's draw, from the sample's
    draw key and the row's duration (the `duration` column, else the decoded length), so it repeats
    with the draw key: on resume, and every epoch under `Draws.PER_ROW`."""
    import wave

    rate = 8000
    for i in range(6):
        with wave.open(str(tmp_path / f"{i}.wav"), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            # (each sample holds its own index, so a span shows where it starts)
            w.writeframes((np.arange((2 + i) * rate) % 30000).astype("<i2").tobytes())
    paths = [str(tmp_path / f"{i}.wav") for i in range(6)]
    durations = np.arange(6, dtype=np.float64) + 2
    if recorded:
        ds = fb.index.files(str(tmp_path / "ds"), str(tmp_path / "*.wav"), column="audio").dataset
        np.testing.assert_array_equal(fb.attributes(ds)["duration"], durations)
    else:
        # (stored bytes: no duration column)
        blobs = [open(p, "rb").read() for p in paths]
        fb.writer.write(str(tmp_path / "ds"), {"audio": fb.writer.Blob()}, [{"audio": blobs}])
        ds = fb.Dataset(str(tmp_path / "ds"))
        assert "duration" not in fb.attributes(ds).keys()

    def run(draws=fb.Draws.PER_USE, epoch=0):
        plan = fb.Plan(ds, global_batch_size=3, seed=4, units=fb.Spans(seconds=1.0), draws=draws)
        pipe = fb.Pipeline(plan, fb.Audio(rate=rate)).to_numpy()
        return pipe, [b for _, b in pipe.epoch(epoch)]

    pipe, got = run()
    starts = []
    for b in got:
        a = np.round(np.asarray(b["audio"]) * 32768).astype(np.int64)
        assert b["start"].dtype == np.float64
        np.testing.assert_array_equal(b["start"] * rate, b["start_sample"])
        for clip, start, row in zip(a, b["start_sample"], b["row"]):
            assert 0 <= start <= (2 + row) * rate - rate
            np.testing.assert_array_equal(clip, (start + np.arange(rate)) % 30000)
            starts.append(int(start))
    assert len(set(starts)) > 1
    # Every source of a sample can find its span from its draw key and its row's duration.
    for b in got:
        room = durations[b["row"]] - 1.0
        want = fb.random.uniform(b["draw"], int(fb._forebay.DrawOp.Span), 0) * room
        np.testing.assert_array_equal(b["start_sample"], np.round(want * rate).astype(np.int64))
    # The same draw keys, the same spans.
    again = pipe.batch_at(1)
    np.testing.assert_array_equal(again["start_sample"], got[1]["start_sample"])
    _, first = run(fb.Draws.PER_ROW)
    _, later = run(fb.Draws.PER_ROW, epoch=1)
    by_row = lambda bs: {int(r): int(s) for b in bs for r, s in zip(b["row"], b["start_sample"])}  # noqa: E731
    assert by_row(first) == by_row(later)


def test_indexing_local_audio_records_each_files_duration(tmp_path):
    """`forebay.index.files` adds a `duration` column for local audio files, from their containers;
    a file that cannot be read gets 0, and a table's own `duration` column is kept."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("needs ffmpeg")
    paths = []
    for i, ext in enumerate(["wav", "flac", "mp3", "ogg", "m4a"]):
        p = str(tmp_path / f"{i}.{ext}")
        subprocess.run(
            ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"sine=duration={1 + i}", p],
            check=True,
        )
        paths.append(p)
    (tmp_path / "5.flac").write_bytes(b"not audio")
    ds = fb.index.files(str(tmp_path / "ds"), str(tmp_path / "*.*"), column="audio").dataset
    # (rows in path order: 0.wav ... 4.m4a, then the broken 5.flac)
    got = np.asarray(fb.attributes(ds)["duration"])
    np.testing.assert_allclose(got[:5], [1, 2, 3, 4, 5], atol=0.05)
    assert got[5] == 0
    own = fb.index.table(
        str(tmp_path / "own"),
        {"audio": paths, "duration": [9.0] * 5},
        file_columns={"audio": fb.index.File()},
    ).dataset
    assert list(fb.attributes(own)["duration"]) == [9.0] * 5
