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
    it = iter(
        pipe.to_numpy(0, tuning=fb.Tuning(loader=fb.tuning.Loader(threads=2)))
        if fb.gpu_available()
        else pipe
    )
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
                if (
                    k % 3 == 1
                ):  # (one sample early: the neighbours become 1023 and 1025 samples long)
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
    assert {"1023", "1025"} <= set(durs)  # (the jitter is in the file)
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
        it = iter(pipe.to_numpy())
        _, b = next(it)
        it.close()
        a = np.asarray(b["audio"])[0, 0]
        s0 = f0 * 1764
        assert np.allclose(a, ref[s0 : s0 + len(a)], atol=1e-5), f0
