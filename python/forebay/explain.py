"""`Pipeline.explain()`: what a running pipeline spends its time and bytes on, and what to change.

Everything here is computed from the lanes' own counters (no extra probing): where the wall time
went (consumer waiting vs. the loader's stages), how much decode work each output frame cost, what
indexing on the fly cost, and properties of the data (GOP length, source resolution, codecs) that
cap what any loader can do. Recommendations are ordered by estimated gain, each with the measurement
behind it and the command or argument that applies it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Finding:
    title: str
    why: str
    do: str
    #: Rough expected speed-up of the loader (1.0 = none; used to order findings).
    gain: float = 1.0
    #: "speed" (loader throughput), "cost" (CPU / bytes / setup time) or "quality" (what you train on).
    kind: str = "speed"


@dataclass
class Report:
    summary: list = field(default_factory=list)
    findings: list = field(default_factory=list)

    def text(self) -> str:
        out = ["forebay explain", "=" * 15, *self.summary, ""]
        if not self.findings:
            out.append("Nothing to change: the loader is not the bottleneck and reads what it needs.")
        for i, f in enumerate(self.findings, 1):
            gain = f" (est. up to {f.gain:.1f}x loader throughput)" if f.kind == "speed" and f.gain > 1.05 else ""
            out += [f"{i}. {f.title}{gain}", f"   why: {f.why}", f"   do:  {f.do}", ""]
        return "\n".join(out)

    def as_dict(self) -> dict:
        return {"summary": self.summary, "findings": [f.__dict__ for f in self.findings]}


def _mb(b):
    return f"{b / 1e6:.1f} MB" if b < 1e9 else f"{b / 1e9:.2f} GB"


def explain(pipe, print_report: bool = True) -> dict:
    st = pipe._state.get("stats")
    if not st or not st["lanes"]:
        raise RuntimeError("iterate the pipeline for a while (a few hundred clips) before explain()")
    if pipe._video is None:
        raise NotImplementedError("explain() covers video pipelines for now")
    r = _explain_video(pipe, st)
    if print_report:
        print(r.text())
    return r.as_dict()


def _explain_video(pipe, st) -> Report:
    vd, plan = pipe._video, pipe.plan
    lanes = st["lanes"]
    c = {}
    for lane in lanes:
        for k, v in lane.counters().items():
            c[k] = c.get(k, 0) + v
    facts = lanes[0].facts()
    wall = max(st["last"] - st["t0"], 1e-9)
    waited = sum(st["waits"])
    n = max(c["items"], 1)
    sessions = vd.sessions * len(lanes)
    rate = st["samples"] / wall
    r = Report()

    # --- What was measured.
    src = facts["source"] + (" on S3" if facts["remote"] else " (local)")
    r.summary += [
        f"source: {src}: {facts['videos']} videos in {facts['objects']} objects, {_mb(facts['media_bytes'])}; "
        f"{facts['units']} units per epoch",
        f"delivered: {st['samples']} clips in {wall:.1f} s = {rate:.1f} clips/s; the training loop waited "
        f"{100 * waited / wall:.0f}% of the time for batches",
    ]
    decode_busy = c["decode_ns"] / 1e9 / (sessions * wall)
    packets_per_frame = c["packets_fed"] / max(c["frames_distinct"], 1)
    gop = c["gop_us"] / 1e6 / n
    clip = c["clip_us"] / 1e6 / n
    r.summary += [
        f"decode: {sessions} NVDEC session(s) {100 * min(decode_busy, 1):.0f}% busy; {packets_per_frame:.1f} frames "
        f"decoded per output frame ({100 * c['lead_in'] / max(c['packets_fed'], 1):.0f}% of decoding is lead-in "
        "from a keyframe to the first wanted frame)",
        f"data: mean GOP {gop:.2f} s, clips span {clip:.2f} s; source frames "
        f"{math.sqrt(c['src_pixels'] / n):.0f}^2 px (mean), output {vd.size[0]}x{vd.size[1]}",
        f"reads: {c['media_reads'] / n:.1f} ranged reads and {_mb(c['media_bytes'] / n)} per clip "
        f"({100 * c['media_bytes'] / n / max(facts['media_bytes'] / facts['videos'], 1):.0f}% of a mean file)",
    ]
    loader_bound = waited / wall > 0.10
    if not loader_bound:
        r.summary.append("verdict: training-bound: the loader keeps up; changes below save CPU, bytes or setup time, "
                         "not step time")
    else:
        r.summary.append("verdict: loader-bound: the training loop is waiting for data")

    f = r.findings
    # --- Indexing on the fly (folder sources).
    if c["index_built"] or facts["source"] == "folder":
        built = c["index_built"]
        ms = c["index_build_ns"] / 1e6 / max(built, 1)
        setup = c["setup_ns"] / 1e9
        why = []
        if built:
            why.append(f"{built} videos were indexed on the fly with ffprobe ({ms:.0f} ms each, "
                       f"{c['index_build_ns'] / 1e9:.0f} s of process time)")
        if c["index_disk_hits"]:
            why.append(f"{c['index_disk_hits']} came from the local index cache (a new machine or job pays again)")
        if setup > 1:
            why.append(f"start-up took {setup:.0f} s indexing every video for segments / buckets")
        if c["index_download_bytes"]:
            why.append(f"{_mb(c['index_download_bytes'])} of whole S3 objects were downloaded only to index them")
        if facts["remote"]:
            why.append(f"{facts['objects']} small objects on S3: one GET per clip per object, no coalescing")
        share = c["index_build_ns"] / 1e9 / 4 / wall  # 4 builder processes
        gain = 1 / max(1 - min(share, 0.9), 0.1) if loader_bound else 1.0
        if c["index_download_bytes"]:
            gain = max(gain, (c["index_download_bytes"] + c["media_bytes"]) / max(c["media_bytes"], 1))
        f.append(Finding(
            "Ingest the folder once into a Lance dataset (indexes built once, travel with the data)",
            "; ".join(why) or "indexes are rebuilt per machine",
            "python -m forebay.tools.ingest_lance OUT.lance <files...> && "
            "forebay-manifest OUT.lance --out OUT.lance/_forebay --blob media --blob media_index "
            "--column duration_s --column width --column height --column label; then "
            "fb.Dataset('OUT.lance') (local or s3://)",
            gain=gain, kind="speed" if gain > 1.05 else "cost"))
    # --- Sessions: latency-bound per clip.
    if loader_bound and decode_busy > 0.8 and vd.sessions < 6:
        f.append(Finding(
            f"Use more NVDEC sessions (sessions={min(6, vd.sessions * 2)})",
            f"the {vd.sessions} session(s) per GPU are {100 * min(decode_busy, 1):.0f}% busy; one session "
            "spends most of each clip waiting on flush and copies, so more sessions overlap on one engine "
            "(2060 SUPER, K400: 1 -> 2 -> 4 sessions = 18 -> 56 -> 65 clips/s)",
            f".video(..., sessions={min(6, vd.sessions * 2)})",
            gain=min(2.0, 1 + 0.6 * (min(6, vd.sessions * 2) - vd.sessions) / vd.sessions)))
    # --- Keyframe alignment.
    lead_first = c["lead_in_first"] / max(c["packets_fed"], 1)
    if vd.align == "random" and lead_first > 0.15:
        starts = max(1.0, 10.0 / max(gop, 1e-3))
        f.append(Finding(
            'Start clips on keyframes (align="keyframe")',
            f"{100 * lead_first:.0f}% of decoded frames are lead-in before each clip's first frame (mean GOP "
            f"{gop:.2f} s); aligned starts decode none of it. Trade-off: starts fall on the GOP grid "
            f"(~{starts:.0f} start points per 10 s of video)",
            '.video(..., align="keyframe")',
            gain=1 / max(1 - lead_first * 0.7, 0.2) if loader_bound else 1.0))
    # --- GOP structure.
    if gop > max(1.0, 1.5 * clip):
        f.append(Finding(
            f"Re-encode with short GOPs (mean GOP is {gop:.1f} s, clips span {clip:.1f} s)",
            "long GOPs cap random access: random starts decode up to a whole GOP of lead-in, keyframe-aligned "
            f"starts get few start points; a {max(0.5, round(clip / 2, 1))} s GOP costs ~5-15% more bytes",
            f"ffmpeg -i in.mp4 -c:v libx264 -g <{max(0.5, round(clip / 2, 1))} s x fps> -bf 0 -c:a copy out.mp4 "
            "(then ingest)", gain=1.2 if loader_bound else 1.0, kind="speed" if loader_bound else "quality"))
    # --- Source resolution.
    out_px = vd.size[0] * vd.size[1]
    src_px = c["src_pixels"] / n
    if src_px > 4 * out_px:
        side = 2 * min(vd.size)
        f.append(Finding(
            f"Store a downscaled copy (sources are {src_px / out_px:.0f}x the output pixels)",
            "NVDEC decodes every frame at full size before the resize; decode time and bytes scale with "
            "source pixels",
            f"ffmpeg -i in.mp4 -vf scale=-2:{side} -c:v libx264 -g <fps> out.mp4 (then ingest)",
            gain=min(4.0, src_px / (4 * out_px)) if loader_bound else 1.0))
    # --- Data issues.
    if c["unsupported"]:
        f.append(Finding(
            f"{c['unsupported']} clips skipped: video codec not decodable on the NVDEC path",
            "only H.264 and HEVC are decoded today (MPEG-4 Part 2, VP9 and AV1 files are skipped and the "
            "batch is filled from the next items)",
            "transcode them: ffmpeg -i in -c:v libx264 out.mp4", kind="quality"))
    if c["short"]:
        f.append(Finding(
            f"{c['short']} clips were shorter than requested (last frame repeated)",
            f"{100 * c['short'] / n:.1f}% of clips cover less than {clip:.1f} s",
            '.video(..., short="skip") to drop them, fewer frames / a lower fps, or Segments units',
            kind="quality"))
    if c["skipped"] or c["decode_failed"]:
        f.append(Finding(
            f"{c['skipped']} items skipped (unreadable) and {c['decode_failed']} replaced (decode failed)",
            "skipped items shift later batches (resume stays exact through state_dict); replaced slots "
            "repeat another clip of the same batch",
            "FOREBAY_DEBUG=1 prints each failure", kind="quality"))
    f.sort(key=lambda x: (x.kind != "speed", -x.gain))
    return r
