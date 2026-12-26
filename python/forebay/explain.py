"""`Pipeline.explain()`: what a running pipeline spends its time and bytes on, and what to change.

Everything here is computed from the engines' own counters (no extra probing): where the wall time
went (consumer waiting vs. the loader's stages), how much decode work each output frame cost, what
indexing on the fly cost, and properties of the data (GOP length, source resolution, codecs) that
cap what any loader can do. Recommendations are ordered by estimated gain, each with the measurement
behind it and the command or argument that applies it.
"""

from __future__ import annotations

import os

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, TypedDict

from forebay._typing import JSON
from forebay.options import (
    Align,
    Blocks,
    On,
    DType,
    FindingKind,
    Runs,
    VideoCrop,
    VideoDecode,
)

if TYPE_CHECKING:
    from forebay import Pipeline, _Stats

PICTURE_PX = 0.19e6
"""Fixed per-picture NVDEC cost, in equivalent pixels: decode time per frame ~ `PICTURE_PX` +
pixels. Fitted on an RTX 2060 SUPER (K400 at 684^2 vs 407^2 mean pixels: 1.84x per frame); a
per-machine calibration replaces it."""
CPU_NS_PER_PX = 6.7
"""libavcodec H.264 decode cost on one CPU thread, ns per pixel per decoded frame (Ryzen 5 3600;
K400 320p: 26.5 clips/s per thread at 34 fed frames of 166k px; colour conversion stays on the
GPU)."""


def _constants() -> tuple[float, float, str]:
    """(picture_px, cpu_ns_per_px, note): this machine's calibration, else the defaults."""
    from forebay import _calibrate as calibrate

    c = calibrate.load()
    if c is None:
        return (
            PICTURE_PX,
            CPU_NS_PER_PX,
            (
                "estimates use defaults fitted on an RTX 2060 SUPER + Ryzen 5 3600; "
                "forebay calibrate measures this machine (~1 min)"
            ),
        )
    pp = c.get("picture_px") or PICTURE_PX
    return (
        pp,
        c.get("cpu_decode_ns_per_px") or CPU_NS_PER_PX,
        f"estimates use this machine's calibration ({c['time']})",
    )


@dataclass
class Finding:
    """`Pipeline.explain()` recommendation: what to change, the measurement behind it, and how.

    Args:
        title: One-line name of the finding.
        why: The measurement behind it.
        do: The command or argument that applies the change.
        gain: Rough expected speed-up of the loader (1.0 = none); used to order findings, and capped
            at the measured `Pipeline.ceiling()` when there is one.
        kind: The category: speed, cost or quality.
    """

    title: str
    why: str
    do: str
    gain: float = 1.0
    kind: FindingKind = FindingKind.SPEED


@dataclass(frozen=True)
class HwJpeg:
    """Batched nvJPEG decode in an image pipeline.

    Args:
        decoded: JPEGs that went to the batched workers (the rest went to the decode threads).
        jpegs: JPEGs in the pipeline's input.
        engine: Whether the batched decode ran on the GPU's hardware JPEG engine (else nvJPEG's
            GPU-hybrid batched decode).
    """

    decoded: int
    jpegs: int
    engine: bool


@dataclass
class Report:
    """What `Pipeline.explain()` found out about a running pipeline.

    `print(report)` shows it; `as_dict()` is its JSON form.

    Args:
        summary: Lines of text: where the time and bytes went.
        findings: What to change, in order of estimated gain.
        loader_bound: Whether the training loop waits on the loader (`None` if undetermined).
        hw_jpeg: Batched nvJPEG decode facts, for image pipelines that use it.
    """

    summary: list[str] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    loader_bound: bool | None = None
    hw_jpeg: HwJpeg | None = None

    def __str__(self) -> str:
        """Return the report as text: the summary, then the numbered findings with why and do."""
        out = ["forebay explain", "=" * 15, *self.summary, ""]
        if not self.findings:
            if self.loader_bound:
                out.append(
                    "No recommendation: the loader binds, but none of explain()'s checks found "
                    "the cause (see the summary; pipe.ceiling(step) shows whether it matters for "
                    "training)."
                )
            elif self.loader_bound is None:
                out.append("No recommendation: this run does not show what limits training.")
            else:
                out.append(
                    "Nothing to change: the loader is not the bottleneck and reads what it needs."
                )
        for i, f in enumerate(self.findings, 1):
            gain = (
                f" (est. up to {f.gain:.1f}x loader throughput)"
                if f.kind is FindingKind.SPEED and f.gain > 1.05
                else ""
            )
            out += [f"{i}. {f.title}{gain}", f"   why: {f.why}", f"   do:  {f.do}", ""]
        return "\n".join(out)

    def as_dict(self) -> JSON:
        """Return the report as JSON-ready data, with enums as their wire names."""
        return {
            "summary": list(self.summary),
            "loader_bound": self.loader_bound,
            "hw_jpeg": None if self.hw_jpeg is None else self.hw_jpeg.__dict__ | {},
            "findings": [f.__dict__ | {"kind": f.kind.value} for f in self.findings],
        }


def _mb(b: float) -> str:
    return f"{b / 1e6:.1f} MB" if b < 1e9 else f"{b / 1e9:.2f} GB"


def _apply_ceiling(pipe: Pipeline, st: _Stats, r: Report) -> None:
    """Report how far the loader is from the measured IO-free limit (Pipeline.ceiling()).

    Each finding's gain is capped there (past it the training step binds: a faster loader gains
    nothing)."""
    c = pipe._state.get("ceiling")
    if not c:
        r.summary.append(
            "ceiling: not measured; pipe.ceiling(train_step) measures the IO-free limit "
            "(one cached batch repeated), so speedups can be capped where they stop paying"
        )
        return
    wall = max(st["last"] - st["t0"], 1e-9)
    rate = st["samples"] / wall
    cap = c["samples_per_s"] / max(rate, 1e-9)
    what = (
        "your training step" if c["with_step"] else "delivery of cached batches (no training step)"
    )
    r.summary.append(
        f"ceiling: {c['samples_per_s']:.0f} samples/s IO-free ({what}, {c['step_ms']:.1f} ms per "
        f"batch of {c['batch']}); the loader delivers {rate:.0f}/s = {100 / cap:.0f}% of it"
        + (
            ": the loader is not what limits training"
            if cap < NEAR_CEILING
            else f"; at most {cap:.1f}x more from any loader change"
        )
    )
    for f in r.findings:
        if f.kind is FindingKind.SPEED and f.gain > cap:
            f.gain = max(cap, 1.0)
            f.why += f" (gain capped at the measured ceiling: {c['samples_per_s']:.0f} samples/s)"
    r.findings.sort(key=lambda f: -f.gain)


def _steady(st: _Stats) -> _Stats:
    """Return the stats from the first batch on.

    Start-up (planning a window plan's epoch, opening engines) otherwise dilutes every rate and busy
    fraction (the zoo metric profile read 2.3k/s, 19% busy for a loader running at 12.5k/s after a
    5 s plan)."""
    if st["steps"] < 2 or "first" not in st:
        return st
    s = st.copy()
    s["startup"] = st["first"] - st["t0"]
    s["t0"], s["samples"], s["steps"] = (
        st["first"],
        st["samples"] - st["first_samples"],
        st["steps"] - 1,
    )
    s["wait_s"] = st["wait_s"] - st.get("first_wait", 0.0)
    return s


#: Above this share of the loop's time spent waiting for batches, the loader limits training.
LOADER_BOUND_SHARE = 0.10
#: Fewer batches than this after the first give no verdict.
FEWEST_STEPS = 10
#: A loader within this factor of the measured ceiling does not limit training.
NEAR_CEILING = 1.1


@dataclass(frozen=True)
class _Verdict:
    """Whether the loop waited on the loader: the one verdict every part of a report uses.

    Args:
        wall: Seconds of the run (steady state: from the first batch on).
        waited: Seconds the loop waited for batches over the same span (all of them, not a recent
            window).
        share: `waited / wall`.
        loader_bound: Whether the loader limits training (`None`: the run does not tell).
        reason: The verdict in words.
    """

    wall: float
    waited: float
    share: float
    loader_bound: bool | None
    reason: str

    @staticmethod
    def of(st: _Stats, ceiling: Mapping[str, Any] | None = None) -> _Verdict:
        """The verdict of a run's statistics.

        A wait during which the GPU never finished the earlier training steps does not show that
        the loader is slow: the loop may only be ahead of the GPU. A ceiling measured with the
        training step settles it.

        Args:
            st: The statistics.
            ceiling: `Pipeline.ceiling()`'s result, when there is one."""
        wall = max(st["last"] - st["t0"], 1e-9)
        waited = st["wait_s"]
        share = waited / wall
        busy = st.get("busy_s", 0.0) / max(st.get("checked_s", 0.0), 1e-9)

        def verdict(loader_bound: bool | None, reason: str) -> _Verdict:
            return _Verdict(wall, waited, share, loader_bound, reason)

        if st["steps"] < FEWEST_STEPS:
            return verdict(None, f"undetermined: only {st['steps']} batches after the first")
        limit = ceiling["samples_per_s"] if ceiling and ceiling["with_step"] else None
        if limit is not None and st["samples"] / wall > limit / NEAR_CEILING:
            return verdict(
                False, "training-bound: the loader keeps up with the measured ceiling of the step"
            )
        if share <= LOADER_BOUND_SHARE:
            return verdict(False, "training-bound: the loader keeps up")
        if share * (1 - busy) > LOADER_BOUND_SHARE or limit is not None:
            return verdict(True, "loader-bound: the training loop is waiting for data")
        return verdict(
            None,
            f"undetermined: the GPU was still busy with earlier training steps for "
            f"{100 * busy:.0f}% of the waiting, so the GPU may be the limit and not the loader; "
            "pipe.ceiling(train_step) measures which",
        )

    def line(self) -> str:
        """The report's verdict line."""
        return "verdict: " + self.reason


def explain(pipe: Pipeline) -> Report:
    """`Pipeline.explain()`: what a running pipeline spends time and bytes on, and what to change.

    Everything is computed from the engines' own counters (no extra probing): where the wall time
    went (consumer waiting vs the loader's stages), how much decode work each output frame cost,
    what indexing on the fly cost, and properties of the data (GOP length, source resolution,
    codecs) that cap what any loader can do. Recommendations are ordered by estimated gain, each
    with the measurement behind it and the command or argument that applies it. Start-up (planning,
    opening engines) is excluded from the rates.

    Args:
        pipe: A pipeline that has been iterated for a while (a few hundred clips).

    Returns:
        The `Report`.

    Raises:
        RuntimeError: The pipeline has not been iterated.
        NotImplementedError: The pipeline has no engine `explain()` covers.
    """
    st = pipe._state.get("stats")
    if not st or not st["lanes"]:
        raise RuntimeError(
            "iterate the pipeline (a few hundred batches of training) before explain()"
        )
    st = _steady(st)
    verdict = _Verdict.of(st, pipe._state.get("ceiling"))
    from forebay._routing import Engine

    # (a join is explained by its first engine's report)
    engine = pipe._route().branches[0].engine
    explainers = {
        Engine.VIDEO: _explain_video,
        Engine.IMAGE: _explain_image,
        Engine.AUDIO: _explain_audio,
        Engine.BOXES: _explain_patches if pipe._patches is not None else _explain_python,
        Engine.TENSOR: _explain_tensor,
        Engine.TOKENS: _explain_tokens,
        Engine.ROWS: _explain_python,
        Engine.DECODE: _explain_python,
    }
    if engine is Engine.DECODE and not pipe._decoders:
        raise NotImplementedError("explain() does not cover raw_bytes alone")
    r = explainers[engine](pipe, st, verdict)
    r.loader_bound = verdict.loader_bound
    _map_note(pipe, st, verdict, r)
    _cpu_note(pipe, r)
    _apply_ceiling(pipe, st, r)
    _tuning_note(pipe, verdict, r)
    _cache_note(pipe, verdict, r)
    _retry_note(st, r)
    if "startup" in st:
        r.summary.append(
            f"first batch after {st['startup']:.1f} s (planning, engine start-up; excluded above)"
        )
    return r


def _cpu_paths(pipe: Pipeline) -> list[str]:
    """The GPU paths a CPU pipeline's engines would take on a CUDA device (for `_cpu_note`)."""
    paths = []
    if pipe._image is not None:
        paths.append(
            "images resized by the GPU kernel (resize_on=forebay.On.GPU), optionally nvJPEG "
            "/ the hardware JPEG engine (jpeg=forebay.On.HARDWARE), nvCOMP for FBZC and a GPU "
            "decoded pool (forebay.tuning.Image(gpu_pool_mb=))"
        )
    if pipe._video is not None:
        paths.append(
            "video decoded by NVDEC (decode=forebay.VideoDecode.NVDEC / HYBRID) with colour "
            "conversion and resize on the GPU, and a GPU decoded pool "
            "(forebay.tuning.Video(gpu_pool_mb=))"
        )
    if pipe._audio is not None:
        paths.append("audio batches uploaded to the GPU (decoding stays on the CPU)")
    if pipe._tensors:
        paths.append("tensor chunks streamed straight into device memory")
    if pipe._patches is not None:
        paths.append(
            "volume chunks decompressed by nvCOMP and patches gathered by a GPU kernel "
            "(decompress=forebay.On.GPU)"
        )
    return paths


def _retry_note(st: _Stats, r: Report) -> None:
    """How often reads of the store were sent again, and how long they waited for it."""
    import re

    total = {"retries": 0.0, "throttles": 0.0, "waited": 0.0}
    for lane in st["lanes"]:
        line = lane.io_stats()
        for k in total:
            m = re.search(rf"{k} ([\d.]+)", line)
            total[k] += float(m.group(1)) if m else 0.0
    if not total["retries"]:
        return
    r.summary.append(
        f"store: {total['retries']:.0f} reads failed and were sent again "
        f"({total['throttles']:.0f} because the store was overloaded), after waits of "
        f"{total['waited'] / 1e3:.1f} s in all (reads wait at the same time); "
        "forebay.tuning.Retry sets the waits"
    )


def _cpu_note(pipe: Pipeline, r: Report) -> None:
    """A pipeline on the CPU (no to_*() call, `to_numpy()`, `to_torch("cpu")`).

    Say so, and what a GPU would add."""
    if pipe._device is not None or pipe._devices:
        return
    from forebay.host import cores

    st = pipe._tuning.stages.threads if pipe._tuning is not None else None
    stages = (
        f"; built-in stages on {cores() if st is None else st} stage threads "
        "(forebay.tuning.Stages(threads=))"
        if pipe._maps
        else ""
    )
    threads = f"{pipe._worker_threads()} per engine: forebay.tuning.Loader(threads=)"
    if pipe._video is not None:
        share = pipe._lane_threads(1 + len(pipe._more_videos))
        n = replace(pipe, _threads=share)._video_decode(pipe._video)[2]
        threads = (
            f"video: {n} decoders"
            if pipe._image is None
            and pipe._audio is None
            and not pipe._tensors
            and pipe._patches is None
            else f"{threads}; video: {n} decoders"
        )
    r.summary.append(
        "device: the CPU (host batches; no CUDA): decode, resize and layout run on the engines' "
        f"CPU threads ({threads}){stages}"
    )
    paths = _cpu_paths(pipe)
    r.findings.append(
        Finding(
            "This pipeline runs on the CPU",
            "no CUDA device was asked for, so every engine ran its CPU path"
            + (": on a GPU, " + "; ".join(paths) if paths else "")
            + "; forebay's built-in stages (.transform, .mixup, .mosaic, ...) run as GPU "
            "kernels there",
            'deliver to a GPU when there is one: .to_torch("cuda") (or .to_jax(), .to_numpy(0) to '
            "inspect)",
            kind=FindingKind.COST,
        )
    )


def _map_note(pipe: Pipeline, st: _Stats, verdict: _Verdict, r: Report) -> None:
    """Report the map stages' host time.

    Inline (no prefetch) they run on the consumer's thread, between the engines' batches, inside its
    wait (RAFT primed: Augment was 3.7 of the 7.4 ms the loop waited per batch). Prefetched, they
    run on a helper thread ahead of the loop, outside its wait: their time is reported, and there is
    no finding to make."""
    native = [
        f"{name} {ns / 1e6 / batches:.2f} ms"
        for lane in (*st.get("lanes", ()), st.get("join"))
        for name, ns, batches in getattr(lane, "stage_times", list)()
        if batches
    ]
    if native:
        r.summary.append(
            f"stages on the engine's thread, ahead of the loop: {', '.join(native)} per batch"
        )
    m = st.get("map_ns") or {}
    if not m:
        return
    # Timings count from the third batch on.
    per = {k: ns / 1e6 / max(calls, 1) for k, (ns, calls) in m.items()}
    total = sum(per.values())
    wait = 1e3 * st["wait_s"] / max(st["steps"], 1)
    ahead = pipe._prefetch_depth()
    where = (
        f"on a helper thread, {ahead} batches ahead" if ahead > 0 else "on the consumer's thread"
    )
    r.summary.append(
        f"map stages {where}: "
        + ", ".join(f"{k} {ms:.2f} ms" for k, ms in sorted(per.items(), key=lambda kv: -kv[1]))
        + " per batch"
        + (f" (of a {wait:.1f} ms wait per batch)" if ahead <= 0 else "")
    )
    if ahead <= 0 and wait > 0 and total > 0.3 * wait and verdict.loader_bound:
        r.findings.append(
            Finding(
                f"Map stages take {100 * total / wait:.0f}% of the loop's wait",
                "the .map and .transform stages and forebay.Text sources run on the training "
                "loop's thread after the engines deliver, so their host time (draws, launches, "
                "uploads) adds to every step even when the GPU is idle",
                "run them on helper threads, 2 batches ahead, with identical batches: "
                "forebay.Tuning(loader=forebay.tuning.Loader(prefetch=2)) (a .map function must "
                "be safe to call from another thread); else move per-sample Python work out of "
                "the stages (or into forebay ops), use fewer, larger stages, and tokenizer "
                "processes for forebay.Text sources "
                "(forebay.Tuning(text={forebay.keys.tokens_of(name): "
                "forebay.tuning.Text(workers=N)}))",
                gain=wait / max(wait - total, 1e-3),
                kind=FindingKind.SPEED,
            )
        )


def _cache_note(pipe: Pipeline, verdict: _Verdict, r: Report) -> None:
    """Report a remote dataset's cache, or the cache to add.

    With a cache: the share of each later epoch it serves. Without one, when the loop waited for
    data: the cache to add (the user turns it on; it never changes the batches)."""
    from forebay.host import available_ram_bytes
    from forebay.options import CacheStore
    from forebay.resources import cache_note, epoch_bytes, is_remote, suggest_cache

    if not is_remote(pipe):
        return
    io = pipe._tuning.io if pipe._tuning is not None else None
    per_epoch = epoch_bytes(pipe)
    if io is not None and io.cache_mb:
        share = 1.0 if not per_epoch else min(1.0, io.cache_mb * (1 << 20) / per_epoch)
        r.summary.append(
            f"cache: {io.cache_mb:,.0f} MiB ({io.cache_store or CacheStore.DISK!r}), about "
            f"{100 * share:.0f}% of each later epoch served locally"
        )
        return
    waited = verdict.share
    if not verdict.loader_bound:
        return
    c = suggest_cache(pipe, per_epoch, available_ram_bytes())
    if c is None:
        return
    r.findings.append(
        Finding(
            "Cache the remote dataset locally",
            f"the loop waited for data {100 * waited:.0f}% of the time, and every epoch fetches "
            f"{'the dataset' if per_epoch is None else _mb(per_epoch)} from the remote store again",
            cache_note(c),
            gain=1 / max(1 - waited * c.share, 0.05),
            kind=FindingKind.SPEED,
        )
    )


def _tuning_note(pipe: Pipeline, verdict: _Verdict, r: Report) -> None:
    """The IO tuning in effect, and a pointer to measuring this machine's when loader-bound."""
    from forebay.tuning import Tuning

    t = pipe._tuning or Tuning()
    r.summary.append(f"tuning: {t}" + ("" if t.set() else " (engine defaults)"))
    if verdict.loader_bound and not t.set():
        r.findings.append(
            Finding(
                "Measure this machine's IO knobs (forebay.tune)",
                "the loop waits for data and the IO knobs are at their defaults; their best "
                "values depend on the machine (cores, L3, DRAM / PCIe bandwidth, store latency): "
                "on the dev box the tensor engine went from 84% to 98% of PCIe by staging less",
                "rep = forebay.tune(pipe); rep.tuning.save(PATH); then .to_torch(..., "
                "tuning=forebay.Tuning.load(PATH))",
                gain=1.0,
                kind=FindingKind.SPEED,
            )
        )


def _explain_video(pipe: Pipeline, st: _Stats, verdict: _Verdict) -> Report:
    from forebay import _FactsLane

    vd, plan = pipe._video, pipe.plan
    assert vd is not None
    vd = pipe._resolved_video(vd)
    assert vd.size is not None
    lanes = [lane for lane in st["lanes"] if isinstance(lane, _FactsLane)]
    c: dict[str, int] = {}
    for lane in lanes:
        for k, v in lane.counters().items():
            c[k] = c.get(k, 0) + v
    facts = lanes[0].facts()
    wall, waited, loader_bound = verdict.wall, verdict.waited, verdict.loader_bound is True
    n = max(c["items"], 1)
    decode, vd_sessions, _ = pipe._video_decode(vd)
    sessions = max(vd_sessions, 1) * len(lanes)
    rate = st["samples"] / wall
    r = Report()

    # --- What was measured.
    src = facts["source"] + (" on S3" if facts["remote"] else " (local)")
    r.summary += [
        f"source: {src}: {facts['videos']} videos in {facts['objects']} objects, "
        f"{_mb(facts['media_bytes'])}; {facts['units']} units per epoch",
        f"delivered: {st['samples']} clips in {wall:.1f} s = {rate:.1f} clips/s; the training loop "
        f"waited {100 * waited / wall:.0f}% of the time for batches",
    ]
    decode_busy = c["decode_ns"] / 1e9 / (sessions * wall)
    packets_per_frame = c["packets_fed"] / max(c["frames_distinct"], 1)
    fed = max(c["packets_fed"], 1)
    gop = c["gop_us"] / 1e6 / n
    clip = c["clip_us"] / 1e6 / n
    r.summary += [
        f"decode: {sessions} NVDEC session(s) {100 * min(decode_busy, 1):.0f}% busy; "
        f"{packets_per_frame:.1f} frames decoded per output frame ({100 * c['lead_in'] / fed:.0f}% "
        "of decoding is lead-in from a keyframe to the first wanted frame; "
        f"{c.get('packets_dropped', 0) / n:.0f} unneeded non-reference frames per clip skipped)",
        f"data: mean GOP {gop:.2f} s, clips span {clip:.2f} s; source frames "
        f"{math.sqrt(c['src_pixels'] / n):.0f}^2 px (mean), output {vd.size[0]}x{vd.size[1]}",
        f"reads: {c['media_reads'] / n:.1f} ranged reads and {_mb(c['media_bytes'] / n)} per clip "
        f"({100 * c['media_bytes'] / n / max(facts['media_bytes'] / facts['videos'], 1):.0f}% of a "
        "mean file)",
    ]
    r.summary.append(verdict.line())

    f = r.findings
    picture_px, cpu_ns, note = _constants()
    r.summary.append(note)
    out_px = vd.size[0] * vd.size[1]
    src_px = c["src_pixels"] / n
    long_gop = gop > max(1.0, 1.5 * clip)
    # 320 for 224 outputs: room for crop and scale jitter.
    side = max(256, 32 * round(1.43 * min(vd.size) / 32))
    # Mean short side, assuming ~4:3.
    short_src = math.sqrt(src_px * 3 / 4)
    new_px = src_px * (side / short_src) ** 2 if short_src > 0 else src_px
    oversized = short_src > 1.25 * side
    gop_s = max(0.5, round(clip / 2, 1))
    lead_first = c["lead_in_first"] / fed
    engine_bound = (
        decode_busy > 0.8
        and (c.get("nvdec_call_ns", 0) + c.get("frame_output_ns", 0)) > 0.6 * c["decode_ns"]
    )
    flags = (f" --gop {gop_s}" if long_gop else "") + (f" --short-side {side}" if oversized else "")
    uri = plan.dataset._root.rstrip("/")
    ingest = f"forebay ingest video {uri}-ds {uri}{flags}"
    # --- CPU decoders next to NVDEC: ~6.7 ns per source pixel per fed frame (Ryzen, K400 320p).
    import os

    from forebay.host import cores as _cores

    cores = _cores()
    if engine_bound and loader_bound and decode is VideoDecode.NVDEC:
        per_clip_s = (c["packets_fed"] / n) * src_px * cpu_ns * 1e-9
        threads = max(1, cores // 2)
        cpu_rate = threads / max(per_clip_s, 1e-6)
        gain = 1 + cpu_rate / max(rate, 1e-6)
        f.append(
            Finding(
                f"Decode on idle CPU cores too (decode=forebay.VideoDecode.HYBRID, {threads} "
                "threads)",
                "NVDEC is the binding resource while the CPU is mostly idle; libavcodec workers "
                f"add an estimated {cpu_rate:.0f} clips/s ({per_clip_s * 1e3:.0f} ms of one core "
                "per clip) and batches stay byte-identical (conversion and resize still run on "
                "the GPU). Costs those cores",
                "forebay.Video(decode=forebay.VideoDecode.HYBRID) with "
                f"forebay.Tuning(video=forebay.tuning.Video(cpu_decoders={threads}))",
                gain=gain,
            )
        )
    # --- Indexing on the fly (folder sources).
    if c["index_built"] or facts["source"] == "folder":
        built = c["index_built"]
        ms = c["index_build_ns"] / 1e6 / max(built, 1)
        setup = c["setup_ns"] / 1e9
        why = []
        if built:
            why.append(
                f"{built} videos were indexed on the fly ({ms:.0f} ms each, "
                f"{c['index_build_ns'] / 1e9:.0f} s of process time)"
            )
        if c["index_disk_hits"]:
            why.append(
                f"{c['index_disk_hits']} came from the local index cache (a new machine or job "
                "pays again)"
            )
        if setup > 1:
            why.append(f"start-up took {setup:.0f} s indexing every video for segments / buckets")
        if c["index_download_bytes"]:
            why.append(
                f"{_mb(c['index_download_bytes'])} of whole S3 objects were downloaded only to "
                "index them"
            )
        if facts["remote"]:
            why.append(
                f"{facts['objects']} small objects on S3: one GET per clip per object, no "
                "coalescing"
            )
        # Indexing overlaps start-up and the run, so measure it against both.
        elapsed = wall + setup
        busy_cores = c["index_build_ns"] / 1e9 / elapsed
        if busy_cores > 0.05:
            why.append(
                f"indexing kept ~{busy_cores:.1f} CPU cores busy"
                + (
                    " (off the critical path: NVDEC is the binding resource)"
                    if engine_bound
                    else ""
                )
            )
        share = min(c["index_build_ns"] / 1e9 / max(4, cores // 2) / elapsed, 0.5)
        gain = 1 / (1 - share) if loader_bound and not engine_bound else 1.0
        if c["index_download_bytes"]:
            gain = max(
                gain, (c["index_download_bytes"] + c["media_bytes"]) / max(c["media_bytes"], 1)
            )
        f.append(
            Finding(
                "Ingest the folder once into a packed dataset (indexes built once, travel with "
                "the data)",
                "; ".join(why) or "indexes are rebuilt per machine",
                f"{ingest}  (builds the manifest too), then forebay.Dataset('{uri}-ds'); upload "
                "the directory for S3",
                gain=gain,
                kind=FindingKind.SPEED if gain > 1.05 else FindingKind.COST,
            )
        )
    # --- Sessions vs. the NVDEC engine: more sessions only overlap the host work.
    engine_share = (c.get("nvdec_call_ns", 0) + c.get("frame_output_ns", 0)) / max(
        c["decode_ns"], 1
    )
    if loader_bound and decode_busy > 0.8 and engine_share < 0.6 and 0 < vd_sessions < 8:
        more = min(8, vd_sessions * 2)
        f.append(
            Finding(
                f"Use more NVDEC sessions (sessions={more})",
                f"the {vd_sessions} session(s) per GPU are {100 * min(decode_busy, 1):.0f}% busy "
                f"but only {100 * engine_share:.0f}% of that is waiting on the decoder engine; "
                "more sessions overlap the rest",
                f"forebay.Tuning(video=forebay.tuning.Video(sessions={more}))",
                gain=min(2.0, 1 / max(engine_share, 0.5)),
            )
        )
    elif loader_bound and decode_busy > 0.8:
        r.summary.append(
            f"decoder engine: {100 * engine_share:.0f}% of session time waits on NVDEC (it is the "
            "binding resource: decode fewer or smaller frames)"
        )
    # --- Keyframe alignment.
    if vd.align is Align.RANDOM and lead_first > 0.15:
        starts = max(1.0, 10.0 / max(gop, 1e-3))
        f.append(
            Finding(
                "Start clips on keyframes (at=forebay.Keyframe())",
                f"{100 * lead_first:.0f}% of decoded frames are lead-in before each clip's first "
                f"frame (mean GOP {gop:.2f} s); aligned starts decode none of it. Trade-off: "
                f"starts fall on the GOP grid (~{starts:.0f} start points per 10 s of video)",
                "Plan(units=forebay.Clips(..., at=forebay.Keyframe()))",
                gain=1 / max(1 - lead_first, 0.2) if loader_bound else 1.0,
            )
        )
    # --- GOP structure.
    if long_gop:
        f.append(
            Finding(
                f"Re-encode with short GOPs (mean GOP is {gop:.1f} s, clips span {clip:.1f} s)",
                "long GOPs cap random access: random starts decode up to a whole GOP of lead-in, "
                f"keyframe-aligned starts get few start points; a {gop_s} s GOP costs ~30% more "
                "bytes (K400 at 320p, CRF 20: +33%)",
                f"re-encode while ingesting: {ingest}"
                if facts["source"] == "folder"
                else "prime a re-encoded copy, the GOP measured for this pipeline: "
                f"forebay.prime(forebay.Dataset('{uri}'), NEW, order=pipe, "
                "transcode={'media': forebay.writer.Video(gop=forebay.options.Gop.AUTO, "
                "pipeline=pipe)}) (forebay.gop.choose_gop(pipe): the table only)",
                gain=1 / max(1 - lead_first * (1 - gop_s / gop), 0.2)
                if loader_bound and vd.align is Align.RANDOM
                else 1.0,
                kind=FindingKind.SPEED
                if loader_bound and vd.align is Align.RANDOM
                else FindingKind.QUALITY,
            )
        )
    # --- Source resolution. Not with crops: shrinking frames shrinks crops below the output size.
    if oversized and vd.crop is None:
        f.append(
            Finding(
                f"Store a downscaled copy (sources are {src_px / out_px:.0f}x the output pixels)",
                f"NVDEC decodes every frame at full size (mean short side ~{short_src:.0f} px) "
                "before the resize; decode time per frame ~ a fixed cost + pixels, so short side "
                f"{side} decodes {(picture_px + src_px) / (picture_px + new_px):.1f}x faster (and "
                "reads fewer bytes)",
                f"downscale while ingesting: {ingest}"
                if facts["source"] == "folder"
                else "re-ingest downscaled: forebay ingest video NEW <sources> "
                f"--short-side {side}",
                gain=(picture_px + src_px) / (picture_px + new_px) if loader_bound else 1.0,
            )
        )
    # --- Small crops: frames decode whole (300VW faces: 2.7k frames/s, pre-cropped 18-19k).
    boxes = None
    if vd.crop is VideoCrop.UNITS:
        boxes = list(getattr(pipe._units, "box", None) or [])
    elif vd.crop is not None:
        boxes = list(vd.crop)
    if boxes:
        areas = [max(b[2] - b[0], 1) * max(b[3] - b[1], 1) for b in boxes]
        crop_frac = sum(areas) / len(areas) / max(src_px, 1)
        if crop_frac < 0.25:
            gain = min(1 / max(crop_frac, 0.02), 7.0) if loader_bound else 1.0
            f.append(
                Finding(
                    f"Pre-crop the videos to the crop regions (crops are {100 * crop_frac:.0f}% of "
                    "a frame)",
                    "video can't be region-decoded: every frame is decoded whole and the crop is "
                    "cut after. Re-encoding each video (or unit) cropped to its box (plus the "
                    "jitter margin) decodes only those pixels (300VW faces: 2.7k -> 18k "
                    "frames/s); alternatively store the frames as JPEG rows read as forebay.Image "
                    "under Clips(group=) with a CropBox, which decodes only the region (12.75k "
                    "frames/s)",
                    "ffmpeg -i in.mp4 -vf crop=W:H:X:Y (even integer X, Y, W, H) -c:v libx264 "
                    "-crf 18 out.mp4 per box with margin, then shift the boxes by (X, Y)",
                    gain=gain,
                )
            )
    # --- Units sharing clips: without the decoded pool each unit decodes the clip again.
    from forebay import _UnitTable

    units = pipe._units
    vids, unit_starts, unit_ends = (
        (units.video, units.start, units.end)
        if isinstance(units, _UnitTable)
        else (None, None, None)
    )
    pool_on = bool(pipe._tuning is not None and pipe._tuning.video.gpu_pool_mb)
    if vids and unit_starts and unit_ends and not pool_on:
        total = len(vids)
        distinct = len(set(zip(vids, unit_starts, unit_ends)))
        if distinct < 0.9 * total:
            f.append(
                Finding(
                    f"Turn on the decoded pool ({total / distinct:.1f} units per distinct clip)",
                    "units repeat the same clip (same video and frames; e.g. several crops of one "
                    "clip) and each decodes it again; the pool keeps a clip's decoded frames on "
                    "the GPU and serves the other units with their own crop / flip, skipping "
                    "their reads and decode",
                    ".tuned(forebay.Tuning(video=forebay.tuning.Video(gpu_pool_mb=256))) (or "
                    "to_torch(..., tuning=...)); size it for a batch's distinct clips at source "
                    "resolution",
                    gain=total / distinct if loader_bound else 1.0,
                )
            )
    # --- Data issues.
    if c["short"]:
        f.append(
            Finding(
                f"{c['short']} clips were shorter than requested (last frame repeated)",
                f"{100 * c['short'] / n:.1f}% of clips cover less than {clip:.1f} s",
                "Clips(short=forebay.Short.SKIP) to drop them, fewer frames / a lower fps, or "
                "Clips(tile=forebay.Tile(...))",
                kind=FindingKind.QUALITY,
            )
        )
    if c["failed"]:
        f.append(
            Finding(
                f"{c['failed']} clips failed to read or decode",
                "each was replaced by another clip of its batch, or set to zero "
                "(to_torch(on_failure=))",
                "pipe.failed_samples() lists them, each with its file and the reason",
                kind=FindingKind.QUALITY,
            )
        )
    f.sort(key=lambda x: (x.kind is not FindingKind.SPEED, -x.gain))
    return r


def _explain_image(pipe: Pipeline, st: _Stats, verdict: _Verdict) -> Report:
    im = pipe._image
    assert im is not None
    c: dict[str, int] = {}
    from forebay import _CountingLane

    image_lanes = [lane for lane in st["lanes"] if isinstance(lane, _CountingLane)]
    for lane in image_lanes:
        for k, v in lane.counters().items():
            c[k] = c.get(k, 0) + v
    wall, waited, loader_bound = verdict.wall, verdict.waited, verdict.loader_bound is True
    n = max(c.get("images", 0), 1)
    threads = pipe._lane_threads(len(image_lanes)) * max(len(image_lanes), 1)
    busy = c.get("decode_ns", 0) / 1e9 / (threads * wall)
    r = Report()
    if c.get("staging_full", 0):
        r.findings.append(
            Finding(
                f"{c['staging_full']} items ({100 * c['staging_full'] / n:.2f}%) spilled past the "
                "batch's pinned staging",
                "decoded crops larger than the staging sizing assumed (large boxes, "
                "high-resolution PNG / FBZC frames) went to a heap buffer uploaded with a "
                "pageable copy (batches are unchanged); the engine's regions grow to the "
                "high-water need, so spills stop after the first batches",
                "raise forebay.tuning.Image(staging_mb=...) to skip the early spills",
                gain=1.0,
            )
        )
    unit = "clips" if im.clips else "images"
    r.summary += [
        f"delivered: {st['samples']} {unit} in {wall:.1f} s = {st['samples'] / wall:.1f}/s; the "
        f"training loop waited {100 * waited / wall:.0f}% of the time for batches",
        f"decode: {c.get('images', 0)} images ({c.get('png', 0)} PNG, {c.get('fbzc', 0)} FBZC, "
        f"{c.get('jpeg', 0)} JPEG), {c.get('bytes', 0) / n / 1e6:.2f} MB each; {threads} decode "
        f"threads {100 * min(busy, 1):.0f}% busy",
    ]
    if c.get("hw_backend"):
        who = (
            "the GPU's hardware JPEG engine"
            if c["hw_backend"] == 1
            else "nvJPEG's GPU-hybrid batched decode (this GPU has no JPEG engine)"
        )
        ti = pipe._tuning.image if pipe._tuning is not None else None
        hw_batch = ti.hw_jpeg_batch if ti is not None and ti.hw_jpeg_batch else 64
        hw_workers = ti.hw_jpeg_workers if ti is not None and ti.hw_jpeg_workers else 4
        hw_busy = c.get("hw_ns", 0) / 1e9 / max(wall * max(hw_workers, 1), 1e-9)
        r.hw_jpeg = HwJpeg(int(c.get("hw_jpeg", 0)), int(c.get("jpeg", 0)), c["hw_backend"] == 1)
        r.summary.append(
            f"batched JPEG decode: {c.get('hw_jpeg', 0)} of {c.get('jpeg', 0)} JPEGs "
            f"({100 * c.get('hw_jpeg', 0) / max(c.get('jpeg', 0), 1):.0f}%) by {who}; the decode "
            f"threads took the rest; batched workers {100 * min(hw_busy, 1):.0f}% busy; "
            f"{c.get('hw_calls', 0)} calls, "
            f"{100 * c.get('hw_padded', 0) / max(c.get('hw_calls', 0) * hw_batch, 1):.0f}% padding"
        )
    if c.get("extra_bytes"):
        r.summary.append(f"extras: {c['extra_bytes'] / 1e6:.0f} MB read with the clips")
    r.summary.append(verdict.line())
    if c.get("png", 0) > 0.5 * n:
        # MPI-Sintel: HEVC 4:4:4 CRF 10 is ~20x smaller than PNG at 43-45 dB.
        r.findings.append(
            Finding(
                "Near-lossless video would store these frames ~20x smaller (lossless sources as "
                "PNG)",
                "the images are PNG. On MPI-Sintel, HEVC 4:4:4 at CRF 10 is ~20x smaller than PNG "
                "at 43-45 dB PSNR (mean per-pixel error < 1 of 255, far below the training-time "
                "colour jitter); forebay decodes it on NVDEC or the CPU. It decodes slower than "
                "PNG (Sintel pairs: 250 vs 710/s here), so it pays when storage or IO binds "
                "(object storage, datasets larger than RAM). Lossless RGB video is not worth it: "
                "only ~1.4x smaller than PNG and 4-8x slower to decode",
                "measure on your frames: forebay video-savings FRAMES_DIR; then "
                "encode with ffmpeg -c:v libx265 -pix_fmt yuv444p -x265-params crf=10:keyint=8 "
                "and write them with forebay.ingest.video",
                kind=FindingKind.COST,
            )
        )
    if c.get("png", 0) > 0.5 * n and loader_bound and busy > 0.6:
        # MPI-Sintel: FBZC matches PNG's ratio; nvCOMP 2.5-2.8k frames/s (RTX 2060 SUPER).
        r.findings.append(
            Finding(
                "Store the frames as FBZC and decompress them on the GPU",
                f"the training loop waits and the decode threads are {100 * min(busy, 1):.0f}% "
                "busy decoding PNG. FBZC (forebay's chunked codec) is bit-exact, about PNG's "
                "size, and decompresses on the GPU (nvCOMP), so the CPU only copies compressed "
                "chunks and PCIe carries compressed bytes",
                "re-encode each frame with forebay.writer.encode_blob(rgb) (or "
                "_forebay.png_to_fbzc(png_bytes)), pip install nvidia-libnvcomp-cu13, then "
                "forebay.Image(format=forebay.ImageFormat.FBZC)",
                gain=1.3,
            )
        )
    if loader_bound and busy > 0.8:
        from forebay.host import cores as _cores

        cores = _cores()
        more = min(threads * 2, cores)
        if more > threads:
            r.findings.append(
                Finding(
                    f"Use more decode threads (threads={more})",
                    f"the {threads} decode threads are {100 * min(busy, 1):.0f}% busy and the "
                    "training loop waits",
                    f"forebay.Tuning(loader=forebay.tuning.Loader(threads={more}))",
                    gain=min(1.5, more / threads),
                )
            )
        else:
            # More threads than hardware threads only time-slice the same cores.
            jpeg = c.get("jpeg", 0) > 0.5 * n
            r.findings.append(
                Finding(
                    "Image decode is CPU-bound",
                    f"the {threads} decode threads ({cores} hardware threads here) are "
                    f"{100 * min(busy, 1):.0f}% busy at {c.get('decode_ns', 0) / 1e6 / n:.2f} ms "
                    "per image",
                    (
                        "prime at the training size (forebay.priming.prime_for: fewer pixels to "
                        "decode), jpeg=forebay.On.GPU (nvJPEG; the hardware JPEG engine on A100 "
                        "/ H100 frees the CPU), or more CPU per GPU"
                    )
                    if jpeg
                    else "prime at the training size (forebay.priming.prime_for), "
                    "or more CPU per GPU",
                    kind=FindingKind.COST,
                )
            )
    _explain_reads(pipe, st, r, wall, unit, loader_bound)
    return r


READ_PLAN_STEPS = 200
"""Steps the read-plan analysis looks at (pure CPU over the manifest: ~ms per step)."""
SMALL_GET_MB = 1.0
"""Below this mean GET size, request latency (not bandwidth) sets object storage's read rate."""
S3_GET_PRICE = 0.0004
"""S3 standard GET price, $ per 1,000 requests (us-east-1, 2026)."""
S3_PREFIX_GETS = 5500
"""Per-prefix request rate S3 sustains before throttling (503 SlowDown)."""


def _explain_reads(
    pipe: Pipeline, st: _Stats, r: Report, wall: float, unit: str, loader_bound: bool
) -> None:
    """Report what the plan's reads cost in requests (from the manifest and the plan, no IO).

    Also suggests plans that issue fewer: shuffles that keep runs of adjacent rows, or a dataset
    primed in plan order."""
    from forebay import _forebay

    lanes = st["lanes"]
    lane = lanes[0] if lanes else None
    # Finished lanes are snapshots with no plan to read.
    if not isinstance(lane, _forebay.ImageLane):
        return
    assert pipe._image is not None
    cur = lane.read_plan(READ_PLAN_STEPS)
    if not cur["gets"] or not cur["samples"]:
        return
    per = cur["gets"] / cur["samples"]
    mb = cur["fetched"] / cur["gets"] / 1e6
    rate = st["samples"] / wall * per
    remote = "://" in pipe.plan.dataset._root
    merged = f", merged over {cur['window']} batches" if cur["window"] > 1 else ""
    primed = cur["baked_gets"] / cur["samples"]
    r.summary.append(
        f"reads: {per:.2f} GETs per {unit[:-1]} ({mb:.2f} MB each{merged}) = {rate:.0f} GETs/s at "
        f"this rate; primed in plan order: {primed:.2f} per {unit[:-1]}"
    )
    if mb >= SMALL_GET_MB or per <= 1.5 * primed or not remote:
        return
    # Alternatives: shuffles keeping runs of adjacent rows, each with the lane's merge window.
    alts = []
    if not pipe._image.clips:
        b = pipe.plan.local_batch_size
        for sh in [Runs(k) for k in (16, 64) if k <= b] + [Blocks(64, 16)]:
            alts.append((sh, lane.read_plan(READ_PLAN_STEPS, shuffle=sh.value)))
    alts = [(sh, a) for sh, a in alts if a["gets"] < 0.5 * cur["gets"]]
    lines = [
        f"shuffle={sh!r}: {a['gets'] / a['samples']:.2f} GETs per {unit[:-1]} "
        f"({a['fetched'] / a['gets'] / 1e6:.1f} MB each)"
        for sh, a in alts
    ]
    lines.append(
        f"prime (rows rewritten in this plan's order): {primed:.2f} per {unit[:-1]} "
        f"({cur['bytes'] / cur['baked_gets'] / 1e6:.1f} MB each), global-shuffle quality for the "
        "primed epochs"
    )
    best = min([a["gets"] for _, a in alts] + [cur["baked_gets"]])
    cost = per * 1e6 * S3_GET_PRICE / 1000
    why = (
        f"{per:.2f} GETs per {unit[:-1]} of {mb * 1e3:.0f} KB: on object storage each GET pays a "
        "round trip (~20-100 ms), so the read rate is set by requests, not bandwidth (ImageNet "
        "from S3 + 20 ms, batch 256: global shuffle 2,295 img/s; block:64,16 merged across "
        f"batches 7,150 and runs:64 8,514, ~32x fewer GETs). S3 GETs cost ${cost:.2f} per million "
        f"{unit}"
    )
    if rate > 0.5 * S3_PREFIX_GETS:
        why += (
            f"; {rate:.0f} GETs/s nears S3's ~{S3_PREFIX_GETS} per prefix per second (503 SlowDown)"
        )
    same, chance = cur["adjacent_same_label_ppm"] / 1e4, cur["chance_same_label_ppm"] / 1e4
    if alts and same > chance + 10:
        mixing = (
            f". The rows are stored sorted by label ({same:.0f}% of neighbouring rows share one; "
            f"random order: {chance:.1f}%), so runs and blocks would be (nearly) single-class: "
            "prime, or rewrite the dataset in a random row order first"
        )
        lines = lines[-1:]
    else:
        mixing = (
            ". Runs and blocks mix less: adjacent rows train together (labels look unsorted: "
            f"{same:.1f}% of neighbouring rows share one, {chance:.1f}% by chance)"
            if alts
            else ""
        )
    r.findings.append(
        Finding(
            f"Issue fewer, larger reads ({per:.2f} -> {best / cur['samples']:.2f} GETs per "
            f"{unit[:-1]})",
            why,
            "; ".join(lines) + mixing,
            gain=min(cur["gets"] / best, 3.0) if loader_bound else 1.0,
            kind=FindingKind.SPEED if loader_bound else FindingKind.COST,
        )
    )


PAD_WORTH = 0.10
"""Padding above this share of the delivered audio is worth bucketing away."""
AUDIO_PLAN_STEPS = 300
"""Steps the audio plan analysis looks at."""


def _duration_edges(durations: Iterable[float], k: int = 8) -> tuple[float, ...] | None:
    """Bucket edges at the duration quantiles: k buckets of about equal clip counts."""
    import numpy as np

    d = np.asarray(durations, float)
    d = d[~np.isnan(d)]
    if len(d) < 2 * k:
        return None
    edges = np.unique(np.round(np.quantile(d, np.arange(1, k) / k), 1))
    return tuple(float(e) for e in edges if 0 < e < d.max())


def _explain_audio(pipe: Pipeline, st: _Stats, verdict: _Verdict) -> Report:
    from dataclasses import replace

    from forebay import _CountingLane

    au = pipe._audio
    assert au is not None
    c: dict[str, int] = {}
    for lane in (lane for lane in st["lanes"] if isinstance(lane, _CountingLane)):
        for k, v in lane.counters().items():
            c[k] = c.get(k, 0) + v
    wall, waited, loader_bound = verdict.wall, verdict.waited, verdict.loader_bound is True
    clips = max(c.get("clips", 0), 1)
    threads = pipe._worker_threads() * len(st["lanes"])
    busy = c.get("decode_ns", 0) / 1e9 / (threads * wall)
    audio_s = c.get("samples", 0) / au.rate
    pad = c.get("padded", 0) / max(c.get("samples", 0) + c.get("padded", 0), 1)
    r = Report()
    r.summary += [
        f"delivered: {st['samples']} clips in {wall:.1f} s = {st['samples'] / wall:.0f}/s "
        f"({audio_s / wall:.0f} audio seconds/s); the training loop waited "
        f"{100 * waited / wall:.0f}% of the time for batches",
        f"decode: {c.get('clips', 0)} clips, {c.get('bytes', 0) / clips / 1e3:.0f} KB each, "
        f"{c.get('decode_ns', 0) / 1e6 / clips:.2f} ms per clip "
        f"({c.get('decode_ns', 0) / 1e6 / max(audio_s, 1e-9):.2f} ms per audio second); {threads} "
        f"decode threads {100 * busy:.0f}% busy; {c.get('failed', 0)} failed",
        f"padding: {100 * pad:.1f}% of the delivered samples are zero padding"
        + (f" (buckets {list(au.buckets)})" if au.buckets else " (no duration buckets)"),
        verdict.line(),
    ]
    # Padding: predict the padding of quantile edges (or finer ones) from the plan itself.
    if pad > PAD_WORTH and au.window is None:
        view = pipe._view(steps=AUDIO_PLAN_STEPS)
        edges = _duration_edges(
            view.samples["duration"], k=8 if not au.buckets else 2 * (len(au.buckets) + 1)
        )
        if edges:
            alt = replace(pipe, _audio=replace(au, buckets=edges))._view(steps=AUDIO_PLAN_STEPS)
            new_pad = alt.summary()["padded_fraction"]
            if new_pad < 0.7 * pad:
                r.findings.append(
                    Finding(
                        f"Bucket clips by duration ({100 * pad:.0f}% -> {100 * new_pad:.0f}% "
                        "padding)",
                        f"batches are padded to their longest clip, so {100 * pad:.0f}% of the "
                        "audio the model processes is zeros: compute spent on nothing (the "
                        "planner predicts the bucketed plan's padding from the manifest "
                        "durations, exactly as the engine would batch them)",
                        f"Plan(batching=forebay.Buckets(seconds={edges}))",
                        kind=FindingKind.COST,
                    )
                )
    if loader_bound and busy > 0.8:
        from forebay.host import cores as _cores

        cores = _cores()
        more = min(threads * 2, cores)
        if more > threads:
            r.findings.append(
                Finding(
                    f"Use more decode threads (threads={more})",
                    f"the {threads} decode threads are {100 * min(busy, 1):.0f}% busy and the "
                    "training loop waits (audio decodes on the CPU)",
                    f"forebay.Tuning(loader=forebay.tuning.Loader(threads={more}))",
                    gain=min(1.5, more / threads),
                )
            )
        else:
            r.findings.append(
                Finding(
                    "Audio decode is CPU-bound",
                    f"the {threads} decode threads ({cores} hardware threads here) are "
                    f"{100 * min(busy, 1):.0f}% busy at "
                    f"{c.get('decode_ns', 0) / 1e6 / max(audio_s, 1e-9):.2f} ms per audio second",
                    "a cheaper-to-decode storage format (PCM / WAV decodes ~10x faster than FLAC, "
                    "at ~2x the bytes), or more CPU per GPU",
                    kind=FindingKind.COST,
                )
            )
    _explain_view_reads(pipe, st, r, wall, "clips", loader_bound)
    return r


def _explain_view_reads(
    pipe: Pipeline, st: _Stats, r: Report, wall: float, unit: str, loader_bound: bool
) -> None:
    """Report the request cost of an audio / video plan from its plan view.

    Also suggests shuffles / a primed dataset that issue fewer GETs (as _explain_reads does for
    images)."""
    import numpy as np

    view = (
        pipe._view(steps=AUDIO_PLAN_STEPS, resolve=True)
        if pipe._video is not None
        else pipe._view(steps=AUDIO_PLAN_STEPS)
    )
    s = view.summary()
    if "gets_per_sample" not in s:
        return
    per, mb = s["gets_per_sample"], s["mb_per_get"]
    rate = st["samples"] / wall * per
    remote = "://" in pipe.plan.dataset._root
    bytes_step = np.asarray(view.steps["bytes"], float)
    primed = float(np.maximum(1, np.ceil(bytes_step / (8 << 20))).sum()) / max(s["samples"], 1)
    r.summary.append(
        f"reads: {per:.2f} GETs per {unit[:-1]} ({mb:.2f} MB each) = {rate:.0f} GETs/s at this "
        f"rate; primed in plan order: {primed:.2f} per {unit[:-1]}"
    )
    if not remote or mb >= SMALL_GET_MB or per <= 1.5 * primed:
        return
    alts = []
    for sh in (Runs(16), Blocks(16, 64)):
        if pipe._video is None and pipe.plan.local_batch_size % 16 == 0:
            a = pipe._view(steps=AUDIO_PLAN_STEPS, shuffle=sh).summary()
            if a["gets_per_sample"] < 0.5 * per:
                alts.append((sh, a))
    lines = [
        f"shuffle={sh!r}: {a['gets_per_sample']:.2f} GETs per {unit[:-1]} ({a['mb_per_get']:.1f} "
        "MB each)"
        for sh, a in alts
    ]
    lines.append(f"prime (rows rewritten in this plan's order): {primed:.2f} per {unit[:-1]}")
    best = min([a["gets_per_sample"] for _, a in alts] + [primed])
    r.findings.append(
        Finding(
            f"Issue fewer, larger reads ({per:.2f} -> {best:.2f} GETs per {unit[:-1]})",
            f"{per:.2f} GETs per {unit[:-1]} of {mb * 1e3:.0f} KB: on object storage each GET pays "
            "a round trip, so requests, not bandwidth, set the read rate; S3 GETs cost "
            f"${per * 1e6 * S3_GET_PRICE / 1000:.2f} per million {unit}",
            "; ".join(lines)
            + (
                ". Runs and blocks train adjacent rows together: only if the rows are stored in a "
                "random order. Datasets ingested in source order (LibriSpeech by speaker and "
                "chapter, video datasets by video or class) would batch near-duplicates; prime "
                "instead, which keeps the shuffle"
                if alts
                else ""
            ),
            gain=min(per / best, 3.0) if loader_bound else 1.0,
            kind=FindingKind.SPEED if loader_bound else FindingKind.COST,
        )
    )


_DTYPE_BYTES = {
    "float32": 4,
    "float16": 2,
    "bfloat16": 2,
    "int64": 8,
    "int32": 4,
    "int16": 2,
    "uint8": 1,
    "int8": 1,
    "float64": 8,
    "bool": 1,
}


def _explain_patches(pipe: Pipeline, st: _Stats, verdict: _Verdict) -> Report:
    """Explain a 3D patches pipeline (Boxes).

    CPU workers decompress volume chunks and assemble patches (or stage them for nvCOMP + a GPU
    gather); the IO task reads the chunks a patch touches."""
    import math

    from forebay.plan_view import _h2d_gbps

    from forebay import _CountingLane

    pa, plan = pipe._patches, pipe.plan
    assert pa is not None
    c: dict[str, int] = {}
    for lane in (lane for lane in st["lanes"] if isinstance(lane, _CountingLane)):
        for k, v in lane.counters().items():
            c[k] = c.get(k, 0) + v
    wall, waited, loader_bound = verdict.wall, verdict.waited, verdict.loader_bound is True
    rate = st["samples"] / wall
    _, kw = pipe._patch_args()
    gpu = bool(kw.get("gpu_decompress"))
    workers = max(c.get("workers", 1), 1)
    busy = c.get("worker_ns", 0) / 1e9 / (workers * wall)
    patches = max(c.get("patches", 0), 1)
    per_chunks = c.get("patch_chunks", 0) / patches
    hits = c.get("pool_hits", 0)
    vox = math.prod(pa.size)
    # image (float32 with intensity scaling, else the stored dtype: ~2 bytes for CT) + uint8 label
    out_bytes = vox * (4 if pa.intensity is not None else 2) + vox
    gbps = rate * out_bytes / 1e9
    h2d = _h2d_gbps()
    window = plan._window is not None
    io = st["lanes"][0].io_stats() if st["lanes"] else ""
    r = Report()
    r.summary += [
        f"delivered: {st['samples']} patches {tuple(pa.size)} in {wall:.1f} s = {rate:.0f}/s; the "
        f"training loop waited {100 * waited / wall:.0f}% of the time for batches",
        f"assembly: {workers} CPU workers {100 * min(busy, 1):.0f}% busy "
        f"({'nvCOMP on the GPU decompresses' if gpu else 'decompressing on the CPU'}); "
        f"{per_chunks:.1f} chunks read per patch; decoded pool hits {hits}",
        f"host -> GPU: {gbps:.2f} GB/s of patches ({100 * gbps / h2d:.0f}% of {h2d:.1f} GB/s "
        "pinned)",
        "plan: "
        f"{'window plan (a volume read once for its patches)' if window else 'per-patch reads'}; "
        f"IO: {io.split(', retries')[0]}",
        verdict.line(),
    ]
    f = r.findings
    if loader_bound and busy > 0.8 and not gpu:
        f.append(
            Finding(
                "Decompress on the GPU (or add workers)",
                f"the {workers} CPU workers are {100 * min(busy, 1):.0f}% busy decompressing "
                "chunks and assembling patches",
                'forebay.Tensor("image", role=forebay.Role.IMAGE, '
                "decompress=forebay.On.GPU) (nvCOMP zstd + a GPU gather; pip install "
                "nvidia-libnvcomp-cu13), or "
                f"forebay.Tuning(loader=forebay.tuning.Loader(threads={2 * workers}))",
                gain=min(2.0, 1 / max(1 - busy, 0.5)),
                kind=FindingKind.SPEED,
            )
        )
    elif loader_bound and busy < 0.5 and not gpu:
        # In GPU mode idle workers say nothing about reads.
        f.append(
            Finding(
                "Reading binds (workers idle)"
                + ("" if window else ": read each volume once for its patches"),
                f"the workers are {100 * busy:.0f}% busy while the loop waits: the chunk reads are "
                f"the limit ({per_chunks:.1f} chunks per patch)",
                (
                    "Plan(shuffle=forebay.StorageWindow(reuse=samples, pool_mb=..., block_mb=...)) "
                    "so a volume is read whole once and serves all its patches"
                    if not window
                    else "forebay.Tuning(io=forebay.tuning.IO(io_limit=128)) / forebay.tune(pipe)"
                ),
                gain=1.5,
                kind=FindingKind.SPEED,
            )
        )
    if loader_bound and gbps > 0.75 * h2d:
        f.append(
            Finding(
                "The PCIe link binds",
                f"{gbps:.1f} GB/s of patches is {100 * gbps / h2d:.0f}% of the pinned host -> GPU "
                "bandwidth",
                "deliver the stored dtype (no intensity= scaling on the host side) or smaller "
                "patches",
                kind=FindingKind.COST,
            )
        )
    r.findings.sort(key=lambda x: -x.gain)
    return r


class IoQueue(TypedDict):
    """The scheduler's concurrency picture from `io_queue()` (`None`: the line lacks it).

    Attributes:
        limit: Concurrency limit.
        in_flight: Requests in flight.
        queued: Requests queued.
        p50: Median latency (ms).
        base: Unloaded base latency (ms).
    """

    limit: float | None
    in_flight: float | None
    queued: float
    p50: float | None
    base: float | None


def io_queue(io: str) -> IoQueue:
    """Parse the scheduler's concurrency picture from an engine's `io_stats()` line.

    Args:
        io: The `io_stats()` line.

    Returns:
        An `IoQueue`: limit, requests in flight and queued, latency p50 and the unloaded base (ms);
        `None` for what the line lacks.
    """
    import re

    def num(pat: str) -> float | None:
        m = re.search(pat, io)
        return float(m.group(1)) if m else None

    return IoQueue(
        limit=num(r"limit (\d+)"),
        in_flight=num(r"in flight (\d+)"),
        queued=num(r"queued (\d+)") or 0,
        p50=num(r"latency p50 ([\d.]+)"),
        base=num(r"\(base ([\d.]+)\)"),
    )


def tensor_item_bytes(tensors: Iterable[tuple[str, DType, Sequence[int], bool, On]]) -> int:
    """Return the bytes per sample of a pipeline's tensor columns.

    Args:
        tensors: `(name, dtype, shape, ragged, decompress)` entries, as in `Pipeline._tensors`.
    """
    import math

    return sum(math.prod(t[2]) * _DTYPE_BYTES.get(t[1].value, 4) for t in tensors)


def _explain_tokens(pipe: Pipeline, st: _Stats, verdict: _Verdict) -> Report:
    from forebay.options import Blocks

    tk = pipe._tokens
    assert tk is not None
    wall, waited, loader_bound = verdict.wall, verdict.waited, verdict.loader_bound is True
    rate = st["samples"] / wall
    view = pipe._view(steps=AUDIO_PLAN_STEPS)
    s = view.summary()
    window_bytes = float(s["bytes_per_sample"][50])
    io = st["lanes"][0].io_stats() if st["lanes"] else ""
    r = Report()
    r.summary += [
        f"delivered: {st['samples']} windows in {wall:.1f} s = {rate:.0f}/s = "
        f"{rate * tk.seq_len / 1e6:.2f}M tokens/s; the training loop waited "
        f"{100 * waited / wall:.0f}% of the time",
        f"reads: {s['gets_per_sample']:.2f} per window ({s['mb_per_get'] * 1e3:.0f} KB each); IO: "
        f"{io.split(', retries')[0]}",
        verdict.line(),
    ]
    r.summary += _supervised_lines(pipe, st)
    if loader_bound and s["mb_per_get"] < SMALL_GET_MB:
        block = max(1, int((1 << 20) // max(window_bytes, 1.0)))
        sh = pipe.plan.shuffle
        pool = sh.mix or 64 if isinstance(sh, Blocks) else 64
        r.findings.append(
            Finding(
                f"Reads are small ({s['mb_per_get'] * 1e3:.0f} KB each)",
                "each window is read on its own; disks and object stores deliver far more in "
                "reads of 1 MiB or more",
                f"Plan(shuffle=forebay.Blocks({block}, {pool})): {block} consecutive windows per "
                f"read, shuffled within {block * pool} windows",
                gain=2.0,
            )
        )
    return r


def _supervised_lines(pipe: Pipeline, st: _Stats) -> list[str]:
    """The supervised targets delivered with `forebay.Tokens(loss_mask=True)`.

    In all, and per source of a mixture."""
    if "supervised" not in st:
        return []
    counted, slots = st["supervised"], st["target_slots"]
    total, all_slots = float(counted.sum()), float(slots.sum())
    lines = [
        f"supervised: {total:.0f} of {all_slots:.0f} target slots delivered count in the loss "
        f"({total / max(all_slots, 1.0):.1%})"
    ]
    if len(counted) > 1:
        names = pipe._token_source_names()
        for name, c, n in zip(names, counted, slots):
            lines.append(
                f"  {name}: {c:.0f} supervised ({c / max(total, 1.0):.1%} of them), "
                f"{c / max(n, 1.0):.1%} of its {n:.0f} slots"
            )
    return lines


def _explain_tensor(pipe: Pipeline, st: _Stats, verdict: _Verdict) -> Report:
    import math

    from forebay.plan_view import _h2d_gbps

    wall, waited, loader_bound = verdict.wall, verdict.waited, verdict.loader_bound is True
    per_item = tensor_item_bytes(pipe._tensors)
    rate = st["samples"] / wall
    gbps = rate * per_item / 1e9
    h2d = _h2d_gbps()
    view = pipe._view(steps=AUDIO_PLAN_STEPS)
    s = view.summary()
    remote = "://" in pipe.plan.dataset._root
    io = st["lanes"][0].io_stats() if st["lanes"] else ""
    r = Report()
    r.summary += [
        f"delivered: {st['samples']} items in {wall:.1f} s = {rate:.0f}/s = {gbps:.2f} GB/s "
        f"({per_item / 1e6:.2f} MB per item); the training loop waited {100 * waited / wall:.0f}% "
        "of the time",
        f"host -> GPU: {100 * gbps / h2d:.0f}% of this machine's pinned bandwidth ({h2d:.1f} GB/s)",
        f"reads: {s['gets_per_sample']:.2f} GETs per item ({s['mb_per_get']:.2f} MB each); IO: "
        f"{io.split(', retries')[0]}",
        verdict.line(),
    ]
    if loader_bound and gbps > 0.75 * h2d:
        r.findings.append(
            Finding(
                "The PCIe link binds",
                f"{gbps:.1f} GB/s of tensors is {100 * gbps / h2d:.0f}% of the pinned host -> GPU "
                "bandwidth: reading faster cannot help",
                "store fewer bytes per item: a smaller dtype (bfloat16 / float8), fewer or "
                "lower-resolution tensors",
                kind=FindingKind.COST,
            )
        )
    elif loader_bound and remote:
        q = io_queue(io)
        if q["queued"] > 0 or q["limit"] is None:
            r.findings.append(
                Finding(
                    "Read more items at once",
                    f"the loader waits at {gbps:.2f} GB/s ({100 * gbps / h2d:.0f}% of PCIe) from "
                    "object storage with reads queued behind the concurrency limit: each item's "
                    "tensors stream on their own, so throughput is items in flight x per-stream "
                    "rate",
                    "forebay.Tuning(io=forebay.tuning.IO(io_limit=128)) (more concurrent "
                    "streams); for many small tensors, store several items per row (the tensor "
                    "engine does not merge reads across items)",
                    gain=min(2.0, 0.75 * h2d / max(gbps, 1e-9)),
                )
            )
        elif q["p50"] is not None and q["base"] and q["p50"] > 2 * q["base"]:
            r.findings.append(
                Finding(
                    "The store's throughput binds",
                    f"no read waits for the concurrency limit ({q['limit']}), yet requests take "
                    f"{q['p50']:.0f} ms (p50) against {q['base']:.0f} ms unloaded: the store slows "
                    "as load rises, so more requests in flight (io_limit) cannot help at "
                    f"{gbps:.2f} GB/s",
                    "fewer bytes per item (smaller dtype), a store / endpoint nearer the GPUs, or "
                    "a copy in local NVMe",
                    kind=FindingKind.COST,
                )
            )
        else:
            r.findings.append(
                Finding(
                    "Latency binds the reads",
                    f"no read waits for the concurrency limit ({q['limit']}) and requests run near "
                    "the store's unloaded latency: the pipeline does not ask for enough at once "
                    "(look-ahead / chunks in flight)",
                    "forebay.tune(pipe) sweeps lookahead, remote_window and remote_staged_mb on "
                    "this store",
                    gain=1.3,
                )
            )
    if remote and s["mb_per_get"] < SMALL_GET_MB:
        r.findings.append(
            Finding(
                f"Tensors are small for object storage ({s['mb_per_get'] * 1e3:.0f} KB per GET)",
                "each GET pays a round trip, and the tensor engine reads every item's tensors "
                "separately (runs, blocks and priming do not merge them)",
                "store several items per row (one blob holding K items' tensors), so one GET "
                "serves K items",
                gain=1.0
                if not loader_bound
                else min(3.0, SMALL_GET_MB / max(s["mb_per_get"], 1e-3)),
                kind=FindingKind.SPEED if loader_bound else FindingKind.COST,
            )
        )
    return r


def _explain_python(pipe: Pipeline, st: _Stats, verdict: _Verdict) -> Report:
    """Python stage: where the wall time went (reads, the user fn across threads, collate)."""
    r = Report()
    t = pipe._state.get("python_stage", {})
    wall, waits, loader_bound = verdict.wall, verdict.waited, verdict.loader_bound is True
    assert pipe._python is not None or pipe._decoders
    from forebay.python_stage import knobs

    threads = knobs(pipe)[0]
    n = st["samples"]
    from forebay import _CountingLane

    if pipe._windowed() is not None:
        c: dict[str, int] = {}
        for lane in st["lanes"]:
            if isinstance(lane, _CountingLane):
                c = lane.counters()
        w = max(c.get("windows", 0), 1)
        r.summary += [
            f"delivered: {n} windows in {wall:.1f} s = {n / wall:.1f}/s on {threads} threads; the "
            f"training loop waited {waits / wall:.0%} of the time for batches",
            f"chunks per window: {c.get('window_chunks', 0) / w:.2f} overlapped, "
            f"{c.get('chunk_reads', 0) / w:.2f} read, {c.get('pool_hits', 0) / w:.2f} from the "
            "decoded pool; bytes read per window byte: "
            f"{c.get('read_bytes', 0) / max(c.get('window_bytes', 0), 1):.2f}",
            verdict.line(),
        ]
        if loader_bound:
            r.findings.append(
                Finding(
                    "More decode threads, or a decoded pool",
                    f"the loop waits {waits / wall:.0%} of the time for windows",
                    f"forebay.Tuning(python=forebay.tuning.Python(threads={threads * 2}), "
                    "pools=forebay.tuning.Pools(decoded_pool_mb=1024))",
                    gain=1.5,
                )
            )
        return r
    # Decode lanes run no Python per sample.
    if pipe._decoders:
        by = " and ".join(
            f"the {d.decoder.name!r} decoder of {d.decoder.column!r}" for d in pipe._decoders
        )
        r.summary += [
            f"delivered: {n} samples in {wall:.1f} s = {n / wall:.1f}/s by {by} on {threads} "
            f"threads; the training loop waited {waits / wall:.0%} of the time for batches",
            verdict.line(),
        ]
        if loader_bound:
            r.findings.append(
                Finding(
                    "More decode threads",
                    f"the loop waits {waits / wall:.0%} of the time for the decoder",
                    f"forebay.Tuning(python=forebay.tuning.Python(threads={threads * 2}))",
                    gain=1.5,
                )
            )
        return r
    fn_busy = t.get("fn_s", 0.0) / (wall * max(threads, 1))
    r.summary += [
        f"delivered: {n} samples in {wall:.1f} s = {n / wall:.1f}/s; the training loop waited "
        f"{waits / wall:.0%} of the time for batches",
        f"user fn: {1e3 * t.get('fn_s', 0.0) / max(n, 1):.2f} ms per sample, {threads} threads "
        f"{fn_busy:.0%} busy; reads {t.get('read_s', 0.0):.1f} s (reader thread, overlaps); "
        f"collate {t.get('collate_s', 0.0):.1f} s (consumer thread)",
        verdict.line(),
    ]
    if loader_bound and fn_busy > 0.8:
        r.findings.append(
            Finding(
                "More threads for the per-sample function",
                f"its {threads} threads are {fn_busy:.0%} busy and the loop waits "
                f"{waits / wall:.0%} of the time (helps when fn releases the GIL: OpenCV, PIL "
                "decode, numpy; else move work to a forebay engine or .map)",
                f"forebay.Tuning(python=forebay.tuning.Python(threads={threads * 2}))",
                gain=1.5,
            )
        )
    if loader_bound and t.get("read_s", 0.0) > 0.8 * wall:
        r.findings.append(
            Finding(
                "Reads bind",
                f"the reader spent {t['read_s']:.1f} s of {wall:.1f} s reading",
                "Plan(shuffle=forebay.StorageWindow(...)) or shuffle=forebay.Runs(k) merges reads "
                "(pipe.tradeoffs())",
                gain=1.5,
            )
        )
    return r
