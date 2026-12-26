"""What this install of forebay can do on this machine.

It covers the build, the NVIDIA driver, each GPU and the GPU libraries. `forebay.capabilities()`
reports it (and `forebay info` prints it, for bug reports); `forebay.gpu_available()` is the
yes / no. Nothing here starts a pipeline: it loads the driver and the libraries, and opens each
GPU's context.
"""

from __future__ import annotations

import functools
import importlib.util
import shutil
from dataclasses import dataclass, field

from forebay.options import On, VideoDecode

#: Oldest supported compute capability: 7.5 (Turing).
MIN_COMPUTE_CAPABILITY = (7, 5)


@dataclass(frozen=True)
class Gpu:
    """One GPU, and what Forebay can do on it.

    Attributes:
        index: The CUDA device index, as `to_torch(index)` takes it.
        name: The GPU's name.
        compute_capability: `(major, minor)`.
        memory_gb: The device memory, in GB.
        supported: Whether the built-in kernels run on it, which needs compute capability 7.5 or
            newer.
        jpeg: Where it can decode JPEG, for `Image(jpeg=)`. `HARDWARE` needs a GPU with a JPEG
            engine.
        decompress: Where it can decompress, for `decompress=`. `GPU` needs nvCOMP to be
            installed.
        video: The `forebay.VideoDecode` paths available on it. `NVDEC` and `HYBRID` need the
            driver's decoder to load.
        problems: Why an option is missing: a library that did not load, and how to install it.
        nvdec_engines: The GPU's NVDEC engines, from its model (`nvdec_engines`); 1 for a model not
            listed.
    """

    index: int
    name: str
    compute_capability: tuple[int, int]
    memory_gb: float
    supported: bool
    jpeg: tuple[On, ...]
    decompress: tuple[On, ...]
    video: tuple[VideoDecode, ...]
    problems: tuple[str, ...] = ()
    nvdec_engines: int = 1


@dataclass(frozen=True)
class Capabilities:
    """What this installation of Forebay can do on this machine, as `capabilities()` reports it.

    Attributes:
        version: Forebay's version.
        nvidia: Whether this platform can drive NVIDIA GPUs: Linux and Windows can, macOS cannot.
        driver: Whether an NVIDIA driver loads. Without one, the GPU paths are unavailable and the
            CPU paths still work.
        gpus: The visible GPUs.
        cores: The CPU cores this process may use, as `forebay.host.cores()` reports them.
        optional: Each optional package or program mapped to whether it is installed: `torch`,
            `jax`, `pyarrow`, `triton` for your own kernels, and `ffmpeg` for x264 re-encodes.
        problems: Why the GPU paths are unavailable, when they are.
    """

    version: str
    nvidia: bool
    driver: bool
    gpus: tuple[Gpu, ...]
    cores: int
    optional: dict[str, bool] = field(default_factory=dict)
    problems: tuple[str, ...] = ()

    @property
    def gpu(self) -> bool:
        """Whether a supported GPU is usable (`gpu_available()`)."""
        return any(g.supported for g in self.gpus)

    def __str__(self) -> str:
        lines = [
            f"forebay {self.version}, {self.cores} CPU cores",
            f"NVIDIA driver: {'yes' if self.driver else 'no'}",
        ]
        for g in self.gpus:
            cc = ".".join(map(str, g.compute_capability))
            lines.append(
                f"GPU {g.index}: {g.name}, compute {cc}, {g.memory_gb:.1f} GB"
                + ("" if g.supported else " (unsupported: needs compute 7.5 or newer)")
            )
            lines.append(
                "  jpeg: "
                + ", ".join(m.name for m in g.jpeg)
                + " | decompress: "
                + ", ".join(m.name for m in g.decompress)
                + " | video: "
                + ", ".join(m.name for m in g.video)
            )
            lines += [f"  - {p}" for p in g.problems]
        lines += [f"- {p}" for p in self.problems]
        lines.append(
            "optional: "
            + ", ".join(f"{k} {'yes' if v else 'no'}" for k, v in self.optional.items())
        )
        return "\n".join(lines)


def _optional() -> dict[str, bool]:
    mods = {
        k: importlib.util.find_spec(k) is not None for k in ("torch", "jax", "pyarrow", "triton")
    }
    return {**mods, "ffmpeg": shutil.which("ffmpeg") is not None}


def capabilities() -> Capabilities:
    """Report what this install of forebay can do on this machine.

    The build, whether an NVIDIA driver loads, each visible GPU (compute capability, memory) with
    the decode paths that work on it (nvJPEG and the hardware JPEG engine, nvCOMP, NVDEC), the CPU
    cores, and the optional packages. Loads the driver and libraries and opens each GPU (a second or
    two the first time).

    Returns:
        The capabilities; `str()` of it is a readable report.
    """
    from forebay import __version__

    from forebay import _forebay, _nvcomp_path, _nvjpeg_path
    from forebay.host import cores

    cuda = bool(getattr(_forebay, "HAS_CUDA", False))
    problems: list[str] = []
    driver = bool(cuda and _forebay.cuda_driver_present())
    gpus: list[Gpu] = []
    if not cuda:
        problems.append("macOS has no NVIDIA driver: forebay runs its CPU paths here")
    elif not driver:
        problems.append("no NVIDIA driver loads: install the NVIDIA driver to use a GPU")
    else:
        n = _forebay.cuda_device_count()
        if n == 0:
            problems.append("the driver loads but no GPU is visible (CUDA_VISIBLE_DEVICES?)")
        jpeg_lib, nvcomp_lib = _nvjpeg_path(), _nvcomp_path()
        for i in range(n):
            d = _forebay.cuda_probe(i, jpeg_lib, nvcomp_lib)
            cc = d["compute_capability"]
            gp: list[str] = []
            jpeg = [On.CPU]
            if d["nvjpeg"] in ("gpu", "hardware"):
                jpeg.append(On.GPU)
                if d["nvjpeg"] == "hardware":
                    jpeg.append(On.HARDWARE)
            else:
                gp.append(f"nvJPEG: {d['nvjpeg']} (pip install 'forebay[cu12]' or 'forebay[cu13]')")
            dec = [On.CPU]
            if d["nvcomp"] is True:
                dec.append(On.GPU)
            else:
                gp.append(f"nvCOMP: {d['nvcomp']}")
            video = [VideoDecode.CPU]
            if d["nvdec"] is True:
                video += [VideoDecode.NVDEC, VideoDecode.HYBRID]
            else:
                gp.append(f"NVDEC: {d['nvdec']}")
            gpus.append(
                Gpu(
                    index=i,
                    name=d["name"],
                    compute_capability=(cc[0], cc[1]),
                    memory_gb=d["memory_bytes"] / 1e9,
                    supported=cc >= MIN_COMPUTE_CAPABILITY,
                    jpeg=tuple(jpeg),
                    decompress=tuple(dec),
                    video=tuple(video),
                    problems=tuple(gp),
                    nvdec_engines=nvdec_engines(d["name"]),
                )
            )
    return Capabilities(
        version=__version__,
        nvidia=cuda,
        driver=driver,
        gpus=tuple(gpus),
        cores=cores(),
        optional=_optional(),
        problems=tuple(problems),
    )


#: NVDEC engines by GPU name substring, most specific first; unlisted models have one.
NVDEC_ENGINES: tuple[tuple[str, int], ...] = (
    ("H200", 7),
    ("H100", 7),
    ("A100", 5),
    ("L40S", 3),
    ("L4", 4),
    ("T4", 2),
)


def nvdec_engines(name: str) -> int:
    """Return GPU model `name`'s NVDEC engines (the driver's name for it); 1 when not listed."""
    return next((n for k, n in NVDEC_ENGINES if k in name), 1)


@functools.cache
def device_nvdec_engines(device: int) -> int:
    """Return CUDA device `device`'s NVDEC engines (`nvdec_engines` of its name).

    1 without a driver."""
    from forebay import _forebay

    if not getattr(_forebay, "HAS_CUDA", False) or not _forebay.cuda_driver_present():
        return 1
    try:
        return nvdec_engines(_forebay.cuda_probe(device)["name"])
    except Exception:  # noqa: BLE001
        # A device that cannot be probed decodes with the defaults.
        return 1


def nvdec_load_error() -> str | None:
    """Return why NVDEC's library does not load here, or `None` when it does.

    A container gets it only with the `video` driver capability."""
    from forebay import _forebay

    return _forebay.nvdec_load_error() if getattr(_forebay, "HAS_CUDA", False) else None


def gpu_available() -> bool:
    """Return whether forebay's GPU paths can run here.

    They need an NVIDIA driver and a supported GPU (not on macOS). Cheaper than `capabilities()`: it
    only asks the driver for the GPUs' compute capabilities.

    Returns:
        `True` when at least one visible GPU has compute capability 7.5 or newer.
    """
    from forebay import _forebay

    if not getattr(_forebay, "HAS_CUDA", False) or not _forebay.cuda_driver_present():
        return False
    return any(
        tuple(_forebay.cuda_compute_capability(i)) >= MIN_COMPUTE_CAPABILITY
        for i in range(_forebay.cuda_device_count())
    )
