"""forebay.host: cores and RAM from affinity, cgroup v2 / v1 and limits().

limits() is for sandboxes that hide theirs."""

import os

import re

import pytest

from forebay import host


@pytest.fixture(autouse=True)
def _reset():
    yield
    host.limits()


#: cgroups and the affinity mask are Linux's.
linux_only = pytest.mark.skipif(
    not hasattr(os, "sched_getaffinity"), reason="Linux (cgroups, affinity)"
)


def fake_fs(monkeypatch, files: dict, meminfo_avail: int):
    monkeypatch.setattr(host, "_cgroup_dirs", lambda: ["/cg/a", "/cg"])
    monkeypatch.setattr(host, "_read", lambda p: files.get(p))
    monkeypatch.setattr(host, "_meminfo", lambda k: meminfo_avail)


@linux_only
def test_cgroup_v2_limits(monkeypatch):
    fake_fs(
        monkeypatch,
        {
            "/cg/a/cpu.max": "400000 100000",
            "/cg/a/memory.max": str(8 << 30),
            "/cg/a/memory.current": str(2 << 30),
        },
        200 << 30,
    )
    assert host.cores() == min(4, len(os.sched_getaffinity(0)))
    assert host.available_ram_bytes() == 6 << 30


@linux_only
@pytest.mark.parametrize(
    "limit, usage, prefix",
    [
        ("memory.max", "memory.current", ""),
        ("memory.limit_in_bytes", "memory.usage_in_bytes", "total_"),
    ],
)
def test_a_cgroups_page_cache_counts_as_available(monkeypatch, limit, usage, prefix):
    stat = [
        f"anon {2 << 30}",
        f"shmem {1 << 30}",
        f"{prefix}inactive_file {3 << 30}",
        f"{prefix}active_file {1 << 30}",
    ]
    fake_fs(
        monkeypatch,
        {
            f"/cg/{limit}": str(8 << 30),
            f"/cg/{usage}": str(7 << 30),
            "/cg/memory.stat": "\n".join(stat),
        },
        200 << 30,
    )
    assert host.available_ram_bytes() == 5 << 30


@linux_only
def test_cgroup_v1_limits(monkeypatch):
    fake_fs(
        monkeypatch,
        {
            "/cg/cpu.cfs_quota_us": "200000",
            "/cg/cpu.cfs_period_us": "100000",
            "/cg/memory.limit_in_bytes": str(16 << 30),
            "/cg/memory.usage_in_bytes": str(4 << 30),
        },
        200 << 30,
    )
    assert host.cores() == min(2, len(os.sched_getaffinity(0)))
    assert host.available_ram_bytes() == 12 << 30


@linux_only
def test_v1_unlimited_and_no_quota_ignored(monkeypatch):
    fake_fs(
        monkeypatch,
        {
            "/cg/cpu.cfs_quota_us": "-1",
            "/cg/cpu.cfs_period_us": "100000",
            "/cg/memory.limit_in_bytes": str(2**63 - 4096),
        },
        50 << 30,
    )
    assert host.cores() == len(os.sched_getaffinity(0))
    assert host.available_ram_bytes() == 50 << 30


def test_limits_cap_hidden_sandbox(monkeypatch):
    # gVisor-style: host-sized meminfo, no cgroup files -> limits() states the real ones
    fake_fs(monkeypatch, {}, 300 << 30)
    host.limits(cores=1, ram_gb=32)
    assert host.cores() == 1
    # Before: RSS only grows by the time available_ram_bytes reads it.
    rss = host.rss_bytes()
    ram = host.available_ram_bytes()
    assert 0 < ram <= 32e9 - rss + 1
    host.limits()
    assert host.available_ram_bytes() == 300 << 30


def test_limits_validates():
    with pytest.raises(ValueError):
        host.limits(cores=0)
    with pytest.raises(ValueError):
        host.limits(ram_gb=-1)


def test_tune_budget_follows_limits(monkeypatch):
    from forebay import tuning

    fake_fs(monkeypatch, {}, 300 << 30)
    host.limits(ram_gb=8)
    assert tuning.available_ram_bytes() <= 8e9


def test_plan_rejects_bad_shuffle(tmp_path):
    import forebay as fb

    for bad in (True, "random", "runs:", "block:", "runs:x"):
        with pytest.raises(TypeError, match="shuffle"):
            fb.Plan(fb.Dataset(str(tmp_path)), shuffle=bad)
    for s, hint in (
        ("global", "forebay.Shuffle.GLOBAL"),
        ("runs:64", "forebay.Runs(64)"),
        ("block:8,64", "forebay.Blocks(8, 64)"),
    ):
        with pytest.raises(TypeError, match=re.escape(hint)):
            fb.Plan(fb.Dataset(str(tmp_path)), shuffle=s)
    for ok in (fb.Shuffle.GLOBAL, fb.Shuffle.NONE, fb.Runs(64), fb.Blocks(8), fb.Blocks(8, 64)):
        assert fb.Plan(fb.Dataset(str(tmp_path)), shuffle=ok).shuffle == ok
    with pytest.raises(ValueError):
        fb.Runs(0)


def test_default_threads_follow_cores(monkeypatch, tmp_path):
    import forebay as fb

    p = fb.Pipeline(fb.Plan(fb.Dataset(str(tmp_path))))
    host.limits(cores=3)
    assert p._threads is None and p._worker_threads() == min(3, host.cores())
    # Cores shared among lanes, at least 2.
    assert p._lane_threads(2) == 2
    assert (
        p.to_torch("cpu", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=5)))._worker_threads()
        == 5
    )


def test_tune_thread_grid_relative_to_cores(monkeypatch, tmp_path):
    from forebay import tuning

    monkeypatch.setattr(tuning, "cores", lambda: 16)
    import forebay as fb

    g = tuning.default_grid(
        fb.Pipeline(fb.Plan(fb.Dataset(str(tmp_path)), global_batch_size=2), fb.Image()).transform(
            fb.RandomResizedCrop(64), fb.HFlip()
        )
    )
    assert g["loader.threads"] == [8, 12, 16, 24]


def test_stated_cores_are_the_process_share(monkeypatch, tmp_path):
    # Detected cores are divided among the GPUs a rank sees, but cores stated with limits() are
    # already this process's share: 2 GPUs and 2 stated cores give 2 decode threads, not 1.
    from test_dlpack import _folder

    import forebay
    from forebay import _forebay

    _folder(tmp_path)
    ds = forebay.index.files(str(tmp_path / "idx"), str(tmp_path / "img" / "**" / "*.jpg")).dataset
    monkeypatch.setattr(_forebay, "cuda_device_count", lambda: 2, raising=False)
    p = forebay.Pipeline(
        forebay.Plan(ds, global_batch_size=8, seed=0, world_size=2, rank=0), forebay.Image()
    ).transform(forebay.RandomResizedCrop(32), forebay.HFlip())
    object.__setattr__(p, "_device", "cuda:0")
    # Detected: shared by the GPUs' ranks.
    assert p._process_cores() == max(1, host.cores() // 2)
    host.limits(cores=2)
    assert host.stated_cores() == 2 and p._process_cores() == 2
