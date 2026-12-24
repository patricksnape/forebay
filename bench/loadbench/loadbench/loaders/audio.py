"""W5 audio: LibriSpeech train-clean-100 (16 kHz FLAC utterances, 1-25 s) to GPU waveform batches.

Baselines: NeMo's AudioToCharDataset (the canonical ASR loader: soundfile decode per item in DataLoader
workers, pad-to-longest collate) and a plain DataLoader (soundfile + pad collate). Both optionally
with duration bucketing (batches drawn from sorted chunks, as NeMo's semi-sorted / Lhotse
bucketing do). forebay: the audio lane, unbucketed or with duration buckets.
Yields (audio float32 [B, T] on the GPU, lengths [B]).
"""
import random

LIBRI = "/home/psnape/.cache/claude-scratch/datasets/librispeech"


_STATS = {"valid": 0, "total": 0, "clips": 0}


def _note(audio, length):
    _STATS["valid"] += int(length.sum())
    _STATS["total"] += int(audio.shape[0] * audio.shape[-1])
    _STATS["clips"] += int(audio.shape[0])
    return audio, length


def after(rec):
    """Padding share and audio seconds per second of the run (loadbench hook)."""
    if _STATS["total"]:
        rec["pad_pct"] = 100 * (1 - _STATS["valid"] / _STATS["total"])
        rec["audio_s_per_sample"] = _STATS["valid"] / 16000 / max(1, _STATS["clips"])
    print(f"padding {rec.get('pad_pct', 0):.1f}% of samples")


def _bucket_batches(durations, batch, seed=0, chunk=100):
    """Semi-sorted batches: shuffle, sort chunks of `chunk` batches by duration, batch, shuffle."""
    rng = random.Random(seed)
    idx = list(range(len(durations)))
    rng.shuffle(idx)
    out = []
    for s in range(0, len(idx), chunk * batch):
        c = sorted(idx[s:s + chunk * batch], key=lambda i: durations[i])
        out += [c[k:k + batch] for k in range(0, len(c) - batch + 1, batch)]
    rng.shuffle(out)
    return out


def nemo(manifest: str = LIBRI + "/nemo-train-clean-100.json", batch: int = 32, workers: int = 10,
         bucket: bool = False):
    """NeMo AudioToCharDataset + DataLoader (run with the nemo venv's python)."""
    import json

    import torch
    from nemo.collections.asr.data.audio_to_text import AudioToCharDataset

    labels = list(" abcdefghijklmnopqrstuvwxyz'")
    ds = AudioToCharDataset(manifest_filepath=manifest, labels=labels, sample_rate=16000, max_duration=30.0)
    kw = dict(num_workers=workers, collate_fn=ds.collate_fn, pin_memory=True, persistent_workers=True,
              prefetch_factor=4)
    if bucket:
        durs = [json.loads(line)["duration"] for line in open(manifest)]
        dl = torch.utils.data.DataLoader(ds, batch_sampler=_bucket_batches(durs, batch), **kw)
    else:
        dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, drop_last=True, **kw)
    for audio, length, _tokens, _tlen in dl:
        yield _note(audio.cuda(non_blocking=True), length)


class _SoundfileSet:
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import soundfile as sf
        import torch

        a, _ = sf.read(self.paths[i], dtype="float32")
        return torch.from_numpy(a)


def _pad(items):
    import torch

    n = torch.tensor([len(a) for a in items])
    out = torch.zeros(len(items), int(n.max()))
    for k, a in enumerate(items):
        out[k, :len(a)] = a
    return out, n


def torch_soundfile(manifest: str = LIBRI + "/nemo-train-clean-100.json", batch: int = 32, workers: int = 10,
                    bucket: bool = False):
    """Plain DataLoader: soundfile decode per item, pad-to-longest collate."""
    import json

    import torch

    rows = [json.loads(line) for line in open(manifest)]
    ds = _SoundfileSet([r["audio_filepath"] for r in rows])
    kw = dict(num_workers=workers, collate_fn=_pad, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    if bucket:
        dl = torch.utils.data.DataLoader(ds, batch_sampler=_bucket_batches([r["duration"] for r in rows], batch), **kw)
    else:
        dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, drop_last=True, **kw)
    for audio, length in dl:
        yield _note(audio.cuda(non_blocking=True), length)


def forebay(uri: str = LIBRI + "/lance-train-clean-100", batch: int = 32, threads: int = 8,
            buckets=None, endpoint: str | None = None):
    """forebay's audio lane (FLAC decoded in Rust, pinned staging, padded on the GPU)."""
    import forebay as fb

    batching = fb.Buckets(seconds=buckets) if buckets else None
    pipe = (fb.Pipeline(fb.Plan(fb.Dataset(uri, endpoint=endpoint), global_batch_size=batch, batching=batching),
                        fb.Audio(rate=16000)).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=threads))))
    for _, b in pipe.steps():
        yield _note(b["audio"], b["length"])
