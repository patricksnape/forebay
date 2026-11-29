"""Throughput, ASR training input (LibriSpeech train-clean-100, 16 kHz waveforms, duration-budget
batches of 200 s): Lhotse's own stack (prepare_librispeech manifests, DynamicBucketingSampler with
its 10 duration bins, a map-style dataset collating the cuts' audio with collate_audio, DataLoader
batch_size=None; best num_workers) vs forebay's audio lane (FLAC decode, the same bins as buckets,
Budget(200 s padded)). Both deliver float32 [B, T] padded waveforms + lengths on the GPU; samples/s
counts utterances.
python zoo/asr_lhotse/bench.py LIBRISPEECH_LANCE LIBRISPEECH_DIR (the directory holding LibriSpeech/)"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import _bench  # noqa: E402
import forebay_loader as L  # noqa: E402
import reference as R  # noqa: E402

uri, corpus = sys.argv[1:3]
MAXD = 200.0


class Waves(torch.utils.data.Dataset):
    """Lhotse's map-style pattern: the sampler yields a CutSet per batch; the dataset collates it."""

    def __getitem__(self, cuts):
        from lhotse.dataset.collation import collate_audio

        audio, lens = collate_audio(cuts)
        return audio, lens


def lhotse_cuts():
    from lhotse import CutSet
    from lhotse.recipes import prepare_librispeech

    man = os.path.join(corpus, "lhotse-manifests")
    m = prepare_librispeech(os.path.join(corpus, "LibriSpeech"), dataset_parts="train-clean-100", output_dir=man,
                            num_jobs=8)["train-clean-100"]
    return CutSet.from_manifests(recordings=m["recordings"], supervisions=m["supervisions"])


def canonical(workers, cuts):
    from lhotse.dataset.sampling.dynamic_bucketing import DynamicBucketingSampler, estimate_duration_buckets

    def gen():
        epoch = 0
        while True:
            s = DynamicBucketingSampler(cuts, max_duration=MAXD, num_buckets=10, shuffle=True, seed=epoch,
                                        buffer_size=20000, duration_bins=estimate_duration_buckets(cuts, num_buckets=10))
            dl = torch.utils.data.DataLoader(Waves(), sampler=s, batch_size=None, num_workers=workers,
                                             pin_memory=True, persistent_workers=False)
            for audio, lens in dl:
                yield audio.cuda(non_blocking=True), lens
            epoch += 1
    return gen()


def forebay_run(pipe):
    def gen():
        it = iter(pipe.to_torch("cuda:0"))
        try:
            for _, b in it:
                _bench._check(b)
                yield b["audio"], b["length"]
        finally:
            it.close()
    return gen


if __name__ == "__main__":
    cuts = lhotse_cuts()
    edges = R.edges([c.duration for c in cuts], 10)
    _bench.warm(os.path.join(corpus, "LibriSpeech", "train-clean-100"), uri)
    w, _ = _bench.best_workers(lambda w: canonical(w, cuts), options=(4, 8, 12), batches=30, warm=6)
    fbp = L.pipeline(uri, edges, MAXD)
    import forebay

    rep = forebay.tune(fbp)
    print(f"  tuned: {rep.tuning}")
    tuned = fbp.tuned(rep.tuning)
    _bench.compare("asr_lhotse", {f"Lhotse DynamicBucketingSampler + collate_audio (workers {w})": lambda: canonical(w, cuts),
                                  "forebay (audio lane, budget batches)": forebay_run(fbp),
                                  "forebay tuned": forebay_run(tuned)}, batches=100, warm=10)
    _bench.profile("asr_lhotse", "forebay", fbp)
    _bench.profile("asr_lhotse", "forebay tuned", tuned)
