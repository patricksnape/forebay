"""Throughput, ASR training input (LibriSpeech train-clean-100, 16 kHz waveforms, duration-budget
batches of 200 s): Lhotse's own stack (prepare_librispeech manifests, DynamicBucketingSampler with
its 10 duration bins, a map-style dataset collating the cuts' audio with collate_audio, DataLoader
batch_size=None; best num_workers) vs forebay's audio engine (FLAC decode, the same bins as buckets,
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
import reference_optimized as O  # noqa: E402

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


def sampler(cuts):
    """epoch -> Lhotse's sampler of that epoch (the duration bins estimated once)."""
    from lhotse.dataset.sampling.dynamic_bucketing import DynamicBucketingSampler, estimate_duration_buckets

    bins = estimate_duration_buckets(cuts, num_buckets=10)
    return lambda epoch: DynamicBucketingSampler(cuts, max_duration=MAXD, num_buckets=10, shuffle=True, seed=epoch,
                                                 buffer_size=20000, duration_bins=bins)


def original(workers, prefetch, sampler_for):
    def gen():
        epoch = 0
        while True:
            dl = torch.utils.data.DataLoader(Waves(), sampler=sampler_for(epoch), batch_size=None,
                                             num_workers=workers, pin_memory=True, prefetch_factor=prefetch)
            for audio, lens in dl:
                yield audio.cuda(non_blocking=True), lens
            epoch += 1
    return gen()


def forebay_run(pipe):
    def gen():
        it = pipe.to_torch("cuda:0").steps()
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
    epochs = sampler(cuts)
    up, up_set = _bench.best_loader(_bench.UPSTREAM, lambda w, p: original(w, p, epochs), warm=6)
    opt, opt_set = _bench.best_loader(_bench.OPTIMIZED, lambda w, p: O.loader(epochs, w, p), warm=6)
    fbp = L.pipeline(uri, edges, MAXD)
    tuned = _bench.tuned(fbp)
    _bench.compare("asr_lhotse", {_bench.UPSTREAM: up, _bench.OPTIMIZED: opt, _bench.DEFAULT: forebay_run(fbp),
                                  _bench.TUNED: forebay_run(tuned)}, warm=10,
                   settings={_bench.UPSTREAM: up_set, _bench.OPTIMIZED: opt_set},
                   missing={_bench.PRIMED: "priming does not change audio"})
    _bench.profile("asr_lhotse", "forebay default", fbp)
    _bench.profile("asr_lhotse", "forebay tuned", tuned)
