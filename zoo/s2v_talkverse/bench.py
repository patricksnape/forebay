"""Throughput, speech-to-video training input (TalkVerse): 145-frame 720p-bucket clips with their 16 kHz audio, text
embedding and reference frame, batch 1 (TalkVerse's training batch), on the GPU.

- TalkVerse: its own dataset class (`VideoDatasetWithContextDynamicReso`) in a torch DataLoader at its best
  num_workers (TalkVerse's training uses 2; each worker holds a whole decoded video as PIL images and a float clip,
  ~2.5 GB, so more do not fit a 32 GB machine), pinned, moved to the GPU.
- forebay: the same clips decoded on the GPU (NVDEC), the audio window and the embedding read with them; the clip
  converted to float in [0, 1] on the GPU as TalkVerse delivers it, the reference frame picked from it.

- forebay primed: the same pipeline on a primed dataset (`prime_for`: H.264 at the size the buckets need, GOP
  measured for these clips; audio and embeddings carried), in PRIMED_DIR (made there if absent). Not tuned:
  `forebay.tune` tries more decoder sessions, which do not fit an 8 GB GPU with these clips.

python zoo/s2v_talkverse/bench.py DATASET_DIR TALKVERSE_REPO [PRIMED_DIR]
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import _bench  # noqa: E402
import forebay_loader as L  # noqa: E402

import forebay  # noqa: E402
import reference as R  # noqa: E402

root, repo = sys.argv[1:3]
primed_dir = sys.argv[3] if len(sys.argv) > 3 else None
KEYS = ("video", "audio", "context", "input_image")


def talkverse(workers):
    def make():
        ds = R.dataset(root, repo)
        dl = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=True, num_workers=workers, pin_memory=True,
                                         prefetch_factor=1, drop_last=True)
        for d in dl:
            yield {k: d[k].cuda(non_blocking=True) for k in KEYS}
    return make


def base(sessions: int = 1):
    return L.pipeline(os.path.join(root, "forebay"), repo, batch=1, seed=0, decode=forebay.VideoDecode.NVDEC,
                      tuning=forebay.Tuning(video=forebay.tuning.Video(sessions=sessions)))


def fb(pipe_of=base):
    def make():
        pipe = pipe_of()
        it = iter(pipe.to_torch("cuda:0"))
        try:
            for _, b in it:
                video = b["video"].float().div_(255)  # (TalkVerse's float clip in [0, 1])
                yield {"video": video, "audio": b["audio"], "context": b["context"],
                       "input_image": L.reference_frames({"video": video}), "failures": b["failures"]}
        finally:
            it.close()
    return make


w, _ = _bench.best_workers(lambda n: talkverse(n)(), options=(2, 3), batches=12, warm=2)
loaders = {f"TalkVerse dataset ({w} workers)": talkverse(w), "forebay (NVDEC)": fb()}
if primed_dir is not None:
    primed = _bench.primed(base(), primed_dir, tune=False)
    loaders["forebay primed (NVDEC)"] = fb(lambda: primed)
_bench.compare("s2v_talkverse", loaders, repeats=2, batches=24, warm=3)
