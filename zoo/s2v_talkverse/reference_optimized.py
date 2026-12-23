"""TalkVerse's clips from a leaner torch loader: torchcodec decodes only the clip's frames (the dataset class decodes
the whole video to PIL images), uint8 frames cross to the GPU, which resizes, crops and scales them to [0, 1]. The
draws, the audio's steps and the embedding are TalkVerse's; its other outputs are not made."""
import os
import random

import av
import numpy as np
import torch
import torchvision.transforms.v2.functional as TF

import reference as R

FRAMES = R.NUM_FRAMES + R.MOTION


class Clips(torch.utils.data.Dataset):
    def __init__(self, ds, threads=2):
        """`ds`: TalkVerse's dataset, for its rows and buckets."""
        import torchaudio

        self.ds, self.threads, self.resample = ds, threads, torchaudio.transforms.Resample(44100, 16000)

    def __len__(self):
        return len(self.ds)

    def audio(self, path, start):
        with av.open(path) as c:
            rate = c.streams.audio[0].rate
            x = torch.from_numpy(np.concatenate([f.to_ndarray() for f in c.decode(audio=0)], axis=1)).float().mean(0)
        assert rate == 44100, rate  # (this dataset's; TalkVerse builds a resampler per sample)
        x = self.resample(x)
        at, n = int(start / R.FPS * 16000), int((FRAMES - 1) / R.FPS * 16000)
        x = x[at:at + n]
        return torch.nn.functional.pad(x, (0, n - len(x)), value=float(x[-1]))

    def __getitem__(self, i):
        from torchcodec.decoders import VideoDecoder

        while True:
            rel = self.ds.data_list[i]["video_path"]
            path = os.path.join(self.ds.base_path, rel)
            dec = VideoDecoder(path, num_ffmpeg_threads=self.threads)
            last = len(dec) - FRAMES - R.MARGIN
            if last >= 0:
                break
            i = random.randint(0, len(self) - 1)
        start = random.randint(0, last)
        cond = random.choice(range(start, start + FRAMES)) - start
        name = os.path.splitext(os.path.basename(rel))[0]
        context = torch.load(os.path.join(self.ds.text_embedding_path, f"{name}.pt"), weights_only=True).squeeze(0)
        return dec.get_frames_in_range(start, start + FRAMES).data, self.audio(path, start), context, cond


def finish(ds, frames, audio, context, cond):
    """TalkVerse's batch of one from a sample: its bucket's resize to cover and centre crop, on the GPU."""
    h, w = frames.shape[-2:]
    table = ds.buckets[ds.size_bucket]
    th, tw = table[min(table, key=lambda k: abs(float(k) - h / w))][0]
    s = max(tw / w, th / h)
    size = [round(h * s), round(w * s)]
    frames = frames.cuda(non_blocking=True)
    video = torch.empty((1, len(frames), 3, th, tw), device="cuda")
    for k in range(0, len(frames), 16):  # (in parts: a whole clip in float is GBs)
        x = TF.center_crop(TF.resize(frames[k:k + 16], size, antialias=True), [th, tw])
        torch.div(x, 255, out=video[0, k:k + 16])
    return {"video": video, "audio": audio[None].cuda(non_blocking=True),
            "context": context[None].cuda(non_blocking=True), "input_image": video[:, cond]}


def loader(ds, workers, prefetch):
    order = torch.utils.data.RandomSampler(ds, num_samples=1000 * len(ds))
    for sample in torch.utils.data.DataLoader(Clips(ds), batch_size=None, sampler=order, num_workers=workers,
                                              pin_memory=True, prefetch_factor=prefetch, in_order=False):
        yield finish(ds, *sample)
