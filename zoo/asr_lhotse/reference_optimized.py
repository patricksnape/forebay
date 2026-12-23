"""Lhotse's duration-bucketed batches as fast as torch and soundfile make them: Lhotse's sampler, with each batch's
FLAC files read as int16 straight into its padded array and scaled to float on the GPU."""
import numpy as np
import torch


class Waves(torch.utils.data.Dataset):
    """The sampler yields a CutSet per batch, each cut a whole one-channel file."""

    def __getitem__(self, cuts):
        import soundfile

        cuts = list(cuts)
        lengths = torch.tensor([c.num_samples for c in cuts], dtype=torch.int32)
        out = np.zeros((len(cuts), int(lengths.max())), np.int16)
        for o, c, n in zip(out, cuts, lengths.tolist()):
            soundfile.read(c.recording.sources[0].source, dtype="int16", out=o[:n])
        return torch.from_numpy(out), lengths


def loader(sampler_for, workers, prefetch):
    """`sampler_for(epoch)`: Lhotse's sampler of one epoch."""
    epoch = 0
    while True:
        dl = torch.utils.data.DataLoader(Waves(), sampler=sampler_for(epoch), batch_size=None, num_workers=workers,
                                         prefetch_factor=prefetch, pin_memory=True)
        for audio, lengths in dl:
            yield audio.cuda(non_blocking=True).float().div_(32768), lengths
        epoch += 1
