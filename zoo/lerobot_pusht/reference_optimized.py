"""LeRobot's pusht input as fast as torch and torchcodec make it: a worker gets a whole batch of indices
(`__getitems__`) and asks its open decoder for all of the batch's frames in one call, which decodes them in file
order; the table rows are gathered for the batch at once. The same rows, frames and padding flags as reference.item."""
import numpy as np
import reference as R
import torch


class Batches(torch.utils.data.Dataset):
    def __init__(self, d, video):
        self.d, self.video, self.decoder = d, video, None
        spans = np.array([d["episodes"][int(e)] for e in d["episode"]])  # (first row, end row, video start) per row
        self.start, self.end, self.offset = spans[:, 0].astype(int), spans[:, 1].astype(int), spans[:, 2]
        self.deltas = {k: np.array(v) for k, v in R.delta_indices(R.DELTAS).items()}

    def __len__(self):
        return len(self.d["episode"])

    def __getitems__(self, idx):
        if self.decoder is None:
            from torchcodec.decoders import VideoDecoder

            self.decoder = VideoDecoder(self.video, seek_mode="approximate", num_ffmpeg_threads=1)
        i = np.asarray(idx)[:, None]
        rows, pad = {}, {}
        for k, delta in self.deltas.items():
            q = i + delta
            rows[k] = np.clip(q, self.start[i], self.end[i] - 1)
            pad[k] = q != rows[k]
        at = self.offset[i] + self.d["timestamp"][rows["observation.image"]]
        frames = np.rint(at * self.decoder.metadata.average_fps).astype(int)
        got = self.decoder.get_frames_at(indices=frames.ravel().tolist())
        if (np.abs(got.pts_seconds.numpy() - at.ravel()) > 1e-4).any():
            raise RuntimeError("a decoded frame is not at its row's timestamp")
        return (got.data.view(*frames.shape, *got.data.shape[1:]),
                torch.from_numpy(self.d["state"][rows["observation.state"]]),
                torch.from_numpy(self.d["action"][rows["action"]]), torch.from_numpy(pad["action"]))


def as_is(batch):
    return batch


def loader(d, video, batch, workers, prefetch):
    dl = torch.utils.data.DataLoader(Batches(d, video), batch_size=batch, shuffle=True, num_workers=workers,
                                     prefetch_factor=prefetch, pin_memory=True, drop_last=True,
                                     persistent_workers=True, collate_fn=as_is)
    while True:
        for b in dl:
            img, state, action, pad = (x.cuda(non_blocking=True) for x in b)
            yield img.float().div_(255), state, action, pad
