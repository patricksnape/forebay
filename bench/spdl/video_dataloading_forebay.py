"""SPDL's examples/video_dataloading.py (v0.8.1) with forebay: every frame of each video, squashed
to 222 x 222, one video per batch (fixed shape: frames past the video's end are padding with
batch['frame'] == -1), storage order; the loop counts frames as their benchmark() does.

    python bench/spdl/video_dataloading_forebay.py --dataset LANCE_URI [--check 16] [--decode nvdec|cpu]

--check N compares N videos with SPDL's own NVDEC decode of the same files (the example's --nvdec
path: demux + decode_packets_nvdec, 222 x 222 squash): frame counts and numbers must match; pixel
differences are reported. (SPDL's CPU path letterboxes: scale force_original_aspect_ratio=decrease
+ pad; forebay video has no letterbox yet.)
"""
import argparse
import time

import numpy as np
import forebay as fb


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--decode", default="nvdec", choices=["nvdec", "cpu", "hybrid"])
    ap.add_argument("--check", type=int, default=0)
    ap.add_argument("--max-videos", type=int, default=None)
    a = ap.parse_args(argv)
    ds = fb.Dataset(a.dataset)
    attrs = fb.attributes(ds)
    max_frames = int(np.nanmax(attrs["frames"])) + 2
    pipe = (fb.Pipeline(fb.Plan(ds, global_batch_size=1, shuffle=fb.Shuffle.NONE,
                                units=fb.Clips(frames=max_frames, whole=True)), fb.Video(decode=a.decode)).transform(fb.Resize((222, 222)))
            .to_torch("cuda:0"))
    n_videos = a.max_videos or attrs.rows
    if a.check:
        import spdl.io
        import torch

        _, paths = fb.annotations.row_keys(ds)
        cfg = spdl.io.cuda_config(device_index=0, allocator=(torch.cuda.caching_allocator_alloc,
                                                             torch.cuda.caching_allocator_delete))
        diffs = []
        for k, (_, b) in enumerate(pipe.steps()):
            r = b["row"][0]
            # SPDL's --nvdec path (squash, as forebay); its CPU path letterboxes (fit + black bars).
            p = spdl.io.demux_video(paths[r])
            ref = spdl.io.to_torch(spdl.io.decode_packets_nvdec(
                p, device_config=cfg, scale_width=222, scale_height=222, pix_fmt="rgb"))[:, :3].permute(0, 2, 3, 1).cpu()
            fr = b["frame"][0]
            valid = int((fr >= 0).sum())
            assert valid == len(ref), f"row {r}: forebay {valid} frames, SPDL {len(ref)}"
            assert fr[:valid].tolist() == list(range(valid)), f"row {r}: frame numbers {fr[:valid].tolist()[:8]}..."
            got = b["video"][0, :valid].permute(0, 2, 3, 1).cpu()  # [T, H, W, C] like SPDL's
            diffs.append((got.float() - ref.float()).abs().mean().item())
            if k + 1 == a.check:
                break
        print(f"check: {a.check} videos, frame counts and numbers == SPDL; mean |pixel diff| {np.mean(diffs):.2f}/255")
        return
    t0 = time.monotonic()
    frames = videos = 0
    for _, b in pipe.steps():
        frames += int((b["frame"][0] >= 0).sum())
        videos += 1
        if videos >= n_videos:
            break
    b["video"].sum().item()
    el = time.monotonic() - t0
    print(f"forebay ({a.decode}): {videos} videos, {frames} frames in {el:.2f} s; FPS={frames / el:.1f}")


if __name__ == "__main__":
    main()
