"""SPDL's examples/image_dataloading.py (v0.8.1) with forebay: decode, fit each whole image inside
224 x 224 with black bars (as SPDL's load_image_batch), batch 32 on the GPU, in storage order; the loop only counts frames (their benchmark()).
One process (SPDL's --num-workers=1).

    python bench/spdl/image_dataloading_forebay.py --dataset LANCE_URI [--max-samples N] [--threads 16]

SPDL's own script on the same files, in the same order:
    python $SPDL/examples/image_dataloading.py --input-flist FLIST --prefix '' --num-workers 1 ...
"""
import argparse
import time

import forebay as fb


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--resize", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--no-dct", action="store_false", dest="dct", help="decode at full resolution, as SPDL does")
    ap.add_argument("--squash", action="store_false", dest="letterbox",
                    help="squash instead of SPDL's letterbox (fit inside 224 x 224 + black bars)")
    a = ap.parse_args(argv)
    pipe = (fb.Pipeline(fb.Plan(fb.Dataset(a.dataset), global_batch_size=a.batch_size, shuffle=fb.Shuffle.NONE))
            .image(resize_on=a.resize, dct_scaling=a.dct)
            .transform(fb.Resize((224, 224), fit=fb.Fit.CONTAIN if a.letterbox else fb.Fit.SQUASH)).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=a.threads))))
    n_max = a.max_samples or fb._forebay.ImagePlanner(a.dataset, a.batch_size).len
    t0 = time.monotonic()
    frames = batches = 0
    for _, b in pipe:
        frames += b["image"].shape[0]
        batches += 1
        if frames >= n_max:
            break
    b["image"].sum().item()  # the last batch is on the GPU
    el = time.monotonic() - t0
    print(f"elapsed={el:.2f}, total_frames={frames}, total_batches={batches}; FPS={frames / el:.2f}")


if __name__ == "__main__":
    main()
