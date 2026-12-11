# Video test-time multi-view: mmaction2 / VideoMAE (K400)

Canonical (mmaction2, ported in reference.py): SampleFrames(clip_len 16, frame_interval 4,
num_clips 5, test_mode) puts clips at the centres of equal parts of the frames; Resize(-1, 224) +
ThreeCrop(224) gives 3 square crops (first, last, centre along the long side); 15 views per video,
scores averaged.

forebay: `forebay.UnitTable.multiview(ds, clips=5, crops=3, frames=16, stride=4, short=224)` builds the
views as units (each exactly one clip long, with its crop box). `Plan(shuffle=forebay.Shuffle.NONE,
global_batch_size=k * 15, units=...)` + `.video(frames=16, stride=4, crop=forebay.VideoCrop.UNITS).transform(forebay.Resize((224, 224)))` then puts whole
videos in each batch, grouped by `batch["row"]`.

Check (`python zoo/video_multiview/check.py K400_LANCE`, 20 videos, 300 views):
| | result |
|---|---|
| frame numbers == mmaction's frame indices | 300 / 300 |
| crop boxes == ThreeCrop (source pixels) | 300 / 300 |
| batches hold whole videos | 10 / 10 |
| pixels vs decord + cv2 resize + crop | mean 1.26, worst 1.43 uint8 levels |

Gaps:
- FIXED (gap I): multi-view eval needed no new sampler, only units. `UnitTable.multiview` builds
  them. Units must be exactly the clip's length, ((frames - 1) * stride + 1) / fps; a longer unit
  lets the planner draw a start inside it, and the first try was off by up to 3 frames.
- OPEN (small): clips running past a short video's end: mmaction loops to the start, forebay
  repeats the last frame (frame -1).
- OPEN (small): forebay crops then resizes on the GPU; mmaction resizes the whole frame (cv2
  bilinear) then crops. The pixels are equal up to interpolation.
