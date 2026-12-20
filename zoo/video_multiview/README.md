# Video test-time multi-view: mmaction2 / VideoMAE (K400)

Canonical (mmaction2, ported in reference.py): SampleFrames(clip_len 16, frame_interval 4,
num_clips 5, test_mode) puts clips at the centres of equal parts of the frames; Resize(-1, 224) +
ThreeCrop(224) gives 3 square crops (first, last, centre along the long side); 15 views per video,
scores averaged.

forebay: `forebay.Clips(frames=16, stride=4, per_row=5, align=forebay.Align.EVEN, views=forebay.ThreeCrop(224))`
makes the views the plan's samples (each clip at the centre of its part, with its crop box), counted from the
manifest. `Plan(shuffle=forebay.Shuffle.NONE, global_batch_size=k * 15, units=...)` +
`forebay.Pipeline(plan, forebay.Video()).transform(forebay.Resize((224, 224)))` then puts whole videos in each
batch, grouped by `batch["row"]`; `batch["view"]` is `clip * 3 + crop`.

Check (`python zoo/video_multiview/check.py K400_INDEX`, the mp4s indexed in place; 20 videos, 300 views):
| | result |
|---|---|
| frame numbers == mmaction's frame indices | 300 / 300 |
| crop boxes == ThreeCrop (source pixels) | 300 / 300 |
| batches hold whole videos | 10 / 10 |
| pixels vs decord + cv2 resize + crop | mean 1.26, worst 1.43 uint8 levels |

Gaps:
- FIXED (gap I): multi-view eval needs no new sampler, only units: `Clips(per_row=, align=forebay.Align.EVEN,
  views=)`. Each clip spans exactly ((frames - 1) * stride + 1) / fps, so the planner has no slack to draw a
  start in.
- OPEN (small): clips running past a short video's end: mmaction loops to the start, forebay
  repeats the last frame (frame -1).
- OPEN (small): forebay crops then resizes on the GPU; mmaction resizes the whole frame (cv2
  bilinear) then crops. The pixels are equal up to interpolation.
