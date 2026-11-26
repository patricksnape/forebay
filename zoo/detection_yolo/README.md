# Detection: YOLO (ultralytics) Mosaic + RandomPerspective

Canonical (ultralytics 8.x data/augment.py, its own classes in check.py): Mosaic(imgsz 640): a
1280 x 1280 canvas (fill 114), centre U[320, 960), four images resized with their long side 640
(load_image) pinned around it, boxes shifted, clipped, zero-area dropped; RandomPerspective(
translate 0.1, scale 0.5, size 640): M = T S R C, cv2.warpAffine (border 114), box corners through
M, clipped, box_candidates (w, h > 2, area > 10% of the scaled box, aspect < 100).

forebay: `.image(crop="short_edge", short_edge=640, max_size=640, size_divisibility=640)` (long side
640, top-left), a `.map` with each image's boxes, `.mosaic(fb.Mosaic(imgsz=640))` (GPU canvas,
grid_sample warp with cv2's pixel convention, the same box rules), draws keyed by seed and position.

Check (`python zoo/detection_yolo/check.py LVIS_INDEX lvis_v1_val.json`, COCO val2017 + LVIS boxes):
| | result |
|---|---|
| mosaic + perspective image vs ultralytics replayed with forebay's draws | 0.0003 levels mean |
| kept boxes per image / boxes and classes | identical |
| centre / scale / translation draws | U[320, 960) / U(0.5, 1.5) / 640 x U(0.4, 0.6) |

Gaps:
- FIXED: mosaic / affine composition across samples (the survey's "mosaic / copy-paste", 4 repos):
  Pipeline.mosaic.
- OPEN: partners come from the batch (ultralytics: a buffer of recently loaded images);
  RandomHSV, CopyPaste, MixUp after the mosaic; horizontal flip of per-image box lists (the
  geometric ops take [B, N, 4] tensors, not ragged lists).
