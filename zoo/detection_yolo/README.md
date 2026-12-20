# Detection: YOLO (ultralytics) Mosaic + RandomPerspective

Canonical (ultralytics 8.x data/augment.py, its own classes in check.py): Mosaic(imgsz 640): a
1280 x 1280 canvas (fill 114), centre U[320, 960), four images resized with their long side 640
(load_image) pinned around it, boxes shifted, clipped, zero-area dropped; RandomPerspective(
translate 0.1, scale 0.5, size 640), RandomHSV(0.015, 0.7, 0.4), RandomFlip(0.5): M = T S R C, cv2.warpAffine (border 114), box corners through
M, clipped, box_candidates (w, h > 2, area > 10% of the scaled box, aspect < 100).

forebay: `forebay.Pipeline(plan, forebay.Image()).transform(forebay.ResizeShortestEdge(640, max_size=640, divisibility=640))` (long side
640, top-left), a `.map` with each image's boxes and classes (`targets={"boxes": forebay.Target(forebay.Role.BOXES,
belongs_to="image"), "cls": forebay.Target(belongs_to="boxes")}`), `.mosaic(forebay.Mosaic(imgsz=640))` (GPU canvas,
grid_sample warp with cv2's pixel convention, the same box rules), draws keyed by seed and position.

Check (`python zoo/detection_yolo/check.py LVIS_INDEX lvis_v1_val.json`, COCO val2017 + LVIS boxes):
| | result |
|---|---|
| mosaic + perspective + RandomHSV + RandomFlip vs ultralytics replayed with forebay's draws | 0.0006 levels mean |
| kept boxes per image / boxes and classes | identical |
| centre / scale / translation draws | U[320, 960) / U(0.5, 1.5) / 640 x U(0.4, 0.6) |

Gaps:
- FIXED: mosaic / affine composition across samples (the survey's "mosaic / copy-paste", 4 repos):
  Pipeline.mosaic.
- FIXED: RandomHSV (OpenCV's 8-bit HSV conversion ported: RGB -> HSV exact on 200k random pixels,
  HSV -> RGB within 1 level on 0.02%; per-image LUTs as ultralytics) and RandomFlip of the image and
  its box list, in the mosaic stage (Mosaic(hsv=, fliplr=)).
- OPEN: partners come from the batch (ultralytics: a buffer of recently loaded images); CopyPaste
  and MixUp (ultralytics defaults 0).

Bench (`python zoo/detection_yolo/prepare.py LVIS_INDEX LVIS_JSON YOLO_DIR`, then
`bench.py LVIS_INDEX LVIS_JSON YOLO_DIR`): ultralytics' own build_yolo_dataset / build_dataloader
(default training hyperparameters) on the same JPEGs vs forebay as-is and primed + tuned.

- FIXED (found by the bench): the mosaic kernel located each tap's patch per channel (48 masked
  gathers a pixel; now 12) and ran its coordinates in float64 (1/32 rate on consumer GPUs): 5.2 ->
  1.2 ms per 16 x 640^2 batch (vs ultralytics: 0.0005 levels mean).
- FIXED: primes renumber rows; side tables keyed by row (these boxes) read forebay.source_rows (the
  prime's `source_row` column). Short-edge resizes prime at the largest short side / long-side cap
  (was 1.43 x the output's short side: 928 for 640).

