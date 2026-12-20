# Codec Avatars decoder input: AVA-256 SingleCaptureDataset

Canonical: the official `SingleCaptureDataset` (facebookresearch/ava-256; reference.py builds it):
per (frame, camera) the camera image and the average texture (AVIF in per-camera zips, decoded
with pillow-avif), the registered mesh vertices (PLY), head pose and the camera's calibration in
head coordinates; a torch DataLoader with its `none_collate_fn` (samples it cannot load are
dropped).

Data: one capture (20230405--1635--AAN112, 8 cameras), fetched from the public bucket
(`urls.txt`); `prepare.py` indexes the zips in place (members are read by range, nothing
extracted). The published zips are complete; each camera simply lacks 0-7 of the 5,022 listed
frames (5,015-5,022 members per camera), as upstream: the official loader drops those samples,
forebay's index lists only the frames present.

forebay: image engines over the zip members (AVIF: libdav1d + YUV -> RGB), the texture as a second
image column, vertices / pose / calibration as tensor columns; primed + tuned for the pipeline.

Check (`python zoo/ava256/check.py CAPTURE_DECODER_DIR INDEX_DIR`): every (frame, camera) once per
epoch; camera image vs the official loader (mean < 0.2 levels); texture (max <= 5 levels); mesh
vertices, head pose, camera rotation / position and focal / principal point equal.

Gaps:
- OPEN: AVIF decodes on the CPU (libdav1d); NVDEC AV1 (Ampere+) could decode it on the GPU.
- YUV -> RGB in float vs libyuv's fixed point: within 1 level on all but ~0.01% of pixels (<= 4).
