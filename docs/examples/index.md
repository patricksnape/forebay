# Examples

Start with [A complete training loop](train.md). It is a runnable script on the toy images, on a GPU or the
CPU, with augmentation, evaluation, mixed precision, a checkpoint in the middle of an epoch, a resume, and
`explain()`. The entries below are the zoo's canonical loaders.

Each example takes a canonical data loader from another framework or paper and puts it next to the forebay
pipeline that does the same job. A check shows that the two agree: batches match exactly where both are
deterministic, and distribution tests compare them otherwise. The examples live in the repository's `zoo/`.
Run one with `python zoo/<entry>/check.py <dataset>`. Each page names the data it needs.

Every page has the same sections: what the canonical loader does, the forebay pipeline, how it is checked,
throughput, and caveats. Speed-ups are in samples/s against the canonical loader at its best `num_workers`,
on an RTX 2060 SUPER and a Ryzen 5 3600 with the data in the page cache. "As-is" is forebay on the data as it
is. "Primed + tuned" is forebay after [`prime_for`][forebay.prime_for] and [`tune`][forebay.tune].
[Performance](../performance/index.md) has the details and the method.

| example | canonical loader | forebay features it shows | speed-up as-is / primed + tuned |
|---|---|---|---|
| [cinic10_lance](cinic10_lance.md) | lance-deeplearning-recipes CINIC-10 | an existing Lance dataset read in place ([`Pipeline.image`][forebay.Pipeline.image], [`Pipeline.fields`][forebay.Pipeline.fields]) | x8.6 / x9.3 |
| [flickr8k_clip](flickr8k_clip.md) | lance-deeplearning-recipes CLIP on Flickr8k | an existing Lance dataset in place, [`forebay.Longest`][forebay.Longest] over a list of captions, [`forebay.Tokenizer`][forebay.Tokenizer] | x5.9 / x18.9 |
| [metric_learning](metric_learning.md) | pytorch-metric-learning MPerClassSampler | [`Balance`][forebay.Balance], [`PerBatch`][forebay.PerBatch], [`Window`][forebay.Window] plans | x8.1 / x12.5 |
| [detection_lvis](detection_lvis.md) | detectron2 repeat-factor sampling, aspect grouping, ResizeShortestEdge | [`RepeatFactor`][forebay.RepeatFactor], [`Homogeneous`][forebay.Homogeneous], short-edge resize on a per-batch canvas, box and polygon transforms | x8.4 / x11.7 |
| [clip_wds](clip_wds.md) | open_clip webdataset | [`Pipeline.text`][forebay.Pipeline.text], [`Tokenizer`][forebay.Tokenizer], [`Choice`][forebay.Choice], tar shards in place | x3.7 / x12.8 |
| [medical_monai](medical_monai.md) | MONAI RandCropByPosNegLabeld | [`Pipeline.patches`][forebay.Pipeline.patches], background above an image threshold | x37 / x36 (window plan) |
| [flow_raft](flow_raft.md) | RAFT FlowAugmentor | asymmetric [`ColorJitter`][forebay.ColorJitter], [`Occlude`][forebay.Occlude] on chosen columns, vector-field targets | x11.1 / x19.2 |
| [video_multiview](video_multiview.md) | mmaction2 5 clips x 3 crops | [`UnitTable.multiview`][forebay.UnitTable], [`Pipeline.video`][forebay.Pipeline.video], hybrid decode | x0.4 / x2.6 (hybrid) |
| [image_cls_timm](image_cls_timm.md) | timm RandAugment + RandomErasing + Mixup / CutMix | [`RandAugment`][forebay.RandAugment], [`RandomErasing`][forebay.RandomErasing], [`Pipeline.mixup`][forebay.Pipeline.mixup] | x8.3 / x13.1 |
| [sd_kohya](sd_kohya.md) | kohya sd-scripts buckets, repeats, captions | aspect buckets, cover crop, integer repeats, [`CaptionDropout`][forebay.CaptionDropout], [`TagShuffle`][forebay.TagShuffle], [`TagDropout`][forebay.TagDropout] | x7.5 / x15.4 |
| [faces_star](faces_star.md) | STAR on 300VW | video face-track units with boxes, [`HFlip`][forebay.HFlip] with landmark pairs, normal [`RandomAffine`][forebay.RandomAffine], point targets | x1.3 (NVDEC), x2.9 (hybrid) / x14 |
| [landmarks_rwsa](landmarks_rwsa.md) | STAR / RwSa AlignmentDataset on WFLW | [`Clips`][forebay.Clips] box crops, [`Heatmaps`][forebay.Heatmaps], [`BoxBlur`][forebay.BoxBlur], [`RandomNoise`][forebay.RandomNoise], [`RandomGamma`][forebay.RandomGamma] | x34 / x45 (tuned, not primed) |
| [asr_lhotse](asr_lhotse.md) | Lhotse DynamicBucketingSampler | [`Budget`][forebay.Budget] batching (variable batch size), [`Pipeline.audio`][forebay.Pipeline.audio] | x2.4 / x2.5 (tuned) |
| [s2v_talkverse](s2v_talkverse.md) | TalkVerse speech-to-video (Wan2.2-S2V style) | aspect buckets with crop boxes, [`Pipeline.audio`][forebay.Pipeline.audio] in sync with the frames, a whole-row [`Pipeline.tensor`][forebay.Pipeline.tensor] with the clip | x11.5 / x11.8 (primed) |
| [lerobot_pusht](lerobot_pusht.md) | LeRobot v3 delta_timestamps | AV1 video in place, [`UnitTable`][forebay.UnitTable] clamped to episodes, [`Pipeline.offsets`][forebay.Pipeline.offsets], several video columns | x30.6 / x30.5 (tuned) |
| [av2_cbgs](av2_cbgs.md) | mmdet3d CBGS | [`Balance`][forebay.Balance] with summed class shares, seven image lanes, [`Pipeline.offsets`][forebay.Pipeline.offsets] | x6.4 / not measured |
| [ava256](ava256.md) | AVA-256 SingleCaptureDataset | AVIF decode, zip members in place, tensor columns | x19 / x73 |
| [detection_yolo](detection_yolo.md) | ultralytics Mosaic + RandomPerspective + RandomHSV + RandomFlip | [`Pipeline.mosaic`][forebay.Pipeline.mosaic], [`source_rows`][forebay.source_rows] | x6.9 / x10.1 |

The video_multiview as-is figure is below the canonical loader on this machine, which has one NVDEC engine. The decoded pool and the hybrid path reverse that. [Performance](../performance/index.md) has the throughput of each entry.
