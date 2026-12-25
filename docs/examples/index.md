# Examples

Start with [a complete training loop](train.md). The script trains and evaluates
a model on the [example images](../getting-started/first-pipeline.md), saves a
checkpoint partway through an epoch and resumes from it. You can run it on the
CPU or a GPU.

## Compare loaders

Each example below pairs a training recipe’s original loader with a Forebay
pipeline. The examples compare outputs directly when both loaders are deterministic.
For random transforms, they compare distributions. To run a check from the repository
root, use `python zoo/<entry>/check.py <dataset>`. Each page lists the data you need.

The last two columns show how fast Forebay delivers batches relative to the original
loader. "As-is" reads the data in place with the default settings, unless the entry says
otherwise. "Optimised" names what changed: [priming](../concepts/priming.md),
[tuning](../concepts/tuning.md) or a different pipeline.

Every figure compares Forebay with the loader the project ships, not with the fastest
loader you could write in PyTorch. The figures for lerobot_pusht, av2_cbgs and
detection_lvis are [too high](../performance/index.md), because they were measured against
slower ports of the original loaders than the zoo has now.
Unless the table names another machine, the measurements used an A100-SXM4
with 16 CPU cores. See [Performance](../performance/index.md) for the benchmark method.

| Example | Original loader | Forebay features | As-is | Optimised |
|---|---|---|---|---|
| [cinic10_lance](cinic10_lance.md) | lance-deeplearning-recipes CINIC-10 | an existing Lance dataset read in place ([`Image`][forebay.Image], [`Fields`][forebay.Fields]) | x4.1 | x4.2 (primed, tuned) |
| [flickr8k_clip](flickr8k_clip.md) | lance-deeplearning-recipes CLIP on Flickr8k | an existing Lance dataset in place, [`forebay.text.Longest`][forebay.text.Longest] over a list of captions, [`forebay.text.Tokenizer`][forebay.text.Tokenizer] | x7.4 | x8.6 (primed, tuned) |
| [metric_learning](metric_learning.md) | pytorch-metric-learning MPerClassSampler | [`Balance`][forebay.Balance], [`PerBatch`][forebay.PerBatch], [`StorageWindow`][forebay.StorageWindow] plans | x11.1 | x12.6 (primed, tuned) |
| [ssl_dinov2](ssl_dinov2.md) | DINOv2 multi-crop transform and block masks | ten crops of one decode ([`Image(random_group=)`][forebay.Image]), [`RandomSolarize`][forebay.RandomSolarize], [`Pipeline.block_masks`][forebay.Pipeline.block_masks] | x22.9 (Ryzen 5 3600) | x25.8 (primed, tuned; Ryzen 5 3600) |
| [scenes_vggt](scenes_vggt.md) | VGGT's scenes of 2 to 24 posed frames with depth | [`RandomRows`][forebay.RandomRows], [`RandomSize`][forebay.RandomSize], crops at a [`Point`][forebay.Point], depth maps and cameras that follow | x38.3 (Ryzen 5 3600) | x63.4 (primed, tuned; Ryzen 5 3600) |
| [detection_lvis](detection_lvis.md) | detectron2 repeat-factor sampling, aspect grouping, ResizeShortestEdge | [`RepeatFactor`][forebay.RepeatFactor], [`Homogeneous`][forebay.Homogeneous], short-edge resize on a per-batch canvas, box and polygon transforms | x8.9 | x11.4 (primed, tuned) |
| [clip_wds](clip_wds.md) | open_clip webdataset | [`forebay.Text`][forebay.Text], [`Tokenizer`][forebay.text.Tokenizer], [`Choice`][forebay.text.Choice], tar shards in place | x4.7 | x14.8 (primed, tuned) |
| [medical_monai](medical_monai.md) | MONAI RandCropByPosNegLabeld | [`Patches`][forebay.Patches] with [`Foreground`][forebay.Foreground], background above an image threshold | x74.3 (ingested volumes) | x65.5 (window plan) |
| [flow_raft](flow_raft.md) | RAFT FlowAugmentor | asymmetric [`ColorJitter`][forebay.ColorJitter], [`Occlude`][forebay.Occlude] on chosen columns, vector-field targets | x11.1 | x14.9 (primed, tuned) |
| [video_multiview](video_multiview.md) | mmaction2 5 clips x 3 crops | [`Clips`][forebay.Clips] with [`ThreeViews`][forebay.ThreeViews], [`Video`][forebay.Video], hybrid decode | x0.5 | x1.7 (ingested, decoded pool, hybrid decoding) |
| [image_cls_timm](image_cls_timm.md) | timm RandAugment + RandomErasing + Mixup / CutMix | [`RandAugment`][forebay.RandAugment], [`RandomErasing`][forebay.RandomErasing], [`Pipeline.mixup`][forebay.Pipeline.mixup] | x7.3 | x14.1 (primed, tuned) |
| [sd_kohya](sd_kohya.md) | kohya sd-scripts buckets, repeats, captions | aspect buckets, cover crop, integer repeats, [`CaptionDropout`][forebay.text.CaptionDropout], [`TagShuffle`][forebay.text.TagShuffle], [`TagDropout`][forebay.text.TagDropout] | x9.3 | x10.5 (primed, tuned) |
| [faces_star](faces_star.md) | STAR on 300VW | video face-track units with boxes, [`HFlip`][forebay.HFlip] with landmark pairs, normal [`RandomAffine`][forebay.RandomAffine], point targets | x2.1 | x16.5 (STAR's JPEG frames instead of the videos) |
| [landmarks_rwsa](landmarks_rwsa.md) | STAR / RwSa AlignmentDataset on WFLW | [`Clips`][forebay.Clips] box crops, [`Heatmaps`][forebay.Heatmaps], [`BoxBlur`][forebay.BoxBlur], [`RandomNoise`][forebay.RandomNoise], [`RandomGamma`][forebay.RandomGamma] | x19.3 | x21.2 (tuned) |
| [asr_lhotse](asr_lhotse.md) | Lhotse DynamicBucketingSampler | [`Budget`][forebay.Budget] batching (variable batch size), [`Audio`][forebay.Audio] | x3.7 | x4.2 (tuned) |
| [s2v_talkverse](s2v_talkverse.md) | TalkVerse speech-to-video (Wan2.2-S2V style) | aspect buckets with crop boxes, [`ClipAudio`][forebay.ClipAudio] in sync with the frames, a whole-row [`Tensor`][forebay.Tensor] with the clip | x12.1 | x12.3 (primed, CPU decoding) |
| [t2v_wan](t2v_wan.md) | musubi-tuner Wan 2.1 / 2.2 on images and videos | [`Clips`][forebay.Clips] frame-count tiers, [`Buckets`][forebay.Buckets] with a batch size per key, a [`Tensor`][forebay.Tensor] whose shape varies with the key | x30 (Ryzen 5 3600) | |
| [lerobot_pusht](lerobot_pusht.md) | LeRobot v3 delta_timestamps | AV1 video in place, [`Clips`][forebay.Clips] anchored at rows and clamped to episodes, [`RowOffsets`][forebay.RowOffsets], several video columns | x24.7 | x29.4 (tuned) |
| [av2_cbgs](av2_cbgs.md) | mmdet3d CBGS | [`Balance`][forebay.Balance] with summed class shares, seven image sources, [`RowOffsets`][forebay.RowOffsets] | x5.5 | |
| [ava256](ava256.md) | AVA-256 SingleCaptureDataset | AVIF decode, zip members in place, tensor columns | x35.3 | x141.6 (primed, tuned) |
| [detection_yolo](detection_yolo.md) | ultralytics Mosaic + RandomPerspective + RandomHSV + RandomFlip | [`Pipeline.mosaic`][forebay.Pipeline.mosaic], [`source_rows`][forebay.source_rows] | x2.0 | x5.4 (primed, tuned) |
| [mnist_from_loader](mnist_from_loader.md) | PyTorch MNIST example | [`forebay.ingest.from_loader`][forebay.ingest.from_loader] for a format no source reads | x4.1 (Ryzen 5 3600) | |
| [lm_nanogpt](lm_nanogpt.md) | nanoGPT `get_batch` | [`TokenWindows`][forebay.TokenWindows] and [`Tokens`][forebay.Tokens] on nanoGPT's `train.bin` in place | x2.6 (Ryzen 5 3600) | |
| [lm_megatron](lm_megatron.md) | Megatron-Core `GPTDataset` | a Megatron shard in place, [`Documents`][forebay.Documents] position ids, the end-of-document loss mask | x3.4 (Ryzen 5 3600) | |
| [sft_trl](sft_trl.md) | TRL `SFTTrainer` packing | [`forebay.ingest.tokenize`][forebay.ingest.tokenize] with completion masks, [`DocumentPacking`][forebay.DocumentPacking] | x3.9 (Ryzen 5 3600) | |
| [vlm_llamafactory](vlm_llamafactory.md) | LlamaFactory fine-tuning data for Qwen2.5-VL | [`forebay.ingest.Chat`][forebay.ingest.Chat] conversations with images, their uint8 patches ([`Patches`][forebay.Patches]) | x8.7 (Ryzen 5 3600) | x14.6 (primed, tuned; Ryzen 5 3600) |

In [video_multiview](video_multiview.md), Forebay initially runs more slowly than
the original loader because it decodes the clip separately for each view. Reusing
decoded frames makes it 1.2 times as fast as decord. Combining CPU and GPU decoding
increases that to 1.7 times as fast.
