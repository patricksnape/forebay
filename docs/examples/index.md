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

Choose a workload to compare its loaders on the A100 or the local Ryzen desktop.
The tabs keep your machine selection as you move between examples.
[Performance](../performance/index.md#throughput) compares rates across workloads.

| Example | Original loader | Forebay features |
|---|---|---|
| [cinic10_lance](cinic10_lance.md) | lance-deeplearning-recipes CINIC-10 | an existing Lance dataset read in place ([`Image`][forebay.Image], [`Fields`][forebay.Fields]) |
| [flickr8k_clip](flickr8k_clip.md) | lance-deeplearning-recipes CLIP on Flickr8k | an existing Lance dataset in place, [`forebay.text.Longest`][forebay.text.Longest] over a list of captions, [`forebay.text.Tokenizer`][forebay.text.Tokenizer] |
| [metric_learning](metric_learning.md) | pytorch-metric-learning MPerClassSampler | [`Balance`][forebay.Balance], [`PerBatch`][forebay.PerBatch], [`StorageWindow`][forebay.StorageWindow] plans |
| [ssl_dinov2](ssl_dinov2.md) | DINOv2 multi-crop transform and block masks | ten crops of one decode ([`Image(random_group=)`][forebay.Image]), [`RandomSolarize`][forebay.RandomSolarize], [`Pipeline.block_masks`][forebay.Pipeline.block_masks] |
| [scenes_vggt](scenes_vggt.md) | VGGT's scenes of 2 to 24 posed frames with depth | [`RandomRows`][forebay.RandomRows], [`RandomSize`][forebay.RandomSize], crops at a [`Point`][forebay.Point], depth maps and cameras that follow |
| [detection_lvis](detection_lvis.md) | detectron2 repeat-factor sampling, aspect grouping, ResizeShortestEdge | [`RepeatFactor`][forebay.RepeatFactor], [`Homogeneous`][forebay.Homogeneous], short-edge resize on a per-batch canvas, box and polygon transforms |
| [clip_wds](clip_wds.md) | open_clip webdataset | [`forebay.Text`][forebay.Text], [`Tokenizer`][forebay.text.Tokenizer], [`Choice`][forebay.text.Choice], tar shards in place |
| [medical_monai](medical_monai.md) | MONAI RandCropByPosNegLabeld | [`Patches`][forebay.Patches] with [`Foreground`][forebay.Foreground], background above an image threshold |
| [flow_raft](flow_raft.md) | RAFT FlowAugmentor | asymmetric [`ColorJitter`][forebay.ColorJitter], [`Occlude`][forebay.Occlude] on chosen columns, vector-field targets |
| [video_multiview](video_multiview.md) | mmaction2 5 clips x 3 crops | [`Clips`][forebay.Clips] with [`ThreeViews`][forebay.ThreeViews], [`Video`][forebay.Video], hybrid decode |
| [image_cls_timm](image_cls_timm.md) | timm RandAugment + RandomErasing + Mixup / CutMix | [`RandAugment`][forebay.RandAugment], [`RandomErasing`][forebay.RandomErasing], [`Pipeline.mixup`][forebay.Pipeline.mixup] |
| [sd_kohya](sd_kohya.md) | kohya sd-scripts buckets, repeats, captions | aspect buckets, cover crop, integer repeats, [`CaptionDropout`][forebay.text.CaptionDropout], [`TagShuffle`][forebay.text.TagShuffle], [`TagDropout`][forebay.text.TagDropout] |
| [faces_star](faces_star.md) | STAR on 300VW | video face-track units with boxes, [`HFlip`][forebay.HFlip] with landmark pairs, normal [`RandomAffine`][forebay.RandomAffine], point targets |
| [landmarks_rwsa](landmarks_rwsa.md) | STAR / RwSa AlignmentDataset on WFLW | [`Clips`][forebay.Clips] box crops, [`Heatmaps`][forebay.Heatmaps], [`BoxBlur`][forebay.BoxBlur], [`RandomNoise`][forebay.RandomNoise], [`RandomGamma`][forebay.RandomGamma] |
| [asr_lhotse](asr_lhotse.md) | Lhotse DynamicBucketingSampler | [`Budget`][forebay.Budget] batching (variable batch size), [`Audio`][forebay.Audio] |
| [s2v_talkverse](s2v_talkverse.md) | TalkVerse speech-to-video (Wan2.2-S2V style) | aspect buckets with crop boxes, [`ClipAudio`][forebay.ClipAudio] in sync with the frames, a whole-row [`Tensor`][forebay.Tensor] with the clip |
| [t2v_wan](t2v_wan.md) | musubi-tuner Wan 2.1 / 2.2 on images and videos | [`Clips`][forebay.Clips] frame-count tiers, [`Buckets`][forebay.Buckets] with a batch size per key, a [`Tensor`][forebay.Tensor] whose shape varies with the key |
| [lerobot_pusht](lerobot_pusht.md) | LeRobot v3 delta_timestamps | AV1 video in place, [`Clips`][forebay.Clips] anchored at rows and clamped to episodes, [`RowOffsets`][forebay.RowOffsets], several video columns |
| [av2_cbgs](av2_cbgs.md) | mmdet3d CBGS | [`Balance`][forebay.Balance] with summed class shares, seven image sources, [`RowOffsets`][forebay.RowOffsets] |
| [ava256](ava256.md) | AVA-256 SingleCaptureDataset | AVIF decode, zip members in place, tensor columns |
| [detection_yolo](detection_yolo.md) | ultralytics Mosaic + RandomPerspective + RandomHSV + RandomFlip | [`Pipeline.mosaic`][forebay.Pipeline.mosaic], [`source_rows`][forebay.source_rows] |
| [mnist_from_loader](mnist_from_loader.md) | PyTorch MNIST example | [`forebay.ingest.from_loader`][forebay.ingest.from_loader] for a format no source reads |
| [lm_nanogpt](lm_nanogpt.md) | nanoGPT `get_batch` | [`TokenWindows`][forebay.TokenWindows] and [`Tokens`][forebay.Tokens] on nanoGPT's `train.bin` in place |
| [lm_megatron](lm_megatron.md) | Megatron-Core `GPTDataset` | a Megatron shard in place, [`Documents`][forebay.Documents] position ids, the end-of-document loss mask |
| [sft_trl](sft_trl.md) | TRL `SFTTrainer` packing | [`forebay.ingest.tokenize`][forebay.ingest.tokenize] with completion masks, [`DocumentPacking`][forebay.DocumentPacking] |
| [vlm_llamafactory](vlm_llamafactory.md) | LlamaFactory fine-tuning data for Qwen2.5-VL | [`forebay.ingest.Chat`][forebay.ingest.Chat] conversations with images, their uint8 patches ([`Patches`][forebay.Patches]) |
| [geo_torchgeo](geo_torchgeo.md) | TorchGeo Sentinel-2 segmentation (synthetic) | 4-band `uint16` TIFF via [`Pixels`][forebay.Pixels], native [`HFlip`][forebay.HFlip] + [`Normalize`][forebay.Normalize]`(scale=1.0)` |
| [weather_zarr](weather_zarr.md) | WeatherBench / Aurora Zarr v3 windows (synthetic) | [`forebay.index.zarr`][forebay.index.zarr] with [`Patches`][forebay.Patches] along time |
| [pc_pointcept](pc_pointcept.md) | Pointcept ragged PLY point clouds (synthetic) | [`forebay.Decoder`][forebay.Decoder]`("pointcloud")` returning concatenated points + offsets |
| [track_cotracker](track_cotracker.md) | CoTracker3 dense point tracks (synthetic) | zero-Python [`Video`][forebay.Video] + rate-matched [`Tensor`][forebay.Tensor] tracks following [`HFlip`][forebay.HFlip] |
| [video_sam2](video_sam2.md) | SAM2 video masklets + prompt points (synthetic) | [`Video`][forebay.Video] + native rate-matched [`Tensor`][forebay.Tensor] masklets following [`HFlip`][forebay.HFlip] |
| [wm_action_video](wm_action_video.md) | NWM / Cosmos world-model episodes (synthetic) | [`Clips`][forebay.Clips] with [`RowTime`][forebay.RowTime] clamping + [`RowOffsets`][forebay.RowOffsets] action chunks |

## Speed relative to optimised PyTorch

Each value divides the Forebay rate by the optimised PyTorch rate for that workload on the same machine.
A dash means the configuration was not measured. TalkVerse uses 720 on the A100 and 480 locally.

<!-- zoo:ratios -->

=== "A100"

    | Example | Forebay default | Forebay tuned | Forebay primed |
    |---|---:|---:|---:|
    | [cinic10_lance](cinic10_lance.md#throughput) | 1.73× | — | 3.93× |
    | [flickr8k_clip](flickr8k_clip.md#throughput) | 1.44× | — | 4.29× |
    | [metric_learning](metric_learning.md#throughput) | 3.23× | — | 3.48× |
    | [ssl_dinov2](ssl_dinov2.md#throughput) | 3.75× | — | 5.23× |
    | [scenes_vggt](scenes_vggt.md#throughput) | 4.41× | — | 6.51× |
    | [detection_lvis](detection_lvis.md#throughput) | 6.67× | — | 7.04× |
    | [clip_wds](clip_wds.md#throughput) | 1.73× | — | 4.24× |
    | [medical_monai](medical_monai.md#throughput) | 1.58× | 14.41× | — |
    | [flow_raft](flow_raft.md#throughput) | 4.93× | — | 8.45× |
    | [video_multiview](video_multiview.md#throughput) | 1.76× | 1.76× | — |
    | [image_cls_timm](image_cls_timm.md#throughput) | 5.58× | — | 6.64× |
    | [sd_kohya](sd_kohya.md#throughput) | 2.56× | — | 2.62× |
    | [faces_star](faces_star.md#throughput) | 2.72× | — | 13.58× |
    | [landmarks_rwsa](landmarks_rwsa.md#throughput) | 6.61× | 6.91× | — |
    | [asr_lhotse](asr_lhotse.md#throughput) | — | — | — |
    | [s2v_talkverse](s2v_talkverse.md#throughput) | 2.16× | — | 2.23× |
    | [t2v_wan](t2v_wan.md#throughput) | 3.44× | 3.94× | — |
    | [lerobot_pusht](lerobot_pusht.md#throughput) | 1.23× | 1.44× | — |
    | [av2_cbgs](av2_cbgs.md#throughput) | 1.24× | — | 7.80× |
    | [ava256](ava256.md#throughput) | 2.23× | — | 2.63× |
    | [detection_yolo](detection_yolo.md#throughput) | 2.42× | — | 2.42× |
    | [mnist_from_loader](mnist_from_loader.md#throughput) | 0.25× | 0.38× | — |
    | [lm_nanogpt](lm_nanogpt.md#throughput) | 2.20× | 2.26× | — |
    | [lm_megatron](lm_megatron.md#throughput) | 7.55× | 7.45× | — |
    | [sft_trl](sft_trl.md#throughput) | 1.80× | 1.81× | — |
    | [vlm_llamafactory](vlm_llamafactory.md#throughput) | — | — | — |

=== "Local Ryzen"

    | Example | Forebay default | Forebay tuned | Forebay primed |
    |---|---:|---:|---:|
    | [cinic10_lance](cinic10_lance.md#throughput) | 3.44× | 3.50× | 10.27× |
    | [flickr8k_clip](flickr8k_clip.md#throughput) | 1.27× | — | 11.53× |
    | [metric_learning](metric_learning.md#throughput) | 3.09× | — | 3.36× |
    | [ssl_dinov2](ssl_dinov2.md#throughput) | 4.22× | — | 4.83× |
    | [scenes_vggt](scenes_vggt.md#throughput) | 3.19× | — | 5.19× |
    | [detection_lvis](detection_lvis.md#throughput) | 2.92× | — | 3.81× |
    | [clip_wds](clip_wds.md#throughput) | 1.99× | — | 4.92× |
    | [medical_monai](medical_monai.md#throughput) | 1.52× | 4.27× | — |
    | [flow_raft](flow_raft.md#throughput) | 3.52× | — | 5.90× |
    | [video_multiview](video_multiview.md#throughput) | 2.30× | 2.53× | — |
    | [image_cls_timm](image_cls_timm.md#throughput) | 6.14× | — | 6.74× |
    | [sd_kohya](sd_kohya.md#throughput) | 3.50× | — | 3.31× |
    | [faces_star](faces_star.md#throughput) | 1.52× | — | 10.06× |
    | [landmarks_rwsa](landmarks_rwsa.md#throughput) | 10.98× | 11.46× | — |
    | [asr_lhotse](asr_lhotse.md#throughput) | 1.34× | 1.74× | — |
    | [s2v_talkverse](s2v_talkverse.md#throughput) | 2.23× | — | 2.26× |
    | [t2v_wan](t2v_wan.md#throughput) | 8.57× | 8.59× | — |
    | [lerobot_pusht](lerobot_pusht.md#throughput) | 1.44× | 1.44× | — |
    | [av2_cbgs](av2_cbgs.md#throughput) | 1.42× | — | 10.22× |
    | [ava256](ava256.md#throughput) | 5.39× | — | 8.57× |
    | [detection_yolo](detection_yolo.md#throughput) | 7.60× | — | 6.96× |
    | [mnist_from_loader](mnist_from_loader.md#throughput) | 0.66× | 0.80× | — |
    | [lm_nanogpt](lm_nanogpt.md#throughput) | 1.54× | 1.51× | — |
    | [lm_megatron](lm_megatron.md#throughput) | 5.43× | 5.51× | — |
    | [sft_trl](sft_trl.md#throughput) | 1.97× | 1.97× | — |
    | [vlm_llamafactory](vlm_llamafactory.md#throughput) | 1.19× | — | 1.98× |

<!-- /zoo:ratios -->
