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
on an A100-SXM4-80GB with 16 CPU cores and the data in the page cache. "As-is" is forebay on the data as it
is. "Primed + tuned" is forebay after [`prime_for`][forebay.priming.prime_for] and [`tune`][forebay.tune].
[Performance](../performance/index.md) has the details and the method.

| example | canonical loader | forebay features it shows | speed-up as-is / primed + tuned |
|---|---|---|---|
| [cinic10_lance](cinic10_lance.md) | lance-deeplearning-recipes CINIC-10 | an existing Lance dataset read in place ([`Image`][forebay.Image], [`Fields`][forebay.Fields]) | x4.1 / x4.2 |
| [flickr8k_clip](flickr8k_clip.md) | lance-deeplearning-recipes CLIP on Flickr8k | an existing Lance dataset in place, [`forebay.text.Longest`][forebay.text.Longest] over a list of captions, [`forebay.text.Tokenizer`][forebay.text.Tokenizer] | x7.4 / x8.6 |
| [metric_learning](metric_learning.md) | pytorch-metric-learning MPerClassSampler | [`Balance`][forebay.Balance], [`PerBatch`][forebay.PerBatch], [`StorageWindow`][forebay.StorageWindow] plans | x11.1 / x12.6 |
| [detection_lvis](detection_lvis.md) | detectron2 repeat-factor sampling, aspect grouping, ResizeShortestEdge | [`RepeatFactor`][forebay.RepeatFactor], [`Homogeneous`][forebay.Homogeneous], short-edge resize on a per-batch canvas, box and polygon transforms | x3.9 / x3.4 |
| [clip_wds](clip_wds.md) | open_clip webdataset | [`Pipeline.text`][forebay.Pipeline.text], [`Tokenizer`][forebay.text.Tokenizer], [`Choice`][forebay.text.Choice], tar shards in place | x4.7 / x14.8 |
| [medical_monai](medical_monai.md) | MONAI RandCropByPosNegLabeld | [`Boxes`][forebay.Boxes] with [`Foreground`][forebay.Foreground], background above an image threshold | x74.3 / x65.5 |
| [flow_raft](flow_raft.md) | RAFT FlowAugmentor | asymmetric [`ColorJitter`][forebay.ColorJitter], [`Occlude`][forebay.Occlude] on chosen columns, vector-field targets | x11.1 / x14.9 |
| [video_multiview](video_multiview.md) | mmaction2 5 clips x 3 crops | [`Clips`][forebay.Clips] with [`ThreeCrop`][forebay.ThreeCrop], [`Video`][forebay.Video], hybrid decode | x0.3 / x1.8 |
| [image_cls_timm](image_cls_timm.md) | timm RandAugment + RandomErasing + Mixup / CutMix | [`RandAugment`][forebay.RandAugment], [`RandomErasing`][forebay.RandomErasing], [`Pipeline.mixup`][forebay.Pipeline.mixup] | x7.3 / x14.1 |
| [sd_kohya](sd_kohya.md) | kohya sd-scripts buckets, repeats, captions | aspect buckets, cover crop, integer repeats, [`CaptionDropout`][forebay.text.CaptionDropout], [`TagShuffle`][forebay.text.TagShuffle], [`TagDropout`][forebay.text.TagDropout] | x9.3 / x10.5 |
| [faces_star](faces_star.md) | STAR on 300VW | video face-track units with boxes, [`HFlip`][forebay.HFlip] with landmark pairs, normal [`RandomAffine`][forebay.RandomAffine], point targets | x1.4 / x12.8 |
| [landmarks_rwsa](landmarks_rwsa.md) | STAR / RwSa AlignmentDataset on WFLW | [`Clips`][forebay.Clips] box crops, [`Heatmaps`][forebay.Heatmaps], [`BoxBlur`][forebay.BoxBlur], [`RandomNoise`][forebay.RandomNoise], [`RandomGamma`][forebay.RandomGamma] | x19.3 / x21.2 |
| [asr_lhotse](asr_lhotse.md) | Lhotse DynamicBucketingSampler | [`Budget`][forebay.Budget] batching (variable batch size), [`Audio`][forebay.Audio] | x3.7 / x4.2 |
| [s2v_talkverse](s2v_talkverse.md) | TalkVerse speech-to-video (Wan2.2-S2V style) | aspect buckets with crop boxes, [`ClipAudio`][forebay.ClipAudio] in sync with the frames, a whole-row [`Tensor`][forebay.Tensor] with the clip | x13.1 / x14.9 |
| [t2v_wan](t2v_wan.md) | musubi-tuner Wan 2.1 / 2.2 on images and videos | [`Clips`][forebay.Clips] frame-count tiers, [`Buckets`][forebay.Buckets] with a batch size per key, a [`Tensor`][forebay.Tensor] whose shape varies with the key | x30 (Ryzen 5 3600) |
| [lerobot_pusht](lerobot_pusht.md) | LeRobot v3 delta_timestamps | AV1 video in place, [`Clips`][forebay.Clips] anchored at rows and clamped to episodes, [`RowOffsets`][forebay.RowOffsets], several video columns | x24.7 / x29.4 |
| [av2_cbgs](av2_cbgs.md) | mmdet3d CBGS | [`Balance`][forebay.Balance] with summed class shares, seven image sources, [`RowOffsets`][forebay.RowOffsets] | x5.5 |
| [ava256](ava256.md) | AVA-256 SingleCaptureDataset | AVIF decode, zip members in place, tensor columns | x35.3 / x141.6 |
| [detection_yolo](detection_yolo.md) | ultralytics Mosaic + RandomPerspective + RandomHSV + RandomFlip | [`Pipeline.mosaic`][forebay.Pipeline.mosaic], [`source_rows`][forebay.source_rows] | x2.0 / x5.4 |
| [mnist_from_loader](mnist_from_loader.md) | PyTorch MNIST example | [`forebay.index.from_loader`][forebay.index.from_loader] for a format no source reads | x4.1 (Ryzen 5 3600) |
| [lm_nanogpt](lm_nanogpt.md) | nanoGPT `get_batch` | [`TokenWindows`][forebay.TokenWindows] and [`Tokens`][forebay.Tokens] on nanoGPT's `train.bin` in place | x2.6 (Ryzen 5 3600) |
| [lm_megatron](lm_megatron.md) | Megatron-Core `GPTDataset` | a Megatron shard in place, [`Documents`][forebay.Documents] position ids, the end-of-document loss mask | x3.4 (Ryzen 5 3600) |
| [sft_trl](sft_trl.md) | TRL `SFTTrainer` packing | [`forebay.index.tokenize`][forebay.index.tokenize] with completion masks, [`DocumentPacking`][forebay.DocumentPacking] | x3.9 (Ryzen 5 3600) |

The video_multiview as-is figure is below the canonical loader: without the decoded pool, forebay decodes each view's clip. With the pool it is 1.2x faster than decord, and the hybrid path 1.7x.
