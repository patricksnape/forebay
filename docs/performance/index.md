# Performance

The [loader zoo](../examples/index.md) measures how quickly each loader supplies batches.
Each example checks outputs against a reference loader. For random transforms the checks
compare distributions. To measure a training loop, see [Comparing Forebay with a PyTorch
DataLoader](pytorch.md). [Other data loaders](loaders.md) compares DALI, FFCV, WebDataset,
Mosaic Streaming, SPDL and PyTorch on the same images.

## Method

Choose a machine in the tabs. The same selection applies on the example pages.

- **A100** uses a Modal A100-SXM4-40GB with 16 CPU cores. Video decoding runs on the CPU.
- **Local Ryzen** uses a Ryzen 5 3600 with six cores, 12 threads and an RTX 2060 SUPER with 8 GB of VRAM.

Rates are medians of three alternating runs after warm-up. Each run measures at least ten batches.
The local MONAI and CINIC-10 measurements use 20 seconds per repeat. All other measurements use
the zoo's quick mode with eight seconds per repeat. Quick mode skips a separate tuned row when
a primed row is available. The A100 measurements used the previous patch settings and existing primed datasets.
The local MONAI run uses the 256 MiB GPU cache, and CINIC-10 uses a fresh primed copy.

The **original** loader follows the upstream recipe. **Optimised PyTorch** uses the zoo's optimised
implementation. **Forebay default** uses the entry's input data and pipeline. **Tuned** uses
settings measured on the machine. **Primed** reads a prepared copy with tuned settings.
A dash means that no rate was recorded for that configuration. The example pages list additional
variants, worker counts and first-batch times.

To repeat the two full desktop runs with the datasets installed, run
`python zoo/run.py medical_monai cinic10_lance --primes NEW_DIRECTORY --out RESULTS`.
Use a new directory to measure codec selection. Add `--quick` for the shorter measurement.

## Throughput

Rates count samples per second. Multiview counts views, MONAI counts patches and TalkVerse counts clips.
TalkVerse uses the 720 bucket on the A100 and 480 on the desktop because 720 exceeded local GPU memory.

<!-- zoo:rates -->

=== "A100"

    | Workload | Original | Optimised PyTorch | Forebay default | Forebay tuned | Forebay primed |
    |---|---:|---:|---:|---:|---:|
    | [cinic10_lance](../examples/cinic10_lance.md#throughput) | 16,157/s | 33,113/s | 57,352/s | — | 130,218/s |
    | [flickr8k_clip](../examples/flickr8k_clip.md#throughput) | 870/s | 5,656/s | 8,157/s | — | 24,256/s |
    | [metric_learning](../examples/metric_learning.md#throughput) | 3,388/s | 8,308/s | 26,856/s | — | 28,919/s |
    | [ssl_dinov2](../examples/ssl_dinov2.md#throughput) | 617/s | 2,625/s | 9,851/s | — | 13,742/s |
    | [scenes_vggt](../examples/scenes_vggt.md#throughput) | 128/s | 572/s | 2,525/s | — | 3,725/s |
    | [detection_lvis](../examples/detection_lvis.md#throughput) | 822/s | 1,005/s | 6,703/s | — | 7,080/s |
    | [clip_wds](../examples/clip_wds.md#throughput) | 1,981/s | 4,300/s | 7,439/s | — | 18,226/s |
    | [medical_monai](../examples/medical_monai.md#throughput) | 61.45/s | 1,298/s | 2,055/s | 18,709/s | — |
    | [flow_raft](../examples/flow_raft.md#throughput) | 145/s | 216/s | 1,065/s | — | 1,825/s |
    | [video_multiview](../examples/video_multiview.md#throughput) | 594/s | 735/s | 1,293/s | 1,296/s | — |
    | [image_cls_timm](../examples/image_cls_timm.md#throughput) | 3,776/s | 4,162/s | 23,243/s | — | 27,620/s |
    | [sd_kohya](../examples/sd_kohya.md#throughput) | 1,289/s | 2,408/s | 6,160/s | — | 6,300/s |
    | [faces_star](../examples/faces_star.md#throughput) | 216/s | 182/s | 496/s | — | 2,475/s |
    | [landmarks_rwsa](../examples/landmarks_rwsa.md#throughput) | 206/s | 2,789/s | 18,437/s | 19,266/s | — |
    | [asr_lhotse](../examples/asr_lhotse.md#throughput) | — | — | — | — | — |
    | [s2v_talkverse](../examples/s2v_talkverse.md#throughput) | 1.23/s | 12.66/s | 27.38/s | — | 28.23/s |
    | [t2v_wan](../examples/t2v_wan.md#throughput) | 79.31/s | 123/s | 423/s | 483/s | — |
    | [lerobot_pusht](../examples/lerobot_pusht.md#throughput) | 15,001/s | 15,515/s | 19,132/s | 22,307/s | — |
    | [av2_cbgs](../examples/av2_cbgs.md#throughput) | 164/s | 294/s | 365/s | — | 2,290/s |
    | [ava256](../examples/ava256.md#throughput) | 62.41/s | 771/s | 1,720/s | — | 2,025/s |
    | [detection_yolo](../examples/detection_yolo.md#throughput) | 1,442/s | 1,977/s | 4,784/s | — | 4,794/s |
    | [mnist_from_loader](../examples/mnist_from_loader.md#throughput) | 35,682/s | 859,043/s | 215,130/s | 324,942/s | — |
    | [lm_nanogpt](../examples/lm_nanogpt.md#throughput) | 13,250/s | 61,525/s | 135,439/s | 139,337/s | — |
    | [lm_megatron](../examples/lm_megatron.md#throughput) | 2,696/s | 6,195/s | 46,791/s | 46,163/s | — |
    | [sft_trl](../examples/sft_trl.md#throughput) | 2,721/s | 30,074/s | 54,185/s | 54,565/s | — |
    | [vlm_llamafactory](../examples/vlm_llamafactory.md#throughput) | — | — | — | — | — |

=== "Local Ryzen"

    | Workload | Original | Optimised PyTorch | Forebay default | Forebay tuned | Forebay primed |
    |---|---:|---:|---:|---:|---:|
    | [cinic10_lance](../examples/cinic10_lance.md#throughput) | 13,579/s | 49,355/s | 170,023/s | 172,989/s | 507,122/s |
    | [flickr8k_clip](../examples/flickr8k_clip.md#throughput) | 1,132/s | 4,086/s | 5,203/s | — | 47,103/s |
    | [metric_learning](../examples/metric_learning.md#throughput) | 1,766/s | 5,741/s | 17,755/s | — | 19,299/s |
    | [ssl_dinov2](../examples/ssl_dinov2.md#throughput) | 278/s | 1,595/s | 6,733/s | — | 7,706/s |
    | [scenes_vggt](../examples/scenes_vggt.md#throughput) | 44.53/s | 496/s | 1,581/s | — | 2,576/s |
    | [detection_lvis](../examples/detection_lvis.md#throughput) | 426/s | 1,463/s | 4,274/s | — | 5,579/s |
    | [clip_wds](../examples/clip_wds.md#throughput) | 1,206/s | 2,338/s | 4,650/s | — | 11,499/s |
    | [medical_monai](../examples/medical_monai.md#throughput) | 36.44/s | 2,017/s | 3,064/s | 8,617/s | — |
    | [flow_raft](../examples/flow_raft.md#throughput) | 44.54/s | 182/s | 639/s | — | 1,071/s |
    | [video_multiview](../examples/video_multiview.md#throughput) | 208/s | 368/s | 846/s | 931/s | — |
    | [image_cls_timm](../examples/image_cls_timm.md#throughput) | 2,165/s | 2,627/s | 16,140/s | — | 17,715/s |
    | [sd_kohya](../examples/sd_kohya.md#throughput) | 311/s | 1,265/s | 4,426/s | — | 4,181/s |
    | [faces_star](../examples/faces_star.md#throughput) | 118/s | 215/s | 328/s | — | 2,164/s |
    | [landmarks_rwsa](../examples/landmarks_rwsa.md#throughput) | 22.86/s | 1,330/s | 14,605/s | 15,236/s | — |
    | [asr_lhotse](../examples/asr_lhotse.md#throughput) | 1,092/s | 1,816/s | 2,431/s | 3,165/s | — |
    | [s2v_talkverse](../examples/s2v_talkverse.md#throughput) | 0.59/s | 4.63/s | 10.32/s | — | 10.48/s |
    | [t2v_wan](../examples/t2v_wan.md#throughput) | 41.51/s | 58.47/s | 501/s | 502/s | — |
    | [lerobot_pusht](../examples/lerobot_pusht.md#throughput) | 15,160/s | 19,893/s | 28,580/s | 28,692/s | — |
    | [av2_cbgs](../examples/av2_cbgs.md#throughput) | 70.18/s | 173/s | 245/s | — | 1,764/s |
    | [ava256](../examples/ava256.md#throughput) | 10.76/s | 157/s | 844/s | — | 1,342/s |
    | [detection_yolo](../examples/detection_yolo.md#throughput) | 485/s | 553/s | 4,205/s | — | 3,850/s |
    | [mnist_from_loader](../examples/mnist_from_loader.md#throughput) | 48,615/s | 995,202/s | 660,630/s | 796,418/s | — |
    | [lm_nanogpt](../examples/lm_nanogpt.md#throughput) | 24,102/s | 139,632/s | 215,545/s | 210,548/s | — |
    | [lm_megatron](../examples/lm_megatron.md#throughput) | 6,358/s | 14,475/s | 78,554/s | 79,828/s | — |
    | [sft_trl](../examples/sft_trl.md#throughput) | 5,177/s | 35,922/s | 70,698/s | 70,864/s | — |
    | [vlm_llamafactory](../examples/vlm_llamafactory.md#throughput) | 120/s | 915/s | 1,087/s | — | 1,807/s |

<!-- /zoo:rates -->

## Memory and time to the first batch

Each cell gives added RAM in GiB, added VRAM in GiB and seconds to the first batch after warm-up.
The benchmark subtracts memory already in use when each loader starts. The A100 run measures
the container's memory and device-wide VRAM. The desktop run measures proportional memory
across the process tree and the process's VRAM. Compare memory within each machine.
A dash in the VRAM column means the benchmark could not read GPU memory usage.

<!-- zoo:memory -->

=== "A100"

    | Workload | Original | Optimised PyTorch | Forebay default | Forebay tuned | Forebay primed |
    |---|---:|---:|---:|---:|---:|
    | [cinic10_lance](../examples/cinic10_lance.md#throughput) | 1.25 / 0.00 / 0.83 | 5.84 / 0.00 / 8.10 | 0.13 / 0.00 / 0.06 | — | 0.35 / 0.00 / 0.20 |
    | [flickr8k_clip](../examples/flickr8k_clip.md#throughput) | 2.95 / 0.02 / 1.87 | 9.67 / 0.02 / 102.98 | 0.08 / 0.00 / 0.06 | — | 0.04 / 0.00 / 0.04 |
    | [metric_learning](../examples/metric_learning.md#throughput) | 12.74 / 0.30 / 2.35 | 3.08 / 0.33 / 1.11 | 1.60 / 0.66 / 0.52 | — | 1.42 / 0.38 / 0.29 |
    | [ssl_dinov2](../examples/ssl_dinov2.md#throughput) | 6.89 / 0.13 / 2.73 | 3.84 / 1.00 / 1.13 | 0.24 / 0.66 / 0.09 | — | 0.23 / 0.31 / 0.08 |
    | [scenes_vggt](../examples/scenes_vggt.md#throughput) | 12.36 / 0.86 / 6.86 | 3.25 / 1.85 / 5.21 | 1.05 / 3.42 / 0.21 | — | 0.95 / 3.41 / 0.21 |
    | [detection_lvis](../examples/detection_lvis.md#throughput) | 4.37 / 0.18 / 1.31 | 3.39 / 0.23 / 1.09 | 1.04 / 0.41 / 0.37 | — | 1.03 / 0.41 / 0.31 |
    | [clip_wds](../examples/clip_wds.md#throughput) | 26.01 / 0.30 / 5.81 | 6.99 / 0.33 / 1.81 | 1.19 / 0.75 / 0.19 | — | 0.95 / 0.69 / 0.21 |
    | [medical_monai](../examples/medical_monai.md#throughput) | 3.49 / 0.11 / 2.58 | 0.76 / 1.43 / 1.89 | 1.57 / 0.69 / 0.37 | 2.17 / 1.34 / 0.47 | — |
    | [flow_raft](../examples/flow_raft.md#throughput) | 3.87 / 0.13 / 1.56 | 2.99 / 0.32 / 0.91 | 0.53 / 0.31 / 0.13 | — | 0.50 / 0.28 / 0.11 |
    | [video_multiview](../examples/video_multiview.md#throughput) | 8.68 / 0.00 / 3.63 | 4.10 / 0.40 / 1.55 | 0.28 / 0.91 / 0.19 | 0.01 / 0.09 / 0.14 | — |
    | [image_cls_timm](../examples/image_cls_timm.md#throughput) | 4.10 / 0.48 / 2.39 | 3.11 / 0.48 / 1.59 | 0.59 / 0.72 / 0.14 | — | 3.39 / 0.53 / 0.47 |
    | [sd_kohya](../examples/sd_kohya.md#throughput) | 4.86 / 0.05 / 0.91 | 1.52 / 0.07 / 0.75 | 1.25 / 0.35 / 0.28 | — | 1.24 / 0.22 / 0.17 |
    | [faces_star](../examples/faces_star.md#throughput) | 8.19 / 0.10 / 3.58 | 1.51 / 0.19 / 1.20 | 0.54 / 0.13 / 0.21 | — | 0.26 / 0.03 / 0.07 |
    | [landmarks_rwsa](../examples/landmarks_rwsa.md#throughput) | 7.83 / 0.02 / 6.42 | 2.12 / 0.24 / 1.30 | 0.35 / 0.19 / 0.07 | 0.36 / 0.06 / 0.07 | — |
    | [asr_lhotse](../examples/asr_lhotse.md#throughput) | — | — | — | — | — |
    | [s2v_talkverse](../examples/s2v_talkverse.md#throughput) | 57.62 / 4.88 / 11.01 | 10.88 / 5.47 / 2.22 | 0.68 / 8.23 / 0.53 | — | 0.14 / 4.80 / 0.51 |
    | [t2v_wan](../examples/t2v_wan.md#throughput) | 4.96 / 0.00 / 0.89 | 2.98 / 0.35 / 0.66 | 0.41 / 0.97 / 0.11 | 0.15 / 0.00 / 0.07 | — |
    | [lerobot_pusht](../examples/lerobot_pusht.md#throughput) | 4.61 / 0.06 / 4.87 | 4.77 / 0.04 / 5.05 | 0.25 / 0.00 / 0.15 | 0.26 / 0.00 / 0.09 | — |
    | [av2_cbgs](../examples/av2_cbgs.md#throughput) | 1.77 / 0.04 / 1.19 | 1.58 / 0.04 / 1.05 | 0.90 / 0.16 / 0.29 | — | 0.45 / 0.22 / 0.14 |
    | [ava256](../examples/ava256.md#throughput) | 35.70 / 0.66 / 58.05 | 14.00 / 1.06 / 3.37 | 0.93 / 2.41 / 0.18 | — | 0.92 / 3.16 / 0.21 |
    | [detection_yolo](../examples/detection_yolo.md#throughput) | 4.98 / 0.04 / 1.12 | 4.42 / 0.04 / 1.06 | 0.11 / 0.00 / 0.15 | — | 0.20 / 0.16 / 0.12 |
    | [mnist_from_loader](../examples/mnist_from_loader.md#throughput) | 1.07 / 0.00 / 0.47 | 0.12 / 0.12 / 0.02 | 0.25 / 0.03 / 0.05 | 0.26 / 0.06 / 0.07 | — |
    | [lm_nanogpt](../examples/lm_nanogpt.md#throughput) | 0.02 / 0.00 / 0.00 | 0.03 / 0.08 / 0.00 | 0.25 / 0.03 / 0.04 | 0.25 / 0.03 / 0.05 | — |
    | [lm_megatron](../examples/lm_megatron.md#throughput) | 0.97 / 0.00 / 0.48 | 0.87 / 0.00 / 0.51 | 0.27 / 0.03 / 0.10 | 0.27 / 0.03 / 0.09 | — |
    | [sft_trl](../examples/sft_trl.md#throughput) | 0.04 / 0.02 / 1.08 | 0.57 / 0.09 / 1.20 | 0.25 / 0.03 / 0.16 | 0.26 / 0.03 / 0.14 | — |
    | [vlm_llamafactory](../examples/vlm_llamafactory.md#throughput) | — | — | — | — | — |

=== "Local Ryzen"

    | Workload | Original | Optimised PyTorch | Forebay default | Forebay tuned | Forebay primed |
    |---|---:|---:|---:|---:|---:|
    | [cinic10_lance](../examples/cinic10_lance.md#throughput) | 0.23 / 0.00 / 0.63 | 7.07 / 0.00 / 5.78 | 0.10 / 0.00 / 0.08 | 0.10 / 0.00 / 0.08 | 0.10 / 0.00 / 0.25 |
    | [flickr8k_clip](../examples/flickr8k_clip.md#throughput) | 0.51 / 0.02 / 0.67 | 6.38 / 0.02 / 39.83 | 0.07 / 0.00 / 0.04 | — | 0.04 / 0.00 / 0.02 |
    | [metric_learning](../examples/metric_learning.md#throughput) | 4.58 / 0.29 / 2.63 | 1.48 / 0.33 / 1.37 | 1.59 / 0.69 / 0.87 | — | 1.42 / 0.41 / 0.83 |
    | [ssl_dinov2](../examples/ssl_dinov2.md#throughput) | 3.11 / 0.13 / 3.05 | 2.21 / 0.98 / 0.90 | 0.23 / 0.50 / 0.15 | — | 3.26 / 0.31 / 1.69 |
    | [scenes_vggt](../examples/scenes_vggt.md#throughput) | 6.62 / 1.00 / 10.84 | 2.63 / 2.51 / 4.32 | 1.06 / 2.95 / 0.56 | — | 0.94 / 3.32 / 0.50 |
    | [detection_lvis](../examples/detection_lvis.md#throughput) | 0.79 / 0.14 / 0.99 | 0.53 / 0.28 / 0.56 | 1.03 / 0.50 / 0.60 | — | 1.04 / 0.50 / 0.58 |
    | [clip_wds](../examples/clip_wds.md#throughput) | 7.39 / 0.15 / 4.82 | 3.64 / 0.33 / 2.54 | 1.20 / 0.91 / 0.48 | — | 1.32 / 0.72 / 0.39 |
    | [medical_monai](../examples/medical_monai.md#throughput) | 2.93 / 0.11 / 6.20 | 0.80 / 1.41 / 6.64 | 1.59 / 0.91 / 1.19 | 1.56 / 1.25 / 1.19 | — |
    | [flow_raft](../examples/flow_raft.md#throughput) | 2.02 / 0.09 / 3.02 | 1.37 / 0.32 / 1.00 | 0.53 / 0.28 / 0.31 | — | 0.52 / 0.34 / 0.30 |
    | [video_multiview](../examples/video_multiview.md#throughput) | 4.25 / 0.00 / 5.40 | 2.18 / 0.33 / 1.93 | 0.31 / 2.11 / 0.23 | 0.28 / 1.35 / 0.26 | — |
    | [image_cls_timm](../examples/image_cls_timm.md#throughput) | 1.53 / 0.47 / 2.42 | 2.06 / 0.47 / 2.80 | 0.58 / 0.72 / 0.22 | — | 3.39 / 0.72 / 1.76 |
    | [sd_kohya](../examples/sd_kohya.md#throughput) | 1.51 / 0.05 / 1.04 | 0.45 / 0.07 / 0.51 | 1.25 / 0.31 / 0.54 | — | 0.35 / 0.22 / 0.15 |
    | [faces_star](../examples/faces_star.md#throughput) | 4.31 / 0.10 / 2.57 | 0.98 / 0.12 / 1.11 | 0.38 / 0.55 / 0.22 | — | 0.01 / 0.22 / 0.19 |
    | [landmarks_rwsa](../examples/landmarks_rwsa.md#throughput) | 4.14 / 0.05 / 17.98 | 0.91 / 0.17 / 1.14 | 0.34 / 0.16 / 0.12 | 0.34 / 0.06 / 0.11 | — |
    | [asr_lhotse](../examples/asr_lhotse.md#throughput) | 0.72 / 0.04 / 0.54 | 0.60 / 0.04 / 0.80 | 0.12 / 0.09 / 0.08 | 0.12 / 0.09 / 0.08 | — |
    | [s2v_talkverse](../examples/s2v_talkverse.md#throughput) | 7.46 / 2.00 / 5.36 | 3.52 / 2.79 / 2.14 | 0.43 / 4.47 / 0.30 | — | 0.08 / 4.45 / 0.29 |
    | [t2v_wan](../examples/t2v_wan.md#throughput) | 2.54 / 0.00 / 0.41 | 1.66 / 0.20 / 0.49 | 0.49 / 3.19 / 0.15 | 0.21 / 1.93 / 0.15 | — |
    | [lerobot_pusht](../examples/lerobot_pusht.md#throughput) | 2.22 / 0.06 / 2.05 | 2.25 / 0.04 / 2.03 | 0.26 / 0.00 / 0.09 | 0.25 / 0.00 / 0.08 | — |
    | [av2_cbgs](../examples/av2_cbgs.md#throughput) | 0.89 / 0.04 / 1.34 | 1.12 / 0.04 / 0.79 | 0.89 / 0.16 / 0.54 | — | 0.88 / 0.22 / 0.51 |
    | [ava256](../examples/ava256.md#throughput) | 11.61 / 0.62 / 15.61 | 3.22 / 1.04 / 4.22 | 0.00 / 2.03 / 0.59 | — | 0.00 / 2.41 / 0.58 |
    | [detection_yolo](../examples/detection_yolo.md#throughput) | 2.13 / 0.04 / 1.41 | 0.45 / 0.04 / 0.75 | 0.14 / 0.00 / 0.14 | — | 0.36 / 0.13 / 0.28 |
    | [mnist_from_loader](../examples/mnist_from_loader.md#throughput) | 0.21 / 0.00 / 0.31 | 0.15 / 0.06 / 0.03 | 0.25 / 0.03 / 0.15 | 0.27 / 0.06 / 0.23 | — |
    | [lm_nanogpt](../examples/lm_nanogpt.md#throughput) | 0.01 / — / 0.00 | 1.03 / — / 0.00 | 0.25 / — / 0.15 | 0.25 / — / 0.15 | — |
    | [lm_megatron](../examples/lm_megatron.md#throughput) | 1.06 / — / 0.10 | 1.13 / — / 0.28 | 0.27 / — / 0.20 | 0.27 / — / 0.20 | — |
    | [sft_trl](../examples/sft_trl.md#throughput) | 0.60 / — / 1.04 | 1.10 / — / 0.86 | 0.26 / — / 0.23 | 0.25 / — / 0.23 | — |
    | [vlm_llamafactory](../examples/vlm_llamafactory.md#throughput) | 2.37 / 0.49 / 1.26 | 1.02 / 0.70 / 0.66 | 0.69 / 0.75 / 0.67 | — | 0.74 / 0.66 / 0.67 |

<!-- /zoo:memory -->

## Bottlenecks

The following profiles come from separate A100 runs with hardware video decoding available.
Their rates include tracing overhead and use different loader settings from the tables above.
For each profiled path
it gives the samples/s while traced, the CPU cores used (process-tree CPU time over wall time), and from NVML the
GPU's SM busy share, the NVDEC busy share and the host-to-GPU PCIe rate. The limit is read from those figures. The
sandbox's CPU accounting is approximate: clip_wds as-is shows 21 cores in a 16-core container.

| entry / path | samples/s | cores of 16 | SM | NVDEC | H2D GB/s | limit |
|---|---|---|---|---|---|---|
| image_cls_timm as-is / primed | 15,861 / 25,489 | 8.9 / 15.2 | 37 / 65% | | 3.6 / 4.6 | decode threads / the cores (CPU JPEG) |
| clip_wds as-is / primed | 7,440 / 21,819 | 21.1 / 5.5 | 34 / 95% | | 3.5 / 6.0 | CPU JPEG at full size / the GPU (augment, normalise) |
| metric_learning as-is / primed | 26,617 / 30,039 | 15.4 / 15.3 | 51 / 48% | | 5.7 / 5.4 | the cores (CPU JPEG) |
| detection_lvis as-is / primed | 6,335 / 8,581 | 15.8 / 15.4 | 56 / 75% | | 5.7 / 8.0 | the cores (CPU JPEG decode at full size) |
| detection_yolo as-is / primed | 2,351 / 7,221 | 5.6 / 4.5 | 18 / 90% | | 2.2 / 3.6 | neither the cores nor the GPU as-is / the GPU (mosaic, resize) |
| sd_kohya as-is / primed | 4,961 / 5,677 | 11.7 / 10.6 | 56 / 74% | | 4.2 / 5.0 | CPU JPEG, then the GPU |
| landmarks_rwsa as-is / tuned | 21,019 / 21,525 | 13.4 / 14.1 | 47% | | 2.2 | the cores (CPU JPEG) |
| cinic10_lance as-is / primed | 57,809 / 59,873 | 7.2 / 5.8 | 5 / 44% | | 0.2 | per-batch host work at B 64 (the loop waits 89%) |
| flickr8k_clip as-is / primed | 8,229 / 10,681 | 15.7 / 3.0 | 5 / 7% | | 0.5 / 0.6 | the cores (full-size JPEG) / the consumer's text stage |
| flow_raft as-is / primed | 968 / 1,439 | 13.6 / 8.7 | 75 / 91% | | 7.9 / 8.9 | CPU PNG, then the GPU (augment, warp) / the GPU |
| medical_monai plain / window | 2,224 / 1,791 | 5.4 / 7.5 | 94 / 93% | | 3.5 / 2.8 | the GPU (nvCOMP decompress, box gather) |
| video_multiview as-is / pool / hybrid | 288 / 735 / 1,161 | 1.7 / 1.8 / 9.8 | 28 / 48 / 48% | 81 / 72 / 54% | 0.3 / 0.3 / 1.1 | NVDEC sessions, then the CPU decoders in hybrid |
| faces_star NVDEC / hybrid / cropped / frames | 423 / 682 / 2,743 / 2,660 | 1.3 / 9.2 / 10.5 / 14.7 | 14 / 38 / 42 / 62% | 84 / 81 / 72 / 0% | 0.3 / 3.2 / 1.9 / 7.1 | NVDEC sessions; CPU JPEG for the frames |
| lerobot_pusht / tuned | 20,268 / 25,014 | 7.0 / 8.8 | 30 / 34% | | 0.6 / 0.8 | AV1 decode on the CPU (the bench decodes on the CPU, not NVDEC) |
| asr_lhotse / tuned | 5,365 / 5,767 | 15.0 / 15.1 | 40 / 36% | | 4.6 / 5.3 | the cores (FLAC decode) |
| av2_cbgs | 363 | 13.3 | 14% | | 2.4 | the cores (7 large camera JPEGs per sample) |
| ava256 as-is / primed | 696 / 2,449 | 14.0 / 11.4 | 24 / 94% | | 4.1 / 14.0 | the cores (AVIF) / the GPU and PCIe |

The A100's NVDEC figure is the engines' average: the video paths stop at about half, so their sessions (3 by
default), not the five engines, set the pace, and `forebay.tuning.Video(sessions=)` is the lever. The CPU-bound
group (image_cls, metric_learning, landmarks_rwsa, asr_lhotse, av2_cbgs, ava256 as-is) gains from more cores per
GPU or, for JPEG, from the hardware engine (`jpeg=forebay.On.HARDWARE`), which these runs did not use. The
primed image paths of clip_wds, flow_raft, medical_monai and ava256 reach the GPU itself.

## PCIe and object storage

These were measured on a desktop (an RTX 2060 SUPER, a Ryzen 5 3600 with 12 threads, PCIe 3) and have not been
repeated on the A100 machine.

- **PCIe.** `forebay.Tensor`, reading page-cached latents, delivers 12.3 GB/s at 4.5 cores. That is 94% of
  the pinned host-to-device bandwidth of 13.1 GB/s. 89% of that CPU time is the kernel's copy from the page
  cache to pinned memory, at about 3.2 GB/s per core. This machine's measured page-cache ceiling is
  19.4 GB/s. Filling PCIe 4 (about 25 GB/s) this way takes about 8 cores. On a larger machine, check the
  cores per GPU and the DRAM bandwidth, or skip the copy with GPUDirect Storage.
- **S3.** These runs use a local object store with 20 ms of added latency and no TLS. Every source runs at
  the store's limit: raw boto3 GETs peak at about 300/s for 230 KB ranges, and Forebay's audio reads reach
  322/s. [`tune`][forebay.tune] finds +3 to +23%. For tensors it raises the rate from 102 to 124/s by
  setting `remote_window`, the part size and one IO thread. Video is NVDEC-bound, at 114/s on S3, the same
  as local. As `explain` says, the lever is fewer, larger reads. Images with a global shuffle run at
  2,387/s, and with `shuffle=forebay.Runs(64)` at 7,828/s, against local defaults of 7.4-9.4k/s. Priming in
  plan order brings the cost to 0.02-0.04 GETs per sample. [Choosing settings](../concepts/performance.md#object-store-s3)
  compares every read shape with a training step. Real S3, with its TLS CPU cost per GB and
  per-prefix request limits, has not been measured.
