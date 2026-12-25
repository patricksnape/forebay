# Comparing Forebay with other data loaders

Which loader should feed an image classifier? This page gives seven loaders the same job: crop, resize and
flip ImageNet photos at random, and deliver batches of 256 images at 224 px to the GPU.

- **Forebay and NVIDIA DALI are close.** Forebay delivered 4% more images per second than DALI on this machine
  with each one's default JPEG decoder, and 7% more when both decoded on the GPU. The other five delivered between
  a sixth and a third as many.
- **Every loader keeps a ResNet-18 on this GPU busy.** The model takes at most 1,452 images/s, and all seven can supply
  more. A faster loader shortens training only when the model waits for data. What remains is how much
  of the CPU each one needs: 2.5 cores for Forebay's default, 2.7 to 6.2 for the other loaders.
- **The loaders differ most in what they ask of you**: whether to convert the dataset first, whether a run can resume
  in the middle of an epoch, and which kinds of data they read. The [features table](#features) compares those.

To compare worker counts and the time a trainer waits, see
[Comparing Forebay with a PyTorch DataLoader](pytorch.md).

## Speed

Higher is better in the first two columns, and lower in the third. Each cell is the median of three runs, with their range in
parentheses.

| loader | images/s, loader alone | images/s, training ResNet-18 | first epoch from a cold disk |
|---|---|---|---|
| Forebay, JPEGs decoded on the GPU | 16,934 (16,927 to 17,153) | 1,401 (1,400 to 1,402) | 2.2 s (2.2 to 2.2) |
| Forebay (default: CPU decode) | 16,473 (16,431 to 16,502) | 1,440 (1,436 to 1,442) | 2.5 s (2.5 to 2.7) |
| DALI (default: GPU decode) | 15,777 (14,523 to 15,793) | 1,415 (1,414 to 1,416) | 2.4 s (2.4 to 2.5) |
| DALI, JPEGs decoded on the CPU | 10,635 (10,568 to 10,679) | 1,423 (1,421 to 1,424) | 2.4 s (2.4 to 2.4) |
| FFCV | 5,676 (5,635 to 5,762) | 1,418 (1,374 to 1,423) | 19.4 s (19.3 to 20.0) |
| SPDL | 3,451 (3,446 to 3,462) | 1,398 (1,396 to 1,402) | 5.2 s (5.2 to 5.3) |
| PyTorch `DataLoader` | 3,365 (3,346 to 3,387) | 1,430 (1,428 to 1,440) | 6.8 s (6.8 to 6.8) |
| WebDataset | 2,724 (2,707 to 2,737) | 1,421 (1,419 to 1,422) | 7.2 s (7.2 to 7.4) |
| Mosaic Streaming | 2,646 (2,488 to 2,722) | 1,427 (1,426 to 1,429) | 7.4 s (7.4 to 7.4) |

**Loader alone** and **training** read data that is already in memory. Without a loader, training on one batch that stays on
the GPU runs at 1,452 images/s, which is the most any loader can reach. Decoding JPEGs on the GPU takes
some of its time from the model.

FFCV restarts its pipeline after every epoch, here every 58 batches, and spent 3% of its training run waiting. ImageNet's
epochs of 5,000 batches would hide that.

**The cold epoch** starts with none of the images in memory. It counts everything from building the loader to the last
batch on the GPU, so it includes starting worker processes. FFCV compiles its pipeline with Numba in that time, which
takes about 9 seconds, and then reads a file five times the size of the JPEGs.

## Cost

Memory and first batch come from the loader-alone runs. While training, a loader only has to deliver what the model takes,
so its CPU use shows what it costs at the same speed as the others. The training loop itself uses 1.1 of those cores.

| loader | CPU cores, alone | CPU cores, training | RAM | GPU memory | first batch | preparing the data | extra disk |
|---|---|---|---|---|---|---|---|
| Forebay, JPEGs decoded on the GPU | 11.1 | 2.6 | 0.9 GB | 0.5 GB | 0.5 s | 2 s | 0.4 MB |
| Forebay (default: CPU decode) | 11.4 | 2.5 | 1.1 GB | 0.4 GB | 0.5 s | 2 s | 0.4 MB |
| DALI (default: GPU decode) | 9.8 | 6.2 | 1.0 GB | 0.7 GB | 0.8 s | none | none |
| DALI, JPEGs decoded on the CPU | 9.9 | 2.7 | 1.0 GB | 0.5 GB | 0.7 s | none | none |
| FFCV | 8.8 | 3.7 | 3.8 GB | 0.5 GB | 9.2 s | 28 s | 4.3 GB |
| SPDL | 8.5 | 4.4 | 0.6 GB | 0.1 GB | 0.4 s | none | none |
| PyTorch `DataLoader` | 11.1 | 4.1 | 2.1 GB | 0.1 GB | 2.3 s | none | none |
| WebDataset | 11.6 | 4.6 | 3.2 GB | 0.1 GB | 2.9 s | 10 s | 0.8 GB |
| Mosaic Streaming | 9.8 | 4.8 | 2.1 GB | 0.1 GB | 3.8 s | 13 s | 0.8 GB |

RAM is the processes' own memory. It leaves out the page cache, including the files that FFCV maps. The original
JPEGs take 0.80 GB. Preparing them happens once: Forebay writes an index and reads the JPEGs where they are. FFCV,
WebDataset and Mosaic Streaming write a copy in their own format. FFCV's is larger because its ImageNet recipe stores half
of the images as raw pixels, which are cheaper to load.

## Features

A dash means that we found no support in the project's documentation or source at the version tested.

| | Forebay | DALI | PyTorch | FFCV | WebDataset | Mosaic Streaming | SPDL |
|---|---|---|---|---|---|---|---|
| reads a folder of JPEGs in place | yes | yes | yes | converts to `.beton` | converts to `.tar` | converts to MDS | yes |
| resumes mid-epoch | yes, with the same random crops | [yes](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/advanced_topics_checkpointing.html) | with torchdata's [`StatefulDataLoader`](https://github.com/meta-pytorch/data/tree/main/torchdata/stateful_dataloader) | — | — | [yes](https://docs.mosaicml.com/projects/streaming/en/latest/distributed_training/fast_resumption.html) | — |
| shuffle | whole dataset, or blocks | a buffer of samples | whole dataset | whole dataset, or pages | shards, then a buffer of samples | shards, then blocks of samples | the order your code gives |
| reads object stores | S3 | S3 | your code | — | through command-line tools | S3 and others | your code |
| decodes JPEG on the GPU | optional | default | your code | — | your code | your code | whole images, without a random crop |
| video | yes, CPU or GPU | yes, GPU | your code | — | yes, CPU | your code | yes, CPU or GPU |
| audio | yes | yes | your code | — | yes | your code | yes |
| transforms run on | CPU and GPU, built in | CPU and GPU, built in | CPU, any Python | CPU and GPU, Numba or PyTorch | CPU, any Python | CPU, any Python | CPU, FFmpeg filters or any Python |

"Your code" means that the loader calls a function you write, which can use any library. Restoring the order of the
samples does not by itself restore the random crops: `StatefulDataLoader` gave
[the same samples with other pixels](pytorch.md#resume-in-the-middle-of-an-epoch).

PyTorch, WebDataset, Mosaic Streaming and SPDL run any Python function on each
sample, which makes unusual transforms easy to write. In Forebay that goes through
[`forebay.Python`][forebay.Python] or `.map`, at Python's speed.

## Test setup

- **Machine:** Ryzen 5 3600 (6 cores, 12 threads), 32 GB of RAM, RTX 2060 SUPER (8 GB), Crucial MX500 SATA SSD. This GPU has
  no JPEG engine, so DALI and Forebay share GPU JPEG decoding between CUDA and
  the CPU. Other machines can rank the loaders differently.
- **Data:** ImageNet-500/100's train folder, 14,959 JPEGs of at most 500 px on the longer side.
- **Output:** uint8 `[256, 3, 224, 224]` and labels on the GPU, after a random resized crop (8% to 100% of the
  area) and a random flip. The loaders use different resize filters. Over 30 batches, their channel means agree within
  1.7 grey levels of 255.
- **Runs:** each is a process of its own, limited to 16 GB of memory. It warms up for 10 seconds and at least 20 batches,
  then measures 20 seconds. The three rounds alternate the loaders. For a cold epoch, the loader's files leave the
  page cache first.
- **Epoch length:** a PyTorch `DataLoader` and Mosaic Streaming drain their queues when an epoch ends. The training runs give
  them epochs of 50 passes over the images, so that this small dataset does not end an epoch every 58 batches.
- **Training step:** torchvision's ResNet-18, channels-last, fp16 autocast and SGD, reading the loss every step.
- **Settings:** every loader ran at the thread or worker count, up to 12 (16 for SPDL's threads), that was fastest in a sweep
  before the timed runs. Training has its own sweep, as worker processes compete with the training loop for the CPU.

| loader | version | settings, alone | settings, training | how it is built |
|---|---|---|---|---|
| Forebay | 0.1.0rc4 and later changes on `main` | 12 threads (default) | 12 threads (default) | an index of the folder, `RandomResizedCrop` and `HFlip` |
| DALI | 2.5.0 | 12 threads | 12 threads | the reader, decoder and resize filter of DALI's PyTorch ImageNet example |
| PyTorch | torch 2.14.1, torchvision 0.29.1 | 12 workers | 8 workers | `ImageFolder` and torchvision's v2 transforms on Pillow images |
| FFCV | 1.0.2 | 12 workers | 12 workers | ffcv-imagenet's training loader, and its 500 px, 50% JPEG, quality 90 file |
| WebDataset | 1.0.2 | 12 workers | 9 workers | 64 MB shards of the original JPEGs, a buffer of 1,000 samples per worker, and PyTorch's transforms |
| Mosaic Streaming | 0.13.0 | 12 workers | 9 workers | 64 MB shards of the original JPEGs, `py1e` shuffling, and PyTorch's transforms |
| SPDL | 0.9.0 | 12 threads | 12 threads | a pipeline that decodes, crops and flips each image with an FFmpeg filter. SPDL's ImageNet example applies one fixed crop to a whole batch |

To reproduce the tables, set the environments' paths at the top of `bench/loadbench/compare_images.py` and run it with
`prepare`, `check`, `sweep`, `final` and `report` in turn. The loaders are in `bench/loadbench/loadbench/loaders`.
