# Why Forebay plans ahead { #design-why-forebay-works-this-way }

Suppose your training loss jumps at step 1000. Which images did the model see?
Did a random crop cut off the object you were trying to classify?

With Forebay, you can answer the first question from the dataset index and the
sampling settings. To answer the second, you can load the batch for step 1000
directly. You don’t have to replay the first thousand steps.

The distinction between **choosing samples** and **loading them** explains much
of Forebay’s design. It also explains when Forebay works well. You can shuffle a
dataset, oversample a rare class or change the sampling weights between epochs.
If the result of each training step determines the next sample, Forebay can’t
plan those steps ahead of time.

## How a step becomes a batch { #plan-first-the-reads-are-a-function }

Consider the 256 JPEGs from [Read your first batch](../getting-started/first-pipeline.md).
For a batch size of 64 and a seed of 0, the first six rows at step 1000 are
`42, 149, 13, 172, 156, 21`. How does Forebay get from those numbers to the
images your model sees?

1. The [plan](model.md#the-plan-is-a-function) chooses the rows. The same dataset,
   sampling settings and step number give the same answer each time.
2. The [manifest](manifest.md) tells Forebay where to read each row. For a folder
   of JPEGs, row 42 points to a file. For a tar archive, it points to a range
   of bytes inside the archive.
3. The [pipeline](model.md#sources-stages-and-outputs) decodes the images,
   applies the transforms and returns the batch. Each crop and flip depends on a
   [random key](randomness.md) for that occurrence of the image. Changing the order
   in which the reads finish won’t change the crop.

You can see the difference in the API. `plan.view(start=1000, steps=1)` lists the
samples without opening the JPEGs. `pipe.batch_at(1000)` reads and transforms
the images. [Dataset, Plan, Pipeline](model.md) shows both calls in Python.

### How far ahead does Forebay read?

Knowing what to read at any step lets Forebay keep only a few batches in flight.
While the GPU works on one batch, native threads can start reading the next ones.
[Lookahead](model.md#threads-lookahead-and-the-hand-over) trades memory for time
to finish those reads. Changing it leaves the sample order alone.

This separation also matters when you [save a checkpoint](model.md#exact-resume).
Suppose your loop has received step 999 and the loader has already prepared
steps 1000 and 1001. The checkpoint records 1000 as the next step. After a restart,
Forebay can rebuild those batches from the plan.

## Why the number of requests matters { #remote-storage-latency-not-bandwidth }

If your 64 images live in 64 separate objects on S3, reading the batch takes
64 requests even when the files are tiny. Each request takes time to reach
the store and return its first byte. You can make several requests at once,
but the number in flight still limits your throughput.

For example, suppose each request takes 20 milliseconds and you can keep 64 in
flight. Even if the transfer itself takes no time, that gives you at most
`64 / 0.020 = 3,200` requests per second. At one image per request, that’s
3,200 images per second. What if one request could fetch several images?

A WebDataset shard, a TFRecord file or a Lance dataset can hold many images
in one object. When the plan selects nearby images, Forebay can combine their
byte ranges into a single read. That may also mean reading the bytes in between.
[Shuffling and IO cost](shuffle.md) shows how to compare the number of requests,
the bytes transferred and the mix of classes in each batch.

In an [ImageNet-500 experiment](performance.md#object-store-s3) on an RTX 2060
SUPER workstation with 12 CPU cores, the store had 20 ms of added latency.
A global shuffle delivered 1,970 images/s. Reading runs of 64 neighbouring
images delivered 4,710 images/s. The images were already stored in random order.
If a shard contains a single class, taking neighbours together can give a very
different mix of labels.

### From the plan to priming

Sometimes the files you have are a poor match for the way you want to read them.
Indexing the 256 JPEGs tells Forebay where they are, but each is still a separate
file. [Priming](priming.md) writes a copy that groups images the pipeline will
read together. It can also resize or re-encode them.

In the [worked example](priming.md#priming-in-one-call), the copy actually takes
more space, 2.2 MB compared with 1.5 MB. Yet the plan can read the whole epoch
in one request. Later epochs can still shuffle samples within and across groups.

Start with your original files. If [`pipe.explain()`](explain.md) shows that
small reads or decoding delay training, consider whether you’ll use the dataset
often enough to justify making a copy.

## Where should decoding happen? { #compressed-data-decoded-on-the-gpu }

An image usually gets much larger when you decode it. A 110 KB JPEG with
400 × 350 RGB pixels occupies 420 KB as an array of 8-bit values. For video,
the difference can be larger still. One second of 1080p H.264 at 8 Mbit/s takes
about 1 MB. At 30 frames per second the decoded YUV 4:2:0 frames take about 93 MB.

If the CPU decodes the video, those frames have to cross the PCIe link to the
GPU. With NVIDIA’s NVDEC decoder, the compressed video crosses the link and
the frames go straight into GPU memory. For a short clip, the video index lets
Forebay start reading at the preceding keyframe and stop at the end of the clip.

You can also [decode JPEGs on the GPU](../guides/images.md) with nvJPEG.
CPU decoding can be a good choice when the GPU is busy, and the same pipeline
can [run entirely on the CPU](../getting-started/outputs.md#without-a-gpu).

### Lossless compression for arrays

A depth map or an optical flow field needs to keep its numeric values exactly.
Forebay’s lossless array format, FBZC, applies a reversible filter and compresses
the result in independent Zstandard frames of about 32 KiB each.

- For 8-bit RGB images, the filter subtracts green from red and blue, then
  predicts each byte from the row above. On Sintel images this reduced the
  raw size by a factor of 3.0 at compression level 19, compared with 2.9 for PNG.
- For multi-byte values such as `float32`, the filter groups the first byte of
  every value together, then the second bytes, and so on. On Sintel optical flow,
  this improved the compression ratio from 1.2 to 1.7.
- Other arrays can be compressed directly.

Independent frames let several CPU threads or GPU kernels decompress one array
in parallel. On an RTX 2060 SUPER, nvCOMP decompressed six Sintel flow fields
per call at 0.87 GB/s with one frame per field. With 32 KiB frames, throughput
rose to 5.6–6.4 GB/s at the same compression ratio.
[`forebay.writer.encode_blob`][forebay.writer.encode_blob] writes this format.

If your transforms are deterministic and the results fit in local RAM, you can
also [prime the output tensors](priming.md) with `store=forebay.options.PrimeStore.OUTPUT`.
You trade the extra space for the ability to skip decoding on each pass.

## Why Arrow

Imagine a dataset with eight cameras. One experiment needs all eight views.
Another needs only the front camera. How should the images be arranged on disk?

Putting all eight views of a sample together makes it easy to read complete
samples, but it can force the second experiment to read seven unwanted images.
Putting each camera in a separate column makes it easy to read one view, but
the first experiment may need eight requests.

When [`prime_for`][forebay.priming.prime_for] writes Arrow IPC files, it groups
rows according to the plan. Within each group, the values for one camera occupy
a contiguous range of bytes. Forebay can read that range alone or combine it with
the neighbouring columns when the pipeline needs several views.

Here’s how those layouts compared on an S3-compatible store with 20 ms of
latency, 128 KiB rows and blocks of 64 rows. All rates are in samples per second.

| Columns read | Row by row | Groups of 64 rows | Column by column |
|---|---:|---:|---:|
| 1 of 8 | 8,846 | 41,521 | 41,134 |
| 4 of 8, spread out | 8,777 | 13,237 | 13,359 |
| All 8 | 8,497 | 8,465 | 6,955 |

Each group is an Arrow record batch. Media columns use `LargeBinary` without
additional compression, so Forebay can read an individual JPEG by offset and
length. If two samples share a value, such as a frame in consecutive optical
flow pairs, Forebay stores it once and records both references. You can open
the files with PyArrow, Polars, DuckDB or arrow-rs.

### Why the manifest is separate

The plan needs the labels and locations of many images at once. The decoder
needs the bytes of a few images at a time. A separate [manifest](manifest.md)
lets the planner work with small tables without opening every media file.
Processes on one machine can share those tables through memory mapping.

This also lets Forebay use the same reader for different formats. For example,
when you [index a Lance dataset](../guides/ingest.md#lance-datasets), Lance
resolves the locations of the media values once. Forebay records the byte
ranges in the manifest. During training, it can schedule those reads in the
same way as reads from a tar archive or a folder of images.

The manifest refers to a particular dataset version. If you append data or
compact the Lance dataset, rebuild the index to use those changes. Keep the
old files until all jobs that depend on them have finished.
