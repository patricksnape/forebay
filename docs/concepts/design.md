# Design: why forebay works this way

forebay's choices follow from one observation: **a training run's reads are known before it starts.** The
order of the samples, their crops and their augmentations come from a seed, and none of them depends on
what the model does. So forebay computes the reads up front. This page explains what that buys you, and why
forebay reads large byte ranges, keeps data compressed until the GPU, and keeps a manifest beside the data.

## Plan first: the reads are a function

A [`Plan`](model.md#the-plan-is-a-function) is a pure function from the seed, the step and the rank to
the items of that step. It has no shuffle buffer and no iterator state. That buys five things:

- **Lookahead.** While step 4,990 trains, the readers already know what step 5,000 reads, so they fetch exactly
  those bytes early and never fetch anything the run will not use. A loader that finds its next sample by
  advancing an iterator can only guess.
- **Fewer, larger reads.** Because the next steps' byte ranges are known, the read scheduler merges nearby
  ranges into one request. The number of requests an epoch costs is a property of the plan, visible before
  training ([Shuffling and IO cost](shuffle.md)).
- **[Exact resume](model.md#exact-resume) on any number of GPUs.** Resuming means asking for step `s`. The
  global batches are the same on 1 or 64 GPUs, so a checkpoint resumes on a different world size.
- **Inspection.** [`plan_view`](../guides/plan-view.md) shows the rows, bytes and requests of any future
  step without reading data and without a GPU. [`check()`][forebay.Pipeline.check] finds plans the data
  cannot satisfy before you pay for them.
- **Reproducibility.** The same seed gives the same batches on any machine and with any thread count, so a
  loss spike at step 31,337 is something you can go back and look at.

### From the plan to priming

If the order of reads is known before training, the data can be rewritten in that order. That is
[priming](priming.md). [`forebay.prime_for`][forebay.prime_for] writes the rows in the order the pipeline's
epoch reads them, at the resolution and in the codec it decodes fastest. A shuffled epoch over files
scattered across a store then becomes long sequential reads of a few large objects. In the
[priming](priming.md) example, 256 requests become 1, and the zoo's primed datasets make 0.02 to 0.04 requests per sample from object
storage.

Later epochs are still shuffled. Block and window plans mix within the order the primed dataset wrote, and each
sample is still used once per epoch. Priming is optional: every pipeline also runs on data as it was
collected, and `explain()` says when priming would pay.

## Remote storage: latency, not bandwidth

At scale, training data lives in object stores (S3, GCS, an HTTP server), not on the training machine. There,
a loader is limited by the fixed cost of each request, not by bandwidth. Every request waits tens of
milliseconds before its first byte arrives, and each one also costs work at both ends: an HTTP exchange, often
a TLS session, and the store's own lookup. That cost is the same for 4 KB as for 16 MB, so small requests
spend almost all their time on overhead:

- **Latency caps the request rate.** With 64 requests in flight at 20 ms each, a loader makes at most 3,200
  requests per second. At one image per request, that is 3,200 images per second whatever the bandwidth.
  Measured here against an S3-compatible store with 20 ms of added latency, globally shuffled ImageNet at one
  request per image delivered 2.3k images/s, and runs of 64 adjacent images per request delivered 8.5k
  ([Choosing settings](performance.md#object-store-s3)).
- **Overhead caps it again.** More requests in flight hide latency, but each one still costs client CPU and
  connection work. The store also limits how many it serves: S3 serves about 5,500 GETs per second per prefix
  before it throttles.
- **Many platforms also bill per request.** At S3's price of $0.0004 per 1,000 GETs, reading a 100 TB
  dataset in 16 MB requests costs about $2.50 per epoch in requests. In 64 KB requests it costs about $600.

So forebay reads **byte ranges of large objects**, not one object per sample. Datasets are packed as Lance,
WebDataset shards, TFRecords or a primed dataset. Every request is a ranged read sized by the plan, and the scheduler
coalesces neighbouring ranges. The shuffle modes (`Runs`, `Blocks` and window plans) trade randomness for
fewer, larger requests, and [`pipe.tradeoffs()`][forebay.Pipeline.tradeoffs] shows the cost up front. For
video, a 2-second clip of a 2-hour file costs a 2-second byte range, found through an index of the file's
keyframes.

## Compressed data, decoded on the GPU

Once requests are under control, bytes are what remain. Every byte travels the network or disk, host
memory and PCIe before the GPU sees it, and decoded pixels are much larger than their compressed form:

- An average ImageNet JPEG is about 110 KB. Its decoded pixels (about 400 x 350 x 3) are about 420 KB, 4x
  larger.
- A 1080p video at 8 Mbit/s is 1 MB per second of H.264. Decoded (YUV 4:2:0, 30 fps), it is about 93 MB
  per second, 90x larger.

Storing a dataset decoded, as raw pixel arrays or uncompressed frames, multiplies its storage, the
bandwidth every epoch needs and the page cache needed to hold it. forebay keeps data compressed end to end
and decodes it where the pixels are used. JPEG is decoded on the GPU (nvJPEG and the hardware JPEG
engine), video on the GPU's decoder (NVDEC), and lossless images and other arrays are stored as FBZC (below)
and decompressed on the GPU. CPU decoders take over when there is no GPU. Only compressed bytes cross PCIe,
and the decoded batch is created in GPU memory.

Not all training data is pixels with a codec of its own. Optical flow, depth, masks, 3D volumes and other
tensors have no JPEG or H.264, so forebay has its own lossless format for any array: FBZC. It runs a
reversible filter suited to the data, then compresses the result as independent zstd frames of about 32 KiB,
so the GPU decompresses one blob's frames in parallel (with nvCOMP), or several CPU threads do:

- **Images** (8-bit RGB): green is subtracted from red and blue, and each byte is predicted from the row
  above. At zstd level 19 in 32 KiB frames, Sintel frames come out 3.0x smaller than raw, against 2.9x for
  PNG.
- **Multi-byte numbers** (float32 flow, depth): the bytes are grouped by their position in each element, so
  similar bytes sit together. Sintel flow compresses 1.7x this way, against 1.2x without the filter.
- **Anything else** is compressed as it is.

The frames are what make decompression fast. On an RTX 2060 SUPER with nvCOMP, six Sintel flow fields per call
decompressed at 0.87 GB/s as one frame each, and at 5.6 to 6.4 GB/s in 32 KiB frames, with the same ratio. Primes store lossless
sources as FBZC, and [`forebay.encode_blob`][forebay.encode_blob] writes it for any array.

Priming helps here too: re-encoding at the training resolution makes each sample smaller and faster to
decode. Storing ImageNet at a short side of 320 for 224 crops, rather than at full resolution, and tuning
the runtime knobs raised the zoo's ImageNet pipeline from 11.2k to 17.8k images/s.

The uncompressed choice still exists where it fits. A deterministic pipeline over data that sits in local
RAM can prime its exact output tensors (`store=forebay.PrimeStore.OUTPUT`). These read at PCIe speed with no
decode, at about 2.5x the bytes of compressed lossless storage. They are the exception for local,
RAM-resident data, not the default.

## Why Arrow

forebay's engine does not read any storage format directly. It reads a **manifest**: for every row, the byte
ranges of its media and the small columns that plans use ([The manifest](manifest.md)). Anything that lays a
sample's bytes out contiguously can have one, so forebay trains from plain files, WebDataset tar shards,
TFRecords and Lance datasets where they are, without converting them ([Getting data in](../guides/ingest.md)).

When forebay writes a dataset itself, by [priming](priming.md), it writes the media as **Arrow IPC files**:

- **Row groups sized to the plan.** Each record batch is one group of rows, and each column of a batch is one
  contiguous range. Priming sizes the groups to the plan's read unit: the rows of a `forebay.Blocks` block, or
  one row when the plan reads rows one at a time.
- **Media as raw bytes.** Media columns are uncompressed `LargeBinary` (the media are compressed already), so
  every value is a plain byte range of the file.
- **Shared values stored once.** A frame two optical-flow pairs share, or a mesh that eight camera views share,
  is written at its first use; later uses point at that copy.
- **Readable by any Arrow tool.** pyarrow, Polars, DuckDB and arrow-rs open a primed media file as a table.

The layout is the trade-off between reading a row's columns together and reading a column alone. Laying rows
out one after another (row-major) gives one request per block of rows, but reading one of eight columns still
moves all eight. Laying columns out one after another (columnar) reads only the columns asked for, but costs a
request per column per block. Row groups sized to the read block get both. Measured on an S3-compatible store
with 20 ms of latency, 128 KiB rows and blocks of 64 rows:

| reading | row-major | groups of 64 rows | columnar |
|---|---|---|---|
| 1 of 8 columns | 8,846 samples/s | 41,521 | 41,134 |
| 4 of 8, spread out | 8,777 | 13,237 | 13,359 |
| all 8 | 8,497 | 8,465 | 6,955 |

The alternatives each miss one of these. Tar shards and TFRecords have no columns and no layout choice.
Parquet stores every value inside an encoded, compressed page, so one image costs a page fetch and decode.
Lance chooses its own blob layout (small values inline, larger ones packed, a separate object for each blob
above about 4 MiB), which forebay cannot size to a plan.

### Why the manifest is separate

A primed dataset's media files are self-describing, and forebay still builds a manifest for them. The two do
different jobs. The media files are storage, read at random from a store. The manifest is the planner's working
set: every row's byte range and small columns. Every process needs it in memory before step 0, because the plan
computes the whole order up front: the permutation, which rows share a block because their bytes are adjacent, the
windows, the weights and the budgets.

A Lance dataset read in place gets a manifest too. Reading that working set from Lance at start-up would cost
more than reading the manifest:

- **Lance decodes; the manifest maps.** Lance stores its tables in its own encodings, so reading them means
  decoding them. The manifest is Arrow IPC (Feather v2), Arrow's in-memory layout written to a file. Each
  machine decompresses it once into a local cache and memory-maps it, so every process on the machine uses
  the same arrays with nothing parsed.
- **Finding the bytes is Lance's work, done once.** Where a blob's bytes are depends on how Lance stored it,
  and only Lance's library resolves that. In a test against a local S3-compatible store with 20 ms of added
  latency, opening a dataset of 65,000 rows and resolving every blob took 0.16 to 1.0 s, depending on its number
  of fragments. Building a manifest took about a second and a peak of 250 MB of memory per million rows. With a manifest, that cost is paid
  once per dataset version instead of by every process of every job.
- **One input for every source.** Files, tar shards and TFRecords need a manifest anyway. Giving Lance
  datasets the same one keeps Lance out of the training path: the [lanes](model.md#lanes-stages-and-outputs) issue plain ranged reads through
  forebay's scheduler, which merges nearby ranges, splits large ones and adapts to the store. In the same
  test, Lance's own reader reached 77% of the speed of raw ranged reads for random rows and 65% for
  sequential ones, because each batched call waits for its slowest read; pipelined, about 92%.

A manifest is built for one version of the dataset
([`forebay.lance.index`][forebay.lance.index] pins the latest unless told otherwise), so
appends and compactions do not change what a running job reads, and rebuilding the manifest picks them up.
Lance keeps an old version's files until its cleanup removes them, so cleanup must not remove a version
that a job is still reading.
