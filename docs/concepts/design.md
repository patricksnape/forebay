# Design: why forebay works this way

forebay's choices follow from one observation: **a training run's reads are known before it starts.** The
order of the samples, their crops and their augmentations come from a seed, and none of them depends on
what the model does. forebay takes that literally, and the rest of the design follows from it.

## Plan first: the reads are a function

A [`Plan`](model.md#the-plan-is-a-function) is a pure function from the seed, the step and the rank to
the items of that step. It has no shuffle buffer and no iterator state. That buys five things:

- **Lookahead.** The lanes know what step 5,000 reads while step 4,990 trains, so they fetch exactly
  those bytes early and never fetch anything the run will not use. A loader that finds its next sample by
  advancing an iterator can only guess.
- **Fewer, larger reads.** Because the next steps' byte ranges are known, the read scheduler merges nearby
  ranges into one request. The number of requests an epoch costs is a property of the plan, visible before
  training ([Shuffling and IO cost](shuffle.md)).
- **Exact resume on any number of GPUs.** Resuming means asking for step `s`. The global batches are the
  same on 1 or 64 GPUs, so a checkpoint resumes on a different world size.
- **Inspection.** [`plan_view`](../guides/plan-view.md) shows the rows, bytes and requests of any future
  step without reading data and without a GPU. [`check()`][forebay.Pipeline.check] finds plans the data
  cannot satisfy before you pay for them.
- **Reproducibility.** The same seed gives the same batches on any machine and with any thread count, so a
  loss spike at step 31,337 is something you can go back and look at.

### From the plan to baking

If the order of reads is known before training, the data can be rewritten in that order. That is
[baking](bake.md). [`forebay.bake_for`][forebay.bake_for] writes the rows in the order the pipeline's
epoch reads them, at the resolution and in the codec it decodes fastest. A shuffled epoch over files
scattered across a store then becomes long sequential reads of a few large objects. In the baking example,
256 requests become 1, and the zoo's baked datasets make 0.02 to 0.04 requests per sample from object
storage.

Later epochs are still shuffled. Block and window plans mix within the order the bake wrote, and each
sample is still used once per epoch. Baking is optional: every pipeline also runs on data as it was
collected, and `explain()` says when baking would pay.

## Remote storage: latency, not bandwidth

At scale, training data lives in object stores (S3, GCS, an HTTP server), not on the training machine. An
object store answers each request after a fixed delay of tens of milliseconds before the first byte, and it
bills per request. Three numbers follow from that:

- **Requests, not bytes, limit the rate.** With 64 requests in flight at 20 ms each, a loader makes at most
  3,200 requests per second. At one image per request, that is 3,200 images per second whatever the
  bandwidth. Measured here against an S3-compatible store with 20 ms of added latency, globally shuffled
  ImageNet at one request per image delivered 2.3k images/s, and runs of 64 adjacent images per request
  delivered 8.5k ([Choosing settings](performance.md#object-store-s3)).
- **Requests cost money.** At S3's price of $0.0004 per 1,000 GETs, reading a 100 TB dataset in 16 MB
  requests costs about $2.50 per epoch in requests. In 64 KB requests it costs about $600.
- **A prefix has a ceiling.** S3 serves about 5,500 GETs per second per prefix before it throttles.

So forebay reads **byte ranges of large objects**, not one object per sample. Datasets are packed as Lance,
WebDataset shards, TFRecords or a bake. Every request is a ranged read sized by the plan, and the scheduler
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
engine), video on the GPU's decoder (NVDEC), and lossless images are stored as FBZC and decompressed on the
GPU. CPU decoders take over when there is no GPU. Only compressed bytes cross PCIe, and the decoded batch
is born in GPU memory.

Baking helps here too. Re-encoding at the training resolution makes each sample smaller and faster to
decode. Storing ImageNet at a short side of 320 for 224 crops, rather than at full resolution, and tuning
the runtime knobs raised the zoo's ImageNet pipeline from 11.2k to 17.8k images/s.

The uncompressed choice still exists where it fits. A deterministic pipeline over data that sits in local
RAM can bake its exact output tensors (`store=forebay.BakeStore.OUTPUT`). These read at PCIe speed with no
decode, at about 2.5x the bytes of compressed lossless storage. They are the exception for local,
RAM-resident data, not the default.

## Why Lance

Two decisions sit behind forebay's storage: the format it writes when it creates a dataset, and the
**manifest** its engine reads instead of reading that format directly.

### The format forebay writes

The rest of the design asks four things of a dataset format:

- **A sample's media is one byte range.** Reading an image or a clip must be a single ranged request, with
  no scan or decompression of anything around it.
- **Media packs into large objects in an order forebay chooses.** A bake writes samples in plan order so
  that the next steps' reads are contiguous ranges of a few objects.
- **Metadata lives next to the media as columns.** Labels, captions, sizes and a bake's provenance must be
  readable by ordinary tools, not locked in a sidecar.
- **Versions and appends work on object stores,** so a training run reads a fixed snapshot while the
  dataset grows.

The common alternatives each miss one of these:

| format | what it lacks |
|---|---|
| a file per sample | packing: every sample is its own object and its own request |
| WebDataset tar shards, TFRecord | random access and columns: no index, so a reader starts at the front, and metadata is per sample, not columnar |
| Parquet | byte-range media: media sits inside the compressed pages of row groups, so one image costs a page fetch and decode |
| [Lance](https://lance.org) | nothing on this list |

Lance stores media in blob columns. A small blob is stored inline with the row; larger ones are written
back to back into packed sidecar files of up to 1 GiB, and each row records where its bytes are. By
default Lance gives every blob above about 4 MiB an object of its own, which would turn a bake of video
clips back into one object per sample. forebay's writers raise that threshold so that every blob packs: in
a test with clips of 2 to 6 MB, 254 of 255 consecutive clips were contiguous, against 58 with the default.

forebay reads the other formats too, indexed in place ([Getting data in](../guides/ingest.md)). It writes
Lance when it writes a dataset itself: the Lance ingesters and every bake.

### Why the engine reads a manifest

Lance can answer queries over its tables, so a fair question is why forebay builds its own manifest (a
directory of Feather files next to the data, described in [The manifest](manifest.md)) instead of asking
Lance at run time. There are four reasons.

**One engine for every source.** Files, tar shards and TFRecords have no Lance table. Indexing them writes
the same manifest that a Lance dataset gets, so the planner and the lanes never branch on where the data
came from.

**The plan needs every row, not a filtered subset.** Before step 0, the planner computes the whole order:
the permutation, which rows share a block because their bytes are adjacent, windows, weights and batch
budgets. That needs every row's byte range and the small columns that `where`, weights and balance read. A
query that returns matching rows does not save that work; the planner reads the full table either way. The
manifest is that table in Arrow's own layout. Each machine decompresses it once into a local cache and
memory-maps it, so it opens without parsing, and every rank on the machine shares one copy through the
page cache.

**The hot path is plain ranged reads.** Where a blob's bytes live depends on its storage kind, and the
logic that resolves it is Lance's. The manifest builder runs that logic once, through the Lance library,
and writes down `(object, offset, length)` for every row. The lanes then issue their own reads into their
own pinned buffers, through forebay's scheduler, which merges nearby ranges into one request, splits large
ones into parallel parts and adapts its concurrency to the store. In a test against a store with 20 ms of
latency and 4 MiB blobs, Lance's own reader reached 77% of the speed of raw ranged reads for random rows and
65% for sequential ones, because each batched call waits for its slowest read. Pipelining several calls
raised that to about 92%. Reading through the manifest runs at the raw speed by construction.

**A run reads one version.** A manifest is built for one version of the dataset
([`forebay.lance.build_manifest`][forebay.lance.build_manifest] takes the version to pin, by default the
latest). Appends and compactions after that do not change what a running job reads; rebuilding the
manifest picks them up. Lance keeps an old version's files until its cleanup removes them, so cleanup must
not remove a version that a job is still reading.

The Lance dataset stays an ordinary Lance table. Query it with Lance, DuckDB or Polars for analysis; the
manifest carries only the columns that planning needs (chosen when it is built), and forebay's own
`where` filters and [`plan_view`](../guides/plan-view.md) queries run on those.
