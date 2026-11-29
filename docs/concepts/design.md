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

forebay's engine does not read any storage format directly. It reads a **manifest**: for every row, the byte
ranges of its media and the small columns that plans use ([The manifest](manifest.md)). Anything that lays a
sample's bytes out contiguously can have one, so forebay trains from plain files, WebDataset tar shards and
TFRecords where they are, without converting them ([Getting data in](../guides/ingest.md)).

That leaves the question of what forebay writes when it creates a dataset itself, as the Lance ingesters and
every bake do. The answer is [Lance](https://lance.org), because a bake should be a good dataset in its own
right, not a cache that only forebay can read.

### A dataset you can use without forebay

A Lance dataset is self-describing. Any Lance reader (Lance itself, DuckDB, Polars, LanceDB) can open it,
query its columns and fetch any row's media, with no index of forebay's:

- **Media and metadata in one table.** Images, clips and audio are blob columns; labels, captions, boxes,
  sizes and a bake's provenance (`source_row`) are typed columns beside them. Several media columns per row
  are as natural as one.
- **Media as raw bytes.** A blob is written back to back with its neighbours, not inside a compressed page,
  so a reader fetches one sample's media as one byte range.
- **Versions, appends and deletes,** committed atomically on local disks and object stores alike.

The alternatives each give up one of these. With a manifest, forebay reads tar shards and TFRecords just as
fast, but without forebay they are read from the front, their metadata is a file per sample rather than
columns, and they cannot change without being rewritten. Parquet has the table and the columns, but it
stores every value inside an encoded, compressed page, so reading one image means fetching and decoding the
page around it, and a Parquet file cannot change in place.

Lance does need one setting for forebay's purpose. By default it gives every blob above about 4 MiB an object
of its own, which would turn a bake of video clips back into one object per sample. forebay's writers raise
that threshold so that every blob packs: in a test with clips of 2 to 6 MB, 254 of 255 consecutive clips were
contiguous, against 58 with the default.

### Why the manifest is separate

A bake is Lance, and forebay still builds a manifest for it. The two do different jobs. The Lance dataset is
storage, read at random from a store. The manifest is the planner's working set: every row's byte range and
small columns, which every process needs in memory before step 0, because the plan computes the whole order
(the permutation, which rows share a block because their bytes are adjacent, windows, weights and budgets).

Reading that working set from Lance at start-up would cost more than reading the manifest:

- **Lance decodes; the manifest maps.** Lance stores its tables in its own encodings, so reading them means
  decoding them. The manifest is Arrow IPC (Feather v2), Arrow's in-memory layout written to a file. Each
  machine decompresses it once into a local cache and memory-maps it, so every process on the machine uses
  the same arrays with nothing parsed.
- **Finding the bytes is Lance's work, done once.** Where a blob's bytes are depends on how Lance stored it,
  and only Lance's library resolves that. In a test against a store with 20 ms of latency, opening a dataset
  of 65,000 rows and resolving every blob took 0.16 to 1.0 s, depending on its number of fragments, and
  building a manifest took about a second and 250 MB per million rows. With a manifest, that cost is paid
  once per dataset version instead of by every process of every job.
- **One input for every source.** Files, tar shards and TFRecords need a manifest anyway. Giving Lance
  datasets the same one keeps Lance out of the training path: the lanes issue plain ranged reads through
  forebay's scheduler, which merges nearby ranges, splits large ones and adapts to the store. In the same
  test, Lance's own reader reached 77% of the speed of raw ranged reads for random rows and 65% for
  sequential ones, because each batched call waits for its slowest read; pipelined, about 92%.

A manifest is built for one version of the dataset
([`forebay.lance.build_manifest`][forebay.lance.build_manifest] pins the latest unless told otherwise), so
appends and compactions do not change what a running job reads, and rebuilding the manifest picks them up.
Lance keeps an old version's files until its cleanup removes them, so cleanup must not remove a version
that a job is still reading.
