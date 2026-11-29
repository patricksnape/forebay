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

The engine reads a **manifest**. For every row, it holds the byte ranges of the row's media and its small
columns (labels, sizes, durations). Any container that can say where a sample's bytes are works with it:
plain files ([`forebay.index.files`][forebay.index.files], [`forebay.index.table`][forebay.index.table]),
WebDataset tar shards and TFRecord files indexed in place, and bakes
([Getting data in](../guides/ingest.md)).

When forebay writes a dataset itself, as the Lance ingesters and every bake do, it writes
[Lance](https://lance.org). Lance is the open format that does all of the following at once:

- **Random access to large blobs.** A row's image or video is stored as a blob: its bytes sit in a packed
  file, addressable by byte range, with no scan or decompression of anything around them. Parquet keeps
  media inside the compressed pages of row groups. A tar shard has no index or columns of its own, so
  forebay builds one when it indexes shards.
- **Packing.** Many blobs go into a few large objects, back to back, so a bake in plan order becomes
  contiguous ranges. The plan-first design needs exactly that.
- **Metadata next to the media.** Labels, captions, annotations and the bake's provenance (`source_row`)
  are columns of the same table. DuckDB, Polars and pandas can read them, and they are what forebay's own
  `where` filters and weights see.
- **Versions and appends,** on local disks and object stores alike.

forebay does not use Lance's reader in the training path. The manifest builder reads Lance's metadata once
to learn where each blob is. After that, the lanes issue their own ranged reads into their own pinned
buffers, so a Lance dataset reads as fast as raw ranged requests to a plain file. Measured while this was
designed (4 MiB blobs, a store with 20 ms latency), Lance's own reader reached about 92% of that speed when
its calls were pipelined. Going through the manifest therefore costs nothing and removes Lance from the
hot path.
