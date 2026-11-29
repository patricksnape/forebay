# Design: why forebay works this way

forebay's choices follow from one observation: **a training run's reads are known before it starts.** The
order of the samples, their crops and their augmentations come from a seed; nothing about them depends on
what the model does. forebay takes that literally, and the rest of the design follows from it.

## Plan first: the reads are a function

A [`Plan`](model.md#the-plan-is-a-function) is a pure function from the seed, the step and the rank to
the items of that step. There is no shuffle buffer and no iterator state. What that buys:

- **Lookahead.** The lanes know what step 5,000 reads while step 4,990 trains, so they fetch exactly
  those bytes early, and never anything the training run will not use. A loader that discovers its
  next sample by advancing an iterator can only guess.
- **Fewer, larger reads.** With the next steps' byte ranges known, the read scheduler merges nearby ranges
  into one request. How many requests an epoch costs is a property of the plan, visible before training
  ([Shuffling and IO cost](shuffle.md)).
- **Exact resume, any number of GPUs.** Resuming is asking for step `s`; the global batches are the same on
  1 or 64 GPUs, so a checkpoint resumes on a different world size.
- **Inspectable.** [`plan_view`](../guides/plan-view.md) shows any future step (rows, bytes, requests)
  without reading data or a GPU, and `check()` finds plans the data cannot satisfy before you pay for them.
- **Reproducible.** The same seed gives the same batches on any machine and thread count, which is what
  makes a loss spike at step 31,337 something you can look at.

### From the plan to baking

If the order of reads is known before training, the data can be rewritten in that order. That is
[baking](bake.md): `forebay.bake_for(pipe)` writes the rows in the order the pipeline's epoch reads them, at the
resolution and in the codec it decodes fastest. A shuffled epoch over files scattered across a store then
becomes long sequential reads of a few large objects. In the baking example that is 256 requests becoming 1,
and the zoo's baked datasets read 0.02 to 0.04 requests per sample from object storage. Later epochs are
still shuffled: block and window plans mix within the order the bake wrote, and each sample is still used
once per epoch. Baking is optional, since every pipeline also runs on data as it was collected, and
`explain()` says when it would pay.

## Remote storage: latency, not bandwidth

At scale, training data lives in object stores (S3, GCS, an HTTP server), not on the training machine. An
object store answers each request after a fixed delay, tens of milliseconds before the first byte, and
bills per request. Three numbers follow:

- **Requests, not bytes, limit the rate.** With 64 requests in flight and 20 ms each, a loader makes at most
  3,200 requests per second. One image per request is 3,200 images per second whatever the bandwidth.
  Measured here against an S3-compatible store with 20 ms added latency: ImageNet globally shuffled, one
  request per image, delivered 2.3k images/s, and 8.5k with runs of 64 adjacent images per request
  ([Choosing settings](performance.md#object-store-s3)).
- **Requests cost money.** At S3's price of $0.0004 per 1,000 GETs, a 100 TB dataset read in 16 MB requests
  costs about $2.50 per epoch in requests, and in 64 KB requests about $600.
- **A prefix has a ceiling.** S3 serves about 5,500 GETs per second per prefix before throttling.

So forebay reads **byte ranges of large objects**, not one object per sample: datasets are packed (Lance,
WebDataset shards, TFRecords, or a bake), every request is a ranged read sized by the plan, the scheduler
coalesces neighbours, and the shuffle modes (`Runs`, `Blocks`, window plans) let you trade randomness for
fewer, larger requests with the cost shown up front (`pipe.tradeoffs()`). For a video, a 2-second clip of a
2-hour file costs a 2-second byte range, found through an index of the file's keyframes.

## Compressed data, decoded on the GPU

Once requests are under control, bytes are what remain, and every byte travels the network or disk, host
memory and PCIe before the GPU sees it. Decoded pixels are much larger than their compressed form:

- an average ImageNet JPEG is about 110 KB; its decoded pixels (about 400 x 350 x 3) are about 420 KB, 4x;
- a 1080p video at 8 Mbit/s is 1 MB per second of H.264; decoded (YUV 4:2:0, 30 fps) it is about 93 MB per
  second, 90x.

Storing datasets decoded (raw pixel arrays, uncompressed frames) multiplies storage, the bandwidth every
epoch needs, and the page cache needed to hold it. forebay keeps data compressed end to end and decodes where
the pixels are used: JPEG on the GPU (nvJPEG and the hardware JPEG engine), video on the GPU's decoder
(NVDEC), lossless images as FBZC (decompressed on the GPU), with CPU decoders when there is no GPU. Only
compressed bytes cross PCIe, and the decoded batch is born in GPU memory.

Baking helps here too. Re-encoding at the training resolution makes each sample smaller and faster to decode.
ImageNet stored at a short side of 320 for 224 crops rather than at full resolution, with the runtime knobs
tuned, raised the zoo's ImageNet pipeline from 11.2k to 17.8k images/s. The uncompressed choice still exists where it fits: a deterministic
pipeline over data that sits in local RAM can bake its exact output tensors (`store=forebay.BakeStore.OUTPUT`),
which read at PCIe speed with no decode, at about 2.5x the bytes of compressed lossless storage. It is the
exception for local, RAM-resident data, not the default.

## Why Lance

The engine reads a **manifest**: for every row, the byte ranges of its media and its small columns (labels,
sizes, durations). Any container that can say where a sample's bytes are works with it: plain files
(`index_files`, `index_table`), WebDataset tar shards and TFRecord files (indexed in place), a bake
([Getting data in](../guides/ingest.md)).
When forebay writes a dataset itself (the Lance ingesters and every bake), it writes
[Lance](https://lance.org), because Lance is the open format that does all of these at once:

- **Random access to large blobs.** A row's image or video is stored as a blob: its bytes in a packed file,
  addressable by byte range, with no scan or decompression of anything around it. Parquet keeps media inside
  the compressed pages of row groups; a tar shard has no index or columns of its own (forebay builds one
  when it indexes shards).
- **Packing.** Many blobs go into a few large objects, back to back, so a bake in plan order becomes
  contiguous ranges: the property the plan-first design needs.
- **Metadata next to the media.** Labels, captions, annotations and the bake's provenance (`source_row`) are
  columns of the same table, readable with DuckDB, Polars or pandas, which is how forebay's own `where=`
  and weights see them.
- **Versions and appends,** on local disks and object stores alike.

forebay does not use Lance's reader in the training path. The manifest builder reads Lance's metadata once
(where each blob is), and the lanes issue their own ranged reads into their own pinned buffers, so a Lance
dataset reads as fast as raw ranged requests to a plain file. Lance's own reader, measured while this was
designed (4 MiB blobs, a store with 20 ms latency), reached about 92% of that when its calls were pipelined, so going through the manifest costs
nothing and removes Lance from the hot path.
