# The GPU contract

Every engine that writes a batch on the GPU follows the rules on this page, and any GPU decoder or plug-in interface
added to the engine must follow them too. They keep overlap with training: no generic part of forebay waits for the
GPU to finish, and no buffer is written while a reader may still use it. The image engine and the compressed tensor
engine (`forebay.Tensor(column, decompress=forebay.Decompress.GPU)`) are the reference implementations.

## Three states of GPU work

A piece of GPU work (an upload, a decode, a crop kernel) is in one of three states, and each state allows different
things.

| State | Meaning | What it allows |
|---|---|---|
| Submitted | The work is queued on the engine's stream; nothing about its result is known yet. | Queueing work that depends on it on the same stream, recording an event after it. |
| Safe to read | An event recorded after the work has completed, or a reader's stream waits on that event. | Reading the output on that stream. |
| Validated | The work's own status (nvCOMP's per-chunk status, a decoder's error code) has been read back and checked. | Counting the result as a success or a failure. |

A batch is handed to the consumer while it is submitted: its tensors carry a ready event, and DLPack export makes
the consumer's stream wait on that event, so the host never waits. Validation can therefore finish after delivery.
Two rules follow:

- **A result whose validity decides which example a slot holds is validated before delivery.** The compressed tensor
  engine reads nvCOMP's statuses back before a slot counts as decoded, on its copier thread, so a corrupt chunk is
  a failed example and is replaced like any other ([Failures](#failures)). The wait synchronises the engine's own
  stream on a worker thread, never the consumer's thread or the device.
- **A result validated after delivery fails the loop.** The image engine decodes compressed (FBZC) images on the GPU
  and checks nvCOMP's statuses when the batch's upload completes. A failed status raises at the next
  `next_batch`, with the step it belongs to, or, for the loop's last batch, when the loop ends; it cannot replace an
  example that the consumer already has.

## Buffers are leased through their last use

Each output buffer is leased to one batch at a time, from the moment the engine takes it from its pool until the
consumer releases it.

- **The lease lasts through the last use.** A consumer that keeps a batch keeps its buffers: a pool whose every
  buffer is held while the consumer waits for the next batch grows by one, instead of reusing a held buffer
  (`device::Waiting`).
- **The next writer honours the consumer's release event.** When the consumer drops a tensor exported to its stream,
  forebay records an event on that stream; the next batch that takes the buffer makes the engine's stream wait on it
  before writing. Freed device memory (labels, fields) is released in the same stream order.
- **Staging outlives its copies.** Pinned staging and read buffers go back to their pools only after the copy or
  kernel that reads them has completed, which is checked with events, not by synchronising the stream.
- **Cancelled or dropped work drains before its memory goes.** An engine that finishes (when its loop ends, or when
  it is dropped) closes its pools, aborts its reads and synchronises its own stream once, so no copy still reads
  memory being freed. An error that synchronisation reports raises when the loop ends.

## No whole-device synchronisation

The generic parts of forebay (the planner, delivery, the failure policy, the pools) never call
`cuCtxSynchronize` or synchronise another component's stream. An engine may wait on its own events, or synchronise its
own stream on a worker thread or when it finishes. The one exception is a tensor exported through DLPack without a
consumer stream: its release cannot be ordered after work forebay does not know about, so dropping it waits for the
context.

## Failures

A complete training example is the unit of failure. When a required component of an example fails (an image that
does not decode, a tensor that is corrupt or too large for its column, an audio clip or a 3-D patch whose bytes do
not read or decode), the example keeps its slot, and by default the whole example is replaced by another
example of the same batch: every output of the slot (pixels, tensors, label, fields, row, position, epoch and draw
key) comes from the substitute. The substitute is the next slot of the batch's real examples, in planned order and
wrapping around, whose example succeeded; it keeps its own draw key. A step whose real examples all failed raises an
error, or with `to_torch(on_failure=forebay.OnFailure.REPLACE_OR_ZERO)` is delivered with each failed example zeroed.
With `OnFailure.ZERO` every failed example is zeroed instead of replaced. A zeroed example's payload is zeros (ragged outputs empty, patches the pad value), its slot keeps its planned identity, and
`batch["valid"]` is False at its slot (every batch of a run that can zero has `valid`). The step keeps its number, so every
rank delivers the same steps, and `batch["failures"]` counts each failed example once. Replacement copies and zeroing
run on the engine's stream after the slots' own writes; they never add a host synchronisation. An engine reports a lost
step when the consumer reaches it, after the steps before it.

Beside other engines (images with tensor columns, several cameras), each engine zeroes its failed examples and reports
them; a slot that any engine failed takes, in every engine, the example the same policy picks from the slots no engine
failed, or is zeroed in every engine under `OnFailure.ZERO`, and a step with no such slot follows `on_failure`. Several
cameras read one shared clip plan: a clip that one camera cannot read fails in that camera, and is replaced in every camera like any failure.

## Reservation

A batch's working set must fit before speculative work starts. Each engine sizes its own pools for at least one batch
and grows them when a held buffer would otherwise block the oldest batch. A setting that cannot hold even the oldest
batch's working set is refused when the pipeline opens: a window plan needs a read arena of at least
`4 x (pool_mb + block_mb) + 2 x block_mb` MiB (its oldest window stays resident while the next ones are read), so a
smaller `forebay.tuning.IO(read_arena_mb=)` raises an error that names the size it needs.
