# Language models

Language-model pretraining reads tokenized corpora: long arrays of token ids, cut into fixed-length windows.
[`Pipeline.tokens`][forebay.Pipeline.tokens] delivers those windows as int64 batches on the GPU. The corpus
stays in the files a tokenizer wrote (Megatron `.bin`/`.idx`, NumPy `.npy`, datatrove `.ds` or raw arrays), read
in place from a local disk or an object store. The plan sets the order, blends corpora by weight and resumes
exactly, as it does for images.

```python
--8<-- "snippets/tokens_pretrain.py"
```

```text
(32, 1024) (32, 1024) torch.int64 cuda
code share: 0.300
steps per epoch: 55
```

## Indexing a corpus

[`forebay.index.tokens`][forebay.index.tokens] lists the files, reads only their headers
and sizes, and writes the dataset's manifest. The files, in path order, are one stream of tokens: the end of
one file runs on into the next. A file larger than `piece_mb` (1 GiB by default) becomes several rows, so a row
of the manifest is a piece of a file.

| Files | Format | Token dtype |
|---|---|---|
| `.bin` with its `.idx` (Megatron-LM, NeMo, NeMo Curator) | `TokenFormat.MEGATRON` | from the `.idx` |
| `.npy` arrays | `TokenFormat.NUMPY` | from the header |
| `.ds` with `.ds.index` (datatrove, nanotron) | `TokenFormat.DATATROVE` | from the `.ds.metadata`, else `dtype=` |
| headerless arrays (OLMo and Dolma, nanoGPT's `.bin`) | `TokenFormat.RAW` | `dtype=` |

The format follows the extension unless `format=` names it. Token ids are `uint16`, `uint32` or `int32`, and
every batch holds them as int64, which PyTorch's embeddings and `cross_entropy` targets take.
`.tokens(dtype=forebay.DType.INT32)` delivers int32 instead: half the bytes, and JAX's default integer.

`path=forebay.index.Template(...)` reads fields from each file's path, such as the corpus in the example. They
become row attributes, which `forebay.Mixture` and `forebay.attributes` read.

## Tokenizing a corpus

[`forebay.index.tokenize`][forebay.index.tokenize] turns text into Megatron shards and indexes them. It reads
JSONL (also gzipped), Parquet and text files, encodes the documents in Rust with any Hugging Face tokenizer, on
every core, and writes `.bin` / `.idx` shards of `shard_mb` MiB under the dataset's directory. Ids are `uint16`
when the largest id written fits, the vocabulary's or `eos`, and `int32` otherwise, as Megatron stores them.
`eos=` appends an end-of-document id to every document. A shard is its `.bin`, `.idx` and, with `prompt=`, its
`.loss`. Tokenizing again into the same directory replaces them, and a shard written without `prompt=` has no
`.loss`, so every one of its ids counts. For example, `forebay.index.tokenize("data/web-tok", "data/web/*.jsonl.gz", "gpt2",
eos=50256)` tokenizes a crawl with GPT-2's tokenizer from the Hugging Face Hub.

Megatron-LM, NeMo and any other reader of the format can read the shards too.

## Supervised fine-tuning

With `prompt=`, each record is a prompt and its response. `tokenize` encodes the prompt with the tokenizer's
special tokens and the response without them, and writes a loss mask beside each shard (`.loss`, one byte per
id) that counts the response's ids and the `eos` that follows them. `.tokens(loss_mask=True)` delivers it as
`batch["loss_mask"]`, float32 `(B, seq_len)`, aligned with the targets `tokens[:, 1:]`.

Fine-tuning examples are usually packed whole rather than cut into windows. With
`packing=forebay.DocumentPacking(pad_id)`, each sample holds whole documents, packed best fit and longest
first, and then padding. With `loss_mask=True`, a target in the padding or in the next document counts 0, so a
packed sample trains as its documents would apart. With `documents=forebay.Documents(cu_seqlens=True)`, each
document is a segment of its own, and the padding is one more:

```python
--8<-- "snippets/tokens_sft.py"
```

```text
(4, 64) (4, 64) torch.float32
targets that count: 0.28, padding: 0.02
counted ids: ['[EOS]', 'four', 'five']
```

The loss is the cross-entropy of the targets, weighted by `loss_mask` and divided by its sum. [Training
frameworks](trainers.md#causal-language-models) has tested examples that hand these batches to a Hugging Face
causal LM, in a plain loop, the Transformers `Trainer` and TRL's `SFTTrainer`.

With `loss_mask=True`, [`pipe.explain()`](../concepts/explain.md) reports the supervised targets the training
loop received: how many of the target slots delivered count in the loss, and with a `Mixture` the same per
source.

```text
supervised: 5051 of 7680 target slots delivered count in the loss (65.8%)
  chat: 1211 supervised (24.0% of them), 31.5% of its 3840 slots
  web: 3840 supervised (76.0% of them), 100.0% of its 3840 slots
```

These are the first 30 steps of the [token budget](#a-token-budget) example's pipeline.

datatrove's loss masks (`<file>.ds.loss`) are read the same way. A row without a mask counts every id, so
`loss_mask=True` also serves pretraining: with `documents=forebay.Documents(eos=...)`, a target whose input is
the end-of-document id counts 0, as Megatron-LM's `--eod-mask-loss` does.

Packing needs the documents' bounds, so the dataset needs a document index: Megatron `.idx` files, datatrove
`.ds.index` files, or shards from `forebay.index.tokenize`. A document longer than a sample fills one of its
own and is cut to it. The plan's shuffle sets which documents are packed together:

| `Plan(shuffle=)` | Packed together | Reads |
|---|---|---|
| `forebay.Shuffle.GLOBAL` | the whole epoch | one per document |
| `forebay.Blocks(block, window)` | the documents of `window` blocks of `block` consecutive documents | one per block |
| `forebay.Shuffle.NONE` | the whole epoch, in storage order | one per document |

As with windows, `Blocks` makes the reads large, so it is the faster choice on a slow disk or an object store.

### Chat conversations

`column=forebay.index.Chat(column, template)` reads a column of conversations: lists of `{"role": ..., "content":
...}` messages, as Hugging Face datasets and TRL store them. `tokenize` renders each conversation through the
tokenizer's chat template (or `template`, a Jinja chat template) with transformers, and writes it as one document.
Its loss mask counts the assistant turns only, as TRL's `assistant_only_loss` does: in a conversation of two turns,
the assistant's two answers and the end-of-turn token after each.

The template decides how the mask is found:

| Template | Mask |
|---|---|
| marks the assistant's output with `{% generation %}` ... `{% endgeneration %}` | transformers' `return_assistant_tokens_mask`: the ids rendered inside the blocks |
| has no markers | each assistant message's ids, found by rendering the conversation up to it: its content and its end-of-turn tokens (whitespace after a special token that ends the turn, such as the newline after ChatML's end-of-turn token, does not count) |

Without markers, each prefix of a conversation has to render as a prefix of the whole. A template that renders
earlier turns differently from the last, such as one that drops earlier reasoning, raises a `ValueError`; give it
the markers in `template=`. Rendering needs `transformers`. The tokenizer is a transformers fast tokenizer, a
Hugging Face hub id or directory, or a `tokenizers.Tokenizer` with `template=`.

A dataset that already holds rendered ids and masks, such as a split that TRL has processed into `input_ids` and
`assistant_masks`, is written by [`forebay.index.from_loader`][forebay.index.from_loader] with a
`writer.Tokens()` and a `writer.LossMask()` column. A sample names only the schema's columns, so select those
columns first (`split.select_columns(["input_ids", "assistant_masks"])`).

```python
--8<-- "snippets/tokens_chat.py"
```

```text
check: no problems found
counted ids: ['hello', '[EOS]', 'goodbye', '[EOS]']
same targets: True
```

### Documents cut by packing

A document longer than a sample is cut to its first `seq_len + 1` ids. When a long prompt pushes the whole answer
past the cut, no target of that document counts, and its sample trains on nothing. With `packing` and
`loss_mask=True`, [`pipe.check()`](../concepts/explain.md) counts the documents that are cut and those that lose
every supervised target, before training starts. It reads the document index and the loss masks of the cut
documents:

```text
[warning] packing cuts away every supervised target: 2 of 33 documents are longer than a sample (17 ids) and no target they keep counts in the loss (3 documents are cut in all)
    fix: a larger seq_len, or shorter prompts when preparing the data (cut the prompt, keep the answer), or leave these documents out
```

### Preference pairs

`column=forebay.index.Preference(prompt, chosen, rejected)` reads preference pairs for DPO or ORPO: each record holds a
prompt, a chosen response and a rejected response, as text or as lists of chat messages. `tokenize` tokenizes each
pair once, with the ids TRL's `DPOTrainer` makes, and writes it as one row of a table:

| Column | Holds |
|---|---|
| `chosen_ids`, `rejected_ids` | the prompt's ids followed by the response's, int64 |
| `chosen_loss_mask`, `rejected_loss_mask` | uint8: 0 on the prompt's ids, 1 on the response's |

A text response ends with the tokenizer's end-of-sequence token, which `tokenize` adds when it is missing. The
response starts where the tokenized prompt stops being a prefix of the tokenized prompt and response, as in TRL.
Chat messages are rendered with the tokenizer's chat template, the prompt with its generation prompt. Tokenizing
needs `transformers`.

A pair is one row, so it is one example: `.fields(*forebay.index.Preference.COLUMNS)` delivers both sides of a pair
in the same slot of the same step, on one rank, and a failed read replaces the pair whole. Each column arrives as
its samples' lists end to end, beside `forebay.keys.offsets_of(name)` (`B + 1` int64 offsets: the side's
`cu_seqlens` for packed attention) and `forebay.keys.length_of(name)`. Batches hold `global_batch_size` pairs: a
batch's size does not follow the pairs' lengths.

The map below pads a batch into the inputs of TRL's `DPOTrainer`: `input_ids`, `attention_mask` and
`completion_mask`, the chosen sequences first and the rejected ones after them, padded on the right.

```python
--8<-- "snippets/tokens_preference_map.py"
```

The example checks the result against TRL's `DataCollatorForPreference` on the same pairs:

```python
--8<-- "snippets/tokens_preference.py"
```

```text
torch.Size([8, 7]) 16 completion tokens
```

### Conversations with images

`column=forebay.index.Chat(images="images")` reads conversations for a vision-language model: each record holds its
messages, with an `{"type": "image"}` content entry where each image goes, and its list of images (paths relative to
the record's file, bytes, or `{"bytes": ..., "path": ...}` dicts). The tokenizer is the model's processor, a
transformers `AutoProcessor` or its hub id. `tokenize` renders and masks each conversation as `Chat` does, puts in
place of each image placeholder the ids the processor gives an image of that size, and writes the conversation as one
row of a table:

| Column | Holds |
|---|---|
| `input_ids` | the conversation's ids, the images' ids included, int64 |
| `loss_mask` | uint8: 1 on the assistant turns' ids, 0 elsewhere (image ids never count) |
| `image_starts` | per image, the position of its first id in `input_ids` |
| `image_tiles` | per image, its frames among the decoded pixels |
| `image_index` | per image, its place in the record's list of images |
| `images` (`forebay.index.Chat.IMAGES`) | the images' bytes, with the sizes the processor resizes each to |

`Chat(max_length=)` cuts a long conversation at its end. A cut never splits an image: when it would, the
conversation ends before that image, and the image is left out of the row with its pixels (`image_index` says which
images a row kept).

`forebay.Decoder("image_tiles", column=forebay.index.Chat.IMAGES)` makes the processor's pixels on the engine's
threads: it decodes each image, resizes it with a Lanczos filter as the processor does, and writes its tiles and the
whole image resized to one tile, as uint8, channels first. The output is ragged over frames: `(frames, 3, 512, 512)`
beside `forebay.keys.offsets_of("images")`, a sample's frames being its images' frames in order. The decoder handles
processors that resize to a longest edge and split images into square tiles, as Idefics3's does (SmolVLM, Idefics3);
`tokenize` refuses other processors.

A conversation is one row, so it is one example: its ids, masks and images are in the same slot of the same step, and
an image that fails to decode replaces the whole conversation with another of its batch. `.fields(*forebay.index.Chat.COLUMNS)`
delivers the list columns end to end beside their offsets, so `offsets_of("input_ids")` is the batch's
`cu_seqlens`, `offsets_of("image_starts")` maps each image to its conversation, and `image_tiles` maps it to its
frames.

The map below pads a batch into the inputs of SmolVLM: `input_ids`, `attention_mask` and `labels` padded on the
right, and `pixel_values` normalised to [-1, 1] with `pixel_attention_mask`, each sample's frames followed by zero
frames.

```python
--8<-- "snippets/vlm_chat_map.py"
```

The example checks the result against TRL's `DataCollatorForVisionLanguageModeling` on the same records: the ids,
attention mask, labels and pixel mask are equal, and the pixels differ by at most a few levels of 255 where the two
Lanczos filters round differently (at most 6 levels, 0.12 on average, for the example's images).

```python
--8<-- "snippets/vlm_chat.py"
```

```text
(3, 2010) (3, 30, 3, 512, 512)
```

## Windows

Each source is one stream of tokens. Window `j` of a source holds its tokens `[j * seq_len, j * seq_len +
seq_len + 1)`, so consecutive windows share one token: the last target of a window is the first input of the
next. A batch's `tokens` is `(B, seq_len + 1)`. The inputs are `tokens[:, :-1]` and the next-token targets
`tokens[:, 1:]`, both views of one tensor.

Windows are cut from the stream as it is, so a window can span the end of one document and the start of the
next, as in GPT-2, Megatron and OLMo pretraining. [Document boundaries](#document-boundaries) keep attention
within documents.

With every batch come, per sample, `position`, `epoch`, `row` (the row that holds the window's first token),
`source` (the source's code), `window` (the window's number in its source: its first token is `window *
seq_len`) and `source_epoch` (the window's pass over its source).

## Document boundaries

`.tokens(documents=forebay.Documents(...))` adds each window's document boundaries to the batch, for attention
that stays within documents:

| Key | Contents |
|---|---|
| `cu_seqlens`, `max_seqlen` | int32 segment offsets in the flattened `(B * seq_len)` inputs, from 0 to `B * seq_len`, and the longest segment: the arguments of FlashAttention's variable-length kernels |
| `segment_ids` | int32 `(B, seq_len)`: each input's segment within its window, from 0 |
| `position_ids` | int32 `(B, seq_len)`: each input's position within its segment, from 0 |

A document ends at the end of each file, at each end that a Megatron `.idx` or a datatrove `.ds.index`
records, and after each `eos` id when `Documents(eos=)` names one. Indexing records where the `.idx` and
`.ds.index` arrays are; the lane reads them when it starts. Each window starts a segment of its own, and the
boundaries cover the inputs, `tokens[:, :-1]`.

```python
--8<-- "snippets/tokens_documents.py"
```

```text
(8, 512) (8, 512)
segments: 26 longest: 315
cu_seqlens starts at 0 and ends at 4096
```

## Fill-in-the-middle

`.tokens(fim=forebay.FIM(rate, prefix_id, middle_id, suffix_id))` trains code models to fill in a gap, as
Megatron's FIM dataset does. Each document segment of a window is rewritten with probability `rate`: two
uniform cuts split it into prefix, middle and suffix, and it becomes `prefix_id prefix suffix_id suffix middle_id
middle` (PSM). With probability `spm_rate`, a rewritten segment takes the SPM order instead, `prefix_id
suffix_id suffix middle_id prefix middle`. A trailing end-of-document id stays last. Each rewrite adds three ids,
so the window is cut back to `seq_len + 1` ids, and the boundaries follow the rewritten segments. The draws
depend on the seed and the sample's position, so a resumed or inspected batch is rewritten in the same way.

## Document order

`.tokens(document_order=forebay.DocumentOrder.SHUFFLED)` shuffles each source's documents every epoch before the
windows are cut, as Megatron-LM's GPT dataset does. The documents that share a window then change from epoch to
epoch: a window that ends one document and starts another pairs different documents in each pass. With the
default, `DocumentOrder.STORAGE`, every epoch cuts the same windows from the stream as stored, and the plan's
shuffle permutes those windows.

The order of an epoch is a function of the seed, the source and the source's epoch, so `item_at`, `batch_at`,
resuming and several ranks give the same windows as one uninterrupted run. Every token of a source is in one
window per pass, each document stays whole and in order, and its ends are [document boundaries](#document-boundaries).
The plan's shuffle still orders the windows of each epoch's stream, and `batch["window"]` numbers the windows of
that stream. The documents are those the document boundaries list without `eos`: the files' ends and the ends a
Megatron `.idx` or datatrove `.ds.index` records. A source keeps the order of its few most recent epochs, 8 bytes
a document.

A window then reads its documents' pieces one by one, wherever they are stored, so `Blocks` no longer makes the
reads large: a block of consecutive windows holds documents from anywhere in the source. With the corpus in the
page cache the cost is the copying of many short pieces, as the table shows. On an object store or a cold disk,
each document piece is a read of its own, as under `Shuffle.GLOBAL` with packing.

| Loader (`bench/tokens/bench.py`, warm) | `DocumentOrder.STORAGE` | `DocumentOrder.SHUFFLED` |
|---|---|---|
| forebay, `Shuffle.GLOBAL` | 213,028 | 131,031 |
| forebay, `Blocks(255, 64)` | 191,217 | 168,555 |

Windows of 2049 int64 ids per second delivered to the host, batches of 32, on the corpus of
[Performance](#performance) (2.2 million documents), each the median of three runs measured one after the other.
The first batch comes after 0.9 to 1.1 s instead of 0.2 s: the lane reads the document index and orders the first
epoch's documents. Machine: AMD Ryzen 5 3600 (6 cores), 32 GB, Crucial MX500 SATA SSD.

## Order and reads

The plan's `shuffle` sets the order of every source's windows, afresh each epoch.

| `Plan(shuffle=)` | Order | Reads |
|---|---|---|
| `forebay.Shuffle.GLOBAL` (the default) | every window of the source, permuted | one read per window |
| `forebay.Blocks(block, window)` | `block` consecutive windows per read; the windows of `window` blocks permuted together | one read per block |
| `forebay.Shuffle.NONE` | the source front to back | about 1 MiB per read |

`Blocks` makes the reads large. Disks and object stores deliver far more bytes in reads of 1 MiB and more than
in the few KB of one window. A block of about 1 MiB of tokens is a good default: `block = 2**20 // ((seq_len +
1) * bytes_per_token)`, 128 for 2048-token windows of `uint32` ids. The windows of a step come from at most
`window` blocks, which the lane reads once and keeps until the stream has passed them, so memory is
`window` blocks per source. `pipe.explain()` recommends a block when small reads hold training back.

The order is a function of the seed and the position. Any position's window is computed on its own, so
`pipe.item_at`, `pipe.batch_at`, `pipe.plan_view` and resuming from a checkpoint read no other window.

## Blending corpora

`Plan(weights=forebay.Mixture(attr, proportion={...}))` blends the sources that an attribute names. Each block
of 4096 samples (positions 0 to 4095, 4096 to 8191, and so on) holds each source's share exactly, and within a
block the sources are spread as evenly as whole samples allow. Sources not named in `proportion` share what is left, by their token counts. Each source
cycles through its own epochs, so a small source that is weighted up repeats, each pass in a fresh order, while
a large one is still in its first.

An epoch of the pipeline (`pipe.epoch(e)`, `pipe.steps_per_epoch(e)`) is as many samples as all the sources'
windows together. `batch["epoch"]` counts these epochs, and `batch["source_epoch"]` counts each source's own
passes.

### A token budget

[`pipe.token_budget(tokens)`][forebay.Pipeline.token_budget] says, before training, what a budget of training tokens
holds. The budget counts input tokens over all ranks, `seq_len` per sample, and is a target to reach: its steps
are the fewest, from step 0 and across epoch boundaries, whose samples hold at least `tokens`. Each step delivers
`global_batch_size * seq_len` tokens, except an epoch's last step under `Last.PARTIAL`, which delivers what is left
of the epoch. `token_budget(tokens, epochs=n)` counts a run of `n` epochs instead; when they end first, the budget
reports its `shortfall`, the tokens they lack. For each source it gives the samples and tokens in those steps, its share, and its
passes over its own data. A small source weighted up repeats, and a large one may not finish a pass. With
`loss_mask=True` it also gives each source's supervised targets, since two sources of equal share can carry very
different amounts of loss. Counting those reads the loss masks once, one byte per id; otherwise nothing is read
beyond the manifest and the document index.

```python
--8<-- "snippets/tokens_budget.py"
```

```text
token budget: 500.00K tokens = 1954 steps (10.15 epochs), 500.22K tokens delivered
  source     samples    tokens   share   passes  supervised
  chat        7816   250.11K   50.0%    66.24    78.95K (32%)
  web         7816   250.11K   50.0%     5.50   250.11K (100%)
```

Here half the samples come from the chat records, but a third of their targets count, so the web text carries
three quarters of the loss. A source's supervised targets are its passes times those of one pass over it in
its stored order. The budget is a `forebay.token_budget.TokenBudget`; `as_dict()` gives it as plain values.

## What the plan takes

A token plan takes `seed`, `global_batch_size`, `world_size`, `rank`, `shuffle`, `weights`, `rows` and `last`.
It raises for `units`, `window`, `rule`, `where`, `order`, `epoch_size`, `draws`, `shuffle=forebay.Runs(...)`,
and weights other than a `Mixture` with `proportion`.

`Plan(rows=)` keeps only the rows it names. The streams are built from those rows alone, so no window holds a
token of a row left out: a window that reaches the end of a kept row runs on into the next kept row of its
source, and the join is a document boundary. With a `Mixture`, every source needs at least one kept row.

## Evaluation

`last=` sets an epoch's last step, as for other plans. `Last.WRAP`, the default, carries it on into the next
epoch's first windows. `Last.DROP` skips the epoch's last windows that do not fill a step. `Last.PARTIAL` delivers
them in a smaller batch, so `pipe.epoch(0)` holds every window exactly once: the plan for held-out perplexity.

```python
--8<-- "snippets/tokens_eval.py"
```

```text
steps: 13 | last batch: 1
windows once each: True | targets: 99328
```

With several ranks, the last step's windows go to the first ranks, and the others get fewer or none (an empty
batch). Sum the losses and target counts over the ranks before dividing, rather than averaging per-rank means.
With `loss_mask=True`, count the targets as the mask's sum.

## Performance

`bench/tokens/bench.py` measures windows of 2049 ids per second (`seq_len=2048`, batches of 32) delivered to the
host by each loader in the way its project trains, forebay's as int64 ids (its default). The corpus is
`bench/tokens/corpus.py`'s 4 GiB of uint16 ids (2.1 billion ids in 2.2 million documents), with each loader reading
its own format. The torch loaders run 6
workers. "Cold" evicts the corpus and caps the page cache at 1 GiB (`bench/cold.py`), as for a corpus larger than
memory. Machine: AMD Ryzen 5 3600 (6 cores), 32 GB, Crucial MX500 SATA SSD under LUKS.

| Loader | First batch | Warm windows/s | Cold windows/s |
|---|---|---|---|
| nanoGPT `get_batch` (`np.memmap`, random offsets) | 0.2 s | 26,750 | 147 |
| Megatron-Core `GPTDataset` (no attention mask) | 2.9 s | 23,784 | 7,884 |
| LitData `TokensLoader` | 1.2 s | 71,350 | 52,057 |
| Mosaic Streaming (MDS samples) | 3.0 s | 21,753 | 14,837 |
| forebay, `Shuffle.GLOBAL` | 0.2 s | 213,028 | 51,323 |
| forebay, `Blocks(255, 64)` (1 MiB blocks) | 0.2 s | 191,217 | 86,523 |

The loaders shuffle differently. nanoGPT draws random offsets, and Megatron and forebay's `Shuffle.GLOBAL`
permute every window of the corpus. LitData shuffles its 64 MB chunks and the windows within the chunks that a
worker holds, and Mosaic shuffles its shards and the samples within blocks of shards. forebay's `Blocks` shuffles
the windows of 64 blocks of 1 MiB. A random window costs one small read, so the cold rates of the global
shuffles depend on how many reads a loader keeps in flight: forebay's scheduler keeps the SSD's queue full, and
nanoGPT's page faults come one at a time.
