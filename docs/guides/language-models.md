# Language models

Language-model pretraining reads tokenized corpora: long arrays of token ids, cut into fixed-length windows.
A plan of token windows, `forebay.Plan(units=forebay.TokenWindows(seq_len))`, says which tokens each sample
is, and the [`forebay.Tokens`][forebay.Tokens] source delivers those windows as int64 batches on the GPU. The corpus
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
`forebay.Tokens(dtype=forebay.DType.INT32)` delivers int32 instead: half the bytes, and JAX's default integer.

`fields_from_path=forebay.index.Template(...)` reads fields from each file's path, such as the corpus in the example. They
become row attributes, which `forebay.Mixture` and `forebay.attributes` read.

## Tokenizing a corpus

[`forebay.ingest.tokenize`][forebay.ingest.tokenize] turns text into token files and indexes them, using all CPU cores. This
tokenizes a web crawl with GPT-2's tokenizer:

```python
indexed = forebay.ingest.tokenize(
    "data/web-tok", "data/web/*.jsonl.gz", "gpt2", eos=50256
)
```

It reads JSONL (also gzipped), Parquet and text files, and takes any Hugging Face tokenizer. `eos=` adds an end-of-document
token to every document.

The output is in Megatron's format, so Megatron-LM and NeMo can read it too. Ids are stored as `uint16` if they all fit,
and as `int32` otherwise. Tokenizing into the same directory again replaces the files.

## Supervised fine-tuning

For fine-tuning, only the response counts in the loss, and each sample usually holds several whole examples:

```python
--8<-- "snippets/tokens_sft.py"
```

```text
(4, 64) (4, 64) torch.float32
targets that count: 0.28, padding: 0.02
counted ids: ['[EOS]', 'four', 'five']
```

Four arguments make the difference from pretraining:

| argument | effect |
|---|---|
| `tokenize(prompt=)` | names the field with the prompt, and stores which tokens belong to the response |
| `forebay.Tokens(loss_mask=True)` | delivers `batch["loss_mask"]`: 1 for each target that counts |
| `forebay.TokenWindows(seq_len, packing=forebay.DocumentPacking(pad_id))` | fills each sample with whole documents, then padding |
| `forebay.Tokens(documents=...)` | delivers the document boundaries, so that attention stays within each document |

The mask has shape `(B, seq_len)` and matches the targets, `tokens[:, 1:]`. It counts the response and the end-of-document
token after it. Padding never counts, and neither does the first token of the next document. The loss is the cross-entropy
multiplied by the mask and divided by the mask's sum.

[Training frameworks](trainers.md#causal-language-models) has tested examples for Hugging Face models, in a plain loop, the
Transformers `Trainer` and TRL's `SFTTrainer`.

### How documents are packed

Documents are packed longest first, each where it leaves the least space. The plan's shuffle decides which documents can
share a sample:

| `Plan(shuffle=)` | packed together | reads |
|---|---|---|
| `forebay.Shuffle.GLOBAL` | the whole epoch | one per document |
| `forebay.Blocks(block, window)` | `window` blocks of `block` neighbouring documents | one per block |
| `forebay.Shuffle.NONE` | the whole epoch, in stored order | one per document |

`Blocks` is faster on a slow disk or an object store, because its reads are larger.

Packing needs to know where documents start and end. `forebay.ingest.tokenize` records this, and so do Megatron's `.idx`
and datatrove's `.ds.index` files.

### How much of the data counts

With `loss_mask=True`, [`pipe.explain()`](../concepts/explain.md) reports how many of the delivered targets count, for each
source of a [mixture](#blending-corpora):

```text
supervised: 5051 of 7680 target slots delivered count in the loss (65.8%)
  chat: 1211 supervised (24.0% of them), 31.5% of its 3840 slots
  web: 3840 supervised (76.0% of them), 100.0% of its 3840 slots
```

These are the first 30 steps of the pipeline under [A token budget](#a-token-budget).

Data without a mask counts every token, so masked and unmasked sources can be mixed. datatrove's masks
(`<file>.ds.loss`) are read too. For pretraining, `loss_mask=True` with `documents=forebay.Documents(eos=...)` leaves out
the targets that follow an end-of-document token, as Megatron-LM's `--eod-mask-loss` does.

### Chat conversations

To fine-tune on conversations, pass a [`Chat`][forebay.ingest.Chat] as the column. Each record holds a list of messages,
`{"role": ..., "content": ...}`, as in Hugging Face datasets:

```python
--8<-- "snippets/tokens_chat.py"
```

```text
check: no problems found
counted ids: ['hello', '[EOS]', 'goodbye', '[EOS]']
same targets: True
```

Each conversation is rendered with the tokenizer's chat template, or with the one you pass as `template=`, and becomes one
document. Only the assistant's turns count in the loss, including the token that ends each turn. This matches TRL's
`assistant_only_loss`.

How forebay finds the assistant's turns depends on the template:

- **A template with `{% generation %}` markers** says itself which parts count.
- **For other templates**, forebay renders the conversation up to each assistant message, and compares. This works only if
  the start of a conversation is rendered the same however it continues. A template that, for example, drops the reasoning
  of earlier turns raises a `ValueError`. Add the markers to such a template and pass it as `template=`.

Rendering needs the `transformers` package.

If your dataset already has token ids and masks, for example from TRL's own preprocessing, write them with
[`forebay.ingest.from_loader`][forebay.ingest.from_loader], using a `writer.Tokens()` and a `writer.LossMask()` column. Select
those two columns first: `split.select_columns(["input_ids", "assistant_masks"])`.

### Documents cut by packing

A document longer than a sample is cut at the end. If a long prompt pushes the whole answer past the cut, nothing is left
to learn from. [`pipe.check()`](../concepts/explain.md) finds such documents before training:

```text
[warning] packing cuts away every supervised target: 2 of 33 documents are longer than a sample (17 ids) and no target they keep counts in the loss (3 documents are cut in all)
    fix: a larger seq_len, or shorter prompts when preparing the data (cut the prompt, keep the answer), or leave these documents out
```

### Preference pairs

`column=forebay.ingest.Preference(prompt, chosen, rejected)` reads preference pairs for DPO or ORPO: each record holds a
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

A pair is one row, so it is one example: `forebay.Fields(*forebay.ingest.Preference.COLUMNS)` delivers both sides of a pair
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

`column=forebay.ingest.Chat(images="images")` reads conversations for a vision-language model: each record holds its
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
| `images` (`forebay.ingest.Chat.IMAGES`) | the images' bytes, with the sizes the processor resizes each to |

`Chat(max_length=)` cuts a long conversation at its end. A cut never splits an image: when it would, the
conversation ends before that image, and the image is left out of the row with its pixels (`image_index` says which
images a row kept).

`forebay.Image(forebay.ingest.Chat.IMAGES, select=forebay.Tiles(512))` makes the processor's pixels on the engine's
threads: it decodes each image, resizes it with a Lanczos filter as the processor does, and writes its tiles and the
whole image resized to one tile, as uint8, channels first. The output is ragged over frames: `(frames, 3, 512, 512)`
beside `forebay.keys.offsets_of("images")`, a sample's frames being its images' frames in order. The decoder handles
processors that resize to a longest edge and split images into square tiles, as Idefics3's does (SmolVLM, Idefics3);
`tokenize` refuses other processors.

A conversation is one row, so it is one example: its ids, masks and images are in the same slot of the same step, and
an image that fails to decode replaces the whole conversation with another of its batch. `forebay.Fields(*forebay.ingest.Chat.COLUMNS)`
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

`forebay.Tokens(documents=forebay.Documents(...))` adds each window's document boundaries to the batch, for attention
that stays within documents:

| Key | Contents |
|---|---|
| `cu_seqlens`, `max_seqlen` | int32 segment offsets in the flattened `(B * seq_len)` inputs, from 0 to `B * seq_len`, and the longest segment: the arguments of FlashAttention's variable-length kernels |
| `segment_ids` | int32 `(B, seq_len)`: each input's segment within its window, from 0 |
| `position_ids` | int32 `(B, seq_len)`: each input's position within its segment, from 0 |

A document ends at the end of each file, at each end that a Megatron `.idx` or a datatrove `.ds.index`
records, and after each `eos` id when `Documents(eos=)` names one. Indexing records where the `.idx` and
`.ds.index` arrays are; the source reads them when it starts. Each window starts a segment of its own, and the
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

`forebay.Tokens(fim=forebay.FIM(rate, prefix_id, middle_id, suffix_id))` trains code models to fill in a gap, as
Megatron's FIM dataset does. Each document segment of a window is rewritten with probability `rate`: two
uniform cuts split it into prefix, middle and suffix, and it becomes `prefix_id prefix suffix_id suffix middle_id
middle` (PSM). With probability `spm_rate`, a rewritten segment takes the SPM order instead, `prefix_id
suffix_id suffix middle_id prefix middle`. A trailing end-of-document id stays last. Each rewrite adds three ids,
so the window is cut back to `seq_len + 1` ids, and the boundaries follow the rewritten segments. The draws
depend on the seed and the sample's position, so a resumed or inspected batch is rewritten in the same way.

## Document order

`forebay.TokenWindows(seq_len, order=forebay.DocumentOrder.SHUFFLED)` shuffles each source's documents every epoch before the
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

A window then reads its documents' pieces one by one, wherever they are stored, so `Blocks` does not make the
reads large: a block of consecutive windows holds documents from anywhere in the source. With the corpus in the
page cache the cost is the copying of many short pieces, as the table shows. On an object store or a cold disk,
each document piece is a read of its own, as under `Shuffle.GLOBAL` with packing.

| Loader (`bench/tokens/bench.py`, warm) | `DocumentOrder.STORAGE` | `DocumentOrder.SHUFFLED` |
|---|---|---|
| forebay, `Shuffle.GLOBAL` | 213,028 | 131,031 |
| forebay, `Blocks(255, 64)` | 191,217 | 168,555 |

Windows of 2049 int64 ids per second delivered to the host, batches of 32, on the corpus of
[Performance](#performance) (2.2 million documents), each the median of three runs measured one after the other.
The first batch comes after 0.9 to 1.1 s instead of 0.2 s: the source reads the document index and orders the first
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
`window` blocks, which the source reads once and keeps until the stream has passed them, so memory is
`window` blocks per source. `pipe.explain()` recommends a block when small reads hold training back.

The order is a function of the seed and the position. Any position's window is computed on its own, so
`pipe.item_at`, `pipe.batch_at`, `plan.view` and resuming from a checkpoint read no other window.

## Blending corpora

`Plan(weights=forebay.Mixture(attr, proportion={...}))` blends the sources that an attribute names. Each block
of 4096 samples (positions 0 to 4095, 4096 to 8191, and so on) holds each source's share exactly, and within a
block the sources are spread as evenly as whole samples allow (`spread=forebay.Spread.RANDOM` places them at
random instead). Sources not named in `proportion` share what is left, by their token counts. Each source cycles
through its own epochs, so a small source that is weighted up repeats, each pass in a fresh order, while a large one
is still in its first. [`forebay.Schedule`][forebay.Schedule] changes the shares at given steps, as for an anneal
on high-quality data: each source goes on from where it was ([Mixtures](../concepts/sampling.md#mixtures)).

An epoch of the pipeline (`pipe.epoch(e)`, `plan.steps(e)`) is as many samples as all the sources'
windows together. `batch["epoch"]` counts these epochs, and `batch["source_epoch"]` counts each source's own
passes.

### A token budget

Before training, [`pipe.token_budget(tokens)`][forebay.Pipeline.token_budget] shows what a run of that many tokens will see
of each source:

```python
--8<-- "snippets/tokens_budget.py"
```

```text
token budget: 500.00K tokens = 1954 steps (10.15 epochs), 500.22K tokens delivered
  source     samples    tokens   share   passes  supervised
  chat        7816   250.11K   50.0%    66.24    78.95K (32%)
  web         7816   250.11K   50.0%     5.50   250.11K (100%)
```

Two columns deserve attention. `passes` says how often the run repeats a source: here it sees the small chat source 66
times. `supervised`, shown with `loss_mask=True`, counts the tokens that contribute to the loss: half of the samples are
chat, but the web text carries three quarters of the loss.

The budget counts input tokens over all ranks. If your run stops after a number of epochs, pass `epochs=n`, and the report
says how many tokens are missing in its `shortfall`.

## What the plan takes

A token plan's units are [`forebay.TokenWindows`][forebay.TokenWindows]: the window length, packing, document order
and the column of ids. It also takes `seed`, `global_batch_size`, `world_size`, `rank`, `shuffle`, `weights`, `rows`
and `last`. It raises for `window`, `rule`, `where`, `order`, `epoch_size`, `draws`, `shuffle=forebay.Runs(...)`,
and weights other than a `Mixture` with `proportion` or a `Schedule` of them.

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
