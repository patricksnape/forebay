# Language models

To predict the next token at four positions, you need five token IDs. Suppose the first
five IDs in a file are `10, 20, 30, 40, 50`. Shift the sequence by one place to pair each
input with its target.

| Position | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| Input | 10 | 20 | 30 | 40 |
| Target | 20 | 30 | 40 | 50 |

[`forebay.TokenWindows`][forebay.TokenWindows] tells the plan how many predictions to make
per sample. [`forebay.Tokens`][forebay.Tokens] reads one extra token for the final target.
The slices `tokens[:, :-1]` and `tokens[:, 1:]` give you inputs and targets without copying
the batch.

## Read a batch for pretraining

The example creates two small corpora of random token IDs in NumPy files. It uses PyTorch
and a CUDA GPU. Run it in an empty directory. If you already have [token files](#indexing-a-corpus),
you can start at `forebay.index.tokens` and adapt the paths to your data.

Each batch has 32 windows of 1,024 predictions. The plan draws 30% of the windows from
`code` and the rest from `web`. The loop measures the mix over 100 steps.

```python
--8<-- "snippets/tokens_pretrain.py"
```

```text
(32, 1024) (32, 1024) torch.int64 cuda
code share: 0.300
steps per epoch: 55
```

The batch contains `(32, 1025)` token IDs. Both slices have shape `(32, 1024)`. The first epoch
ends after 55 steps, so the loop continues into a second epoch to finish counting.

## Indexing a corpus

[`forebay.index.tokens`][forebay.index.tokens] reads the file headers and sizes and writes
a manifest. The token files stay on disk or in the object store. Within a source, Forebay
treats the files in path order as one stream. A file larger than `piece_mb` (1 GiB by default)
occupies several manifest rows.

| Files | Format | Token dtype |
|---|---|---|
| `.bin` with its `.idx` (Megatron-LM, NeMo, NeMo Curator) | `TokenFormat.MEGATRON` | from the `.idx` |
| `.npy` arrays | `TokenFormat.NUMPY` | from the header |
| `.ds` with `.ds.index` (datatrove, nanotron) | `TokenFormat.DATATROVE` | from the `.ds.metadata`, else `dtype=` |
| headerless arrays (OLMo and Dolma, nanoGPT's `.bin`) | `TokenFormat.RAW` | `dtype=` |

Forebay infers the format from the extension unless you supply `format=`. The files can
store `uint16`, `uint32` or `int32` token IDs. By default, batches use `int64`, which PyTorch
accepts for embeddings and cross-entropy targets. To halve the size of the token tensor,
use `forebay.Tokens(dtype=forebay.DType.INT32)`.

In the example above, `fields_from_path=forebay.index.Template("{corpus}/**")` records
the folder name for each file. `forebay.Mixture` uses this column to choose between
`web` and `code`. You can inspect it with `forebay.attributes`.

## Tokenizing a corpus

[`forebay.ingest.tokenize`][forebay.ingest.tokenize] turns text into token files and indexes them, using all CPU cores.
For example, you can tokenize a web crawl with the GPT-2 tokenizer.

```python
indexed = forebay.ingest.tokenize(
    "data/web-tok", "data/web/*.jsonl.gz", "gpt2", eos=50256
)
```

It reads JSONL (also gzipped), Parquet and text files, and takes any Hugging Face tokenizer. `eos=` adds an end-of-document
token to every document.

The output is in Megatron's format, so Megatron-LM and NeMo can read it too. Forebay stores IDs as `uint16` if they all fit,
and as `int32` otherwise. Choose an empty output directory. To replace an existing dataset and delete its old files,
pass `overwrite=True`.

## Supervised fine-tuning

For supervised fine-tuning, the model reads a prompt and learns to predict a response.
Consider the question “what is two plus three” and the answer “five”. The example tokenizer
assigns one ID to each word and adds an end-of-document token, `[EOS]`.

| Input | what | is | two | plus | three | five |
|---|---|---|---|---|---|---|
| Target | is | two | plus | three | five | `[EOS]` |
| Loss mask | 0 | 0 | 0 | 0 | 1 | 1 |

The first `1` lines up with the **target** “five”. The model sees “three” at that position
and uses the prompt to predict the answer. The second `1` teaches it when to stop.

This example uses the `tokenizers` package to build a small vocabulary locally. Run it in
an empty directory. It writes `data/sft.jsonl` and replaces any dataset at `data/sft-tok`.

```python
--8<-- "snippets/tokens_sft.py"
```

```text
(4, 64) (4, 64) torch.float32
targets that count: 0.28, padding: 0.02
counted ids: ['[EOS]', 'four', 'five']
```

Only “four”, “five” and `[EOS]` contribute to the loss. The rest of the batch contains
prompt tokens and padding. Several prompt–response pairs share each row.

1. Pass `prompt="prompt"` and `column="response"` to `forebay.ingest.tokenize` to record
   which tokens belong to the answer.
2. Use `DocumentPacking(pad_id=0)` to [fit several documents into a window](#how-documents-are-packed).
3. Set `loss_mask=True` on `forebay.Tokens`. Multiply the per-token losses by `batch["loss_mask"]`,
   sum them and divide by the mask sum. The mask excludes padding and the first token of
   the next document.
4. To keep attention within each document, request [document boundaries](#document-boundaries)
   and pass them to an attention implementation that uses them. The loss mask only determines
   which predictions contribute to the loss.

See [Training frameworks](trainers.md#causal-language-models) for examples with Hugging Face
models, the Transformers `Trainer` and TRL's `SFTTrainer`.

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

How Forebay finds the assistant's turns depends on the template:

- **A template with `{% generation %}` markers** says itself which parts count.
- **For other templates**, Forebay renders the conversation up to each assistant message, and compares. This works only if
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

The example checks the result against TRL's `DataCollatorForVisionLanguageModeling` on the same records: the ids,
attention mask, labels, pixel mask and pixels are equal.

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
| `image_patches` | per image, its number of patches: 0 for an image that fits one |
| `image_index` | per image, its place in the record's list of images |
| `images` (`forebay.ingest.Chat.IMAGES`) | the images' bytes, with the sizes the processor resizes each to |

`Chat(max_length=)` cuts a long conversation at its end. A cut never splits an image: when it would, the
conversation ends before that image, and the image is left out of the row with its pixels (`image_index` says which
images a row kept).

SmolVLM's processor resizes an image, cuts it into 512 x 512 patches, and adds an overview: the whole image
resized to one patch. The patches and the overview are two `forebay.Image` sources of the one column:

| Source | Delivers |
|---|---|
| `forebay.Image(Chat.IMAGES, name="patches", select=forebay.Patches())` | `(patches, 3, 512, 512)`: each image's patches in row-major order |
| `forebay.Image(Chat.IMAGES, name="overview")`, with `forebay.Resize((512, 512))` | `(images, 3, 512, 512)`: each image whole |

Both are `uint8`, and ragged: a sample's patches, or images, are those between its two entries of
`forebay.keys.offsets_of("patches")`, or `offsets_of("overview")`. Each image is read and decoded once, on the engine's
threads. Its patches are cut from the size its processor resizes it to, and its overview is resized from that size as
well, so the pixels are the processor's. `forebay.Interpolation.LANCZOS` is the filter SmolVLM resizes with. Leave out
a source you do not need, and add one for each further size.

Whole images of a conversation take one `forebay.Resize((height, width))` and no other transform. Normalise them in a
`.map`, as below. `tokenize` accepts the processors of Idefics3 and SmolVLM, and those of
[Qwen2-VL, Qwen2.5-VL and Qwen3-VL](#qwen-vl). It refuses others.

A conversation is one row, so it is one example: its ids, masks and images are in the same slot of the same step, and
an image that fails to decode replaces the whole conversation with another of its batch. `forebay.Fields(*forebay.ingest.Chat.COLUMNS)`
delivers the list columns end to end beside their offsets, so `offsets_of("input_ids")` is the batch's
`cu_seqlens`, `offsets_of("image_starts")` maps each image to its conversation, and `image_patches` maps it to its
patches.

The map below pads a batch into the inputs of SmolVLM: `input_ids`, `attention_mask` and `labels` padded on the
right, and `pixel_values` normalised to [-1, 1] with `pixel_attention_mask`. Each image's patches are followed by
its overview, and each sample's frames by zero frames.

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

### Qwen-VL

A Qwen processor resizes an image once, to sides that are multiples of 28 pixels (32 for Qwen3-VL) and an area between
its `min_pixels` and `max_pixels`, and cuts it into 14 x 14 patches (16 x 16). It has no overview, so one source reads
the images: `forebay.Image(Chat.IMAGES, name="patches", select=forebay.Patches())` delivers `(patches, 3, 14, 14)`,
`uint8`, in the order the model merges them. Set the pixel limits on the processor you give to `tokenize`.

The dataset has two more columns, which you add to `forebay.Fields`:

| Column | Holds |
|---|---|
| `image_grid_thw` | per image, `(1, rows, columns)` of its patches |
| `position_ids` | per id, Qwen's `(time, height, width)` position in its conversation |

The function below makes the model's inputs from a batch. The conversations of a batch lie end to end in one row, so no id is padding.
The patches cross to the GPU as `uint8`, an eighth of the bytes of the processor's `pixel_values`, and are normalised
there.

```python
--8<-- "snippets/qwen_vl_map.py"
```

Call the model with `use_cache=False`. Transformers separates packed conversations by their positions only without a
cache. With one, each conversation also attends to those before it, and nothing warns you.

```python
--8<-- "snippets/qwen_vl.py"
```

```text
(1, 1098) (3864, 1176)
```

### Priming the images

Every epoch decodes each photo and resizes it. [Priming](../concepts/priming.md) resizes it once:

```python
primed = forebay.priming.prime_for(pipe, "data/qwen-vl-primed").pipeline
```

The copy holds each image at the size its processor gives it, so it saves the most where the photos are much larger than
that. Photos are stored as JPEG at quality 95: the patches are then close to the processor's, not equal to them. For equal
pixels, pass `codec=forebay.Codec.PNG`, which takes several times the space. The IDs and grids do not change.
For a smaller copy, call [`forebay.prime`][forebay.prime] with
`transcode={Chat.IMAGES: forebay.writer.Image(forebay.Codec.JPEG, quality=85)}`, and read it with
[`primed_pipeline`][forebay.priming.primed_pipeline]. Prime again after you tokenize with other pixel limits.

## Windows

For consecutive windows in the same source, the last target of one window becomes the
first input of the next. In the [four-position example](#language-models), the next window
begins with token `50`. For a sequence length of `seq_len`, window `j` starts at token
`j * seq_len` and contains `seq_len + 1` IDs.

A window can cross a document boundary. To find where it came from, inspect the batch.

| Field | What it identifies |
|---|---|
| `position`, `epoch` | The sample's place in the training stream and its epoch |
| `row` | The manifest row containing the first token |
| `source`, `window` | The numeric ID of the source and the window number within that source |
| `source_epoch` | Which pass through the source produced the window |

## Document boundaries

Suppose a window holds the end of one article and the beginning of another. To prevent
the second article from attending to the first, pass `documents=forebay.Documents(...)` to
`forebay.Tokens`. Choose the fields your model needs and use them in its attention layer.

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

The eight windows contain 4,096 input positions in total. The offsets in `cu_seqlens` divide
those positions into 26 segments. The longest contains 315 tokens.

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
| Forebay, `Shuffle.GLOBAL` | 213,028 | 131,031 |
| Forebay, `Blocks(255, 64)` | 191,217 | 168,555 |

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
host by each loader in the way its project trains, Forebay's as int64 ids (its default). The corpus is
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
| Forebay, `Shuffle.GLOBAL` | 0.2 s | 213,028 | 51,323 |
| Forebay, `Blocks(255, 64)` (1 MiB blocks) | 0.2 s | 191,217 | 86,523 |

The loaders shuffle differently. nanoGPT draws random offsets, and Megatron and Forebay's `Shuffle.GLOBAL`
permute every window of the corpus. LitData shuffles its 64 MB chunks and the windows within the chunks that a
worker holds, and Mosaic shuffles its shards and the samples within blocks of shards. Forebay's `Blocks` shuffles
the windows of 64 blocks of 1 MiB. A random window costs one small read, so the cold rates of the global
shuffles depend on how many reads a loader keeps in flight: Forebay's scheduler keeps the SSD's queue full, and
nanoGPT's page faults come one at a time.
