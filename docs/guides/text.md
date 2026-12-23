# Text

Captions, prompts and tags travel with the images. The [`forebay.Text`][forebay.Text] source delivers a
string column with every batch as a list of `str`. It first applies deterministic text augmentation to
each use, and it can tokenize the result. CLIP-style pretraining needs this to pick one of several
captions per image and tokenize it to 77 ids. Stable Diffusion fine-tuning needs it to shuffle and drop
tags, and to drop captions for classifier-free guidance. `forebay.Text` gives the same guarantees as the
image sources: the captions are the same on any rank layout, thread count or resume.

```python
--8<-- "snippets/text_ops.py"
```

```text
0 -> animal, whiskers, fur
1 -> a cat sat on a mat
2 -> <empty>
3 -> animal, whiskers, mat0, fur
['caption', 'caption_tokens'] (4, 10) int64
['animal, fur, whiskers, cat, mat2', 'a cat sat on a mat', 'animal, cat, fur, mat2, whiskers', '<empty>']
[ 7 10  8 10  9 10  3 10  1  0]
same captions on a second run: True
```

The first four lines call [`forebay.text.apply`](#the-ops) directly on one caption with four draw
keys, and the rest is the pipeline. The page claims only that the example's random draws repeat, not
what they are.

## Where the strings come from

`forebay.Text(column)` reads a string column of the dataset one batch's strings at a time. It reads from
a memory-mapped copy cached per node in `~/.cache/forebay/text`, which every rank and process shares. Any
dataset that has the column works:

| Source | How the column gets there |
|---|---|
| a table of files | [`forebay.index.table`](ingest.md#a-table-of-files-and-byte-ranges) keeps every non-file column (the example above, or `rows="meta.parquet"`) |
| JSONL | `forebay.index.lines(..., fields=["caption"])` ([Getting data in](ingest.md#tfrecord-and-lines)) |
| WebDataset shards | `.txt`, `.json` and `.caption` members become string columns named by extension |
| TFRecord | `Str(name)` features |
| Lance / Parquet | any string column; `forebay.ingest.parquet` keeps caption columns as ordinary Lance columns |

High-cardinality strings such as captions and paths are stored compressed in the manifest's `text.arrow`.
They are not attributes, so `where=` and weights cannot read them. Put what you sample over, such as a
quality score or a class, in a separate column or in [annotations](annotations.md).

## The ops

Ops run in order. Each use draws from the sample's draw key (`batch["draw"]`, which holds the plan seed) and the op's index, as
the [augmentations](augment.md) do. The draws are therefore deterministic, resumable, and independent of
threads and ranks. The tag ops follow the semantics of kohya's sd-scripts.

| Op | Does | kohya / open_clip counterpart |
|---|---|---|
| [`forebay.text.Choice(sep="\n")`][forebay.text.Choice] | picks one of the caption's alternatives, uniformly | open_clip webdataset with several captions per image |
| [`forebay.text.Longest(sep="\n")`][forebay.text.Longest] | picks the longest alternative, the first on a tie | the lance-deeplearning-recipes CLIP example |
| [`forebay.text.TagShuffle(sep=",", keep=0)`][forebay.text.TagShuffle] | shuffles the tags, keeping the first `keep` in place | `shuffle_caption`, `keep_tokens` |
| [`forebay.text.TagDropout(p, sep=",", keep=0)`][forebay.text.TagDropout] | drops each tag with probability `p`, never the first `keep` | `caption_tag_dropout_rate` |
| [`forebay.text.CaptionDropout(p, replacement="")`][forebay.text.CaptionDropout] | replaces the whole caption with `replacement` with probability `p` | `caption_dropout_rate` (classifier-free guidance) |

A column that holds a list of strings per row, such as Flickr8k's five captions in its Lance release,
arrives as the items joined by newlines, so `Choice` and `Longest` pick among them as they are.

Order matters, as in any pipeline. `Choice` or `Longest` comes first and picks the alternative that the tag
ops then work on. `CaptionDropout` comes last and wipes whatever the others produced. Tags are re-joined with
`sep + " "`.

`zoo/sd_kohya` uses `CaptionDropout(0.05)`, `TagShuffle(keep=1)` and `TagDropout(0.1, keep=1)`. It matches
kohya's caption dropout rate (0.049 against 0.050) and its tags kept per caption (6.30 against 6.30).
`zoo/clip_wds` uses `Choice("\n")` over a column of all of an image's captions, and checks that the choice
is uniform.

## Tokenizing

A tokenizer is any callable from a list of strings to an array or tensor of ids. The strings are delivered as
`batch[name]` and the tokens as `batch[forebay.keys.tokens_of(name)]` (`<name>_tokens`), in the batch's array
library, where `name` is the source's `name=` (the column by default). With
`to_torch` this is a `torch.Tensor`, but unlike the images it is on the **host** (CPU). Move it with
`.to(device)` in your step.

- [`forebay.text.Tokenizer(source, max_length, pad_id=0, threads=1)`][forebay.text.Tokenizer] runs any Hugging Face
  `tokenizer.json` in Rust with the GIL released. Its source can be a transformers fast tokenizer, a
  `tokenizers.Tokenizer` (as above), a path to the JSON or a directory holding it, or a hub id, which needs
  `huggingface_hub`. It returns `int64 [B, max_length]`, truncated so that the special tokens are kept and
  padded with `pad_id`. It needs the `tokenizers` package.
- `forebay.text.Tokenizer.clip(77)` is OpenAI CLIP's BPE with start and end tokens, loaded from the Hub
  (`openai/clip-vit-base-patch32`). For "a photo of a cat" it gave
  `[49406, 320, 1125, 539, 320, 2368, 49407, 0, ...]` on the machine these pages were written on, with the
  model in its Hub cache.
- Any other tokenizer works too, for instance `open_clip.get_tokenizer("ViT-B-32")`. It runs as a Python
  call on the text stage's thread. open_clip's tokenizer takes about 20 ms per 256 captions, which can cap a
  loader running near 9k images/s.

Tokenizer workers remove that cap. They are set per `forebay.Text` source by the key of its tokens, as in
`forebay.Tuning(text={forebay.keys.tokens_of("caption"): forebay.tuning.Text(workers=N)})`, and tokenize each batch in `N`
spawned processes. The workers start with a stub main, so the pipeline's script does not need an
`if __name__ == "__main__"` guard. `zoo/clip_wds` runs open_clip's tokenizer with 4 tokenizer workers, and
its primed benchmark uses `forebay.text.Tokenizer` ([Performance](../performance/index.md)).
`forebay.text.Tokenizer` objects pickle, being rebuilt from their `tokenizer.json`, so they also work with
tokenizer workers.

## Limits

- A `forebay.Text` source runs as a stage on the consumer side of the pipeline, so it costs host time per batch.
  The ops are cheap, and tokenization is the cost. `forebay.text.Tokenizer` runs a batch ahead on a helper
  thread.
- Text ops see strings, not tokens, so tags are dropped or shuffled before tokenization. There is no
  token-level augmentation.
- Each `forebay.Text` source reads one string column. Add another for another column, such as a negative
  prompt or a second caption. Two sources that deliver one batch key raise: give one a `name=` of its own.
- `forebay.Text` reads plans of `Rows`, `Clips` of videos, `Spans`, `Boxes` and `Grid`: one text per sample. It
  does not read clips of frames stored as rows (`Clips(group=)`).
