# Text

An image can have several captions. If you want to train on a different
one each time you use the image, store the alternatives in one column
and let [`forebay.Text`][forebay.Text] choose among them. You can inspect
the chosen strings in the batch even if you also ask for token IDs.

## Where the strings come from

Start with the [example images](../getting-started/first-pipeline.md#prepare-the-images).
You’ll also need the `tokenizers` package for this example. It runs on the CPU
and uses a small vocabulary you can build locally.

Give each of 16 images two descriptions on separate lines. The first
is a sentence and the second is a list of tags.

```python
--8<-- "snippets/text_ops.py:data"
```

With this index, `forebay.Text("caption")` returns the complete strings as
a list in `batch["caption"]`. Each string belongs to the image in the same
position. For a second column, add another `Text` source. If the sources
would write to the same key, give one a different `name`.

## Choose and edit captions { #the-ops }

Try the operations on the first image before building a pipeline.
`forebay.text.apply` takes a string, a sequence of operations and a draw key.
Change the key to see four possible results.

```python
--8<-- "snippets/text_ops.py:ops"
```

```text
0 -> animal, whiskers, fur
1 -> a cat sat on a mat
2 -> <empty>
3 -> animal, whiskers, mat0, fur
```

The operations run in order. At draw 0, `Choice` picked the tags. The
first tag, `animal`, stayed in place because both tag operations use
`keep=1`. At draw 2, `CaptionDropout` replaced the entire result,
including any tags protected by `keep`.

| Operation | Effect |
|---|---|
| [`Choice`][forebay.text.Choice] | Pick one alternative with equal probability. |
| [`Longest`][forebay.text.Longest] | Take the longest alternative, choosing the first in a tie. |
| [`TagShuffle`][forebay.text.TagShuffle] | Shuffle the tags after the first `keep` tags. |
| [`TagDropout`][forebay.text.TagDropout] | Drop each unprotected tag independently with probability `p`. |
| [`CaptionDropout`][forebay.text.CaptionDropout] | Replace the entire caption with probability `p`. The default replacement is an empty string. |

By default, alternatives are separated by newlines and tags by commas.
Use `sep` to change either separator. Forebay joins a list of captions
with newlines, so `Choice` also works on columns such as the five captions
per image in [Flickr8k](../examples/flickr8k_clip.md).

## Tokenizing

A tokenizer converts the chosen strings to numbers. Build a small word
vocabulary so you can follow the first caption through this step. ID 0
marks padding and ID 1 stands for a word outside the vocabulary.

```python
--8<-- "snippets/text_ops.py:tokenizer"
```

Add the text source alongside the images and ask for ten token IDs per
caption. `forebay.keys.tokens_of("caption")` gives the key for those IDs.

```python
--8<-- "snippets/text_ops.py:pipe"
```

```text
['caption', 'caption_tokens'] (4, 10) int64
['animal, fur, whiskers, cat, mat2', 'a cat sat on a mat', 'animal, cat, fur, mat2, whiskers', '<empty>']
[ 7 10  8 10  9 10  3 10  1  0]
```

In the first row, `animal` has ID 7 and each comma has ID 10.
`mat2` is missing from the vocabulary, so it gets ID 1. The last zero
pads the row to ten tokens.

Read the first batch again to check that you get the same captions.

```python
--8<-- "snippets/text_ops.py:repeat"
```

```text
same captions on a second run: True
```

In a pipeline, each operation uses the sample's [draw key](../concepts/randomness.md)
and the operation's position. With the same plan and operations, changing
the thread count, splitting a batch across ranks or resuming at a saved step
preserves the choice for each sample.

### Use a trained tokenizer

[`forebay.text.Tokenizer`][forebay.text.Tokenizer] accepts a `tokenizer.json`
file, its directory, a `tokenizers.Tokenizer` or a fast tokenizer from
Transformers. For a model ID on the Hugging Face Hub, install `huggingface_hub`.
`forebay.text.Tokenizer.clip(77)` loads the tokenizer for
`openai/clip-vit-base-patch32`.

The result is an `int64` array of shape `(batch, max_length)`. The tokenizer
keeps special tokens when truncating and pads shorter sequences with
`pad_id`, which defaults to zero. With PyTorch, the built-in tokenizer
returns a CPU tensor. Move it to the model's device with `.to(device)`.

You can also pass a Python callable that takes a list of strings and
returns an array or tensor. If tokenization slows training, see the
[WebDataset example](../examples/clip_wds.md) for a comparison of
tokenizers and the [tag augmentation example](../examples/sd_kohya.md)
for a longer sequence of operations.

## Other sources of text

| Input | Where to find the captions |
|---|---|
| [Table of files](ingest.md#a-table-of-files-and-byte-ranges) | `forebay.index.table` keeps the non-file columns, including strings. |
| [JSON lines](ingest.md#tfrecord-and-lines) | Select the field with `forebay.index.lines(..., fields=["caption"])`. |
| WebDataset | Members ending in `.txt`, `.json` or `.caption` become columns named by extension. |
| TFRecord | Read a string feature with `Str(name)`. |
| Lance or Parquet | Use the string column directly. `forebay.ingest.parquet` preserves it in Lance. |

## Limits

- Forebay applies these operations to strings before tokenization.
  For data stored as token IDs, see [Language models](language-models.md).
- Captions with many distinct values are stored in `text.arrow`. A
  memory-mapped cache in `~/.cache/forebay/text` lets local processes
  share them. To filter or weight samples, put the relevant class or score
  in a separate column or [annotation](annotations.md).
- `Text` reads one string per sample for rows, video clips, audio spans,
  volume boxes and grid windows. It does not support
  [clips made from image rows](clips.md).
- Tokenization uses the CPU. The built-in tokenizer can work a batch ahead
  in Rust. For a Python tokenizer, you can use worker processes by passing
  `forebay.Tuning(text={"caption_tokens": forebay.tuning.Text(workers=4)})`
  to the output method as `tuning=`. Use the token key for your source.
