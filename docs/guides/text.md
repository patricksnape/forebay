# Text

Captions, prompts and tags travel with the images: [`Pipeline.text`][forebay.Pipeline.text] delivers a
string column with every batch as a list of `str`, after deterministic per-use text augmentation, and
optionally tokenizes it. It is what CLIP-style pretraining (one of several captions per image, tokenized
to 77 ids) and Stable Diffusion fine-tuning (shuffled and dropped tags, dropped captions for
classifier-free guidance) need, with the same guarantees as the image lane: the same captions on any
rank layout, thread count or resume.

```python
--8<-- "snippets/text_ops.py"
```

```text
0 -> <empty>
1 -> animal, whiskers, fur, mat0, cat
2 -> animal, cat, whiskers, mat2
3 -> animal, mat0, cat
['caption', 'caption_tokens'] (4, 10) int64
['<empty>', 'animal, whiskers, fur, mat1, cat', 'animal, cat, whiskers, mat2', 'animal, mat0, cat']
[1 1 1 0 0 0 0 0 0 0]
same captions on a second run: True
```

(The first four lines call [`forebay.text.apply`](#the-ops) directly on one caption at four stream
positions; the rest is the pipeline. The random draws of the example are not part of the page's claims, only
that they repeat.)

## Where the strings come from

`Pipeline.text(column)` reads a string column of the dataset, one batch's strings at a time, from a
memory-mapped copy cached per node (`~/.cache/forebay/text`, shared by every rank and process). Any
dataset that has the column works:

| Source | How the column gets there |
|---|---|
| a table of files | [`index_table`](ingest.md#a-table-of-files-and-byte-ranges): every non-file column (the example above, or `rows="meta.parquet"`) |
| JSONL | `index_lines(..., fields=["caption"])` ([Getting data in](ingest.md#tfrecord-and-lines)) |
| WebDataset shards | `.txt`, `.json` and `.caption` members become string columns named by extension |
| TFRecord | `Str(name)` features |
| Lance / Parquet | any string column; `ingest_parquet` keeps caption columns as ordinary Lance columns |

High-cardinality strings (captions, paths) are stored compressed in the manifest's `text.arrow` and are
not attributes: `where=` and weights cannot read them. Put what you sample over (a quality score, a
class) in a separate column or in [annotations](annotations.md).

## The ops

Ops run in order. Each use draws from (plan seed, the sample's stream position, the op's index), like the
[augmentations](augment.md): deterministic, resumable, independent of threads and ranks. The tag ops
follow kohya sd-scripts' semantics.

| Op | Does | kohya / open_clip counterpart |
|---|---|---|
| [`forebay.Choice(sep="\n")`][forebay.Choice] | picks one of the caption's alternatives, uniformly | open_clip webdataset with several captions per image |
| [`forebay.TagShuffle(sep=",", keep=0)`][forebay.TagShuffle] | shuffles the tags, the first `keep` stay in place | `shuffle_caption`, `keep_tokens` |
| [`forebay.TagDropout(p, sep=",", keep=0)`][forebay.TagDropout] | drops each tag with probability `p`, never the first `keep` | `caption_tag_dropout_rate` |
| [`forebay.CaptionDropout(p, replacement="")`][forebay.CaptionDropout] | replaces the whole caption with `replacement` with probability `p` | `caption_dropout_rate` (classifier-free guidance) |

Order matters, as in any pipeline: `Choice` first picks the alternative the tag ops then work on;
`CaptionDropout` last wipes whatever the rest produced. Tags are re-joined with `sep + " "`.
`zoo/sd_kohya` uses `CaptionDropout(0.05)`, `TagShuffle(keep=1)`, `TagDropout(0.1, keep=1)` and matches kohya's
caption dropout rate (0.049 against 0.050) and tags kept per caption (6.30 against 6.30);
`zoo/clip_wds` uses `Choice("\n")` over a column of all of an image's captions and checks that it is uniform.

## Tokenizing

`tokenizer=` is any callable from a list of strings to an array or tensor of ids, delivered as
`batch[column + "_tokens"]` (or `out=`), in the batch's array library: a `torch.Tensor` for `to_torch`, but
on the **host** (CPU), unlike the images; move it with `.to(device)` in your step.

- [`forebay.Tokenizer(source, max_length, pad_id=0, threads=1)`][forebay.Tokenizer] runs any Hugging Face
  `tokenizer.json` in Rust with the GIL released: pass a transformers fast tokenizer, a `tokenizers.Tokenizer`
  (as above), a path to the JSON or a directory holding it, or a hub id (needs `huggingface_hub`). It returns
  `int64 [B, max_length]`, truncated keeping the special tokens, padded with `pad_id`.
  `forebay.Tokenizer.clip(77)` is OpenAI CLIP's BPE with start / end tokens, loaded from the Hub
  (`openai/clip-vit-base-patch32`; it gave `[49406, 320, 1125, 539, 320, 2368, 49407, 0, ...]` for
  "a photo of a cat" on the machine these pages were written on, with the model in its Hub cache). Needs the
  `tokenizers` package.
- Any other tokenizer works too, `open_clip.get_tokenizer("ViT-B-32")` for instance. It runs as a Python call
  on the stage's thread: open_clip's takes about 20 ms per 256 captions, which can cap a loader running
  near 9k images/s. Tokenizer workers, set per stage by its output name
  (`forebay.Tuning(text={"caption_tokens": forebay.tuning.Text(workers=N)})`), tokenize each batch in `N`
  spawned processes (the pipeline's script need not be guarded by `if __name__ == "__main__"`, the workers start with a stub main); `zoo/clip_wds` runs open_clip's tokenizer
  with 4 tokenizer workers, and its baked benchmark uses `forebay.Tokenizer` ([Performance](../performance/index.md)).

`forebay.Tokenizer` objects pickle (rebuilt from their `tokenizer.json`), so they also work with tokenizer workers.

## Limits

- The text stage is a `.map` stage on the consumer side of the pipeline: it costs host time per batch (the
  ops are cheap; tokenization is the cost). `forebay.Tokenizer` runs a batch ahead on a helper thread.
- Text ops see strings, not tokens: dropping or shuffling tags happens before tokenization. There is no
  token-level augmentation.
- One string column per `.text()` call. Call it again for another column (a negative prompt, a second caption).
