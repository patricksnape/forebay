# --8<-- [start:data]
import glob
import os

from tokenizers import Tokenizer, models, pre_tokenizers

import forebay

# 16 images, each with two alternative captions on separate lines: a sentence
# and a tag list.
paths = sorted(glob.glob(os.path.abspath("data/images/cat/*.jpg")))[:16]
caption = [
    f"a cat sat on a mat\nanimal, cat, fur, whiskers, mat{i % 3}"
    for i in range(16)
]
forebay.index.table(
    "data/txt_ds",
    {"image": paths, "caption": caption},
    file_columns={"image": forebay.index.File()},
)
ds = forebay.Dataset("data/txt_ds")
# --8<-- [end:data]

# --8<-- [start:ops]
ops = (
    forebay.text.Choice(),
    forebay.text.TagShuffle(keep=1),
    forebay.text.TagDropout(0.3, keep=1),
    forebay.text.CaptionDropout(0.25, replacement="<empty>"),
)
for draw in range(4):
    print(draw, "->", forebay.text.apply(caption[0], ops, draw))
# --8<-- [end:ops]

# --8<-- [start:tokenizer]
# A toy word-level tokenizer, so that the example needs no download.
# forebay.text.Tokenizer takes any tokenizer.json.
vocab = {
    w: i
    for i, w in enumerate(
        [
            "[PAD]",
            "[UNK]",
            "a",
            "cat",
            "sat",
            "on",
            "mat",
            "animal",
            "fur",
            "whiskers",
            ",",
        ]
    )
}
words = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
words.pre_tokenizer = pre_tokenizers.Whitespace()
# --8<-- [end:tokenizer]

# --8<-- [start:pipe]
pipe = (
    forebay.Pipeline(
        forebay.Plan(ds, global_batch_size=4, seed=0),
        forebay.Image(),
        forebay.Text(
            "caption",
            *ops,
            tokenizer=forebay.text.Tokenizer(words, max_length=10),
        ),
    )
    .transform(forebay.RandomResizedCrop(16), forebay.HFlip())
    .to_numpy()
)
tokens = forebay.keys.tokens_of("caption")  # "caption_tokens"
for step, batch in pipe.steps():
    print(
        sorted(k for k in batch if k.startswith("caption")),
        batch[tokens].shape,
        batch[tokens].dtype,
    )
    print(batch["caption"])
    print(batch[tokens][0])
    break
# --8<-- [end:pipe]

# --8<-- [start:repeat]
# The captions are deterministic: the same plan gives the same captions on every
# run.
again = next(pipe.steps())[1]["caption"]
same_captions = again == batch["caption"]
assert same_captions
print("same captions on a second run:", same_captions)
# --8<-- [end:repeat]
