import glob
import os

from tokenizers import Tokenizer, models, pre_tokenizers

import forebay as fb
from forebay.text import apply
from forebay.tools.index_files import File, index_table

# 16 images, each with two alternative captions (one per line): a sentence, and a tag list.
paths = sorted(glob.glob(os.path.abspath("data/images/cat/*.jpg")))[:16]
caption = [f"a cat sat on a mat\nanimal, cat, fur, whiskers, mat{i % 3}" for i in range(16)]
index_table("data/txt_ds", {"image": paths, "caption": caption}, files={"image": File()})
ds = fb.Dataset("data/txt_ds")

# The ops draw per use, keyed by the plan seed and the sample's position: look at one caption at 4 positions.
ops = (fb.Choice(), fb.TagShuffle(keep=1), fb.TagDropout(0.3, keep=1), fb.CaptionDropout(0.25, replacement="<empty>"))
for position in range(4):
    print(position, "->", apply(caption[0], ops, seed=0, position=position))

# A toy word-level tokenizer, so the example needs no download; fb.Tokenizer takes any tokenizer.json.
vocab = {w: i for i, w in enumerate(["[PAD]", "[UNK]", "a", "cat", "sat", "on", "mat", "animal", "fur", "whiskers", ","])}
words = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
words.pre_tokenizer = pre_tokenizers.Whitespace()

pipe = (fb.Pipeline(fb.Plan(ds, batch=4, seed=0))
        .image(size=16)
        .text("caption", *ops, tokenizer=fb.Tokenizer(words, max_length=10))
        .to_numpy(0))
for step, batch in pipe:
    print(sorted(k for k in batch if k.startswith("caption")), batch["caption_tokens"].shape, batch["caption_tokens"].dtype)
    print(batch["caption"])
    print(batch["caption_tokens"][0])
    break

# Deterministic: the same plan gives the same captions on every run.
again = next(iter(pipe))[1]["caption"]
print("same captions on a second run:", again == batch["caption"])
