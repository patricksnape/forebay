"""CLIP training on Flickr8k from its Lance release, loaded with forebay.

The dataset is read in place: its manifest gives each row's JPEG as a byte range
in the Lance file. The image engine decodes each image at full size and resizes it
to 128 x 128 on its CPU threads, whose filter is torchvision's antialiased
bilinear, and `.transform` normalises it on the GPU. The `forebay.Text` source
takes the longest of the image's captions and tokenises it with bert-base-cased
in Rust, and a map stage adds the attention mask and token types that BERT
takes.

The batch holds:

- `batch["image"]`: float32 [B, 3, 128, 128], scaled to [-1, 1].
- `batch["input_ids"]`, `batch["attention_mask"]`, `batch["token_type_ids"]`:
  int64 [B, 18].
"""

import torch

import forebay

SIZE, MAX_LEN = (128, 128), 18


class BertInputs:
    """Map stage: the token ids, with BERT's attention mask (non-padding tokens)
    and token types (zeros)."""

    def __call__(self, b: forebay.Batch) -> forebay.Batch:
        out = dict(b)
        # (a pipeline without a torch output, as forebay.tune and prime_for run
        # it, holds NumPy arrays)
        device = b["image"].device if torch.is_tensor(b["image"]) else None
        tokens = forebay.keys.tokens_of("captions")
        ids = torch.as_tensor(out.pop(tokens), device=device)
        out["input_ids"] = ids
        out["attention_mask"] = (ids != 0).long()
        out["token_type_ids"] = torch.zeros_like(ids)
        return out


def pipeline(
    uri: str, tokenizer: object, batch: int = 32, seed: int = 0
) -> forebay.Pipeline:
    """The recipe's input, in its order (unshuffled). `tokenizer`:
    bert-base-cased, from transformers."""
    plan = forebay.Plan(
        forebay.Dataset(uri),
        global_batch_size=batch,
        seed=seed,
        shuffle=forebay.Shuffle.NONE,
    )
    return (
        forebay.Pipeline(
            plan,
            forebay.Image(dct_scaling=False, resize_on=forebay.ResizeOn.CPU),
            forebay.Text(
                "captions",
                forebay.text.Longest(),
                tokenizer=forebay.text.Tokenizer(tokenizer, MAX_LEN),
            ),
        )
        .transform(
            forebay.Resize(SIZE),
            forebay.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        )
        .map(BertInputs())
    )
