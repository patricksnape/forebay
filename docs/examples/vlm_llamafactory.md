# Fine-tune Qwen2.5-VL on conversations

A vision-language model is fine-tuned on conversations with images in them. The model sees an image as a run of tokens,
one for each 28 x 28 pixels, so a loader must know the size of an image before it can write the conversation's IDs. This
example builds the inputs of Qwen2.5-VL from conversations about photos.

## What the original loader does { #what-the-canonical-loader-does }

`reference.py` imports the dataset and collator from [LlamaFactory](https://github.com/hiyouga/LLaMA-Factory).

1. **Tokenize.** Before training, LlamaFactory writes out each conversation with the model's template and turns it into
   IDs. It opens and resizes every image to count its tokens. The labels cover the answers alone.
2. **Load the images.** The collate function runs in the `DataLoader`'s workers. It opens the batch's images again, resizes
   each to a multiple of 28 pixels, normalises it and cuts it into patches of 14 x 14 pixels.
3. **Pad.** It pads the IDs to the longest conversation of the batch, rounded up to a multiple of 8.
4. **Place.** Each ID has a position in time, height and width. The collate function asks the model for them.

## The Forebay pipeline

```python
--8<-- "zoo/vlm_llamafactory/forebay_loader.py"
```

**Tokenize once.** [`forebay.ingest.tokenize`][forebay.ingest.tokenize] takes the model's processor and the conversations. It
reads only the header of each image, and writes the IDs, the loss mask, the positions and the size of each image in patches.
`prepare.py` has the call.

**Small patches.** [`forebay.Patches`][forebay.Patches] in `select=` delivers each image as uint8 patches, in the order the
model wants them. LlamaFactory's batch holds them as float32, each written twice, because the model reads two video
frames at a time. That is eight times the bytes to send to the GPU. Here `inputs` normalises and repeats them there.

**No padding in the batch.** The conversations arrive end to end, with offsets that say where each one starts. `inputs` pads
them as LlamaFactory does. You can also train on them unpadded
([Qwen-VL](../guides/language-models.md#qwen-vl)).

## Checked against the original loader { #checked-against-the-canonical-loader }

Clone LlamaFactory at the commit under [Upstream](#upstream), and install `zoo/requirements-llamafactory.txt` in an
environment of its own. `python zoo/vlm_llamafactory/prepare.py COCO_DIR MODEL_DIR DATA` makes 4,000 conversations about the
5,000 photos of COCO's `val2017`. `MODEL_DIR` holds the tokenizer and processor files of
[Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct).

`python zoo/vlm_llamafactory/check.py DATA MODEL_DIR LLAMAFACTORY_DIR` then compares 40 batches of 8 conversations, with 400
images.

| | LlamaFactory and Forebay |
|---|---|
| IDs, attention mask, image sizes | equal |
| positions | equal, outside the padding |
| labels | equal, but for the newline after each answer |
| pixels | equal |

## Throughput

The workload is batches of 8 conversations with 10 photos on average, padded, normalised and delivered to the GPU. Rates count conversations.
See [Performance](../performance/index.md#method) for the timing and memory measurements.

To reproduce the workload, run `python zoo/vlm_llamafactory/bench.py DATA PRIMED_DIR MODEL_DIR LLAMAFACTORY_DIR`.

<!-- zoo:rates -->

=== "A100"

    No measurement is available for this machine.

=== "Local Ryzen"

    Ryzen 5 3600 with an RTX 2060 SUPER. Each repeat ran for at least 8 s (quick run).

    | Loader | Rate | vs optimised PyTorch | RAM added | VRAM added | First batch |
    |---|---:|---:|---:|---:|---:|
    | Original loader (8 workers) | 120/s | 0.13× | 2.37 GiB | 0.49 GiB | 1.26 s |
    | Optimised PyTorch (12 workers) | 915/s | 1.00× | 1.02 GiB | 0.70 GiB | 0.66 s |
    | Forebay default | 1,087/s | 1.19× | 0.69 GiB | 0.75 GiB | 0.67 s |
    | Forebay primed | 1,807/s | 1.98× | 0.74 GiB | 0.66 GiB | 0.67 s |

<!-- /zoo:rates -->

The optimised PyTorch loader is `reference_optimized.py`. It starts from conversations that are already tokenized, with their
image sizes and positions. Its workers decode and resize with torchvision and send uint8 patches, and the GPU does the rest.
Forebay decodes these photos on the CPU, so both are limited by its cores.

The primed copy holds each photo at the size the model takes, as JPEG at quality 95, so its pixels are close to
LlamaFactory's and not equal to them. COCO's photos are small, 0.27 megapixels on average. Larger photos gain more:
[Priming the images](../guides/language-models.md#priming-the-images) says why.

## Caveats

- **The newline after an answer.** Qwen's template ends an answer with `<|im_end|>` and a newline. LlamaFactory trains
  both. Forebay trains `<|im_end|>` alone, because generation stops there.
- **Large images.** LlamaFactory first shrinks an image to at most `image_max_pixels`, and then resizes it again to a
  multiple of 28. Forebay resizes once, straight from the original, so the pixels of such an image differ. COCO's photos
  are all below the limit of 768 x 768.
- **Batches without images.** LlamaFactory adds a blank image to a batch that has none, so that every GPU runs the vision
  model. Forebay delivers no patches for such a batch.
- **Preparing again.** The image sizes are written with the IDs. Tokenize again if you change the processor's
  `max_pixels`.

## Upstream
[hiyouga/LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory/tree/6f0ec85c4aca070985c00aaf9f4984f6d84bc759) at commit `6f0ec85c4aca070985c00aaf9f4984f6d84bc759` (commit of 2026-12-11).

- The "upstream default" row runs its argument parser, `get_dataset` and collator, imported from a clone.
- Upstream's own machine settings: 4 workers and batches of 1, accumulated 8 times, in its Qwen-VL example. The bench tunes workers and prefetch for the machine it runs on and prints what it chose.

| what | upstream code |
|---|---|
| tokenizing | [`src/llamafactory/data/processor/supervised.py`, line 51](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/processor/supervised.py#L51-L113) |
| image size limits | [`src/llamafactory/data/mm_plugin.py`, line 219](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/mm_plugin.py#L219-L236) |
| collator: images, positions | [`src/llamafactory/data/collator.py`, line 340](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/data/collator.py#L340-L503) |
| dataset and collator set up | [`src/llamafactory/train/sft/workflow.py`, line 49](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/src/llamafactory/train/sft/workflow.py#L49-L72) |
| example settings | [`examples/train_lora/qwen3vl_lora_sft.yaml`, line 1](https://github.com/hiyouga/LLaMA-Factory/blob/6f0ec85c4aca070985c00aaf9f4984f6d84bc759/examples/train_lora/qwen3vl_lora_sft.yaml#L1-L36) |

Where our loader differs from upstream's:

- batches of 8 conversations, where the example accumulates 8 batches of 1
- `image_max_pixels` is LlamaFactory's default, 768 x 768; the example lowers it to 262,144
- the model is made without weights: the collator needs only its position function
- persistent workers
