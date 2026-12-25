# Vision-language fine-tuning (LlamaFactory, Qwen2.5-VL)

## Original loader

LlamaFactory's supervised fine-tuning data, imported from a clone (Apache-2.0), with the `qwen2_vl` template:

- `get_dataset` renders and tokenizes each conversation before training. It opens and resizes every image to learn how many
  tokens it takes.
- `SFTDataCollatorWith4DAttentionMask` opens the batch's images again in the `DataLoader`'s workers. Each image is limited to
  `image_max_pixels` (768 x 768), then the processor resizes it to a multiple of 28 and cuts it into normalised patches of
  14 pixels, each repeated for the two frames the model reads at a time.
- The collator pads the ids to a multiple of 8, and asks the model's `get_rope_index` for the position ids.

## Forebay pipeline

`forebay.ingest.tokenize` with the model's processor writes ids, loss mask, position ids and image grids.
`Image(select=Patches())` delivers the uint8 patches. `inputs` pads and normalises them on the GPU.

## Data

`python zoo/vlm_llamafactory/prepare.py COCO_DIR MODEL_DIR DATA` makes 4,000 conversations about 5,000 COCO photos from
`val2017` and `captions_val2017.json`: 3,000 with one image and two questions, 1,000 with two images. MODEL_DIR holds the
tokenizer, processor and config files of [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct); no
weights are read. The clone:

    git clone https://github.com/hiyouga/LLaMA-Factory LLAMAFACTORY_DIR
    git -C LLAMAFACTORY_DIR checkout 6f0ec85c4aca070985c00aaf9f4984f6d84bc759

The entry needs an environment of its own, with `zoo/requirements-llamafactory.txt`.

## Check

`python zoo/vlm_llamafactory/check.py DATA MODEL_DIR LLAMAFACTORY_DIR` compares the first 40 batches of 8 conversations
(400 images) with both batches in the order of the file:

| | Forebay and LlamaFactory |
|---|---|
| ids, attention mask, image grids | equal |
| position ids | equal where the attention mask is 1 |
| labels | equal but for the newline after each answer's `<\|im_end\|>`, which LlamaFactory trains and Forebay does not |
| pixels | equal |

`reference_optimized.py` passes the same check.

## Throughput

`python zoo/vlm_llamafactory/bench.py DATA PRIMED_DIR MODEL_DIR LLAMAFACTORY_DIR` compares the loaders; the
[example page](../../docs/examples/vlm_llamafactory.md) has the results.

## Differences

- An image above `image_max_pixels` is resized twice by LlamaFactory, first to the limit and then to the grid. Forebay resizes
  it once, so its pixels differ. No COCO photo is that large.
- LlamaFactory cuts a conversation at `cutoff_len` ids. `Chat(max_length=)` does so in Forebay; no conversation here reaches it.
- LlamaFactory adds a blank image to a batch that has none. Forebay delivers no patches for it.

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
