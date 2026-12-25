"""LlamaFactory's Qwen2.5-VL fine-tuning batches, with forebay.

`prepare.py` tokenizes the conversations once. The pipeline delivers their ids
and the uint8 patches of their images, and `inputs` pads and normalises them on
the GPU.
"""

import torch

import forebay

CHAT = forebay.ingest.Chat
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)


def pipeline(
    uri: str,
    batch: int = 8,
    shuffle: forebay.Shuffle = forebay.Shuffle.GLOBAL,
) -> forebay.Pipeline:
    plan = forebay.Plan(
        forebay.Dataset(uri), global_batch_size=batch, shuffle=shuffle
    )
    return forebay.Pipeline(
        plan,
        forebay.Image(CHAT.IMAGES, name="patches", select=forebay.Patches()),
        forebay.Fields(*CHAT.COLUMNS, "image_grid_thw", "position_ids"),
    )


def inputs(batch: forebay.Batch, pad_id: int) -> dict[str, torch.Tensor]:
    """The model's inputs: input_ids, attention_mask and labels [B, L] and
    position_ids [4, B, L], padded on the right to a multiple of 8,
    pixel_values [patches, 1176] and image_grid_thw [images, 3]."""
    ids, positions = batch["input_ids"], batch["position_ids"]
    offsets = batch[forebay.keys.offsets_of("input_ids")]
    lengths = offsets[1:] - offsets[:-1]
    length = -(-int(lengths.max()) // 8) * 8
    real = torch.arange(length, device=ids.device) < lengths[:, None]
    shape = real.shape
    labels = torch.where(batch["loss_mask"] == 1, ids, -100)
    # Time, then time, height and width.
    places = positions.new_ones((*shape, 4))
    places[real] = positions[:, [0, 0, 1, 2]]
    mean = torch.tensor(MEAN, device=ids.device).view(1, 3, 1, 1) * 255
    std = torch.tensor(STD, device=ids.device).view(1, 3, 1, 1) * 255
    patches = (batch["patches"].float() - mean) / std
    return {
        "input_ids": ids.new_full(shape, pad_id).masked_scatter(real, ids),
        "attention_mask": real.long(),
        "labels": ids.new_full(shape, -100).masked_scatter(real, labels),
        "position_ids": places.permute(2, 0, 1),
        # The model reads two frames of video at a time: a still is both.
        "pixel_values": patches[:, :, None]
        .expand(-1, -1, 2, -1, -1)
        .flatten(1),
        "image_grid_thw": batch["image_grid_thw"],
    }
