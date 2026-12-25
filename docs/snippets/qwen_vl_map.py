# A batch of conversations with images as a Qwen2-VL-family model takes it:
# end to end in one row, without padding.
import torch

import forebay


def qwen_vl_inputs(
    batch: forebay.Batch,
    mean: list[float],
    std: list[float],
    assistant_only: bool = True,
) -> dict[str, torch.Tensor]:
    """input_ids and labels [1, L], position_ids [4, 1, L], pixel_values
    [patches, 1176] (float32, normalised) and image_grid_thw [images, 3].

    labels are -100 on each conversation's first id, which no id of its own
    comes before, and with `assistant_only` off the assistant turns."""
    ids, grids = batch["input_ids"], batch["image_grid_thw"]
    offsets = batch[forebay.keys.offsets_of("input_ids")]
    starts, lengths = offsets[:-1], offsets[1:] - offsets[:-1]
    keep = batch["loss_mask"] == 1
    if not assistant_only:
        keep = torch.ones_like(keep)
    keep[starts[lengths > 0]] = False
    # Positions within each conversation say where it starts, then come Qwen's
    # (time, height, width).
    within = torch.arange(len(ids), device=ids.device)
    within -= torch.repeat_interleave(starts, lengths)
    positions = torch.cat([within[None], batch["position_ids"].T])
    out = {
        "input_ids": ids[None],
        "labels": torch.where(keep, ids, -100)[None],
        "position_ids": positions[:, None],
    }
    if len(grids):
        patches = batch["patches"].float() / 255
        shape = (1, 3, 1, 1)
        patches = (patches - patches.new_tensor(mean).view(shape)) / (
            patches.new_tensor(std).view(shape)
        )
        # The model reads two frames of video at a time: a still is both.
        frames = patches[:, :, None].expand(-1, -1, 2, -1, -1)
        out |= {
            "pixel_values": frames.flatten(1),
            "image_grid_thw": grids,
        }
    return out
