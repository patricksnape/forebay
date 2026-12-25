# A batch of conversations with images as an Idefics3-family model (SmolVLM)
# takes it.
import torch

import forebay


def vlm_inputs(
    batch: forebay.Batch, pad_id: int, assistant_only: bool = False
) -> dict[str, torch.Tensor]:
    """input_ids, attention_mask and labels [B, L], padded on the right;
    pixel_values [B, N, 3, T, T] (float32, normalised to [-1, 1]) and
    pixel_attention_mask [B, N, T, T], each sample's frames then zero frames.

    labels are -100 on padding, and with `assistant_only` also off the assistant
    turns."""
    ids, mask = batch["input_ids"], batch["loss_mask"]
    offsets = batch[forebay.keys.offsets_of("input_ids")]
    starts, lengths = offsets[:-1], offsets[1:] - offsets[:-1]
    columns = torch.arange(int(lengths.max()), device=ids.device)
    # [B, L]: the sequence's own ids, padding after them
    real = columns < lengths[:, None]
    at = (starts[:, None] + columns).clamp(max=max(len(ids) - 1, 0))
    input_ids = torch.where(real, ids[at], pad_id)
    keep = real & (mask[at] == 1) if assistant_only else real
    out = {
        "input_ids": input_ids,
        "attention_mask": real.long(),
        "labels": torch.where(keep, input_ids, -100),
    }
    # The processor's frames: each image's patches, then its overview.
    patches, overview = batch["patches"], batch["overview"]
    images = batch[forebay.keys.offsets_of("overview")]  # [B + 1]
    ends = (batch["image_patches"] + 1).cumsum(0)  # one per image
    frames = patches.new_empty(
        (len(patches) + len(overview), *overview.shape[1:])
    )
    last = torch.zeros(len(frames), dtype=torch.bool, device=ends.device)
    last[ends - 1] = True
    frames[last], frames[~last] = overview, patches
    # [B + 1]: where each sample's frames start
    f_off = torch.cat([ends.new_zeros(1), ends])[images]
    counts = f_off[1:] - f_off[:-1]
    n = int(counts.max())
    if n == 0:
        return out
    slot = torch.arange(n, device=frames.device)
    real_frame = slot < counts[:, None]  # [B, N]
    at = (f_off[:-1, None] + slot).clamp(max=max(len(frames) - 1, 0))
    pixels = (frames[at].float() / 255 - 0.5) / 0.5
    out["pixel_values"] = torch.where(
        real_frame[:, :, None, None, None], pixels, 0.0
    )
    side = frames.shape[-1]
    out["pixel_attention_mask"] = real_frame[:, :, None, None].expand(
        -1, -1, side, side
    )
    return out
