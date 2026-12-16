# A batch of preference pairs as TRL's DPOTrainer takes it: chosen then
# rejected, padded on the right.
import torch

import forebay


def dpo_inputs(batch: forebay.Batch, pad_id: int) -> dict[str, torch.Tensor]:
    """input_ids, attention_mask and completion_mask, [2B, L]: the B chosen
    sequences, then the B rejected ones."""
    sides = []
    for side in ("chosen", "rejected"):
        offsets = batch[forebay.keys.offsets_of(f"{side}_ids")]
        sides.append(
            (
                batch[f"{side}_ids"],
                batch[f"{side}_loss_mask"],
                offsets[:-1],
                offsets[1:] - offsets[:-1],
            )
        )
    longest = int(max(int(lengths.max()) for *_, lengths in sides))
    columns = torch.arange(longest, device=sides[0][0].device)
    input_ids, attention, completion = [], [], []
    for ids, mask, starts, lengths in sides:
        # [B, L]: the sequence's own ids, padding after them
        real = columns < lengths[:, None]
        at = (starts[:, None] + columns).clamp(max=max(len(ids) - 1, 0))
        input_ids.append(torch.where(real, ids[at], pad_id))
        attention.append(real.long())
        completion.append((real & (mask[at] == 1)).long())
    return {
        "input_ids": torch.cat(input_ids),
        "attention_mask": torch.cat(attention),
        "completion_mask": torch.cat(completion),
    }
