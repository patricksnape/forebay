# Language-model pretraining: Megatron-Core's GPT samples

## What the canonical loader does
`reference.py` builds Megatron-Core's `GPTDataset` as Megatron-LM's `pretrain_gpt.py` builds it. Each epoch
shuffles the documents of the `.bin` / `.idx` shard, concatenates them, cuts samples of `sequence_length + 1` ids
and shuffles the samples. With `--reset-position-ids --eod-mask-loss`, a sample's positions restart after each
end-of-document id, and the loss is 0 where the input is that id. A torch DataLoader batches the samples.

## The forebay pipeline
```python
--8<-- "zoo/lm_megatron/forebay_loader.py"
```

- [`forebay.index.tokens`][forebay.index.tokens] reads the Megatron shard in place, its `.idx` included.
- [`Documents(position_ids=True, eos=50256)`][forebay.Documents] gives the positions within each document, and
  `loss_mask=True` gives 0 where the input is the end-of-document id.
- `megatron_batch` names the batch's views as Megatron does: `tokens`, `labels`, `loss_mask`, `position_ids`.

## Checked against the canonical loader
`python zoo/lm_megatron/check.py OUT` runs the check on the TinyStories shard that `zoo/lm_nanogpt/prepare.py`
writes.

| | Megatron | forebay |
|---|---|---|
| position ids | reset after each end-of-document id | equal for every window: Megatron's own function on forebay's inputs (1,600 windows, 8,237 resets) |
| loss mask | `--eod-mask-loss` | equal |
| an epoch | every id of the corpus once | every id once |

## Throughput
Batches of 8 x 1024 ids with position ids and loss mask to the GPU, the data in the page cache, on a Ryzen 5 3600
with an RTX 2060 SUPER. To reproduce, run `python zoo/lm_megatron/bench.py OUT`.

| Megatron `GPTDataset` (12 workers) | forebay as-is |
|---|---|
| 6,188/s | 20,894/s (x3.4) |

## Caveats
Megatron shuffles the documents before it cuts samples, so the documents next to each other in a sample change
from epoch to epoch. forebay cuts windows from the stream as it is stored and shuffles the windows.
