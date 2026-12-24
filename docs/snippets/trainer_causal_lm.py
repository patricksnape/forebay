import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, LlamaConfig

import forebay

# data/lm-tok: packed prompt / response records, from make_toy_lm.py.
dataset = forebay.Dataset("data/lm-tok")
plan = forebay.Plan(
    dataset,
    global_batch_size=8,
    seed=0,
    units=forebay.TokenWindows(32, packing=forebay.DocumentPacking(pad_id=0)),
)
pipe = forebay.Pipeline(
    plan,
    forebay.Tokens(
        loss_mask=True, documents=forebay.Documents(position_ids=True)
    ),
).to_torch("cuda")

torch.manual_seed(0)
vocab = Tokenizer.from_file("data/lm-tokenizer.json").get_vocab_size()
config = LlamaConfig(
    vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
    num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=64,
)  # fmt: skip
model = AutoModelForCausalLM.from_config(config).to("cuda")
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)


def forward(batch: forebay.Batch) -> tuple[torch.Tensor, torch.Tensor]:
    """The model's loss over forebay's targets, and its logits."""
    t = batch["tokens"]  # (B, seq_len + 1): not shifted
    inputs, targets = t[:, :-1], t[:, 1:]
    # The targets that count, already shifted: shift_labels tells the model not
    # to shift them again. (labels= is what makes it compute a loss;
    # shift_labels takes its place.)
    labels = targets.masked_fill(batch["loss_mask"] == 0, -100)
    out = model(
        input_ids=inputs,
        # (packed documents attend only within themselves)
        position_ids=batch["position_ids"].long(),
        labels=labels,
        shift_labels=labels,
        # (with a cache, the model ignores the documents in position_ids)
        use_cache=False,
    )
    return out.loss, out.logits


step, batch = next(pipe.steps())
loss, logits = forward(batch)
t, mask = batch["tokens"], batch["loss_mask"]
# The reference: cross-entropy of every target, weighted by the loss mask, over
# the counted targets.
per_target = F.cross_entropy(
    logits.flatten(0, 1).float(), t[:, 1:].flatten(), reduction="none"
)
reference = (per_target * mask.flatten()).sum() / mask.sum()
torch.testing.assert_close(loss, reference)
print(f"loss {loss.item():.4f} = explicit cross-entropy {reference.item():.4f}")

# Each packed document trains as it would alone: its summed loss equals the
# documents' run one by one.
with torch.no_grad():
    alone = 0.0
    for i in range(t.shape[0]):
        # (each document, and the padding, starts at position 0)
        starts = (
            batch["position_ids"][i] == 0
        ).nonzero().flatten().tolist() + [t.shape[1] - 1]
        for a, b in zip(starts, starts[1:]):
            doc = model(input_ids=t[i : i + 1, a:b], use_cache=False).logits[0]
            ce = F.cross_entropy(
                doc.float(), t[i, a + 1 : b + 1], reduction="none"
            )
            alone += (ce * mask[i, a:b]).sum().item()
torch.testing.assert_close(
    alone, (reference * mask.sum()).item(), rtol=1e-5, atol=1e-4
)
print(f"summed loss of the packed documents: {alone:.3f}, the same as apart")

for step, batch in pipe.steps():
    loss, _ = forward(batch)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    if step == 99:
        break
print(f"loss after 100 steps: {loss.item():.3f}")
