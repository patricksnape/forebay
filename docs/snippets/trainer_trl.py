from typing import Any

import datasets
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, LlamaConfig, PreTrainedTokenizerFast, PrinterCallback
from trl import SFTConfig, SFTTrainer

import forebay

config = SFTConfig(
    output_dir="ckpt-trl",
    max_steps=4,
    gradient_accumulation_steps=2,
    learning_rate=1e-3,
    lr_scheduler_type="constant",
    optim="adamw_torch",
    bf16=False,  # (float32, as the reference below trains: SFTConfig's default is bfloat16)
    # forebay tokenizes and packs: TRL's own preparation of the dataset is turned off
    dataset_kwargs={"skip_prepare_dataset": True},
    report_to=[],
    logging_strategy="no",
    save_strategy="no",
    disable_tqdm=True,
    # (TRL's GPU loss kernel needs compute capability 8.0: on older GPUs this toy model trains on the CPU)
    use_cpu=not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
)


def model_keys(batch: forebay.Batch) -> forebay.Batch:
    """Add the keys a causal LM and the Trainer read: labels are forebay's targets, already shifted."""
    t = batch["tokens"]
    labels = t[:, 1:].masked_fill(batch["loss_mask"] == 0, -100)
    # (the Trainer counts labels != -100 into num_items_in_batch)
    return {**batch, "input_ids": t[:, :-1], "labels": labels}


def pipeline() -> forebay.Pipeline:
    # data/lm-tok: packed prompt / response records, from make_toy_lm.py.
    plan = forebay.Plan(
        forebay.Dataset("data/lm-tok"), global_batch_size=8, seed=0,
        world_size=config.world_size, rank=config.process_index,
    )  # fmt: skip
    # The Trainer holds an optimizer step's batches while it fetches the next step's.
    held = forebay.tuning.Loader(max_batches_out=2 * config.gradient_accumulation_steps + 2)
    return (
        forebay.Pipeline(plan)
        .tokens(
            seq_len=32,
            packing=forebay.DocumentPacking(pad_id=0),
            loss_mask=True,
            documents=forebay.Documents(position_ids=True),
        )
        .map(model_keys)
        .to_torch(config.device, tuning=forebay.Tuning(loader=held))
    )


def model() -> torch.nn.Module:
    torch.manual_seed(0)
    lm = LlamaConfig(
        vocab_size=Tokenizer.from_file("data/lm-tokenizer.json").get_vocab_size(),
        hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, max_position_embeddings=64,
    )  # fmt: skip
    return AutoModelForCausalLM.from_config(lm)


class ForebaySFTTrainer(SFTTrainer):
    """TRL's SFTTrainer with a forebay pipeline in place of the dataset, its preparation, the collator and DataLoader."""

    def __init__(self, *a: Any, batches: forebay.Epochs, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.batches = batches

    def get_train_dataloader(self) -> Any:
        return self.batches

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        # The keys TRL's collator would give it, and shift_labels: TRL scores pre-shifted labels without shifting
        # them again. TRL divides the summed loss by num_items_in_batch, which the Trainer counts from labels.
        model_inputs = {
            "input_ids": inputs["input_ids"],
            "position_ids": inputs["position_ids"].long(),
            "labels": inputs["labels"],
            "shift_labels": inputs["labels"],
        }
        return super().compute_loss(model, model_inputs, return_outputs, num_items_in_batch)


tokenizer = PreTrainedTokenizerFast(
    tokenizer_file="data/lm-tokenizer.json", pad_token="[PAD]", eos_token="[EOS]"
)
batches = forebay.Epochs(pipeline(), length=forebay.EpochLength.LEFT)
trainer = ForebaySFTTrainer(
    model=model(),
    args=config,
    # (SFTTrainer requires a dataset; forebay's pipeline replaces it, so a one-row placeholder stands in)
    train_dataset=datasets.Dataset.from_dict({"input_ids": [[0]]}),
    processing_class=tokenizer,
    batches=batches,
)
trainer.remove_callback(PrinterCallback)
trainer.train()
trained = trainer.model

# The reference: the same batches in a plain loop, each optimizer step's loss the cross-entropy of its counted
# targets summed over its two micro-batches and divided by their number.
reference = model().to(config.device)
optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3, weight_decay=0.0)
batches = pipeline().steps()
for _ in range(4):
    group = [next(batches)[1] for _ in range(2)]
    counted = sum(b["loss_mask"].sum() for b in group)
    for b in group:
        t = b["tokens"]
        pos = b["position_ids"].long()
        logits = reference(input_ids=t[:, :-1], position_ids=pos, use_cache=False).logits
        ce = F.cross_entropy(logits.flatten(0, 1), t[:, 1:].flatten(), reduction="none")
        ((ce * b["loss_mask"].flatten()).sum() / counted).backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), config.max_grad_norm)
    optimizer.step()
    optimizer.zero_grad()
for (name, a), b in zip(trained.named_parameters(), reference.parameters()):
    torch.testing.assert_close(a, b, msg=name)
print("SFTTrainer and the explicit loss trained the same weights")
