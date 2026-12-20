from typing import Any

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import (
    AutoModelForCausalLM,
    LlamaConfig,
    PrinterCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

import forebay

targs = TrainingArguments(
    output_dir="ckpt-hf-lm",
    max_steps=4,
    gradient_accumulation_steps=2,
    learning_rate=1e-3,
    lr_scheduler_type="constant",
    optim="adamw_torch",
    save_steps=2,
    # (on resume the pipeline continues from its saved step: see
    # trainer_transformers.py)
    ignore_data_skip=not hasattr(Trainer, "get_resumed_dataloader"),
    report_to=[],
    logging_strategy="no",
    disable_tqdm=True,
)


def model_keys(batch: forebay.Batch) -> forebay.Batch:
    """Add the keys a causal LM and the Trainer read: labels are forebay's
    targets, already shifted."""
    t = batch["tokens"]
    labels = t[:, 1:].masked_fill(batch["loss_mask"] == 0, -100)
    # (the Trainer counts labels != -100 into num_items_in_batch)
    return {**batch, "input_ids": t[:, :-1], "labels": labels}


def pipeline() -> forebay.Pipeline:
    # data/lm-tok: packed prompt / response records, from make_toy_lm.py.
    plan = forebay.Plan(
        forebay.Dataset("data/lm-tok"), global_batch_size=8, seed=0,
        world_size=targs.world_size, rank=targs.process_index,
        units=forebay.TokenWindows(32, packing=forebay.DocumentPacking(pad_id=0)),
    )  # fmt: skip
    return (
        forebay.Pipeline(
            plan,
            forebay.Tokens(
                loss_mask=True, documents=forebay.Documents(position_ids=True)
            ),
        )
        .map(model_keys)
        .to_torch(targs.device)
    )


def model() -> torch.nn.Module:
    torch.manual_seed(0)
    lm = LlamaConfig(
        vocab_size=Tokenizer.from_file("data/lm-tokenizer.json").get_vocab_size(),
        hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=4, max_position_embeddings=64,
    )  # fmt: skip
    return AutoModelForCausalLM.from_config(lm)


class ForebayTrainer(Trainer):
    """The Trainer with a forebay pipeline in place of the dataset, sampler,
    collator and DataLoader."""

    def __init__(self, *a: Any, batches: forebay.Epochs, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.batches = batches

    def get_train_dataloader(self) -> Any:
        return self.batches

    def get_resumed_dataloader(self, dataloader: Any, num_batches: int) -> Any:
        return dataloader  # (the pipeline is already at the saved step)

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        # Only the model's keys. shift_labels: the labels are shifted already,
        # so the model must not shift them; use_cache=False: with a cache the
        # model ignores the documents in position_ids. The Trainer's own
        # compute_loss then divides the summed loss by num_items_in_batch: the
        # counted targets of the whole optimizer step, over every micro-batch
        # and rank.
        model_inputs = {
            "input_ids": inputs["input_ids"],
            "position_ids": inputs["position_ids"].long(),
            "labels": inputs["labels"],
            "shift_labels": inputs["labels"],
            "use_cache": False,
        }
        return super().compute_loss(
            model, model_inputs, return_outputs, num_items_in_batch
        )


class PipelineState(TrainerCallback):
    """Keeps the pipeline's position in every checkpoint, and restores it when
    the Trainer resumes."""

    def __init__(self, batches: forebay.Epochs, resume: str | None) -> None:
        self.batches, self.resume = batches, resume

    def on_save(
        self, args: TrainingArguments, state: Any, control: Any, **kw: Any
    ) -> None:
        if state.is_world_process_zero:
            path = (
                f"{args.output_dir}/checkpoint-{state.global_step}/forebay.pt"
            )
            torch.save(self.batches.state_dict(), path)

    def on_train_begin(
        self, args: TrainingArguments, state: Any, control: Any, **kw: Any
    ) -> None:
        if self.resume:
            self.batches.load_state_dict(
                torch.load(f"{self.resume}/forebay.pt")
            )


def train(resume: str | None = None) -> torch.nn.Module:
    batches = forebay.Epochs(pipeline(), length=forebay.EpochLength.LEFT)
    trainer = ForebayTrainer(
        model=model(),
        args=targs,
        batches=batches,
        callbacks=[PipelineState(batches, resume)],
    )
    trainer.remove_callback(PrinterCallback)
    trainer.train(resume_from_checkpoint=resume)
    return trainer.model


trained = train()

# The reference: the same batches in a plain loop, each optimizer step's loss
# the cross-entropy of its counted targets summed over its two micro-batches and
# divided by their number.
reference = model().to(targs.device)
optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-3, weight_decay=0.0)
batches = pipeline().steps()
for _ in range(4):
    group = [next(batches)[1] for _ in range(2)]
    counted = sum(b["loss_mask"].sum() for b in group)
    for b in group:
        t = b["tokens"]
        pos = b["position_ids"].long()
        logits = reference(
            input_ids=t[:, :-1], position_ids=pos, use_cache=False
        ).logits
        ce = F.cross_entropy(
            logits.flatten(0, 1), t[:, 1:].flatten(), reduction="none"
        )
        ((ce * b["loss_mask"].flatten()).sum() / counted).backward()
    torch.nn.utils.clip_grad_norm_(reference.parameters(), targs.max_grad_norm)
    optimizer.step()
    optimizer.zero_grad()
for (name, a), b in zip(trained.named_parameters(), reference.parameters()):
    torch.testing.assert_close(a, b, msg=name)
print("Trainer and the explicit loss trained the same weights")

resumed = train(resume="ckpt-hf-lm/checkpoint-2")
for a, b in zip(trained.parameters(), resumed.parameters()):
    torch.testing.assert_close(a, b)
print(
    "resumed from step 2: the same weights as the run that was not interrupted"
)
