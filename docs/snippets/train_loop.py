import glob
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

import forebay

device = "cuda:0" if torch.cuda.is_available() else "cpu"
amp_dtype = torch.float16 if device != "cpu" else torch.bfloat16
torch.manual_seed(0)

# --- data: every 8th toy image is held out, and both sets are indexed in place
files = sorted(glob.glob("data/images/*/*.jpg"))
forebay.index.files(
    "data/train_ds",
    [f for i, f in enumerate(files) if i % 8],
    fields_from_path=forebay.index.PARENT,
)
forebay.index.files(
    "data/val_ds",
    [f for i, f in enumerate(files) if i % 8 == 0],
    fields_from_path=forebay.index.PARENT,
)

# --8<-- [start:train]
STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
# (RESIZE: the evaluation short side before the centre crop)
BATCH, SIZE, RESIZE = 32, 64, 73


def train_pipe() -> forebay.Pipeline:
    # shuffled, endless
    plan = forebay.Plan(
        forebay.Dataset("data/train_ds"), global_batch_size=BATCH, seed=0
    )
    return (
        forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
        .transform(
            forebay.RandomResizedCrop(SIZE),
            forebay.HFlip(),
            forebay.ColorJitter(brightness=0.2, contrast=0.2),
            forebay.Normalize(*STATS),
        )
        .to_torch(device)
    )


# --8<-- [end:train]


# --8<-- [start:validate]
def eval_pipe() -> forebay.Pipeline:
    # Every image once per pass: 32 images in batches of 24 and 8, as
    # Last.PARTIAL allows a smaller last batch.
    plan = forebay.Plan(
        forebay.Dataset("data/val_ds"),
        global_batch_size=24,
        seed=0,
        shuffle=forebay.Shuffle.NONE,
        last=forebay.Last.PARTIAL,
    )
    return (
        forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
        .transform(
            forebay.Resize(RESIZE),
            forebay.CenterCrop(SIZE),
            forebay.Normalize(*STATS),
        )
        .to_torch(device, max_failures=0)
    )


# --8<-- [end:validate]


def make_model() -> nn.Module:
    def block(i: int, o: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(i, o, 3, padding=1),
            nn.BatchNorm2d(o),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

    return nn.Sequential(
        block(3, 16),
        block(16, 32),
        block(32, 64),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(64, 4),
    ).to(device)


@torch.no_grad()
def evaluate(model: nn.Module, val: forebay.Pipeline) -> float:
    model.eval()
    hit = n = 0
    for _, batch in val.epoch(0):  # exactly one pass over the set
        with torch.autocast(device.split(":")[0], dtype=amp_dtype):
            pred = model(batch["image"]).argmax(1)
        hit += (pred == batch["label"]).sum().item()
        n += len(pred)
    model.train()
    return hit / n


def fit(
    until: int, resume: str | None = None, save_at: int | None = None
) -> tuple[dict[int, Any], forebay.Pipeline]:
    """Train from the checkpoint `resume`, or from step 0, up to step `until`.

    Returns the rows of each step and the training pipeline.
    """
    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    # fp16 needs it, bf16 does not
    scaler = torch.amp.GradScaler("cuda", enabled=device != "cpu")
    train, val = train_pipe(), eval_pipe()
    steps_per_epoch = train.plan.steps(0)
    if resume:
        ck = torch.load(resume)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        # the data continues at the checkpoint's step
        train.load_state_dict(ck["data"])
        print(
            f"resumed at step {ck['data']['step']} (epoch {ck['data']['step'] // steps_per_epoch})"
        )
    rows = {}
    for step, batch in train.steps():
        with torch.autocast(device.split(":")[0], dtype=amp_dtype):
            loss = F.cross_entropy(model(batch["image"]), batch["label"])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        rows[step] = batch["row"].tolist()
        if (step + 1) % steps_per_epoch == 0:
            print(
                f"epoch {step // steps_per_epoch}: step {step} loss {loss.item():.3f} "
                f"val acc {evaluate(model, val):.2f}"
            )
        if step + 1 == save_at:  # a checkpoint in the middle of an epoch
            torch.save(
                {
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                    "data": train.state_dict(),
                },
                "data/ckpt.pt",
            )
            print("checkpoint: next step", train.state_dict()["step"])
        if step + 1 == until:
            break
    return rows, train


print(f"device {device}, autocast {amp_dtype}")
# --8<-- [start:restart]
rows, train = fit(until=21, save_at=10)  # 3 epochs of 7 steps
print("again, from the checkpoint:")
resumed, _ = fit(until=21, resume="data/ckpt.pt")
same_rows = all(rows[s] == resumed[s] for s in range(10, 21))
assert same_rows
print("steps 10..20 saw the same rows:", same_rows)
# --8<-- [end:restart]
print("--- explain")
print(train.explain())
