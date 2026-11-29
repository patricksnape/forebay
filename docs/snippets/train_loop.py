import glob
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

import forebay

device = "cuda:0" if torch.cuda.is_available() else "cpu"
amp_dtype = torch.float16 if device != "cpu" else torch.bfloat16
torch.manual_seed(0)

# --- data: every 8th toy image is held out for evaluation; both sets are indexed in place --------
files = sorted(os.path.abspath(f) for f in glob.glob("data/images/*/*.jpg"))   # relative paths would resolve against the dataset
forebay.index.files("data/train_ds", [f for i, f in enumerate(files) if i % 8], label="parent")
forebay.index.files("data/val_ds", [f for i, f in enumerate(files) if i % 8 == 0], label="parent")

STATS = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
BATCH, SIZE = 32, 64


def train_pipe():
    plan = forebay.Plan(forebay.Dataset("data/train_ds"), batch=BATCH, seed=0)            # shuffled, endless
    return (forebay.Pipeline(plan).image(size=SIZE)                                  # random-resized crop + flip
            .augment(forebay.ColorJitter(brightness=0.2, contrast=0.2), forebay.Normalize(*STATS))
            .to_torch(device))


def eval_pipe():
    # every image once per pass: 32 images in batches of 24 and 8 (Last.PARTIAL: a smaller last batch)
    plan = forebay.Plan(forebay.Dataset("data/val_ds"), batch=24, seed=0, shuffle=forebay.Shuffle.NONE, last=forebay.Last.PARTIAL)
    return (forebay.Pipeline(plan).image(size=SIZE, crop=forebay.Crop.CENTER)             # resize + centre crop
            .augment(forebay.Normalize(*STATS))
            .to_torch(device))


def make_model():
    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
    return nn.Sequential(block(3, 16), block(16, 32), block(32, 64), nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(), nn.Linear(64, 4)).to(device)


@torch.no_grad()
def evaluate(model, val):
    model.eval()
    hit = n = 0
    for _, batch in val.epoch(0):                                               # exactly one pass
        with torch.autocast(device.split(":")[0], dtype=amp_dtype):
            pred = model(batch["image"]).argmax(1)
        hit += (pred == batch["label"]).sum().item()
        n += len(pred)
    model.train()
    return hit / n


def fit(until, resume=None, save_at=None):
    """Train from the checkpoint `resume` (or step 0) up to step `until`; returns the rows of each step."""
    model = make_model()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=device != "cpu")             # fp16 needs it; bf16 does not
    train, val = train_pipe(), eval_pipe()
    steps_per_epoch = len(train)
    if resume:
        ck = torch.load(resume)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        train.load_state_dict(ck["data"])                                      # continues at that step
        print(f"resumed at step {ck['data']['step']} (epoch {ck['data']['step'] // steps_per_epoch})")
    rows = {}
    for step, batch in train:
        with torch.autocast(device.split(":")[0], dtype=amp_dtype):
            loss = F.cross_entropy(model(batch["image"]), batch["label"])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        rows[step] = batch["row"]
        if (step + 1) % steps_per_epoch == 0:
            print(f"epoch {step // steps_per_epoch}: step {step} loss {loss.item():.3f} "
                  f"val acc {evaluate(model, val):.2f}")
        if step + 1 == save_at:                                                # mid-epoch checkpoint
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                        "data": train.state_dict()}, "data/ckpt.pt")
            print("checkpoint:", train.state_dict())
        if step + 1 == until:
            break
    return rows, train


print(f"device {device}, autocast {amp_dtype}")
rows, train = fit(until=21, save_at=10)                                        # 3 epochs of 7 steps
print("again, from the checkpoint:")
resumed, _ = fit(until=21, resume="data/ckpt.pt")
print("steps 10..20 saw the same rows:", all(rows[s] == resumed[s] for s in range(10, 21)))
print("--- explain")
train.explain()
