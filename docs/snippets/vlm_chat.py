# Conversations with images for a vision-language model: ids, assistant masks
# and images in one row each, the processor's pixels made on the engine's
# threads.
import json
import os

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor
from trl.trainer.sft_trainer import DataCollatorForVisionLanguageModeling

import forebay
from vlm_chat_map import vlm_inputs

processor = AutoProcessor.from_pretrained("HuggingFaceTB/SmolVLM-256M-Instruct")
os.makedirs("data/vlm", exist_ok=True)
rng = np.random.default_rng(0)
for name, (w, h) in {
    "cat.jpg": (640, 480),
    "dog.jpg": (300, 500),
    "sign.jpg": (512, 512),
}.items():
    y, x = np.mgrid[0:h, 0:w]
    rgb = np.stack(
        [x * 255 // w, y * 255 // h, (x + y) % 256], -1
    ) + rng.integers(0, 32, (h, w, 3))
    Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).save(
        f"data/vlm/{name}", quality=90
    )


def turn(role: str, text: str, images: int = 0) -> dict:
    return {
        "role": role,
        "content": [{"type": "image"}] * images
        + [{"type": "text", "text": text}],
    }


records = [
    {
        "messages": [turn("user", "Hello!"), turn("assistant", "Hi there.")],
        "images": [],
    },
    {
        "messages": [
            turn("user", "What is this?", 1),
            turn("assistant", "A cat."),
        ],
        "images": ["cat.jpg"],
    },
    {
        "messages": [
            turn("user", "Compare them.", 2),
            turn("assistant", "A dog, then a sign."),
        ],
        "images": ["dog.jpg", "sign.jpg"],
    },
]
with open("data/vlm/chat.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in records)
forebay.ingest.tokenize(
    "data/vlm-tok",
    "data/vlm/chat.jsonl",
    processor,
    column=forebay.ingest.Chat(images="images"),
    overwrite=True,
)

plan = forebay.Plan(
    forebay.Dataset("data/vlm-tok"), global_batch_size=3, seed=0
)
pipe = forebay.Pipeline(
    plan,
    forebay.Image(
        forebay.ingest.Chat.IMAGES, name="patches", select=forebay.Patches()
    ),
    forebay.Image(forebay.ingest.Chat.IMAGES, name="overview"),
    forebay.Fields(*forebay.ingest.Chat.COLUMNS),
)
pipe = pipe.transform(
    forebay.Resize((512, 512), interpolation=forebay.Interpolation.LANCZOS),
    columns=["overview"],
).to_torch("cpu")
step, batch = next(iter(pipe.epoch(0)))
inputs = vlm_inputs(batch, pad_id=processor.tokenizer.pad_token_id)

# The same inputs as TRL's collator makes from the records, in the batch's
# order.
examples = []
for row in batch["row"].tolist():
    images = [Image.open(f"data/vlm/{p}") for p in records[row]["images"]]
    examples.append({"messages": records[row]["messages"], "images": images})
reference = DataCollatorForVisionLanguageModeling(processor)(examples)
for key in ("input_ids", "attention_mask", "labels", "pixel_attention_mask"):
    assert torch.equal(inputs[key], reference[key]), key
assert torch.allclose(
    inputs["pixel_values"], reference["pixel_values"], atol=1e-6
)
print(tuple(inputs["input_ids"].shape), tuple(inputs["pixel_values"].shape))
