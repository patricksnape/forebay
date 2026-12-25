# Conversations with images for a Qwen2-VL-family model, packed end to end.
import json
import os

import numpy as np
from PIL import Image
from transformers import AutoProcessor

import forebay
from qwen_vl_map import qwen_vl_inputs

processor = AutoProcessor.from_pretrained(
    "Qwen/Qwen2.5-VL-3B-Instruct", max_pixels=768 * 768
)
os.makedirs("data/qwen-vl", exist_ok=True)
rng = np.random.default_rng(0)
with open("data/qwen-vl/chat.jsonl", "w") as f:
    for i in range(8):
        size = (300 + 60 * i, 400, 3)
        image = Image.fromarray(rng.integers(0, 256, size, dtype=np.uint8))
        image.save(f"data/qwen-vl/{i}.jpg")
        ask = [{"type": "image"}, {"type": "text", "text": "What is this?"}]
        answer = [{"type": "text", "text": f"Noise, number {i}."}]
        record = {
            "messages": [
                {"role": "user", "content": ask},
                {"role": "assistant", "content": answer},
            ],
            "images": [f"{i}.jpg"],
        }
        f.write(json.dumps(record) + "\n")
Chat = forebay.ingest.Chat
forebay.ingest.tokenize(
    "data/qwen-vl-tok",
    "data/qwen-vl/chat.jsonl",
    processor,
    column=Chat(images="images"),
    overwrite=True,
)

plan = forebay.Plan(
    forebay.Dataset("data/qwen-vl-tok"), global_batch_size=4, seed=0
)
pipe = forebay.Pipeline(
    plan,
    forebay.Image(Chat.IMAGES, name="patches", select=forebay.Patches()),
    forebay.Fields(*Chat.COLUMNS, "image_grid_thw", "position_ids"),
).to_torch("cpu")
images = processor.image_processor
for step, batch in pipe.epoch(0):
    inputs = qwen_vl_inputs(batch, images.image_mean, images.image_std)
    # loss = model(**inputs, use_cache=False).loss
    assert inputs["position_ids"].shape == (4, *inputs["input_ids"].shape)
    patches = int(inputs["image_grid_thw"].prod(1).sum())
    assert inputs["pixel_values"].shape == (patches, 3 * 2 * 14 * 14)
print(tuple(inputs["input_ids"].shape), tuple(inputs["pixel_values"].shape))
