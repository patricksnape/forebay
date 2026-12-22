import numpy as np
from PIL import Image, ImageDraw

import forebay

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SIZE = 160

ds = forebay.Dataset("data/ds")
plan = forebay.Plan(ds, global_batch_size=64, seed=0)
pipe = (
    forebay.Pipeline(plan, forebay.Image(), forebay.Fields("label"))
    .transform(
        forebay.RandomResizedCrop(SIZE),
        forebay.HFlip(),
        forebay.ColorJitter(0.4, 0.4),
        forebay.Normalize(MEAN, STD),
    )
    .to_numpy()
)

batch = pipe.batch_at(0)  # exactly what training gets at step 0
files, names = forebay.row_keys(ds), ds.classes

sheet = Image.new("RGB", (6 * SIZE, 2 * SIZE), "white")
for i in range(6):
    row = batch["row"][i]
    # above: the file, with the crop that was drawn from it
    source = Image.open(files[row]).convert("RGB")
    x, y, w, h = batch["crop"][i]
    ImageDraw.Draw(source).rectangle(
        (x, y, x + w, y + h), outline="red", width=4
    )
    source.thumbnail((SIZE - 8, SIZE - 8))
    sheet.paste(source, (i * SIZE, 0))
    # below: what the model sees, with Normalize undone
    pixels = batch["image"][i] * np.reshape(STD, (3, 1, 1))
    pixels = (pixels + np.reshape(MEAN, (3, 1, 1))) * 255
    pixels = pixels.clip(0, 255).astype(np.uint8).transpose(1, 2, 0)
    sheet.paste(Image.fromarray(pixels), (i * SIZE, SIZE))
    print(
        f"row {row:3} {names[batch['label'][i]]}/{files[row].split('/')[-1]}"
        f" flipped: {bool(batch['flip'][i])}"
    )
sheet.save("batch.png")
