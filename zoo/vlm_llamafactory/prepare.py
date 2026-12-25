"""Conversations about COCO photos, from the captions: OUT/chat.json for LlamaFactory (its `sharegpt` layout, with an
`<image>` in the text for each image, and OUT/dataset_info.json beside it), OUT/chat.jsonl for forebay (an image entry
for each) and OUT/index, the conversations tokenized for forebay. Three in four have one image and two questions about
it; one in four compares two images.
python zoo/vlm_llamafactory/prepare.py COCO_DIR MODEL_DIR OUT  (COCO_DIR: val2017/ and captions_val2017.json)"""
import json
import os
import sys

import forebay


def records(coco: str) -> list[tuple[list[tuple[str, str]], list[str]]]:
    """((question, answer) turns, image paths) of each conversation; `<image>` marks an image in a question."""
    with open(os.path.join(coco, "captions_val2017.json")) as f:
        notes = json.load(f)
    says: dict[int, list[str]] = {}
    for a in notes["annotations"]:
        says.setdefault(a["image_id"], []).append(a["caption"].strip())
    images = [(os.path.join(os.path.abspath(coco), "val2017", i["file_name"]), says[i["id"]])
              for i in sorted(notes["images"], key=lambda i: i["id"]) if i["id"] in says]
    out, at = [], 0
    while at + 2 <= len(images):
        (p, a), (q, b) = images[at], images[at + 1]
        if len(out) % 4 == 3:
            out.append(([("<image><image>What do these two photos show?", f"First: {a[0]} Second: {b[0]}")], [p, q]))
            at += 2
        else:
            out.append(([("<image>What does this photo show?", a[0]), ("Say it in other words.", a[1])], [p]))
            at += 1
    return out


def main(coco: str, model: str, out: str) -> None:
    os.makedirs(out, exist_ok=True)
    rows = records(coco)
    turns = [[m for q, a in t for m in (("user", q), ("assistant", a))] for t, _ in rows]
    with open(os.path.join(out, "chat.json"), "w") as f:
        json.dump([{"messages": [{"role": r, "content": c} for r, c in t], "images": p}
                   for t, (_, p) in zip(turns, rows)], f)
    tags = dict(role_tag="role", content_tag="content", user_tag="user", assistant_tag="assistant")
    with open(os.path.join(out, "dataset_info.json"), "w") as f:
        json.dump({"chat": {"file_name": "chat.json", "formatting": "sharegpt", "tags": tags,
                            "columns": {"messages": "messages", "images": "images"}}}, f)

    def content(text: str) -> list[dict[str, str]]:
        n = text.count("<image>")
        return [{"type": "image"}] * n + [{"type": "text", "text": text.replace("<image>", "")}]

    with open(os.path.join(out, "chat.jsonl"), "w") as f:
        for t, (_, p) in zip(turns, rows):
            f.write(json.dumps({"messages": [{"role": r, "content": content(c)} for r, c in t], "images": p}) + "\n")
    from transformers import AutoProcessor

    # LlamaFactory's image_max_pixels.
    processor = AutoProcessor.from_pretrained(model, max_pixels=768 * 768)
    forebay.ingest.tokenize(os.path.join(out, "index"), os.path.join(out, "chat.jsonl"), processor,
                            column=forebay.ingest.Chat(images="images"), overwrite=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
