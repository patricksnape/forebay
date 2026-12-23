"""The Flickr8k CLIP input as fast as torch makes it: a worker takes its whole batch of rows in one Lance `take`
(`__getitems__`), decodes with torchvision, resizes uint8 and tokenises the captions in one call; the GPU normalises."""
import lance
import torch


class Batches(torch.utils.data.Dataset):
    def __init__(self, uri, tokenizer, max_len, size):
        self.uri, self.tokenizer, self.max_len, self.size = uri, tokenizer, max_len, size
        self.ds = lance.dataset(uri)

    def __len__(self):
        return self.ds.count_rows()

    def image(self, jpeg):
        from torchvision.io import ImageReadMode, decode_jpeg
        from torchvision.transforms.v2.functional import resize

        x = decode_jpeg(torch.frombuffer(bytearray(jpeg), dtype=torch.uint8), mode=ImageReadMode.RGB)
        x = x.permute(1, 2, 0).contiguous().permute(2, 0, 1)  # (torchvision's resize is fastest on this layout)
        return resize(x, list(self.size), antialias=True)

    def __getitems__(self, rows):
        t = self.ds.take(rows, columns=["image", "captions"])
        images = torch.stack([self.image(b) for b in t.column("image").to_pylist()])
        captions = [max(c, key=len) for c in t.column("captions").to_pylist()]
        ids = self.tokenizer(captions, truncation=True, padding="max_length", max_length=self.max_len,
                             return_tensors="pt")
        return images, ids["input_ids"], ids["attention_mask"]


def as_is(batch):
    return batch


def loader(uri, tokenizer, config, workers, prefetch):
    ds = Batches(uri, tokenizer, config.max_len, config.img_size)
    dl = torch.utils.data.DataLoader(ds, batch_size=config.bs, shuffle=False, num_workers=workers,
                                     prefetch_factor=prefetch, pin_memory=True, persistent_workers=True,
                                     collate_fn=as_is, multiprocessing_context="spawn")
    while True:
        for x, ids, mask in dl:
            x = x.cuda(non_blocking=True).float().div_(127.5).sub_(1)
            yield x, ids.cuda(non_blocking=True), mask.cuda(non_blocking=True)
