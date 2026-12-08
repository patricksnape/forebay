"""forebay through its Python API (fb.Pipeline), same contract as the other image loaders:
(uint8 [B,3,224,224] on the GPU, int64 labels on the GPU)."""


def forebay(uri: str, batch: int = 256, threads: int = 10, shuffle: str = "global", kind: str = "lance",
            lookahead: int = 4, io_limit: int = 16, endpoint: str | None = None, resize: str = "gpu"):
    import forebay as fb
    from forebay.options import shuffle_from_wire

    src = fb.Dataset(uri, endpoint=endpoint) if kind == "lance" else fb.Pack(uri, endpoint=endpoint)
    pipe = (fb.Pipeline(fb.Plan(src, batch=batch, shuffle=shuffle_from_wire(shuffle)))
            .image(resize_on=fb.ResizeOn(resize)).transform(fb.RandomResizedCrop(224), fb.HFlip()).to_torch("cuda:0", tuning=fb.Tuning(loader=fb.tuning.Loader(threads=threads, lookahead=lookahead), io=fb.tuning.IO(io_limit=io_limit))))
    for _, b in pipe:
        yield b["image"], b["label"]
