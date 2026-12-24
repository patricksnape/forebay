"""forebay through its Python API, the same contract as the other image loaders: uint8 [B, 3, 224, 224] and labels
on the GPU (torch tensors, or JAX arrays). The dataset is indexed in place (forebay.index.files) or primed."""


def _pipe(uri: str, batch: int, threads: int | None, resize_on: str = "auto", dct_scaling: bool = True,
          jpeg: str = "cpu", jpeg_share: float = 0.25):
    import forebay

    plan = forebay.Plan(forebay.Dataset(uri), global_batch_size=batch, seed=0)
    image = forebay.Pipeline(plan, forebay.Image(resize_on=forebay.ResizeOn(resize_on), dct_scaling=dct_scaling,
                                             jpeg=forebay.Jpeg(jpeg), jpeg_share=jpeg_share), forebay.Fields("label"))
    pipe = image.transform(forebay.RandomResizedCrop(224), forebay.HFlip())
    if threads:
        pipe = pipe.tuned(forebay.Tuning(loader=forebay.tuning.Loader(threads=threads)))
    return pipe


def forebay(uri: str, batch: int = 256, threads: int | None = None, resize_on: str = "auto", dct_scaling: bool = True,
            jpeg: str = "cpu", jpeg_share: float = 0.25):
    """PyTorch. JPEGs decode on the CPU (the default); `resize_on="cpu"` keeps the crop's resize there too."""
    for _, b in _pipe(uri, batch, threads, resize_on, dct_scaling, jpeg, jpeg_share).to_torch("cuda:0").steps():
        yield b["image"], b["label"]


def forebay_jax(uri: str, batch: int = 256, threads: int | None = None, jpeg: str = "cpu"):
    """JAX: jax.Arrays on the GPU."""
    for _, b in _pipe(uri, batch, threads, jpeg=jpeg).to_jax(0).steps():
        yield b["image"], b["label"]
