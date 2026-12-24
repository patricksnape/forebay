"""forebay tensor lane through fb.Pipeline: {"latent": bf16 [B,16,21,60,104], "text": bf16 [B,512,4096]}."""


def forebay(uri: str, batch: int = 8, endpoint: str | None = None):
    import forebay as fb

    pipe = (fb.Pipeline(fb.Plan(fb.Dataset(uri, endpoint=endpoint), global_batch_size=batch), fb.Tensor("latent", dtype=fb.DType.BFLOAT16, shape=(16, 21, 60, 104)), fb.Tensor("text", dtype=fb.DType.BFLOAT16, shape=(512, 4096)))
            .to_torch("cuda:0"))
    for _, b in pipe.steps():
        yield {"latent": b["latent"], "text": b["text"]}
