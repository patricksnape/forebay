"""NVIDIA DALI image loader as DALI's ImageNet training example builds it: the file reader, a crop-aware decode on
the GPU (nvJPEG decodes only the random crop's region) or the CPU, a resize to 224 on the GPU with the example's
triangular filter and a random flip. The same contract as the
other image loaders: uint8 [B, 3, 224, 224] and labels on the GPU (torch tensors, or JAX arrays)."""


def _pipeline(root: str, batch: int, threads: int, seed: int, decoder: str = "mixed",
              dynamic: bool = False):
    from nvidia.dali import fn, pipeline_def, types

    @pipeline_def(batch_size=batch, num_threads=threads, device_id=0, seed=seed, exec_dynamic=dynamic)
    def train():
        jpegs, labels = fn.readers.file(file_root=root, random_shuffle=True, name="Reader")
        images = fn.decoders.image_random_crop(jpegs, device=decoder, output_type=types.RGB,
                                               random_area=[0.08, 1.0], random_aspect_ratio=[3 / 4, 4 / 3])
        images = fn.resize(images.gpu(), resize_x=224, resize_y=224, interp_type=types.INTERP_TRIANGULAR)
        images = fn.flip(images, horizontal=fn.random.coin_flip())
        images = fn.transpose(images, perm=[2, 0, 1])  # (HWC -> CHW, uint8)
        return images, labels.gpu()

    p = train()
    p.build()
    return p


def dali(root: str, batch: int = 256, threads: int = 6, seed: int = 0, decoder: str = "mixed",
         dynamic: bool = False):
    """PyTorch: DALI's torch iterator. `decoder`: "mixed" (nvJPEG) or "cpu"; `dynamic`: DALI's dynamic executor."""
    from nvidia.dali.plugin.pytorch import DALIGenericIterator, LastBatchPolicy

    it = DALIGenericIterator(_pipeline(root, batch, threads, seed, decoder, dynamic), ["image", "label"], reader_name="Reader",
                             auto_reset=True, last_batch_policy=LastBatchPolicy.DROP)
    while True:
        for out in it:
            yield out[0]["image"], out[0]["label"].squeeze(-1).long()


def dali_jax(root: str, batch: int = 256, threads: int = 6, seed: int = 0):
    """JAX: DALI's JAX iterator (jax.Arrays on the GPU)."""
    from nvidia.dali.plugin.jax import DALIGenericIterator

    it = DALIGenericIterator(_pipeline(root, batch, threads, seed), ["image", "label"], reader_name="Reader",
                             auto_reset=True)
    while True:
        for out in it:
            yield out["image"], out["label"]
